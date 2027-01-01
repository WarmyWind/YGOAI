#!/usr/bin/env python3
"""
M3.3 Paired Search Verification & Calibration:
  - --calibrate: quick 40-game mirror check (trigger rate, ms/search, WR lift)
  - --run-1000:
      Test A: 1,000-game Paired Mirror (500 fixed seeds x 2 swapped sides, strictly oppo_info=False)
              Main+Search vs Main Policy-Only, computing exact two-sided McNemar & Binomial p-value.
      Test B: 200-game Paired CRN vs OOB-clamped 0546_22750M (Policy-Only vs +Hybrid Search on exact same 200 seeds).
"""
import argparse
import gc
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
    if "microsoft" in platform.release().lower()
    else "",
)

import flax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession

from ygoai.rl.jax import get_compute_dtype
from ygoai.rl.jax.agent_p2 import ModelArgsP2, RNNAgentP2
from ygoai.rl.jax.hl_gauss import HLGaussTransform
from ygoai.rl.jax.search_p3 import (
    BeliefWorldSampler,
    DECK_ORDER,
    HybridSearchAgent,
    ISPUCTSearchAgent,
    MultiDepthTreeSearchAgent,
    SequentialHalvingTreeSearchAgent,
)
from ygoai.utils import init_ygopro, load_card_priors

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from p2_eval import LoadedModel


from typing import Dict, List, Optional

def build_p3_search_agent(
    repo: Path,
    ckpt_path: Path,
    priors: np.ndarray,
    tau_p: float = 0.85,
    tau_m: float = 0.50,
    tau_h: float = 0.35,
    c_scale: float = 2.0,
    model_args: Optional[ModelArgsP2] = None,
    open_world: bool = True,
    deck_dir: Optional[Path] = None,
    meta: Optional[Dict] = None,
    t1_only: bool = False,
    max_replay_ms: float = 250.0,
    d1_t1: int = 4,
    d2_t1: int = 4,
    d_lbs: int = 5,
    q_span_floor: float = 0.30,
    leaf_value_mode: str = "auto",
    max_root_abs_v: float = 0.88,
    search_mode: str = "flat",
    m_cand: int = 4,
    k_worlds: int = 4,
    k_t1: int = 0,
    tree_forks: int = 4,
    tree_plies: int = 6,
    fork_tau: float = 0.88,
    c_prior: float = 0.04,
    opp_pessimism: float = 0.50,
    dynamic_risk: bool = False,
    m_keep: int = 3,
    k_screen: int = 4,
    screen_plies: int = 2,
    puct_waves: int = 8,
    c_puct: float = 1.15,
    fpu_reduction: float = 0.15,
    max_children: int = 4,
    forced_tau: float = 0.94,
    max_forced_chain: int = 6,
    max_total_plies: int = 24,
    max_total_branches: int = 224,
    screen_forks: int = 2,
    c_prior_s1: float = 0.055,
    cvar_tail_k: int = 2,
    enable_3way_fork: bool = False,
    three_way_scope: str = "",
    t1_strict_cvar: bool = False,
    fork3_p12_thresh: float = 0.85,
    fork3_p3_min: float = 0.08,
    exit_temp: float = 0.035,
    skip_msg_ids: tuple = (),
) -> HybridSearchAgent:
    if meta is None:
        auto_mp = ckpt_path.parent / f"{ckpt_path.stem}_meta.json"
        if auto_mp.exists():
            meta = json.loads(auto_mp.read_text(encoding="utf-8"))
        else:
            meta = {}
    if model_args is not None:
        m = model_args
    elif meta:
        from s2_eval import build_model_args_from_meta
        m = build_model_args_from_meta(meta)
    else:
        m = ModelArgsP2()
    emb_shape = (priors.shape[0] - 1, priors.shape[1])
    cdtype = get_compute_dtype()
    actor_root = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=True, eval=True, **asdict(m)
    )
    actor_masked = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=True, eval=False, **asdict(m)
    )
    critic = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=False, eval=False, **asdict(m)
    )
    import ygoenv
    d_list = list(meta.get("deck_names") or [])
    d_hint = d_list[0] if d_list else "Branded"
    n_hist = int(meta.get("n_history_actions", 48 if meta else 32))
    dummy = ygoenv.make(
        "YGOPro-v1", env_type="gymnasium", num_envs=1, num_threads=1, seed=1,
        deck1=d_hint, deck2=d_hint,
        max_options=int(meta.get("max_options", 48)),
        max_cards=int(meta.get("max_cards", 64)),
        n_history_actions=n_hist, play_mode="self", timeout=0, oppo_info=False,
        prune_lossless=True, skip_oppo_hidden_tokens=True,
        choose_turn_order=bool(meta.get("choose_turn_order", True if meta else False)),
        public_event_history=bool(meta.get("public_event_history", True if meta else False)),
        deck_order_critic=bool(meta.get("deck_order_critic", False)),
    )
    s_obs = jax.tree.map(lambda x: jnp.array([x]), dummy.observation_space.sample())
    dummy.close()

    k = jax.random.PRNGKey(0)
    a_t = flax.core.unfreeze(actor_root.init(
        k, s_obs, actor_root.init_rnn_state(1),
        return_belief=True, return_obs_value=m.use_obs_value, return_raw_value=m.use_raw_value_head,
    ))
    oc0 = jnp.zeros((1, 8), dtype=jnp.float32) if m.use_critic_opp_cond else None
    c_t = flax.core.unfreeze(critic.init(
        k, s_obs, critic.init_rnn_state(1),
        return_raw_value=m.use_raw_value_head, opp_cond=oc0,
    ))
    tmpl = {"actor": {"params": a_t["params"], "batch_stats": {}}, "critic": {"params": c_t["params"], "batch_stats": {}}}
    raw_bytes = Path(ckpt_path).read_bytes()
    try:
        loaded = flax.serialization.from_bytes(tmpl, raw_bytes)
        actor_v = flax.core.unfreeze(loaded["actor"])
        critic_v = flax.core.unfreeze(loaded["critic"])
    except ValueError:
        from ygoai.rl.jax.agent_p2 import warmstart_merge_params
        raw_d = flax.serialization.msgpack_restore(raw_bytes)
        actor_v, _ = warmstart_merge_params(tmpl["actor"], raw_d["actor"])
        critic_v, _ = warmstart_merge_params(tmpl["critic"], raw_d["critic"])
    shared_emb = jax.device_put(priors.astype(np.float32))
    actor_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
    critic_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
    loaded = {"actor": actor_v, "critic": critic_v}

    hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51, sigma_ratio=0.75)
    sampler = BeliefWorldSampler(
        repo,
        deck_dir=deck_dir or (repo / "assets/deck_md_2026" if (repo / "assets/deck_md_2026").exists() else None),
        deck_names=d_list or None,
        strict_closed_world=not open_world,
    )
    common_kw = dict(
        actor_root=actor_root,
        actor_masked=actor_masked,
        actor_vars=jax.device_put(loaded["actor"]),
        critic=critic,
        critic_vars=jax.device_put(loaded["critic"]),
        hl_gauss=hl,
        world_sampler=sampler,
        tau_p=tau_p,
        tau_m=tau_m,
        tau_h=tau_h,
        c_scale=c_scale,
        has_obs_value=m.use_obs_value,
        use_raw_value_head=m.use_raw_value_head,
        use_critic_opp_cond=m.use_critic_opp_cond,
        t1_only=t1_only,
        max_replay_ms=max_replay_ms,
        d1_t1=d1_t1,
        d2_t1=d2_t1,
        d_lbs=d_lbs,
        q_span_floor=q_span_floor,
        leaf_value_mode=leaf_value_mode,
        max_root_abs_v=max_root_abs_v,
        skip_msg_ids=skip_msg_ids,
    )
    if search_mode == "puct_v1":
        return ISPUCTSearchAgent(
            m_t1=m_cand,
            k_t1=k_worlds,
            m_lbs=m_cand,
            k_lbs=k_worlds,
            c_prior=c_prior,
            opp_pessimism=opp_pessimism,
            exit_temp=exit_temp,
            dynamic_risk=dynamic_risk,
            m_keep=m_keep,
            k_screen=k_screen,
            screen_plies=screen_plies,
            puct_waves=puct_waves,
            c_puct=c_puct,
            fpu_reduction=fpu_reduction,
            max_children=max_children,
            forced_tau=forced_tau,
            max_forced_chain=max_forced_chain,
            max_total_plies=max_total_plies,
            max_total_branches=max_total_branches,
            **common_kw,
        )
    if search_mode in ("tree_v3_sh", "tree_v3_hybrid"):
        eff_m_keep = max(m_cand, m_keep) if search_mode == "tree_v3_hybrid" else m_keep
        eff_t1_strict = True if search_mode == "tree_v3_hybrid" else t1_strict_cvar
        eff_scope = three_way_scope or ("non_t1" if search_mode == "tree_v3_hybrid" else ("all" if enable_3way_fork else "none"))
        eff_k_t1 = int(k_t1) if int(k_t1) > 0 else int(k_worlds)
        return SequentialHalvingTreeSearchAgent(
            m_t1=m_cand,
            k_t1=eff_k_t1,
            m_lbs=m_cand,
            k_lbs=k_worlds,
            tree_forks=tree_forks,
            tree_plies=tree_plies,
            fork_tau=fork_tau,
            c_prior=c_prior,
            opp_pessimism=opp_pessimism,
            exit_temp=exit_temp,
            dynamic_risk=dynamic_risk,
            m_keep=eff_m_keep,
            k_screen=k_screen,
            screen_forks=screen_forks,
            screen_plies=screen_plies,
            c_prior_s1=c_prior_s1,
            cvar_tail_k=cvar_tail_k,
            enable_3way_fork=enable_3way_fork,
            three_way_scope=eff_scope,
            t1_strict_cvar=eff_t1_strict,
            fork3_p12_thresh=fork3_p12_thresh,
            fork3_p3_min=fork3_p3_min,
            **common_kw,
        )
    if search_mode == "tree_v2":
        return MultiDepthTreeSearchAgent(
            m_t1=m_cand,
            k_t1=k_worlds,
            m_lbs=m_cand,
            k_lbs=k_worlds,
            tree_forks=tree_forks,
            tree_plies=tree_plies,
            fork_tau=fork_tau,
            c_prior=c_prior,
            opp_pessimism=opp_pessimism,
            exit_temp=exit_temp,
            dynamic_risk=dynamic_risk,
            **common_kw,
        )
    return HybridSearchAgent(**common_kw)


def play_search_vs_policy_game(
    sess: YGOSearchSession,
    search_agent: HybridSearchAgent,
    opp_step_fn,
    opp_init_rstate,
    deck1: str,
    deck2: str,
    fixed_seed: int,
    search_side: int,
    rng: np.random.Generator,
    is_legacy_opp: bool = False,
    opp_search_agent: Optional[HybridSearchAgent] = None,
    rng_opp: Optional[np.random.Generator] = None,
):
    obs, info = sess.reset(deck1, deck2, fixed_seed=fixed_seed)
    rs_s = search_agent.init_rnn_state(1)
    rs_o = opp_search_agent.init_rnn_state(1) if opp_search_agent is not None else jax.device_put(opp_init_rstate)
    done = False
    n_s_steps = 0
    n_triggers = 0
    n_disagreements = 0
    search_ms_list = []
    spawn_ms_list = []
    max_forks_list = []
    min_forks_list = []
    stage_counts: Dict[str, int] = {}
    t_game0 = time.perf_counter()
    first_seat = int(info.get("first_seat", -1))

    while not done:
        tp = int(info["to_play"])
        n_opts = int(info["num_options"])
        if first_seat not in (0, 1):
            fs_now = int(info.get("first_seat", -1))
            if fs_now in (0, 1):
                first_seat = fs_now
        if tp == search_side:
            rs_s, act, _, _, meta = search_agent.select_action(
                sess, obs, rs_s, done, search_side, n_opts, rng, gumbel_temp=0.0
            )
            n_s_steps += 1
            st_k = str(meta.get("stage", "none"))
            stage_counts[st_k] = stage_counts.get(st_k, 0) + 1
            if meta["triggered"]:
                n_triggers += 1
                search_ms_list.append(float(meta["search_ms"]))
                if "spawn_ms" in meta:
                    spawn_ms_list.append(float(meta["spawn_ms"]))
                if "max_forks" in meta:
                    max_forks_list.append(int(meta["max_forks"]))
                if "min_forks" in meta:
                    min_forks_list.append(int(meta["min_forks"]))
                if meta["chosen_act"] != meta["greedy_act"]:
                    n_disagreements += 1
        elif opp_search_agent is not None:
            opp_side = 1 - search_side
            rs_o, act, _, _, _ = opp_search_agent.select_action(
                sess, obs, rs_o, done, opp_side, n_opts, rng_opp if rng_opp is not None else rng, gumbel_temp=0.0
            )
        else:
            b_obs = jax.tree.map(lambda x: x[None, ...], obs)
            rs_o, act_j = opp_step_fn(b_obs, rs_o, jnp.array([done]))
            act = int(act_j[0])
        obs, _rew, done, info = sess.step(act)

    winner = int(info["winner"])
    is_draw = winner not in (0, 1)
    search_won = 0.5 if is_draw else (1.0 if winner == search_side else 0.0)
    if first_seat not in (0, 1):
        first_seat = int(sess.get_public_state(search_side).get("first_seat", 0))
    game_ms = (time.perf_counter() - t_game0) * 1000.0
    return {
        "search_won": search_won,
        "is_draw": is_draw,
        "search_side": search_side,
        "search_went_first": bool(first_seat == search_side),
        "steps": int(sess.get_public_state(search_side)["step_count"]),
        "search_steps": n_s_steps,
        "triggers": n_triggers,
        "disagreements": n_disagreements,
        "search_ms_list": search_ms_list,
        "spawn_ms_list": spawn_ms_list,
        "max_forks_list": max_forks_list,
        "min_forks_list": min_forks_list,
        "stage_counts": stage_counts,
        "game_ms": game_ms,
    }


def play_policy_vs_policy_crn(
    sess: YGOSearchSession,
    main_agent: HybridSearchAgent,
    opp_step_fn,
    opp_init_rstate,
    deck1: str,
    deck2: str,
    fixed_seed: int,
    main_side: int,
):
    obs, info = sess.reset(deck1, deck2, fixed_seed=fixed_seed)
    rs_m = main_agent.init_rnn_state(1)
    rs_o = jax.device_put(opp_init_rstate)
    done = False
    while not done:
        tp = int(info["to_play"])
        if tp == main_side:
            rf = main_agent._root_forward(obs, rs_m, done)
            rs_m, root_logits = rf[0], rf[1]
            act = int(np.asarray(root_logits).argmax())
        else:
            b_obs = jax.tree.map(lambda x: x[None, ...], obs)
            rs_o, act_j = opp_step_fn(b_obs, rs_o, jnp.array([done]))
            act = int(act_j[0])
        obs, _rew, done, info = sess.step(act)
    winner = int(info["winner"])
    return 0.5 if winner not in (0, 1) else (1.0 if winner == main_side else 0.0)


def run_paired_mirror(
    repo: Path,
    search_agent: HybridSearchAgent,
    policy_model,
    n_seeds_per_deck: int,
    seed_base: int = 50000,
    deck_names: Optional[List[str]] = None,
    true_mirror: bool = True,
    deck_order_critic: bool = False,
    seed_stride: int = 997,
    choose_turn_order: bool = True,
    partial_out: Optional[Path] = None,
    ckpt_name: str = "",
    opp_search_agent: Optional[HybridSearchAgent] = None,
):
    """For each fixed seed, play two paired games swapping sides (search_side=0 and search_side=1)."""
    decks = list(deck_names) if deck_names else list(DECK_ORDER)
    n_opts = int(getattr(policy_model, "max_options", 48))
    n_cards = int(getattr(policy_model, "max_cards", 64))
    n_hist = int(getattr(policy_model, "n_history_actions", 48))
    n_thr = max(2, min(12, os.cpu_count() or 4))
    sess = YGOSearchSession(
        decks[0], decks[0],
        max_options=n_opts, max_cards=n_cards, n_history_actions=n_hist,
        prune_lossless=True, skip_oppo_hidden_tokens=True,
        num_threads=n_thr, max_steps=1000,
        choose_turn_order=bool(choose_turn_order), public_event_history=True,
        deck_order_critic=bool(deck_order_critic), deck_order_top_k=8,
    )
    if hasattr(policy_model, "actor_vars") and hasattr(policy_model, "agent") and getattr(policy_model, "kind", "") == "s2":
        @jax.jit
        def _s2_opp_step(b_obs, rstate, done_arr):
            rn, logits = policy_model.agent.apply(
                policy_model.actor_vars, b_obs, rstate, done_arr, None, train=False, return_belief=False
            )
            return rn, jnp.argmax(logits, axis=-1)
        opp_step_fn = _s2_opp_step
        opp_init_r = policy_model.agent.init_rnn_state(1)
    else:
        opp_step_fn = policy_model.build_step_fn()
        opp_init_r = policy_model.agent.init_rnn_state(1)
    rng = np.random.default_rng(seed_base)
    rng_opp = np.random.default_rng(seed_base + 77777) if opp_search_agent is not None else None

    # Warmup JIT once
    _ = play_search_vs_policy_game(
        sess, search_agent, opp_step_fn, opp_init_r, decks[0], decks[0], seed_base, 0, rng,
        opp_search_agent=opp_search_agent, rng_opp=rng_opp,
    )

    per_deck_buckets = {d: {"1st": [], "2nd": []} for d in decks}
    all_wins, first_wins, second_wins = [], [], []
    discordant_search_p0_policy_p0 = [0, 0]
    discordant_search_p1_policy_p1 = [0, 0]
    swept_seeds = [0, 0]
    stage_totals: Dict[str, int] = {}

    total_steps_s, total_trigs, total_disagree = 0, 0, 0
    all_search_ms, all_spawn_ms, all_game_ms = [], [], []
    all_max_forks, all_min_forks = [], []
    swept_seeds_19d = [0, 0]
    t_start = time.perf_counter()

    for d_idx, d_name in enumerate(decks):
        for k in range(n_seeds_per_deck):
            opp_deck = d_name if true_mirror else decks[(d_idx + k) % len(decks)]
            fseed = seed_base + (d_idx * n_seeds_per_deck + k) * seed_stride

            g0 = play_search_vs_policy_game(
                sess, search_agent, opp_step_fn, opp_init_r, d_name, opp_deck, fseed, 0, rng,
                opp_search_agent=opp_search_agent, rng_opp=rng_opp,
            )
            g1 = play_search_vs_policy_game(
                sess, search_agent, opp_step_fn, opp_init_r, d_name, opp_deck, fseed, 1, rng,
                opp_search_agent=opp_search_agent, rng_opp=rng_opp,
            )
            w_search_p0 = float(g0["search_won"])
            w_search_p1 = float(g1["search_won"])
            w_policy_p0 = 1.0 - w_search_p1
            w_policy_p1 = 1.0 - w_search_p0

            if w_search_p0 > w_policy_p0:
                discordant_search_p0_policy_p0[0] += 1
            elif w_search_p0 < w_policy_p0:
                discordant_search_p0_policy_p0[1] += 1

            if w_search_p1 > w_policy_p1:
                discordant_search_p1_policy_p1[0] += 1
            elif w_search_p1 < w_policy_p1:
                discordant_search_p1_policy_p1[1] += 1

            pair_score = w_search_p0 + w_search_p1
            if pair_score > 1.0 + 1e-6:
                swept_seeds[0] += 1
                if d_name != "SkyStriker" and opp_deck != "SkyStriker":
                    swept_seeds_19d[0] += 1
            elif pair_score < 1.0 - 1e-6:
                swept_seeds[1] += 1
                if d_name != "SkyStriker" and opp_deck != "SkyStriker":
                    swept_seeds_19d[1] += 1

            for gr, s_deck in ((g0, d_name), (g1, opp_deck)):
                total_steps_s += gr["search_steps"]
                total_trigs += gr["triggers"]
                total_disagree += gr["disagreements"]
                all_search_ms.extend(gr["search_ms_list"])
                all_spawn_ms.extend(gr["spawn_ms_list"])
                all_max_forks.extend(gr.get("max_forks_list", []))
                all_min_forks.extend(gr.get("min_forks_list", []))
                all_game_ms.append(gr["game_ms"])
                all_wins.append(gr["search_won"])
                for sk, sv in gr.get("stage_counts", {}).items():
                    stage_totals[sk] = stage_totals.get(sk, 0) + sv
                if gr["search_went_first"]:
                    first_wins.append(gr["search_won"])
                    per_deck_buckets[s_deck]["1st"].append(gr["search_won"])
                else:
                    second_wins.append(gr["search_won"])
                    per_deck_buckets[s_deck]["2nd"].append(gr["search_won"])

            if (k + 1) % 25 == 0:
                gc.collect()
                rss_mb = 0.0
                try:
                    for line in open("/proc/self/status"):
                        if line.startswith("VmRSS:"):
                            rss_mb = int(line.split()[1]) / 1024.0
                            break
                except OSError:
                    pass
                print(
                    f"    [progress {d_name} {k + 1}/{n_seeds_per_deck}] "
                    f"elapsed={time.perf_counter() - t_start:.1f}s rss={rss_mb:.1f}MB",
                    flush=True,
                )
        dw = per_deck_buckets[d_name]["1st"] + per_deck_buckets[d_name]["2nd"]
        tr_now = total_trigs / max(1, total_steps_s)
        print(
            f"  [deck {d_idx + 1}/{len(decks)} {d_name}] WR={(float(np.mean(dw)) if dw else 0.0):.4f} ({len(dw)}g) | "
            f"cum={len(all_wins)}g wr={(float(np.mean(all_wins)) if all_wins else 0.0):.4f} "
            f"sw={swept_seeds[0]}-{swept_seeds[1]} trig={tr_now:.4f} elapsed={time.perf_counter() - t_start:.1f}s",
            flush=True,
        )
        if partial_out is not None:
            snap = {
                "checkpoint": ckpt_name, "partial": True, "decks_done": d_idx + 1, "decks_total": len(decks),
                "total_games": len(all_wins), "total_wins": float(np.sum(all_wins)),
                "win_rate": round(float(np.mean(all_wins)) if all_wins else 0.0, 4),
                "paired_swept_by_search": swept_seeds[0], "paired_swept_by_policy": swept_seeds[1],
                "trigger_rate": round(tr_now, 4), "stage_counts": stage_totals,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            tmp_p = partial_out.with_name(partial_out.name + ".tmp")
            tmp_p.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            os.replace(tmp_p, partial_out)

    per_deck = {}
    for d_name in decks:
        w1 = per_deck_buckets[d_name]["1st"]
        w2 = per_deck_buckets[d_name]["2nd"]
        w_all = w1 + w2
        per_deck[d_name] = {
            "games": len(w_all),
            "win_rate": round(float(np.mean(w_all)) if w_all else 0.0, 4),
            "first_win_rate": round(float(np.mean(w1)) if w1 else 0.0, 4),
            "second_win_rate": round(float(np.mean(w2)) if w2 else 0.0, 4),
        }
        print(
            f"  [{d_name}] WR={per_deck[d_name]['win_rate']:.4f} "
            f"(1st={per_deck[d_name]['first_win_rate']:.4f}, 2nd={per_deck[d_name]['second_win_rate']:.4f})",
            flush=True,
        )

    n_games = len(all_wins)
    n_wins = float(np.sum(all_wins))
    n_decisive_games = sum(1 for w in all_wins if w != 0.5)
    n_decisive_wins = sum(1 for w in all_wins if w > 0.5)
    n_draws = n_games - n_decisive_games
    p_binom_overall = float(binomtest(n_decisive_wins, max(1, n_decisive_games), p=0.5, alternative="two-sided").pvalue)
    n_sw_s, n_sw_p = swept_seeds
    n_dec = n_sw_s + n_sw_p
    p_mcnemar_independent = float(
        binomtest(n_sw_s, max(1, n_dec), p=0.5, alternative="two-sided").pvalue
    )
    w19 = [w for d_n in decks if d_n != "SkyStriker" for w in (per_deck_buckets[d_n]["1st"] + per_deck_buckets[d_n]["2nd"])]
    wr_19d = round(float(np.mean(w19)) if w19 else 0.0, 4)
    p_mcnemar_19d = float(
        binomtest(swept_seeds_19d[0], max(1, swept_seeds_19d[0] + swept_seeds_19d[1]), p=0.5, alternative="two-sided").pvalue
    )

    return {
        "total_games": n_games,
        "total_wins": n_wins,
        "draws": n_draws,
        "win_rate": round(n_wins / max(1, n_games), 4),
        "win_rate_19d": wr_19d,
        "paired_swept_19d": f"{swept_seeds_19d[0]}-{swept_seeds_19d[1]}",
        "p_value_mcnemar_19d": p_mcnemar_19d,
        "avg_max_forks": round(float(np.mean(all_max_forks)) if all_max_forks else 0.0, 2),
        "avg_min_forks": round(float(np.mean(all_min_forks)) if all_min_forks else 0.0, 2),
        "going_first_win_rate": round(float(np.mean(first_wins)) if first_wins else 0.0, 4),
        "going_second_win_rate": round(float(np.mean(second_wins)) if second_wins else 0.0, 4),
        "paired_swept_by_search": n_sw_s,
        "paired_swept_by_policy": n_sw_p,
        "decisive_pairs": n_dec,
        "paired_tied_seeds": (n_games // 2) - n_dec,
        "p_value_independent_mcnemar": p_mcnemar_independent,
        "p_value_overall_binom": p_binom_overall,
        "trigger_rate": round(total_trigs / max(1, total_steps_s), 4),
        "disagree_rate_when_triggered": round(total_disagree / max(1, total_trigs), 4),
        "stage_counts": stage_totals,
        "avg_search_ms": round(float(np.mean(all_search_ms)) if all_search_ms else 0.0, 2),
        "p95_search_ms": round(float(np.percentile(all_search_ms, 95)) if all_search_ms else 0.0, 2),
        "avg_spawn_ms": round(float(np.mean(all_spawn_ms)) if all_spawn_ms else 0.0, 2),
        "p95_spawn_ms": round(float(np.percentile(all_spawn_ms, 95)) if all_spawn_ms else 0.0, 2),
        "max_spawn_ms": round(float(np.max(all_spawn_ms)) if all_spawn_ms else 0.0, 2),
        "avg_game_ms": round(float(np.mean(all_game_ms)) if all_game_ms else 0.0, 2),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "per_deck": per_deck,
    }


def run_paired_crn_vs_0546(
    repo: Path,
    search_agent: HybridSearchAgent,
    legacy_model: LoadedModel,
    n_seeds_per_deck: int = 40,
    seed_base: int = 60000,
):
    """Run Policy-Only vs 0546 and +HybridSearch vs 0546 on IDENTICAL seeds/sides."""
    sess = YGOSearchSession("CenturIon", "CenturIon", num_threads=12)
    leg_step_fn = legacy_model.build_step_fn()
    leg_init_r = legacy_model.agent.init_rnn_state(1)
    rng = np.random.default_rng(seed_base)

    pol_wins, srh_wins = [], []
    discordant_crn = [0, 0]  # [Search=1 Policy=0, Search=0 Policy=1]
    per_deck = {}
    t0 = time.perf_counter()

    for d_idx, d_name in enumerate(DECK_ORDER):
        dp_w, ds_w = [], []
        for k in range(n_seeds_per_deck):
            main_side = 0 if k < (n_seeds_per_deck // 2) else 1
            fseed = seed_base + d_idx * 500 + k
            d1 = d_name if main_side == 0 else "random"
            d2 = "random" if main_side == 0 else d_name

            wp = play_policy_vs_policy_crn(
                sess, search_agent, leg_step_fn, leg_init_r, d1, d2, fseed, main_side
            )
            gs = play_search_vs_policy_game(
                sess, search_agent, leg_step_fn, leg_init_r, d1, d2, fseed, main_side, rng, is_legacy_opp=True
            )
            ws = gs["search_won"]
            dp_w.append(wp)
            ds_w.append(ws)
            pol_wins.append(wp)
            srh_wins.append(ws)
            if ws == 1 and wp == 0:
                discordant_crn[0] += 1
            elif ws == 0 and wp == 1:
                discordant_crn[1] += 1

        per_deck[d_name] = {
            "games": len(dp_w),
            "policy_wr": round(float(np.mean(dp_w)), 4),
            "search_wr": round(float(np.mean(ds_w)), 4),
            "crn_delta": round(float(np.mean(ds_w) - np.mean(dp_w)), 4),
        }
        print(
            f"  [vs 0546 | {d_name}] Policy={per_deck[d_name]['policy_wr']:.4f} "
            f"-> Search={per_deck[d_name]['search_wr']:.4f} (delta={per_deck[d_name]['crn_delta']:+.4f})",
            flush=True,
        )

    n10, n01 = discordant_crn
    p_mcnemar = float(binomtest(n10, max(1, n10 + n01), p=0.5, alternative="two-sided").pvalue)
    return {
        "games": len(pol_wins),
        "policy_wr": round(float(np.mean(pol_wins)), 4),
        "search_wr": round(float(np.mean(srh_wins)), 4),
        "crn_delta": round(float(np.mean(srh_wins) - np.mean(pol_wins)), 4),
        "crn_discordant_search_win_policy_loss": n10,
        "crn_discordant_search_loss_policy_win": n01,
        "p_value_mcnemar": p_mcnemar,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_deck": per_deck,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="../checkpoints/s2_m3_v1_B_crn_plr.flax_model")
    parser.add_argument("--meta", type=str, default="")
    parser.add_argument("--deck-dir", type=str, default="../assets/deck_md_2026")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--n-seeds-per-deck", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=61000)
    parser.add_argument("--t1-only", action="store_true", default=False)
    parser.add_argument("--max-replay-ms", type=float, default=250.0)
    parser.add_argument("--d1-t1", type=int, default=4)
    parser.add_argument("--d2-t1", type=int, default=4)
    parser.add_argument("--d-lbs", type=int, default=5)
    parser.add_argument("--q-span-floor", type=float, default=0.30)
    parser.add_argument("--leaf-value-mode", type=str, default="auto", choices=["auto", "ptie_critic", "obs_raw_carry"])
    parser.add_argument("--max-root-abs-v", type=float, default=0.88)
    parser.add_argument("--force-no-deck-order", action="store_true", default=False)
    parser.add_argument("--run-1000", action="store_true")
    parser.add_argument("--run-crn-only", action="store_true")
    parser.add_argument("--mirror-json", type=str, default="../tools/p3_search_1000_mirror.json")
    parser.add_argument("--tau-p", type=float, default=0.85)
    parser.add_argument("--tau-m", type=float, default=0.50)
    parser.add_argument("--tau-h", type=float, default=0.35)
    parser.add_argument("--c-scale", type=float, default=2.0)
    parser.add_argument("--search-mode", type=str, default="flat", choices=["flat", "tree_v2", "puct_v1", "tree_v3_sh", "tree_v3_hybrid"])
    parser.add_argument("--m-cand", type=int, default=4)
    parser.add_argument("--k-worlds", type=int, default=4)
    parser.add_argument("--k-t1", type=int, default=0, help="Optional Turn-1 Going-1st world count override (0=same as --k-worlds)")
    parser.add_argument("--tree-forks", type=int, default=4)
    parser.add_argument("--tree-plies", type=int, default=6)
    parser.add_argument("--fork-tau", type=float, default=0.88)
    parser.add_argument("--c-prior", type=float, default=0.04)
    parser.add_argument("--opp-pessimism", type=float, default=0.50)
    parser.add_argument("--dynamic-risk", action="store_true", default=False, help="Enable root_v-adaptive opp_pessimism & CVaR (anti-throw when leading, play-to-outs when behind)")
    parser.add_argument("--m-keep", type=int, default=3)
    parser.add_argument("--k-screen", type=int, default=4)
    parser.add_argument("--screen-forks", type=int, default=2)
    parser.add_argument("--screen-plies", type=int, default=6)
    parser.add_argument("--c-prior-s1", type=float, default=0.055)
    parser.add_argument("--cvar-tail-k", type=int, default=2)
    parser.add_argument("--enable-3way-fork", action="store_true", default=False)
    parser.add_argument("--three-way-scope", type=str, default="", choices=["", "none", "non_t1", "all"])
    parser.add_argument("--t1-strict-cvar", action="store_true", default=False)
    parser.add_argument("--fork3-p12-thresh", type=float, default=0.85)
    parser.add_argument("--fork3-p3-min", type=float, default=0.08)
    parser.add_argument("--opp-ckpt", type=str, default="", help="Optional separate opponent checkpoint (defaults to --checkpoint)")
    parser.add_argument("--opp-search-mode", type=str, default="none", choices=["none", "flat", "tree_v2", "puct_v1", "tree_v3_sh", "tree_v3_hybrid"])
    parser.add_argument("--opp-m-cand", type=int, default=6)
    parser.add_argument("--opp-k-worlds", type=int, default=6)
    parser.add_argument("--opp-tree-forks", type=int, default=5)
    parser.add_argument("--opp-tree-plies", type=int, default=10)
    parser.add_argument("--puct-waves", type=int, default=8)
    parser.add_argument("--c-puct", type=float, default=1.15)
    parser.add_argument("--fpu-reduction", type=float, default=0.15)
    parser.add_argument("--max-children", type=int, default=4)
    parser.add_argument("--forced-tau", type=float, default=0.94)
    parser.add_argument("--max-forced-chain", type=int, default=6)
    parser.add_argument("--max-total-plies", type=int, default=24)
    parser.add_argument("--max-total-branches", type=int, default=224)
    parser.add_argument("--no-choose-turn-order", action="store_true", default=False, help="Force balanced 50/50 going-1st/2nd without coin-flip choice")
    parser.add_argument("--out", type=str, default="../tools/p3_search_2026_eval.json")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo / "scripts")
    ckpt_p = (repo / "scripts" / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    meta_p = Path(args.meta) if args.meta else (ckpt_p.parent / f"{ckpt_p.stem}_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    deck_dir = (repo / "scripts" / args.deck_dir).resolve() if not Path(args.deck_dir).is_absolute() else Path(args.deck_dir)
    _, deck_names = init_ygopro("YGOPro-v1", "english", str(deck_dir), str(repo / "scripts/code_list.txt"), return_deck_names=True)
    deck_names = sorted(deck_names)
    prior_rel = meta.get("prior_file", "../assets/embeddings/md_card_priors_bge_256.npz")
    prior_p = (repo / "scripts" / prior_rel).resolve() if not Path(prior_rel).is_absolute() else Path(prior_rel)
    priors = load_card_priors(str(prior_p), str(repo / "scripts/code_list.txt"))

    search_agent = build_p3_search_agent(
        repo, ckpt_p, priors, args.tau_p, args.tau_m, args.tau_h, args.c_scale,
        deck_dir=deck_dir, meta=meta, t1_only=args.t1_only, max_replay_ms=args.max_replay_ms,
        d1_t1=args.d1_t1, d2_t1=args.d2_t1, d_lbs=args.d_lbs, q_span_floor=args.q_span_floor,
        leaf_value_mode=args.leaf_value_mode, max_root_abs_v=args.max_root_abs_v,
        search_mode=args.search_mode, m_cand=args.m_cand, k_worlds=args.k_worlds, k_t1=args.k_t1,
        tree_forks=args.tree_forks, tree_plies=args.tree_plies, fork_tau=args.fork_tau,
        c_prior=args.c_prior, opp_pessimism=args.opp_pessimism,
        dynamic_risk=args.dynamic_risk,
        m_keep=args.m_keep, k_screen=args.k_screen, screen_plies=args.screen_plies,
        puct_waves=args.puct_waves, c_puct=args.c_puct, fpu_reduction=args.fpu_reduction,
        max_children=args.max_children, forced_tau=args.forced_tau,
        max_forced_chain=args.max_forced_chain, max_total_plies=args.max_total_plies,
        max_total_branches=args.max_total_branches,
        screen_forks=args.screen_forks,
        c_prior_s1=args.c_prior_s1,
        cvar_tail_k=args.cvar_tail_k,
        enable_3way_fork=args.enable_3way_fork,
        three_way_scope=args.three_way_scope,
        t1_strict_cvar=args.t1_strict_cvar,
        fork3_p12_thresh=args.fork3_p12_thresh,
        fork3_p3_min=args.fork3_p3_min,
    )
    opp_ckpt_p = (
        ((repo / "scripts" / args.opp_ckpt).resolve() if not Path(args.opp_ckpt).is_absolute() else Path(args.opp_ckpt))
        if args.opp_ckpt
        else ckpt_p
    )
    opp_meta_p = opp_ckpt_p.parent / f"{opp_ckpt_p.stem}_meta.json"
    opp_meta = json.loads(opp_meta_p.read_text(encoding="utf-8")) if opp_meta_p.exists() else meta
    opp_search_agent = None
    if args.opp_search_mode != "none":
        opp_search_agent = build_p3_search_agent(
            repo, opp_ckpt_p, priors, args.tau_p, args.tau_m, args.tau_h, args.c_scale,
            deck_dir=deck_dir, meta=opp_meta, t1_only=args.t1_only, max_replay_ms=args.max_replay_ms,
            d1_t1=args.d1_t1, d2_t1=args.d2_t1, d_lbs=args.d_lbs, q_span_floor=args.q_span_floor,
            leaf_value_mode=args.leaf_value_mode, max_root_abs_v=args.max_root_abs_v,
            search_mode=args.opp_search_mode, m_cand=args.opp_m_cand, k_worlds=args.opp_k_worlds,
            tree_forks=args.opp_tree_forks, tree_plies=args.opp_tree_plies, fork_tau=args.fork_tau,
            c_prior=args.c_prior, opp_pessimism=args.opp_pessimism, dynamic_risk=args.dynamic_risk,
        )
    from s2_eval import LoadedS2Model
    policy_model = LoadedS2Model("s2", opp_ckpt_p, priors=priors, meta=opp_meta, deck_hint=deck_names[0])
    deck_ord = False if args.force_no_deck_order else bool(meta.get("deck_order_critic", False))
    print(f"[search-cfg] mode={args.search_mode} opp={args.opp_search_mode} leaf_value_mode={search_agent.leaf_value_mode} critic_has_rnn={search_agent.critic_has_rnn} deck_ord={deck_ord} m={args.m_cand}->{args.m_keep} k={args.k_screen}->{args.k_worlds} F={args.screen_forks}->{args.tree_forks} plies={args.screen_plies}->{args.tree_plies} tail_k={args.cvar_tail_k} 3way={args.enable_3way_fork} c_prior={args.c_prior} opp_pess={args.opp_pessimism} dyn_risk={args.dynamic_risk}", flush=True)

    if args.calibrate:
        out_p = (repo / "scripts" / args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== 2026 PTIE Search Mirror Calibration ({len(deck_names)} decks x {args.n_seeds_per_deck} seeds x 2, t1_only={args.t1_only}, opp={args.opp_search_mode}) ===", flush=True)
        cal = run_paired_mirror(
            repo, search_agent, policy_model,
            n_seeds_per_deck=args.n_seeds_per_deck, seed_base=args.seed_base,
            deck_names=deck_names, true_mirror=True, deck_order_critic=deck_ord,
            choose_turn_order=not args.no_choose_turn_order,
            partial_out=out_p, ckpt_name=ckpt_p.name,
            opp_search_agent=opp_search_agent,
        )
        out_p.write_text(json.dumps({"checkpoint": ckpt_p.name, "t1_only": args.t1_only, "result": cal}, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in cal.items() if k != "per_deck"}, indent=2), flush=True)
        print(f"Saved {out_p}", flush=True)
        return

    if args.run_1000 or args.run_crn_only:
        if args.run_1000:
            print(f"=== 2026 Paired Mirror Search vs Policy ({len(deck_names)} decks x {args.n_seeds_per_deck} seeds x 2) ===", flush=True)
            mirror_res = run_paired_mirror(
                repo, search_agent, policy_model,
                n_seeds_per_deck=args.n_seeds_per_deck, seed_base=args.seed_base,
                deck_names=deck_names, true_mirror=True, deck_order_critic=deck_ord,
                choose_turn_order=not args.no_choose_turn_order,
            )
            print("MIRROR_RES:", json.dumps({k: v for k, v in mirror_res.items() if k != "per_deck"}, indent=2), flush=True)
        else:
            mj_p = (repo / "scripts" / args.mirror_json).resolve()
            with open(mj_p, "r", encoding="utf-8") as mf:
                mirror_res = json.load(mf)
            print(f"Loaded verified mirror from {mj_p}", flush=True)

        out_p = (repo / "scripts" / args.out).resolve()
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": ckpt_p.name, "t1_only": args.t1_only, "mirror": mirror_res}, f, indent=2)
        print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
