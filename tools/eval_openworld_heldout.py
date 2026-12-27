#!/usr/bin/env python3
"""Phase A.1 Open-World Generalization Benchmark on Held-Out Unseen 2026 Deck Variants.

Registers the held-out `test` split from `assets/deck_md_2026_rand_manifest.json`
(60 unseen decklists across 20 archetypes covering anti_combo_nibiru,
blind_2nd_breaker, heavy_trap, balanced variants) without polluting the canonical
`random` pool, and measures:
  1. Paired CRN Head-to-Head (`ckpt_a` vs `ckpt_b`) on unseen held-out decks
     (both `argmax` and `sample`, 20d + 19d excl SkyStriker, paired sweeps + p-value,
     plus winrate breakdown by opponent build style!).
  2. Self-play Belief Head + Critic/ObsValue diagnostics on unseen held-out decks
     (testing out-of-list staple & handtrap recognition free from deck-list memorization!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ygoenv
from ygoenv.ygopro import ygopro_ygoenv

from ygoai.rl.jax.belief import extract_belief_targets, load_threat_bank
from ygoai.rl.jax.hl_gauss import HLGaussTransform
from ygoai.utils import init_ygopro, load_card_priors
from s2_eval import (
    LoadedS2Model,
    compute_auroc,
    compute_ece_10bin,
    wilson_ci,
)


def parse_ydk(path: Path) -> Tuple[List[int], List[int]]:
    main, extra = [], []
    sec = None
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s or s.startswith("!side"):
            if s.startswith("!side"):
                sec = "side"
            continue
        if s == "#main":
            sec = "main"
            continue
        if s == "#extra":
            sec = "extra"
            continue
        if s.isdigit():
            if sec == "main":
                main.append(int(s))
            elif sec == "extra":
                extra.append(int(s))
    return main, extra


def register_heldout_decks(manifest_path: Path) -> List[Dict[str, str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(data.get("test") or [])
    registered = []
    for entry in entries:
        ydk_p = Path(entry["path"])
        if not ydk_p.is_absolute():
            ydk_p = REPO_ROOT / ydk_p
        main_c, extra_c = parse_ydk(ydk_p)
        ygopro_ygoenv.register_deck(
            entry["name"],
            main_c,
            extra_c,
            archetype_name=entry["archetype"],
            add_to_random_pool=False,
        )
        registered.append(dict(entry))
    return registered


def run_paired_unseen_match(
    model_a: LoadedS2Model,
    model_b: LoadedS2Model,
    test_decks: List[Dict[str, str]],
    *,
    num_pairs: int = 120,
    seed_base: int = 81000,
    stochastic: bool = False,
    stochastic_b: Optional[bool] = None,
    choose_turn_order: bool = True,
    max_ep_steps: int = 2000,
    batch_pairs: int = 16,
) -> Dict[str, Any]:
    """Paired CRN seat-swapped head-to-head purely on held-out unseen deck variants."""
    rng = np.random.default_rng(seed_base)
    stoch_b = stochastic if stochastic_b is None else bool(stochastic_b)
    n_decks = len(test_decks)
    pairs: List[Tuple[Dict[str, str], Dict[str, str], int]] = []
    # Guarantee every held-out deck appears evenly as both Deck 0 and Deck 1
    for i in range(num_pairs):
        d0 = test_decks[i % n_decks]
        # Cross-archetype opponent with varied style
        d1_idx = int((i * 7 + rng.integers(1, n_decks)) % n_decks)
        if test_decks[d1_idx]["archetype"] == d0["archetype"]:
            d1_idx = (d1_idx + 3) % n_decks
        d1 = test_decks[d1_idx]
        deal_seed = int(seed_base * 13 + i * 97 + 17)
        pairs.append((d0, d1, deal_seed))

    step_a = model_a.build_step_fn(stochastic=stochastic)
    step_b = model_b.build_step_fn(stochastic=stoch_b)

    all_a_scores: List[float] = []
    all_a_scores_19: List[float] = []
    all_sweeps = {"a_sweep": 0, "b_sweep": 0, "split": 0}
    sweeps_19 = {"a_sweep": 0, "b_sweep": 0, "split": 0}
    by_opp_style: Dict[str, List[float]] = {}
    by_my_style: Dict[str, List[float]] = {}
    first_scores: List[float] = []
    second_scores: List[float] = []
    draws = 0
    timeouts = 0
    all_lens: List[int] = []

    # Run 2 games (seat 0 & seat 1) per pair with identical fixed_seed for exact CRN opening hands & coin flip!
    n_envs = 2
    t0 = time.time()
    for p_idx, (d0, d1, deal_seed) in enumerate(pairs):
        env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=n_envs,
            num_threads=2,
            seed=deal_seed,
            fixed_seed=deal_seed,
            deck1=d0["name"],
            deck2=d1["name"],
            max_options=max(model_a.max_options, model_b.max_options),
            max_cards=max(model_a.max_cards, model_b.max_cards),
            n_history_actions=max(model_a.n_history_actions, model_b.n_history_actions),
            play_mode="self",
            timeout=0,
            oppo_info=False,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            greedy_reward=False,
            deck_order_critic=False,
            choose_turn_order=choose_turn_order,
            public_event_history=bool(model_a.public_event_history or model_b.public_event_history),
        )
        obs, info = env.reset()
        ra = jax.device_put(model_a.agent.init_rnn_state(n_envs))
        rb = jax.device_put(model_b.agent.init_rnn_state(n_envs))
        ka = jax.random.PRNGKey(deal_seed + 101)
        kb = jax.random.PRNGKey(deal_seed + 202)
        dones = np.zeros(n_envs, dtype=np.bool_)
        collected = np.zeros(n_envs, dtype=np.bool_)
        ep_len = np.zeros(n_envs, dtype=np.int32)
        # env 0: Model A is ext seat 0 (plays d0), Model B is ext seat 1 (plays d1)
        # env 1: Model A is ext seat 1 (plays d1), Model B is ext seat 0 (plays d0)
        a_seat = np.array([0, 1], dtype=np.int32)
        scores_pair = [0.5, 0.5]
        first_seat_seen = [-1, -1]
        ticks = 0

        while not np.all(collected) and ticks < max_ep_steps:
            ticks += 1
            tp = np.asarray(info["to_play"], dtype=np.int32)
            fs = np.asarray(info.get("first_seat", np.array([-1, -1])), dtype=np.int32)
            for e in range(2):
                if not collected[e] and not dones[e] and fs[e] >= 0:
                    first_seat_seen[e] = int(fs[e])
            is_a = tp == a_seat
            ra_next, act_a, ka = step_a(obs, ra, jnp.asarray(dones), ka)
            rb_next, act_b, kb = step_b(obs, rb, jnp.asarray(dones), kb)
            a_mask = jnp.asarray(is_a)[:, None]
            ra = jax.tree.map(lambda n, o: jnp.where(a_mask, n, o), ra_next, ra)
            rb = jax.tree.map(lambda n, o: jnp.where(a_mask, o, n), rb_next, rb)
            act_a_np = np.asarray(act_a, dtype=np.int32)
            act_b_np = np.asarray(act_b, dtype=np.int32)
            act = np.where(is_a, act_a_np, act_b_np)
            obs, rew, term, trunc, info = env.step(act)
            dones = np.logical_or(term, trunc)
            ep_len += 1
            for e in range(2):
                if dones[e] and not collected[e]:
                    collected[e] = True
                    r_val = float(rew[e])
                    if abs(r_val) <= 1e-6:
                        sc = 0.5
                        draws += 1
                    else:
                        r_a = r_val * (1.0 if bool(is_a[e]) else -1.0)
                        sc = 1.0 if r_a > 1e-6 else 0.0
                    scores_pair[e] = sc
                    all_lens.append(int(ep_len[e]))
        env.close()

        for e in range(2):
            if not collected[e]:
                timeouts += 1
                scores_pair[e] = 0.5
            sc = scores_pair[e]
            all_a_scores.append(sc)
            is_sky = (d0["archetype"] == "SkyStriker" or d1["archetype"] == "SkyStriker")
            if not is_sky:
                all_a_scores_19.append(sc)
            my_d = d0 if e == 0 else d1
            op_d = d1 if e == 0 else d0
            by_opp_style.setdefault(op_d["style"], []).append(sc)
            by_my_style.setdefault(my_d["style"], []).append(sc)
            if first_seat_seen[e] >= 0:
                if first_seat_seen[e] == int(a_seat[e]):
                    first_scores.append(sc)
                else:
                    second_scores.append(sc)

        s_sum = scores_pair[0] + scores_pair[1]
        is_sky_pair = (d0["archetype"] == "SkyStriker" or d1["archetype"] == "SkyStriker")
        if s_sum > 1.5:
            all_sweeps["a_sweep"] += 1
            if not is_sky_pair:
                sweeps_19["a_sweep"] += 1
        elif s_sum < 0.5:
            all_sweeps["b_sweep"] += 1
            if not is_sky_pair:
                sweeps_19["b_sweep"] += 1
        else:
            all_sweeps["split"] += 1
            if not is_sky_pair:
                sweeps_19["split"] += 1

        if (p_idx + 1) % 30 == 0 or (p_idx + 1) == num_pairs:
            wr_now = float(np.mean(all_a_scores))
            print(
                f"  [unseen-h2h {'sample' if stochastic else 'argmax'}] "
                f"pair {p_idx + 1}/{num_pairs} | WR20={wr_now:.4f} | "
                f"sweeps={all_sweeps['a_sweep']}-{all_sweeps['b_sweep']} (split={all_sweeps['split']}) | "
                f"draws={draws} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    def _p_val(sw: Dict[str, int]) -> float:
        n_dec = sw["a_sweep"] + sw["b_sweep"]
        if n_dec <= 0:
            return 1.0
        return float(binomtest(sw["a_sweep"], n_dec, 0.5, alternative="two-sided").pvalue)

    n_tot = len(all_a_scores)
    n_19 = len(all_a_scores_19)
    wr20 = float(np.mean(all_a_scores)) if n_tot else 0.5
    wr19 = float(np.mean(all_a_scores_19)) if n_19 else 0.5
    return {
        "mode": "sample" if stochastic else "argmax",
        "games": n_tot,
        "pairs": num_pairs,
        "wr_20d": round(wr20, 4),
        "ci_20d": wilson_ci(sum(all_a_scores), n_tot),
        "sweeps_20d": all_sweeps,
        "p_value_20d": round(_p_val(all_sweeps), 6),
        "wr_19d": round(wr19, 4),
        "ci_19d": wilson_ci(sum(all_a_scores_19), n_19),
        "sweeps_19d": sweeps_19,
        "p_value_19d": round(_p_val(sweeps_19), 6),
        "going_1st_wr": round(float(np.mean(first_scores)), 4) if first_scores else None,
        "going_2nd_wr": round(float(np.mean(second_scores)), 4) if second_scores else None,
        "draws": draws,
        "timeouts": timeouts,
        "avg_len": round(float(np.mean(all_lens)), 1) if all_lens else 0.0,
        "by_opp_style": {
            k: {"n": len(v), "wr": round(float(np.mean(v)), 4)}
            for k, v in sorted(by_opp_style.items())
        },
        "by_my_style": {
            k: {"n": len(v), "wr": round(float(np.mean(v)), 4)}
            for k, v in sorted(by_my_style.items())
        },
        "by_style_paired": {
            k: {
                "n_my": len(by_my_style.get(k, [])),
                "n_opp": len(by_opp_style.get(k, [])),
                "wr": round(0.5 * (
                    (float(np.mean(by_my_style[k])) if by_my_style.get(k) else 0.5)
                    + (float(np.mean(by_opp_style[k])) if by_opp_style.get(k) else 0.5)
                ), 4),
            }
            for k in sorted(set(by_my_style.keys()) | set(by_opp_style.keys()))
        },
    }


def run_unseen_selfplay_diagnostics(
    model: LoadedS2Model,
    test_decks: List[Dict[str, str]],
    *,
    num_episodes: int = 120,
    seed_base: int = 85000,
    choose_turn_order: bool = True,
    toggle_domain_rand: bool = False,
    max_ep_steps: int = 2000,
) -> Dict[str, Any]:
    """Evaluate zero-leakage Belief Head & Value calibration on 60 unseen held-out decklists."""
    code_list_file = str(SCRIPTS_DIR / "code_list.txt")
    threat_bank = str(model.meta.get("threat_bank", "v2"))
    staple_ids_np, staple_names, ht_mask_np = load_threat_bank(code_list_file, version=threat_bank)
    staple_ids_j = jnp.asarray(staple_ids_np, dtype=jnp.int32)
    ht_mask_j = jnp.asarray(ht_mask_np, dtype=jnp.bool_)
    hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51, sigma_ratio=0.75)

    actor_masked = model.agent_masked_train
    actor_vars = model.actor_vars
    critic = model.critic_agent
    critic_vars = model.critic_vars
    m = model.model_args

    @jax.jit
    def diag_step(obs, ra, ra_nt, rc, done, opp_cond, key):
        a_out = actor_masked.apply(
            actor_vars,
            obs,
            ra,
            done,
            None,
            train=False,
            return_belief=True,
            return_obs_value=m.use_obs_value,
            return_raw_value=m.use_raw_value_head,
        )
        # Unpack (next_r, logits, (th_logits, dk_logits), [obs_val], [obs_raw_val])
        next_ra, logits, belief_pair = a_out[0], a_out[1], a_out[2]
        b_threat, b_deck = belief_pair
        obs_v = None
        if m.use_raw_value_head and len(a_out) >= 5 and a_out[4] is not None:
            obs_v = hl.logits_to_value(a_out[4])
        elif m.use_obs_value and len(a_out) >= 4 and a_out[3] is not None:
            obs_v = hl.logits_to_value(a_out[3])

        oc = opp_cond if m.use_critic_opp_cond else None
        c_out = critic.apply(
            critic_vars,
            obs,
            rc,
            done,
            None,
            train=False,
            return_raw_value=m.use_raw_value_head,
            opp_cond=oc,
        )
        next_rc = c_out[0]
        crit_v = hl.logits_to_value(c_out[2] if (m.use_raw_value_head and len(c_out) >= 3) else c_out[1])

        act = logits.argmax(axis=-1)
        p_threat = jax.nn.sigmoid(b_threat)
        # Strict full-trajectory counterfactual Phase B.4 check: independent clean GRU state `ra_nt`
        # that has NEVER observed dyn[:, 22:24] toggle bits on any step of the episode!
        obs_no_tog = dict(obs)
        if "dyn_" in obs and obs["dyn_"].shape[-1] >= 24:
            obs_no_tog["dyn_"] = obs["dyn_"].at[:, 22:24].set(0)
        a_out_nt = actor_masked.apply(
            actor_vars,
            obs_no_tog,
            ra_nt,
            done,
            None,
            train=False,
            return_belief=True,
            return_obs_value=False,
            return_raw_value=False,
        )
        next_ra_nt = a_out_nt[0]
        p_threat_no_tog = jax.nn.sigmoid(a_out_nt[2][0])
        deck_pred = jnp.argmax(b_deck, axis=-1)
        dummy_deck = jnp.zeros((obs["global_"].shape[0], 2), dtype=jnp.int32)
        dummy_tp = jnp.zeros((obs["global_"].shape[0],), dtype=jnp.int32)
        t_threat, _ = extract_belief_targets(
            obs["cards_"],
            dummy_deck,
            dummy_tp,
            staple_ids_j,
            ht_mask_j,
            num_deck_classes=int(m.num_deck_classes),
            obs_mask=obs["mask_"],
        )
        return next_ra, next_ra_nt, next_rc, act, p_threat, p_threat_no_tog, deck_pred, t_threat, crit_v, obs_v, key

    all_p_threat, all_p_threat_nt, all_t_threat, all_opp_arch, all_turn = [], [], [], [], []
    all_dyn21, all_dyn22, all_dyn23 = [], [], []
    all_deck_pred, all_deck_true = [], []
    all_crit_v, all_obs_v, all_outcome = [], [], []
    imperm_col_active_steps = 0
    draws = 0
    timeouts = 0
    total_steps = 0

    deck_names_canon = list(model.meta.get("deck_names") or [])
    arch_to_id = {d: i for i, d in enumerate(deck_names_canon)}
    rng = np.random.default_rng(seed_base)
    n_decks = len(test_decks)

    t0 = time.time()
    for ep in range(num_episodes):
        d0 = test_decks[ep % n_decks]
        d1 = test_decks[int((ep * 11 + rng.integers(1, n_decks)) % n_decks)]
        env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=1,
            num_threads=1,
            seed=seed_base + ep * 31,
            deck1=d0["name"],
            deck2=d1["name"],
            max_options=model.max_options,
            max_cards=model.max_cards,
            n_history_actions=model.n_history_actions,
            play_mode="self",
            timeout=0,
            oppo_info=True,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            greedy_reward=False,
            deck_order_critic=model.deck_order_critic,
            choose_turn_order=choose_turn_order,
            public_event_history=model.public_event_history,
            toggle_domain_rand=toggle_domain_rand,
        )
        obs, info = env.reset()
        ra_seats = [jax.device_put(actor_masked.init_rnn_state(1)), jax.device_put(actor_masked.init_rnn_state(1))]
        ra_nt_seats = [jax.device_put(actor_masked.init_rnn_state(1)), jax.device_put(actor_masked.init_rnn_state(1))]
        rc_seats = [jax.device_put(critic.init_rnn_state(1)), jax.device_put(critic.init_rnn_state(1))]
        key = jax.random.PRNGKey(seed_base + ep)
        done = np.zeros(1, dtype=np.bool_)

        ep_rec = []
        ep_winner_seat = -1
        for _ in range(max_ep_steps):
            tp = int(info["to_play"][0])
            turn_n = int(obs["global_"][0, 4])
            # Opponent's true archetype ID
            opp_arch_name = d1["archetype"] if tp == 0 else d0["archetype"]
            opp_arch_id = arch_to_id.get(opp_arch_name, -1)
            oc_np = np.zeros((1, 8), dtype=np.float32)
            oc_np[0, 0] = 1.0
            oc_np[0, 1] = 1.0 if tp == 0 else 0.0
            ra_next, ra_nt_next, rc_next, act, p_th, p_th_nt, d_pred, t_th, cv, ov, key = diag_step(
                obs, ra_seats[tp], ra_nt_seats[tp], rc_seats[tp], jnp.asarray(done), jnp.asarray(oc_np), key
            )
            ra_seats[tp] = ra_next
            ra_nt_seats[tp] = ra_nt_next
            rc_seats[tp] = rc_next
            d21 = int(obs["dyn_"][0, 21]) if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24) else 0
            d22 = int(obs["dyn_"][0, 22]) if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24) else 0
            d23 = int(obs["dyn_"][0, 23]) if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24) else 0
            if (d21 & 0x1F) != 0:
                imperm_col_active_steps += 1
            ep_rec.append((
                tp,
                turn_n,
                opp_arch_id,
                np.asarray(p_th[0], dtype=np.float32),
                np.asarray(p_th_nt[0], dtype=np.float32),
                np.asarray(t_th[0], dtype=np.float32),
                1.0,
                int(d_pred[0]),
                float(cv[0]),
                float(ov[0]) if ov is not None else 0.0,
                d21,
                d22,
                d23,
            ))
            obs, rew, term, trunc, info = env.step(np.asarray(act, dtype=np.int32))
            total_steps += 1
            if bool(term[0]) or bool(trunc[0]):
                r_val = float(rew[0])
                if abs(r_val) <= 1e-6:
                    draws += 1
                    ep_winner_seat = 2
                else:
                    ep_winner_seat = tp if r_val > 0 else (1 - tp)
                break
        env.close()

        if ep_winner_seat < 0:
            timeouts += 1
            ep_winner_seat = 2
        for (tp, turn_n, opp_arch_id, p_th, p_th_nt, t_th, tm, dp, cv, ov, d21, d22, d23) in ep_rec:
            if ep_winner_seat in (0, 1):
                y = 1.0 if tp == ep_winner_seat else 0.0
                all_crit_v.append(0.5 * (cv + 1.0))
                all_obs_v.append(0.5 * (ov + 1.0))
                all_outcome.append(y)
            if tm > 0.5 and opp_arch_id >= 0:
                all_p_threat.append(p_th)
                all_p_threat_nt.append(p_th_nt)
                all_t_threat.append(t_th)
                all_opp_arch.append(opp_arch_id)
                all_turn.append(turn_n)
                all_dyn21.append(d21)
                all_dyn22.append(d22)
                all_dyn23.append(d23)
                all_deck_pred.append(dp)
                all_deck_true.append(opp_arch_id)

        if (ep + 1) % 30 == 0 or (ep + 1) == num_episodes:
            print(
                f"  [unseen-diag] ep {ep + 1}/{num_episodes} | steps={total_steps} draws={draws} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    p_mat = np.asarray(all_p_threat, dtype=np.float32)
    p_mat_nt = np.asarray(all_p_threat_nt, dtype=np.float32)
    t_mat = np.asarray(all_t_threat, dtype=np.float32)
    arch_arr = np.asarray(all_opp_arch, dtype=np.int32)
    turn_arr = np.asarray(all_turn, dtype=np.int32)
    d22_arr = np.asarray(all_dyn22, dtype=np.int32)
    d23_arr = np.asarray(all_dyn23, dtype=np.int32)
    dp_arr = np.asarray(all_deck_pred, dtype=np.int32)
    dt_arr = np.asarray(all_deck_true, dtype=np.int32)

    overall_aucs, within_aucs, within_aucs_no_tog = {}, {}, {}
    toggle_stratified = {}
    flashed_mask = d22_arr != 0
    unflashed_mask = d22_arr == 0
    silent_5th_mask = (d23_arr & 16) != 0
    for j, name in enumerate(staple_names):
        if len(p_mat) == 0 or name == "Facedown S/T":
            continue
        ov_auc = compute_auroc(t_mat[:, j], p_mat[:, j])
        if ov_auc is not None:
            overall_aucs[name] = round(ov_auc, 4)
        # Within-archetype macro AUROC (crucial on unseen builds!)
        w_list, w_nt_list = [], []
        for a_id in np.unique(arch_arr):
            m_a = arch_arr == a_id
            au = compute_auroc(t_mat[m_a, j], p_mat[m_a, j])
            if au is not None:
                w_list.append(au)
            au_nt = compute_auroc(t_mat[m_a, j], p_mat_nt[m_a, j])
            if au_nt is not None:
                w_nt_list.append(au_nt)
        if w_list:
            within_aucs[name] = round(float(np.mean(w_list)), 4)
        if w_nt_list:
            within_aucs_no_tog[name] = round(float(np.mean(w_nt_list)), 4)
        if name in ("Nibiru", "Ash Blossom", "Infinite Impermanence", 'Maxx "C"', "Effect Veiler", "Any Handtrap"):
            toggle_stratified[name] = {
                "within_auroc_real": within_aucs.get(name),
                "within_auroc_no_toggle": within_aucs_no_tog.get(name),
                "delta_auroc_toggle": round(within_aucs[name] - within_aucs_no_tog[name], 4)
                if (name in within_aucs and name in within_aucs_no_tog) else None,
                "mean_p_flashed": round(float(np.mean(p_mat[flashed_mask, j])), 4) if np.any(flashed_mask) else None,
                "mean_p_unflashed": round(float(np.mean(p_mat[unflashed_mask, j])), 4) if np.any(unflashed_mask) else None,
                "true_rate_flashed": round(float(np.mean(t_mat[flashed_mask, j])), 4) if np.any(flashed_mask) else None,
                "true_rate_unflashed": round(float(np.mean(t_mat[unflashed_mask, j])), 4) if np.any(unflashed_mask) else None,
                "mean_p_silent_5th": round(float(np.mean(p_mat[silent_5th_mask, j])), 4) if np.any(silent_5th_mask) else None,
                "true_rate_silent_5th": round(float(np.mean(t_mat[silent_5th_mask, j])), 4) if np.any(silent_5th_mask) else None,
            }

    y_arr = np.asarray(all_outcome, dtype=np.float32)
    cv_arr = np.clip(np.asarray(all_crit_v, dtype=np.float32), 0.0, 1.0)
    ov_arr = np.clip(np.asarray(all_obs_v, dtype=np.float32), 0.0, 1.0)
    brier_base = float(np.mean((y_arr - np.mean(y_arr)) ** 2)) if len(y_arr) else 0.25
    crit_bss = 1.0 - float(np.mean((cv_arr - y_arr) ** 2)) / max(1e-8, brier_base) if len(y_arr) else 0.0
    obs_bss = 1.0 - float(np.mean((ov_arr - y_arr) ** 2)) / max(1e-8, brier_base) if len(y_arr) else 0.0

    t2_mask = turn_arr == 2
    t3_mask = turn_arr >= 3
    return {
        "episodes": num_episodes,
        "total_steps": total_steps,
        "draws": draws,
        "timeouts": timeouts,
        "toggle_domain_rand": bool(toggle_domain_rand),
        "choose_turn_order": bool(choose_turn_order),
        "seed_base": int(seed_base),
        "critic_auroc": round(compute_auroc(y_arr, cv_arr) or 0.0, 4),
        "critic_bss": round(crit_bss, 4),
        "critic_ece": compute_ece_10bin(cv_arr, y_arr),
        "obs_val_auroc": round(compute_auroc(y_arr, ov_arr) or 0.0, 4),
        "obs_val_bss": round(obs_bss, 4),
        "obs_val_ece": compute_ece_10bin(ov_arr, y_arr),
        "deck_acc_t2": round(float(np.mean(dp_arr[t2_mask] == dt_arr[t2_mask])), 4) if np.any(t2_mask) else None,
        "deck_acc_t3p": round(float(np.mean(dp_arr[t3_mask] == dt_arr[t3_mask])), 4) if np.any(t3_mask) else None,
        "belief_overall_macro_auroc": round(float(np.mean(list(overall_aucs.values()))), 4) if overall_aucs else None,
        "belief_within_deck_macro_auroc": round(float(np.mean(list(within_aucs.values()))), 4) if within_aucs else None,
        "belief_within_deck_macro_auroc_no_toggle": round(float(np.mean(list(within_aucs_no_tog.values()))), 4) if within_aucs_no_tog else None,
        "phase_b_toggle_audit": {
            "flash_step_rate": round(float(np.mean(flashed_mask)), 4) if len(flashed_mask) else 0.0,
            "silent_5th_step_rate": round(float(np.mean(silent_5th_mask)), 4) if len(silent_5th_mask) else 0.0,
            "imperm_col_active_steps": imperm_col_active_steps,
            "per_handtrap": toggle_stratified,
        },
        "belief_overall_per_threat": overall_aucs,
        "belief_within_deck_per_threat": within_aucs,
    }


def main():
    ap = argparse.ArgumentParser(description="Phase A.1 Held-Out Open-World 2026 Deck Generalization Benchmark")
    ap.add_argument("--ckpt-a", required=True, help="Primary checkpoint (.flax_model)")
    ap.add_argument("--meta-a", default=None)
    ap.add_argument("--ckpt-b", default=None, help="Optional baseline checkpoint for paired CRN H2H")
    ap.add_argument("--meta-b", default=None)
    ap.add_argument("--manifest", default="assets/deck_md_2026_rand_manifest.json")
    ap.add_argument("--deck-dir", default="assets/deck_md_2026")
    ap.add_argument("--num-pairs", type=int, default=120, help="Paired CRN duels per mode (x2 games)")
    ap.add_argument("--diag-episodes", type=int, default=120, help="Self-play diagnostic episodes on unseen decks")
    ap.add_argument("--seed-base", type=int, default=81000)
    ap.add_argument("--sample-seed-offset", type=int, default=0, help="Seed offset for sample H2H vs argmax (default 0 = identical deals/pairings; use 5000 for legacy W14/W15 reproduction)")
    ap.add_argument("--opp-stochastic", choices=["match", "argmax", "sample"], default="match", help="Opponent decoding mode independent of model_a")
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--skip-diag", action="store_true")
    ap.add_argument("--toggle-domain-rand", action="store_true", default=False)
    ap.add_argument("--no-choose-turn-order", action="store_true", default=False, help="Disable coin-toss turn choice so seat0/1 strictly alternate 50/50 G1/G2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    deck_dir = Path(args.deck_dir)
    if not deck_dir.is_absolute():
        deck_dir = REPO_ROOT / deck_dir
    manifest_p = Path(args.manifest)
    if not manifest_p.is_absolute():
        manifest_p = REPO_ROOT / manifest_p

    os.chdir(SCRIPTS_DIR)
    init_ygopro("YGOPro-v1", "english", str(deck_dir), str(SCRIPTS_DIR / "code_list.txt"), return_deck_names=True)
    test_decks = register_heldout_decks(manifest_p)
    print(f"[openworld] Registered {len(test_decks)} held-out unseen decks from {manifest_p.name}", flush=True)

    priors = load_card_priors(
        str(REPO_ROOT / "assets/embeddings/md_card_priors_bge_256.npz"),
        str(SCRIPTS_DIR / "code_list.txt"),
    )

    def _load(ckpt_s: str, meta_s: Optional[str]) -> LoadedS2Model:
        cp = Path(ckpt_s)
        if not cp.is_absolute():
            cp = (REPO_ROOT / cp).resolve() if (REPO_ROOT / cp).exists() else cp.resolve()
        mp = Path(meta_s) if meta_s else cp.with_name(f"{cp.stem}_meta.json")
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        return LoadedS2Model("s2", cp, priors=priors, meta=meta, deck_hint=test_decks[0]["archetype"])

    model_a = _load(args.ckpt_a, args.meta_a)
    result: Dict[str, Any] = {
        "ckpt_a": str(args.ckpt_a),
        "ckpt_b": str(args.ckpt_b) if args.ckpt_b else None,
        "manifest": str(args.manifest),
        "num_heldout_decks": len(test_decks),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if args.ckpt_b:
        model_b = _load(args.ckpt_b, args.meta_b)
        opp_b_arg = None if args.opp_stochastic == "match" else (args.opp_stochastic == "sample")
        result["h2h_argmax"] = run_paired_unseen_match(
            model_a, model_b, test_decks,
            num_pairs=args.num_pairs, seed_base=args.seed_base, stochastic=False,
            stochastic_b=opp_b_arg,
            choose_turn_order=(not args.no_choose_turn_order),
        )
        if not args.skip_sample:
            result["h2h_sample"] = run_paired_unseen_match(
                model_a, model_b, test_decks,
                num_pairs=args.num_pairs, seed_base=args.seed_base + int(args.sample_seed_offset), stochastic=True,
                stochastic_b=opp_b_arg,
                choose_turn_order=(not args.no_choose_turn_order),
            )

    if not args.skip_diag:
        result["selfplay_diag"] = run_unseen_selfplay_diagnostics(
            model_a, test_decks, num_episodes=args.diag_episodes, seed_base=args.seed_base + 9000,
            choose_turn_order=(not args.no_choose_turn_order),
            toggle_domain_rand=args.toggle_domain_rand,
        )

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[openworld] Saved report -> {out_p}", flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != "selfplay_diag"}, indent=2), flush=True)
    if "selfplay_diag" in result:
        sd = result["selfplay_diag"]
        print(
            f"[openworld:diag] Critic AUROC={sd['critic_auroc']} BSS={sd['critic_bss']} ECE={sd['critic_ece']} | "
            f"ObsVal AUROC={sd['obs_val_auroc']} BSS={sd['obs_val_bss']} | "
            f"Belief Within={sd['belief_within_deck_macro_auroc']} Overall={sd['belief_overall_macro_auroc']} | "
            f"DeckAcc T2={sd['deck_acc_t2']} T3+={sd['deck_acc_t3p']} | draws={sd['draws']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
