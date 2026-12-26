#!/usr/bin/env python3
"""
S2-M1 Comprehensive Fair Evaluation & Diagnostic Suite (strictly oppo_info=False during gameplay):
  - Metadata-driven Stage 2 loader (L4_C256_R512, n_history_actions=48, dyn_, choose_turn_order, ObsValue, Threat Bank v2)
  - Supports Legacy 0546_22750M baseline comparison (h_actions sliced to 32, OOB card IDs masked >= 1000, choose_turn_order=False)
  - Balanced evaluations vs RandomBot & GreedyBot across all 20 modern 2026 decks
  - Vectorized Paired Common-Random-Number (CRN) head-to-head comparisons with McNemar/exact binomial p-values
  - Held-out 20-deck Belief Head (20-deck Top-1 Acc + 22-class Threat Bank v2 AUROC) & PTIE Critic / ObsValue diagnostics
"""
import argparse
import dataclasses
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from scipy.stats import binomtest, rankdata
import ygoenv

from ygoai.rl.jax.agent import ModelArgs as LegacyModelArgs, RNNAgent as LegacyRNNAgent
from ygoai.rl.jax import get_compute_dtype
from ygoai.rl.jax.agent_p2 import ModelArgsP2, RNNAgentP2
from ygoai.rl.jax.belief import _read_code_to_id, extract_belief_targets, load_threat_bank
from ygoai.rl.jax.hl_gauss import HLGaussTransform
from ygoai.rl.jax.utils import categorical_sample
from ygoai.utils import init_ygopro, load_card_priors


def build_deck_threat_priors(
    deck_dir: Path,
    deck_names: List[str],
    code_list_file: str,
    threat_bank: str,
    hand_size: int = 5,
) -> np.ndarray:
    """Hypergeometric draw-`hand_size` deck-prior probability P(threat_i in opening hand | opp_deck=d)."""
    staple_ids_np, staple_names, ht_mask_np = load_threat_bank(code_list_file, version=threat_bank)
    id_to_code = {v: k for k, v in _read_code_to_id(code_list_file).items()}
    staple_codes = [id_to_code.get(int(cid), 0) for cid in staple_ids_np]
    n_decks = len(deck_names)
    n_threats = len(staple_names)
    prior_mat = np.full((max(1, n_decks), n_threats), 0.5, dtype=np.float32)

    for d_idx, d_name in enumerate(deck_names):
        ydk_p = deck_dir / f"{d_name}.ydk"
        if not ydk_p.exists():
            continue
        main_codes: List[int] = []
        in_main = False
        for line in ydk_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s == "#main":
                in_main = True
                continue
            if s.startswith("#extra") or s.startswith("!side"):
                break
            if in_main and s.isdigit():
                main_codes.append(int(s))
        m_len = max(hand_size, len(main_codes))
        denom = math.comb(m_len, hand_size)
        counts = {}
        for c in main_codes:
            counts[c] = counts.get(c, 0) + 1
        k_ht = 0
        for t_i, code in enumerate(staple_codes):
            k = min(m_len, counts.get(code, 0))
            prior_mat[d_idx, t_i] = 1.0 - float(math.comb(m_len - k, hand_size)) / float(denom)
            if t_i < len(ht_mask_np) and bool(ht_mask_np[t_i]):
                k_ht += k
        if len(staple_codes) < n_threats:
            k_ht_clamped = min(m_len, k_ht)
            prior_mat[d_idx, len(staple_codes)] = 1.0 - float(math.comb(m_len - k_ht_clamped, hand_size)) / float(denom)
    return prior_mat


def wilson_ci(successes: float, n: int, z: float = 1.959964) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = float(successes) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    rad = z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - rad), 4), round(min(1.0, center + rad), 4)]


def compute_ece_10bin(p_pred: np.ndarray, y_target: np.ndarray) -> float:
    if len(p_pred) == 0:
        return 0.0
    ece = 0.0
    n = float(len(p_pred))
    for b in range(10):
        lo = b * 0.1
        hi = (b + 1) * 0.1
        if b == 9:
            m = (p_pred >= lo) & (p_pred <= hi)
        else:
            m = (p_pred >= lo) & (p_pred < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_target[m])) - float(np.mean(p_pred[m])))
    return round(float(ece), 4)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    pos = y_true > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(y_score)
    auc = (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def build_model_args_from_meta(meta: Dict[str, Any]) -> ModelArgsP2:
    m1 = dict(meta.get("m1") or {})
    m1["num_deck_classes"] = int(meta.get("num_deck_classes", m1.get("num_deck_classes", 20)))
    m1["num_threat_classes"] = int(meta.get("num_threat_classes", m1.get("num_threat_classes", 22)))
    m1["use_dyn_feats"] = bool(meta.get("use_dyn_feats", m1.get("use_dyn_feats", True)))
    m1["use_phase_b_dyn"] = bool(meta.get("use_phase_b_dyn", m1.get("use_phase_b_dyn", False)))
    m1["use_phase_c_obs"] = bool(meta.get("use_phase_c_obs", m1.get("use_phase_c_obs", False)))
    m1["card_ext_drop_rate"] = float(meta.get("card_ext_drop_rate", m1.get("card_ext_drop_rate", 0.0)))
    m1["use_action_field_xattn"] = bool(meta.get("use_action_field_xattn", m1.get("use_action_field_xattn", False)))
    m1["use_obs_value"] = bool(meta.get("use_obs_value", m1.get("use_obs_value", True)))
    m1["use_raw_value_head"] = bool(meta.get("use_raw_value_head", m1.get("use_raw_value_head", False)))
    m1["use_critic_opp_cond"] = bool(meta.get("use_critic_opp_cond", m1.get("use_critic_opp_cond", False)))
    m1["use_history_actor_emb"] = bool(meta.get("use_history_actor_emb", m1.get("use_history_actor_emb", False)))
    m1["history_actor_classes"] = int(meta.get("history_actor_classes", m1.get("history_actor_classes", 3)))
    m1["use_action_local_rel"] = bool(meta.get("use_action_local_rel", m1.get("use_action_local_rel", False)))
    m1["use_state_skip_residual"] = bool(meta.get("use_state_skip_residual", m1.get("use_state_skip_residual", False)))
    m1["use_belief_policy_feedback"] = bool(meta.get("use_belief_policy_feedback", m1.get("use_belief_policy_feedback", False)))
    m1["adapter_drop_rate"] = float(meta.get("adapter_drop_rate", m1.get("adapter_drop_rate", 0.0)))
    m1["card_tokens_128"] = bool(meta.get("card_tokens_128", m1.get("card_tokens_128", False)))
    m1["stop_grad_obs_value"] = bool(meta.get("stop_grad_obs_value", m1.get("stop_grad_obs_value", False)))
    m1["use_turn_order_head"] = bool(meta.get("use_turn_order_head", m1.get("use_turn_order_head", False)))
    valid_fields = {f.name for f in dataclasses.fields(ModelArgsP2)}
    filtered = {k: v for k, v in m1.items() if k in valid_fields and v is not None}
    return ModelArgsP2(**filtered)


class LoadedS2Model:
    """Loads Stage 2 (L4_C256_R512 + Priors + Dyn + ObsValue) or Legacy 0546_22750M checkpoints."""

    def __init__(
        self,
        kind: str,
        ckpt_path: Path,
        priors: Optional[np.ndarray] = None,
        meta: Optional[Dict[str, Any]] = None,
        deck_hint: str = "Branded",
    ):
        self.kind = kind  # "s2" or "legacy"
        self.ckpt_path = ckpt_path
        self.meta = meta or {}
        self.n_history_actions = int(self.meta.get("n_history_actions", 48 if kind == "s2" else 32))
        self.max_options = int(self.meta.get("max_options", 48))
        self.max_cards = int(self.meta.get("max_cards", 64))
        self.use_obs_value = bool(self.meta.get("use_obs_value", kind == "s2"))
        self.public_event_history = bool(self.meta.get("public_event_history", False))
        self.deck_order_critic = bool(self.meta.get("deck_order_critic", False))
        self.enable_toggle_control = bool(self.meta.get("enable_toggle_control", False))

        dummy_env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=1,
            num_threads=1,
            seed=1,
            deck1=deck_hint,
            deck2=deck_hint,
            max_options=self.max_options,
            max_cards=self.max_cards,
            n_history_actions=32 if kind == "legacy" else self.n_history_actions,
            play_mode="self",
            timeout=0,
            oppo_info=False,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            deck_order_critic=False if kind == "legacy" else self.deck_order_critic,
            choose_turn_order=False if kind == "legacy" else bool(self.meta.get("choose_turn_order", True)),
            public_event_history=False if kind == "legacy" else self.public_event_history,
        )
        sample_obs = jax.tree.map(lambda x: jnp.array([x]), dummy_env.observation_space.sample())
        dummy_env.close()

        key = jax.random.PRNGKey(0)
        if kind == "legacy":
            m = LegacyModelArgs()
            self.model_args = m
            self.agent = LegacyRNNAgent(**asdict(m), embedding_shape=None, dtype=jnp.float32, param_dtype=jnp.float32)
            vars_t = self.agent.init(key, sample_obs, self.agent.init_rnn_state(1))
            with open(ckpt_path, "rb") as f:
                self.actor_vars = jax.device_put(flax.serialization.from_bytes(vars_t, f.read()))
            self.agent_masked_train = None
            self.critic_agent = None
            self.critic_vars = None
            return

        if priors is None:
            raise ValueError("Stage 2 model requires loaded card priors matrix.")
        m = build_model_args_from_meta(self.meta)
        self.model_args = m
        emb_shape = (priors.shape[0] - 1, priors.shape[1])
        cdtype = get_compute_dtype()

        self.agent = RNNAgentP2(
            embedding_shape=emb_shape,
            use_priors=True,
            dtype=cdtype,
            param_dtype=jnp.float32,
            freeze_id=True,
            actor=True,
            eval=True,
            **asdict(m),
        )
        self.agent_masked_train = RNNAgentP2(
            embedding_shape=emb_shape,
            use_priors=True,
            dtype=cdtype,
            param_dtype=jnp.float32,
            freeze_id=True,
            actor=True,
            eval=False,
            **asdict(m),
        )
        critic = RNNAgentP2(
            embedding_shape=emb_shape,
            use_priors=True,
            dtype=cdtype,
            param_dtype=jnp.float32,
            freeze_id=True,
            actor=False,
            eval=False,
            **asdict(m),
        )
        a_t = flax.core.unfreeze(
            self.agent.init(
                key, sample_obs, self.agent.init_rnn_state(1),
                return_belief=True, return_obs_value=m.use_obs_value, return_raw_value=m.use_raw_value_head,
            )
        )
        c_opp_init = jnp.zeros((1, 8), dtype=jnp.float32) if m.use_critic_opp_cond else None
        c_t = flax.core.unfreeze(
            critic.init(key, sample_obs, critic.init_rnn_state(1), return_raw_value=m.use_raw_value_head, opp_cond=c_opp_init)
        )
        tmpl = {"actor": {"params": a_t["params"], "batch_stats": {}}, "critic": {"params": c_t["params"], "batch_stats": {}}}
        raw_bytes = Path(ckpt_path).read_bytes()
        try:
            loaded = flax.serialization.from_bytes(tmpl, raw_bytes)
            actor_v = flax.core.unfreeze(loaded["actor"])
            critic_v = flax.core.unfreeze(loaded["critic"])
        except ValueError:
            from ygoai.rl.jax.agent_p2 import warmstart_merge_params
            raw_d = flax.serialization.msgpack_restore(raw_bytes)
            if isinstance(raw_d, dict) and "actor" in raw_d:
                raw_a = raw_d["actor"]
                raw_c = raw_d.get("critic")
            elif isinstance(raw_d, dict) and "params" in raw_d:
                raw_a = raw_d
                raw_c = None
            else:
                raw_a = {"params": raw_d, "batch_stats": {}}
                raw_c = None
            actor_v, a_stat = warmstart_merge_params(tmpl["actor"], raw_a)
            if raw_c is not None:
                critic_v, c_stat = warmstart_merge_params(tmpl["critic"], raw_c)
            else:
                critic_v, c_stat = tmpl["critic"], {}
            print(f"[LoadedS2Model:WARN] {ckpt_path.name} used warmstart fallback (actor={a_stat}, critic={c_stat}) — verify *_meta.json matches!", flush=True)

        shared_emb = jax.device_put(priors.astype(np.float32))
        actor_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
        critic_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
        self.actor_vars = jax.device_put(actor_v)
        self.critic_agent = critic
        self.critic_vars = jax.device_put(critic_v)

    def build_step_fn(self, stochastic: bool = False):
        agent = self.agent
        actor_vars = self.actor_vars
        is_legacy = self.kind == "legacy"
        n_hist_self = 32 if is_legacy else int(self.n_history_actions)
        allow_toggle_hide = bool(self.enable_toggle_control)

        @jax.jit
        def step_fn(obs, rstate, done, key):
            obs_clean = dict(obs)
            if "h_actions_" in obs_clean and obs_clean["h_actions_"].shape[1] > n_hist_self:
                obs_clean["h_actions_"] = obs_clean["h_actions_"][:, :n_hist_self]
            hide_mask = None
            if not allow_toggle_hide and "actions_" in obs_clean:
                a_raw = jnp.asarray(obs_clean["actions_"])
                hide_mask = (a_raw[..., 4] == 9) & (a_raw[..., 9] == 1)
                obs_clean["actions_"] = jnp.where(hide_mask[..., None], jnp.uint8(0), a_raw)
            if is_legacy:
                obs_clean["mask_"] = None
                for k, off in (("cards_", 0), ("actions_", 1), ("h_actions_", 1)):
                    a = jnp.asarray(obs_clean[k])
                    cid = a[..., off].astype(jnp.int32) * 256 + a[..., off + 1].astype(jnp.int32)
                    oob = cid >= 1000
                    a = a.at[..., off].set(jnp.where(oob, jnp.uint8(0), a[..., off]))
                    a = a.at[..., off + 1].set(jnp.where(oob, jnp.uint8(0), a[..., off + 1]))
                    obs_clean[k] = a
                next_r, logits = agent.apply(actor_vars, obs_clean, rstate)[:2]
                next_r = jax.tree.map(lambda x: jnp.where(done[:, None], 0, x), next_r)
            else:
                next_r, logits = agent.apply(actor_vars, obs_clean, rstate, done, None, train=False, return_belief=False)
            if hide_mask is not None:
                logits = jnp.where(hide_mask, jnp.asarray(-1e9, dtype=logits.dtype), logits)
            if stochastic:
                act, key = categorical_sample(logits, key)
            else:
                act = logits.argmax(axis=-1)
            return next_r, act, key

        return step_fn


def _summarize_scores(scores: List[float], lens: List[int]) -> Dict[str, Any]:
    n = len(scores)
    wins = sum(1 for s in scores if s > 0.75)
    draws = sum(1 for s in scores if 0.25 <= s <= 0.75)
    losses = n - wins - draws
    total_pts = wins + 0.5 * draws
    return {
        "episodes": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(total_pts / n, 4) if n > 0 else 0.0,
        "decisive_win_rate": round(wins / n, 4) if n > 0 else 0.0,
        "draw_rate": round(draws / n, 4) if n > 0 else 0.0,
        "wilson_ci_95": wilson_ci(total_pts, n),
        "low_sample_warning": n < 200,
        "avg_len": round(float(np.mean(lens)), 1) if lens else 0.0,
    }


def eval_vs_bot(
    model: LoadedS2Model,
    deck_names: List[str],
    bot_mode: str,
    episodes_per_deck: int = 10,
    seed_base: int = 10000,
    choose_turn_order: bool = True,
    max_ep_steps: int = 2000,
    stochastic: bool = False,
) -> Dict[str, Any]:
    """Evaluate model vs RandomBot or GreedyBot balanced across all decks (strict oppo_info=False)."""
    assert bot_mode in ("random", "bot")
    step_fn = model.build_step_fn(stochastic=stochastic)
    half = max(1, episodes_per_deck // 2)
    per_deck = {}
    all_scores, all_first_scores, all_second_scores, all_lens = [], [], [], []
    timeouts = 0

    for d_idx, d_name in enumerate(deck_names):
        d_scores, d_first, d_second, d_lens = [], [], [], []
        for player_side in (0, 1):
            n_envs = half
            env = ygoenv.make(
                task_id="YGOPro-v1",
                env_type="gymnasium",
                num_envs=n_envs,
                num_threads=min(12, n_envs),
                seed=seed_base + d_idx * 100 + player_side * 10,
                deck1=d_name if player_side == 0 else "random",
                deck2="random" if player_side == 0 else d_name,
                player=player_side,
                max_options=model.max_options,
                max_cards=model.max_cards,
                n_history_actions=model.n_history_actions,
                play_mode=bot_mode,
                timeout=0,
                oppo_info=False,
                prune_lossless=True,
                skip_oppo_hidden_tokens=True,
                greedy_reward=False,
                deck_order_critic=False,
                choose_turn_order=choose_turn_order,
                public_event_history=model.public_event_history,
            )
            obs, _ = env.reset()
            rstate = jax.device_put(model.agent.init_rnn_state(n_envs))
            key = jax.random.PRNGKey(seed_base + d_idx * 100 + player_side * 10)
            dones = np.zeros(n_envs, dtype=np.bool_)
            collected = np.zeros(n_envs, dtype=np.bool_)
            ep_len = np.zeros(n_envs, dtype=np.int32)
            ticks = 0

            while not np.all(collected) and ticks < max_ep_steps:
                ticks += 1
                rstate, act, key = step_fn(obs, rstate, jnp.asarray(dones), key)
                obs, rew, term, trunc, _ = env.step(np.asarray(act))
                dones = np.logical_or(term, trunc)
                ep_len += 1
                for i in range(n_envs):
                    if dones[i] and not collected[i]:
                        collected[i] = True
                        r_val = float(rew[i])
                        score = 1.0 if r_val > 1e-6 else (0.5 if abs(r_val) <= 1e-6 else 0.0)
                        d_scores.append(score)
                        d_lens.append(int(ep_len[i]))
                        if player_side == 0:
                            d_first.append(score)
                        else:
                            d_second.append(score)
                        ep_len[i] = 0
            if not np.all(collected):
                for i in range(n_envs):
                    if not collected[i]:
                        timeouts += 1
                        collected[i] = True
                        d_scores.append(0.5)
                        d_lens.append(int(ep_len[i]))
                        if player_side == 0:
                            d_first.append(0.5)
                        else:
                            d_second.append(0.5)
            env.close()

        dk_sum = _summarize_scores(d_scores, d_lens)
        dk_sum["seat0_win_rate"] = round(float(np.mean(d_first)), 4) if d_first else 0.0
        dk_sum["seat1_win_rate"] = round(float(np.mean(d_second)), 4) if d_second else 0.0
        per_deck[d_name] = dk_sum
        all_scores.extend(d_scores)
        all_first_scores.extend(d_first)
        all_second_scores.extend(d_second)
        all_lens.extend(d_lens)

    out = _summarize_scores(all_scores, all_lens)
    out["decode_mode"] = "sample_T1" if stochastic else "argmax"
    out["seat0_win_rate"] = round(float(np.mean(all_first_scores)), 4) if all_first_scores else 0.0
    out["seat1_win_rate"] = round(float(np.mean(all_second_scores)), 4) if all_second_scores else 0.0
    out["step_guard_timeouts"] = timeouts
    out["per_deck"] = per_deck
    return out


def paired_bootstrap_ci(pair_means: List[float], n_boot: int = 2000, seed: int = 42) -> List[float]:
    if not pair_means:
        return [0.0, 1.0]
    arr = np.asarray(pair_means, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def eval_paired_crn(
    m1: LoadedS2Model,
    m2: LoadedS2Model,
    deck_names: List[str],
    pairs_per_deck: int = 10,
    seed_base: int = 20000,
    choose_turn_order: bool = True,
    max_ep_steps: int = 2000,
    stochastic: bool = False,
    mirror: bool = False,
    seed_stride: int = 100,
) -> Dict[str, Any]:
    """
    Vectorized Common-Random-Number (CRN) paired evaluation swapping seat 0 / seat 1 under identical deals.
    When `mirror=True`, runs identical-deck mirror matches (d_name vs d_name).
    """
    step1 = m1.build_step_fn(stochastic=stochastic)
    step2 = m2.build_step_fn(stochastic=stochastic)
    n_hist = max(m1.n_history_actions, m2.n_history_actions)
    use_pub_hist = m1.public_event_history or m2.public_event_history
    use_toggle_ctrl = bool(getattr(m1, "enable_toggle_control", False) or getattr(m2, "enable_toggle_control", False))

    def _filter_self_history_obs(obs_dict):
        ha = obs_dict["h_actions_"]
        n_e, n_h, _ = ha.shape
        out_ha = np.zeros_like(ha)
        is_self = np.isin(ha[:, :, 0], (1, 3, 4)) & (ha[:, :, 3] != 0)
        for e in range(n_e):
            rows = ha[e][is_self[e]]
            k = min(n_h, len(rows))
            if k > 0:
                out_ha[e, :k] = rows[:k]
                out_ha[e, :k, 0] = 0
        out_obs = dict(obs_dict)
        out_obs["h_actions_"] = out_ha
        return out_obs

    def _run_batch(d1: str, d2: str, pair_seed: int, m1_side: int):
        n_envs = pairs_per_deck
        env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=n_envs,
            num_threads=min(12, n_envs),
            seed=pair_seed,
            deck1=d1,
            deck2=d2,
            max_options=m1.max_options,
            max_cards=m1.max_cards,
            n_history_actions=n_hist,
            play_mode="self",
            timeout=0,
            oppo_info=False,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            greedy_reward=False,
            deck_order_critic=False,
            choose_turn_order=choose_turn_order,
            public_event_history=use_pub_hist,
            enable_toggle_control=use_toggle_ctrl,
        )
        obs, info = env.reset()
        init_decks = info["deck"].copy()
        coin_winners = np.asarray(info.get("coin_winner", np.zeros(n_envs, dtype=np.int32)), dtype=np.int32).copy()
        cur_first_seat = np.asarray(info.get("first_seat", np.zeros(n_envs, dtype=np.int32)), dtype=np.int32).copy()
        tp = info["to_play"]
        r1 = jax.device_put(m1.agent.init_rnn_state(n_envs))
        r2 = jax.device_put(m2.agent.init_rnn_state(n_envs))
        key1 = jax.random.PRNGKey(pair_seed + 11)
        key2 = jax.random.PRNGKey(pair_seed + 29)
        dones = np.zeros(n_envs, dtype=np.bool_)
        collected = np.zeros(n_envs, dtype=np.bool_)
        ep_len = np.zeros(n_envs, dtype=np.int32)
        scores = np.zeros(n_envs, dtype=np.float32)
        lens = np.zeros(n_envs, dtype=np.int32)
        ep_first_seat = np.full(n_envs, -1, dtype=np.int32)
        ticks = 0

        while not np.all(collected) and ticks < max_ep_steps:
            ticks += 1
            is_m1 = tp == m1_side
            obs1 = obs if (m1.public_event_history or not use_pub_hist) else _filter_self_history_obs(obs)
            obs2 = obs if (m2.public_event_history or not use_pub_hist) else _filter_self_history_obs(obs)
            r1_next, a1, key1 = step1(obs1, r1, jnp.asarray(dones), key1)
            r2_next, a2, key2 = step2(obs2, r2, jnp.asarray(dones), key2)
            m1_mask = jnp.asarray(is_m1)[:, None]
            r1 = jax.tree.map(lambda n, o: jnp.where(m1_mask, n, o), r1_next, r1)
            r2 = jax.tree.map(lambda n, o: jnp.where(m1_mask, o, n), r2_next, r2)
            act = np.where(is_m1, np.asarray(a1), np.asarray(a2))

            obs, rew, term, trunc, info = env.step(act)
            tp_next = info["to_play"]
            fs_now = info.get("first_seat", cur_first_seat)
            dones = np.logical_or(term, trunc)
            ep_len += 1
            for i in range(n_envs):
                if not collected[i]:
                    if not dones[i]:
                        cur_first_seat[i] = int(fs_now[i])
                    else:
                        collected[i] = True
                        r_main = float(rew[i]) * (1.0 if is_m1[i] else -1.0)
                        scores[i] = 1.0 if r_main > 1e-6 else (0.5 if abs(r_main) <= 1e-6 else 0.0)
                        lens[i] = int(ep_len[i])
                        ep_first_seat[i] = int(cur_first_seat[i])
                        ep_len[i] = 0
            tp = tp_next

        n_to = 0
        if not np.all(collected):
            for i in range(n_envs):
                if not collected[i]:
                    n_to += 1
                    collected[i] = True
                    scores[i] = 0.5
                    lens[i] = int(ep_len[i])
                    ep_first_seat[i] = int(cur_first_seat[i])
        env.close()
        return scores, lens, init_decks, n_to, ep_first_seat, coin_winners

    per_deck_all = {d: [] for d in deck_names}
    per_deck_s0 = {d: [] for d in deck_names}
    per_deck_s1 = {d: [] for d in deck_names}
    per_deck_lens = {d: [] for d in deck_names}
    all_scores, all_s0, all_s1, all_lens = [], [], [], []
    pair_means = []
    going_first_scores, going_second_scores, coin_chose_first = [], [], []
    coin_winner_scores, g1_when_chose1, g1_when_chose2 = [], [], []
    m1_swept, m2_swept, splits, timeouts = 0, 0, 0, 0

    for d_idx, d_name in enumerate(deck_names):
        p_seed = seed_base + d_idx * seed_stride
        opp_arg = d_name if mirror else "random"
        w0, l0, dk0, to0, fs0, cw0 = _run_batch(d_name, opp_arg, p_seed, m1_side=0)
        w1, l1, dk1, to1, fs1, cw1 = _run_batch(d_name, opp_arg, p_seed, m1_side=1)
        timeouts += to0 + to1

        if not np.array_equal(dk0, dk1):
            raise RuntimeError(f"CRN paired deal deck mismatch at {d_name}: {dk0} vs {dk1}")

        for i in range(pairs_per_deck):
            sa, sb = float(w0[i]), float(w1[i])
            pair_means.append(0.5 * (sa + sb))
            if (sa > 0.75 and sb > 0.25) or (sa > 0.25 and sb > 0.75):
                m1_swept += 1
            elif (sa < 0.25 and sb < 0.75) or (sa < 0.75 and sb < 0.25):
                m2_swept += 1
            else:
                splits += 1

            for side_m1, sc, fs_i, cw_i in ((0, sa, int(fs0[i]), int(cw0[i])), (1, sb, int(fs1[i]), int(cw1[i]))):
                if fs_i in (0, 1):
                    chose_1st = (fs_i == cw_i)
                    if fs_i == side_m1:
                        going_first_scores.append(sc)
                        (g1_when_chose1 if chose_1st else g1_when_chose2).append(sc)
                    else:
                        going_second_scores.append(sc)
                    if cw_i == side_m1:
                        coin_chose_first.append(1.0 if chose_1st else 0.0)
                        coin_winner_scores.append(sc)

            per_deck_all[d_name].append(sa)
            per_deck_s0[d_name].append(sa)
            per_deck_lens[d_name].append(int(l0[i]))

            if mirror:
                per_deck_all[d_name].append(sb)
                per_deck_s1[d_name].append(sb)
                per_deck_lens[d_name].append(int(l1[i]))
            else:
                opp_idx = int(dk1[i, 1])
                if 0 <= opp_idx < len(deck_names):
                    d_s1 = deck_names[opp_idx]
                    per_deck_all[d_s1].append(sb)
                    per_deck_s1[d_s1].append(sb)
                    per_deck_lens[d_s1].append(int(l1[i]))

        all_scores.extend(w0.tolist() + w1.tolist())
        all_s0.extend(w0.tolist())
        all_s1.extend(w1.tolist())
        all_lens.extend(l0.tolist() + l1.tolist())

    per_deck = {}
    for d in deck_names:
        ds = _summarize_scores(per_deck_all[d], per_deck_lens[d])
        ds["seat0_win_rate"] = round(float(np.mean(per_deck_s0[d])), 4) if per_deck_s0[d] else 0.0
        ds["seat1_win_rate"] = round(float(np.mean(per_deck_s1[d])), 4) if per_deck_s1[d] else 0.0
        per_deck[d] = ds

    n_disc = m1_swept + m2_swept
    n_pairs = len(pair_means)
    p_val = float(binomtest(min(m1_swept, m2_swept), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    out = _summarize_scores(all_scores, all_lens)
    out.update({
        "paired": True,
        "mirror": bool(mirror),
        "decode_mode": "sample_T1" if stochastic else "argmax",
        "seat0_win_rate": round(float(np.mean(all_s0)), 4) if all_s0 else 0.0,
        "seat1_win_rate": round(float(np.mean(all_s1)), 4) if all_s1 else 0.0,
        "going_first_wr": round(float(np.mean(going_first_scores)), 4) if going_first_scores else None,
        "going_second_wr": round(float(np.mean(going_second_scores)), 4) if going_second_scores else None,
        "coin_winner_wr": round(float(np.mean(coin_winner_scores)), 4) if coin_winner_scores else None,
        "going_first_wr_when_chose_1st": round(float(np.mean(g1_when_chose1)), 4) if g1_when_chose1 else None,
        "going_first_wr_when_chose_2nd": round(float(np.mean(g1_when_chose2)), 4) if g1_when_chose2 else None,
        "coin_winner_choose_first_rate": round(float(np.mean(coin_chose_first)), 4) if coin_chose_first else None,
        "seed_base": int(seed_base),
        "seed_stride": int(seed_stride),
        "m1_swept": m1_swept,
        "m2_swept": m2_swept,
        "splits": splits,
        "decisive_pairs": n_disc,
        "decisive_pair_ratio": round(n_disc / n_pairs, 4) if n_pairs > 0 else 0.0,
        "decisive_pair_win_rate": round(m1_swept / n_disc, 4) if n_disc > 0 else None,
        "paired_bootstrap_ci_95": paired_bootstrap_ci(pair_means),
        "mcnemar_p": round(p_val, 6),
        "step_guard_timeouts": timeouts,
        "per_deck": per_deck,
    })
    return out


def eval_s2_diagnostics(
    model: LoadedS2Model,
    repo: Path,
    deck_names: Optional[List[str]] = None,
    num_episodes: int = 200,
    seed_base: int = 90000,
    diag_mode: str = "both",
    compare_critic_reset: bool = False,
    toggle_domain_rand: bool = False,
) -> Dict[str, Any]:
    """Evaluate leak-free Belief Head (with deck-conditioned AUROC) & PTIE Critic / RawValue / ObsValue calibration."""
    t_bank = str(model.meta.get("threat_bank", "v2"))
    num_deck_classes = int(model.meta.get("num_deck_classes", 20))
    code_list_p = str(repo / "scripts/code_list.txt")
    staple_ids_np, staple_names, ht_mask_np = load_threat_bank(code_list_p, version=t_bank)
    staple_ids_jnp = jax.device_put(jnp.asarray(staple_ids_np, dtype=jnp.int32))
    ht_mask_jnp = jax.device_put(jnp.asarray(ht_mask_np, dtype=bool))
    hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51, sigma_ratio=0.75)
    dk_list = list(deck_names or model.meta.get("deck_names") or [])
    deck_prior_mat = (
        build_deck_threat_priors(repo / "assets/deck_md_2026", dk_list, code_list_p, t_bank)
        if dk_list
        else None
    )

    actor_masked = model.agent_masked_train
    actor_vars = model.actor_vars
    critic_m = model.critic_agent
    critic_vars = model.critic_vars
    use_ov = model.use_obs_value
    use_raw = bool(model.model_args.use_raw_value_head)
    use_opp_cond = bool(model.model_args.use_critic_opp_cond)

    def _run_diag_play(play_mode: str, s_off: int) -> Dict[str, Any]:
        is_self = (play_mode == "self")

        @jax.jit
        def infer_diag(obs, ra, rc, rc_rst, main_sw, done, opp_cond):
            rets = actor_masked.apply(
                actor_vars, obs, ra, done, main_sw if is_self else None,
                train=False, return_belief=True, return_obs_value=use_ov, return_raw_value=use_raw,
            )
            if use_raw:
                ra_next, logits, (th_logits, dk_logits), ov_raw, obs_raw_raw = rets
                v_ov = hl.logits_to_value(ov_raw) if (use_ov and ov_raw is not None) else jnp.zeros((logits.shape[0],), dtype=jnp.float32)
                v_obs_raw = hl.logits_to_value(obs_raw_raw) if obs_raw_raw is not None else jnp.zeros((logits.shape[0],), dtype=jnp.float32)
            elif use_ov:
                ra_next, logits, (th_logits, dk_logits), ov_raw = rets
                v_ov = hl.logits_to_value(ov_raw)
                v_obs_raw = jnp.zeros((logits.shape[0],), dtype=jnp.float32)
            else:
                ra_next, logits, (th_logits, dk_logits) = rets
                v_ov = jnp.zeros((logits.shape[0],), dtype=jnp.float32)
                v_obs_raw = jnp.zeros((logits.shape[0],), dtype=jnp.float32)

            c_rets = critic_m.apply(critic_vars, obs, rc, done, train=False, return_raw_value=use_raw, opp_cond=opp_cond)
            cr_raw = c_rets[1]
            rc_next = c_rets[0]
            v_cr = hl.logits_to_value(cr_raw)
            v_cr_raw = hl.logits_to_value(c_rets[2]) if (use_raw and len(c_rets) > 2) else jnp.zeros_like(v_cr)

            if compare_critic_reset:
                c_rst_rets = critic_m.apply(critic_vars, obs, rc_rst, done, train=False, return_raw_value=use_raw, opp_cond=opp_cond)
                rc_rst_next = c_rst_rets[0]
                v_cr_rst = hl.logits_to_value(c_rst_rets[1])
            else:
                rc_rst_next, v_cr_rst = rc_rst, v_cr
            return (
                ra_next, rc_next, rc_rst_next, logits.argmax(axis=-1),
                jax.nn.sigmoid(th_logits), dk_logits.argmax(axis=-1), v_cr, v_cr_rst, v_ov, v_cr_raw, v_obs_raw,
            )

        n_envs = min(40, max(1, num_episodes))
        env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=n_envs,
            num_threads=min(10, n_envs),
            seed=seed_base + s_off,
            deck1="random",
            deck2="random",
            player=-1 if play_mode == "bot" else 0,
            max_options=model.max_options,
            max_cards=model.max_cards,
            n_history_actions=model.n_history_actions,
            play_mode=play_mode,
            timeout=0,
            oppo_info=True,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            greedy_reward=False,
            deck_order_critic=model.deck_order_critic,
            choose_turn_order=bool(model.meta.get("choose_turn_order", True)),
            public_event_history=model.public_event_history,
            toggle_domain_rand=toggle_domain_rand,
        )
        obs, info = env.reset()
        if is_self:
            ra = jax.device_put((actor_masked.init_rnn_state(n_envs), actor_masked.init_rnn_state(n_envs)))
        else:
            ra = jax.device_put(actor_masked.init_rnn_state(n_envs))
        rc = jax.device_put(critic_m.init_rnn_state(n_envs))
        rc_rst = jax.device_put(critic_m.init_rnn_state(n_envs))
        dones = np.zeros(n_envs, dtype=np.bool_)
        ep_len = np.zeros(n_envs, dtype=np.int32)
        ep_buf = [[] for _ in range(n_envs)]
        turns_all, opp_h_all, dk_p_all, dk_t_all = [], [], [], []
        th_p_all, th_t_clean_all, th_t_leaky_all = [], [], []
        v_cr_all, v_cr_rst_all, v_ov_all, v_cr_raw_all, v_obs_raw_all, y_win_all = [], [], [], [], [], []
        started = n_envs
        active = np.ones(n_envs, dtype=np.bool_)
        completed = 0
        draws = 0
        max_ticks = 6000
        ticks = 0
        last_log = 0

        while np.any(active) and ticks < max_ticks:
            ticks += 1
            tp = info["to_play"]
            if compare_critic_reset and (ticks % 128 == 0):
                rc_rst_in = jax.tree.map(jnp.zeros_like, rc_rst)
            else:
                rc_rst_in = rc_rst

            main_sw = jnp.asarray(tp == 0) if is_self else jnp.zeros((n_envs,), dtype=jnp.bool_)
            if use_opp_cond:
                if is_self:
                    oc_np = np.zeros((n_envs, 8), dtype=np.float32)
                    oc_np[:, 0] = 1.0
                    oc_np[:, 1] = np.asarray(tp == 0, dtype=np.float32)
                else:
                    oc_np = np.broadcast_to(
                        np.array([[0.0, 1.0, 1.0, 0.9, -1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                        (n_envs, 8),
                    ).copy()
                opp_cond_in = jnp.asarray(oc_np)
            else:
                opp_cond_in = None

            ra, rc, rc_rst, act, th_prob, dk_pred, v_cr, v_cr_rst, v_ov, v_cr_raw, v_obs_raw = infer_diag(
                obs, ra, rc, rc_rst_in, main_sw, jnp.asarray(dones), opp_cond_in
            )

            cards_j = jnp.asarray(obs["cards_"])
            dk_j = jnp.asarray(info["deck"])
            tp_j = jnp.asarray(tp)
            y_th_clean, y_dk = extract_belief_targets(
                cards_j, dk_j, tp_j, staple_ids_jnp,
                handtrap_mask=ht_mask_jnp, num_deck_classes=num_deck_classes,
                obs_mask=jnp.asarray(obs["mask_"]),
            )
            y_th_leaky, _ = extract_belief_targets(
                cards_j, dk_j, tp_j, staple_ids_jnp,
                handtrap_mask=ht_mask_jnp, num_deck_classes=num_deck_classes,
                obs_mask=None,
            )

            turn_np = obs["global_"][:, 4].astype(np.int32)
            opp_h_np = obs["global_"][:, 16].astype(np.int32)
            dk_p_np = np.asarray(dk_pred)
            dk_t_np = np.asarray(y_dk)
            th_p_np = np.asarray(th_prob)
            th_tc_np = np.asarray(y_th_clean)
            th_tl_np = np.asarray(y_th_leaky)
            v_cr_np = np.asarray(v_cr)
            v_cr_r_np = np.asarray(v_cr_rst)
            v_ov_np = np.asarray(v_ov)
            v_crr_np = np.asarray(v_cr_raw)
            v_obr_np = np.asarray(v_obs_raw)

            for e in range(n_envs):
                if not active[e]:
                    continue
                ep_buf[e].append((
                    int(tp[e]), int(turn_np[e]), dk_p_np[e], dk_t_np[e],
                    th_p_np[e], th_tc_np[e], th_tl_np[e],
                    v_cr_np[e], v_cr_r_np[e], v_ov_np[e], v_crr_np[e], v_obr_np[e],
                    int(opp_h_np[e]),
                ))

            obs, rew, term, trunc, info = env.step(np.asarray(act))
            dones = np.logical_or(term, trunc)
            ep_len += 1
            for e in range(n_envs):
                if not active[e] or not dones[e]:
                    continue
                tp_term = ep_buf[e][-1][0]
                r_term = float(rew[e])
                if abs(r_term) <= 1e-6:
                    draws += 1
                    s_term = 0.0
                    win_p0 = 0.0
                else:
                    s_term = 1.0 if r_term > 0 else -1.0
                    win_p0 = s_term * (1.0 if tp_term == 0 else -1.0)
                for item in ep_buf[e]:
                    s_tp = item[0]
                    step_y = win_p0 * (1.0 if s_tp == 0 else -1.0) if is_self else s_term
                    turns_all.append(item[1])
                    opp_h_all.append(item[12])
                    dk_p_all.append(item[2])
                    dk_t_all.append(item[3])
                    th_p_all.append(item[4])
                    th_t_clean_all.append(item[5])
                    th_t_leaky_all.append(item[6])
                    v_cr_all.append(item[7])
                    v_cr_rst_all.append(item[8])
                    v_ov_all.append(item[9])
                    v_cr_raw_all.append(item[10])
                    v_obs_raw_all.append(item[11])
                    y_win_all.append(step_y)
                ep_buf[e] = []
                ep_len[e] = 0
                completed += 1
                if started < num_episodes:
                    started += 1
                else:
                    active[e] = False
            if (completed // 50 > last_log // 50) or (completed >= num_episodes and completed > last_log):
                last_log = completed
                print(f"[S2-DIAG:{play_mode}] completed={completed}/{num_episodes} ticks={ticks}", flush=True)

        incomplete = int(np.sum(active))
        env.close()

        turns = np.asarray(turns_all)
        opp_h = np.asarray(opp_h_all, dtype=np.float32)
        dp = np.asarray(dk_p_all)
        dt = np.asarray(dk_t_all)
        th_p = np.asarray(th_p_all)
        th_tc = np.asarray(th_t_clean_all)
        th_tl = np.asarray(th_t_leaky_all)
        vcr = np.asarray(v_cr_all)
        vcr_r = np.asarray(v_cr_rst_all)
        vov = np.asarray(v_ov_all)
        vcrr = np.asarray(v_cr_raw_all)
        vobr = np.asarray(v_obs_raw_all)
        yw = np.asarray(y_win_all)

        deck_acc = {
            "overall": round(float(np.mean(dp == dt)), 4) if len(dp) else None,
            "turn_1": round(float(np.mean(dp[turns <= 1] == dt[turns <= 1])), 4) if np.any(turns <= 1) else None,
            "turn_2": round(float(np.mean(dp[turns == 2] == dt[turns == 2])), 4) if np.any(turns == 2) else None,
            "turn_3_plus": round(float(np.mean(dp[turns >= 3] == dt[turns >= 3])), 4) if np.any(turns >= 3) else None,
        }

        threat_aucs_clean, threat_aucs_leaky = {}, {}
        within_deck_aucs, deck_prior_aucs = {}, {}
        within_t12_h3_aucs = {}
        valid_wd_hpos, valid_wd_t12_h3, valid_wd_hbase = [], [], []
        valid_clean_no_fd, valid_clean_all, valid_leaky_all = [], [], []
        valid_within_no_fd, valid_prior_no_fd = [], []
        dt_clamped = np.clip(dt, 0, len(deck_prior_mat) - 1) if (deck_prior_mat is not None and len(dt) > 0) else None
        for i, name in enumerate(staple_names):
            auc_c = compute_auroc(th_tc[:, i], th_p[:, i])
            auc_l = compute_auroc(th_tl[:, i], th_p[:, i])
            if auc_c is not None:
                threat_aucs_clean[name] = round(auc_c, 4)
                valid_clean_all.append(auc_c)
                if name != "Facedown S/T":
                    valid_clean_no_fd.append(auc_c)
            if auc_l is not None:
                threat_aucs_leaky[name] = round(auc_l, 4)
                valid_leaky_all.append(auc_l)
            if name != "Facedown S/T" and dt_clamped is not None:
                d_aucs = []
                for d_i in range(len(deck_prior_mat)):
                    md = (dt == d_i)
                    if np.any(md):
                        da = compute_auroc(th_tc[md, i], th_p[md, i])
                        if da is not None:
                            d_aucs.append(da)
                if d_aucs:
                    wd_auc = float(np.mean(d_aucs))
                    within_deck_aucs[name] = round(wd_auc, 4)
                    valid_within_no_fd.append(wd_auc)
                hp_aucs, t12_aucs, hb_aucs = [], [], []
                for d_i in range(len(deck_prior_mat)):
                    md = (dt == d_i)
                    mh = md & (opp_h >= 1)
                    if np.any(mh):
                        ah = compute_auroc(th_tc[mh, i], th_p[mh, i])
                        if ah is not None:
                            hp_aucs.append(ah)
                        ab = compute_auroc(th_tc[mh, i], opp_h[mh])
                        if ab is not None:
                            hb_aucs.append(ab)
                    mt = md & (turns <= 2) & (opp_h >= 3)
                    if np.any(mt):
                        at = compute_auroc(th_tc[mt, i], th_p[mt, i])
                        if at is not None:
                            t12_aucs.append(at)
                if hp_aucs:
                    valid_wd_hpos.append(float(np.mean(hp_aucs)))
                if hb_aucs:
                    valid_wd_hbase.append(float(np.mean(hb_aucs)))
                if t12_aucs:
                    v_t12 = float(np.mean(t12_aucs))
                    valid_wd_t12_h3.append(v_t12)
                    within_t12_h3_aucs[name] = round(v_t12, 4)
                prior_scores = deck_prior_mat[dt_clamped, i]
                pr_auc = compute_auroc(th_tc[:, i], prior_scores)
                if pr_auc is not None:
                    deck_prior_aucs[name] = round(pr_auc, 4)
                    valid_prior_no_fd.append(pr_auc)

        def val_metrics(v_pred):
            if len(yw) == 0:
                return {}
            p_win = np.clip((v_pred + 1.0) * 0.5, 0.0, 1.0)
            y_prob = np.where(yw > 0.5, 1.0, np.where(yw < -0.5, 0.0, 0.5)).astype(np.float32)
            brier = float(np.mean((p_win - y_prob) ** 2))
            const_p = float(np.mean(y_prob))
            const_brier = float(np.mean((const_p - y_prob) ** 2))
            bss = 1.0 - brier / max(const_brier, 1e-9)
            decisive = np.abs(yw) > 0.5
            auc = compute_auroc((yw[decisive] > 0).astype(np.float32), p_win[decisive]) if np.any(decisive) else None
            ev = float(1.0 - np.var(yw - v_pred) / max(np.var(yw), 1e-6))
            ece = compute_ece_10bin(p_win, y_prob)
            return {
                "brier": round(brier, 4),
                "constant_baseline_brier": round(const_brier, 4),
                "brier_skill_score": round(bss, 4),
                "ece_10bin": ece,
                "auroc": round(auc, 4) if auc is not None else None,
                "explained_var": round(ev, 4),
            }

        macro_clean = float(np.mean(valid_clean_no_fd)) if valid_clean_no_fd else None
        macro_prior = float(np.mean(valid_prior_no_fd)) if valid_prior_no_fd else None
        res = {
            "play_mode": play_mode,
            "toggle_domain_rand": bool(toggle_domain_rand),
            "deck_order_critic_used": bool(model.deck_order_critic),
            "card_tokens_128_used": bool(model.model_args.card_tokens_128),
            "episodes": completed,
            "draws": draws,
            "ep_incomplete_timeouts": incomplete,
            "steps": len(yw),
            "threat_bank": t_bank,
            "num_threat_classes_total": len(staple_names),
            "num_threat_classes_hidden": sum(1 for n in staple_names if n != "Facedown S/T"),
            "belief_deck_acc": deck_acc,
            "belief_threat_macro_auroc": round(macro_clean, 4) if macro_clean is not None else None,
            "belief_threat_within_deck_macro_auroc": round(float(np.mean(valid_within_no_fd)), 4) if valid_within_no_fd else None,
            "belief_threat_within_deck_macro_auroc_hpos": round(float(np.mean(valid_wd_hpos)), 4) if valid_wd_hpos else None,
            "belief_threat_within_deck_macro_auroc_t12_h3": round(float(np.mean(valid_wd_t12_h3)), 4) if valid_wd_t12_h3 else None,
            "belief_threat_within_deck_hand_count_baseline_auroc": round(float(np.mean(valid_wd_hbase)), 4) if valid_wd_hbase else None,
            "belief_threat_within_deck_excess_over_hand_count": round(float(np.mean(valid_wd_hpos) - np.mean(valid_wd_hbase)), 4) if (valid_wd_hpos and valid_wd_hbase) else None,
            "belief_threat_within_deck_t12_h3_per_class_auroc": within_t12_h3_aucs,
            "belief_threat_deck_prior_baseline_auroc": round(macro_prior, 4) if macro_prior is not None else None,
            "belief_threat_excess_auroc_over_prior": round(macro_clean - macro_prior, 4) if (macro_clean is not None and macro_prior is not None) else None,
            "belief_threat_within_deck_per_class_auroc": within_deck_aucs,
            "belief_threat_deck_prior_per_class_auroc": deck_prior_aucs,
            "belief_threat_per_class_auroc": threat_aucs_clean,
            "legacy_leaky_comparison": {
                "macro_auroc_no_mask_with_fd_st": round(float(np.mean(valid_leaky_all)), 4) if valid_leaky_all else None,
                "macro_auroc_with_mask_with_fd_st": round(float(np.mean(valid_clean_all)), 4) if valid_clean_all else None,
                "facedown_st_auroc": threat_aucs_clean.get("Facedown S/T"),
            },
            "critic_hlgauss_ptie": val_metrics(vcr),
        }
        if compare_critic_reset:
            res["critic_reset_128_ptie"] = val_metrics(vcr_r)
        if use_ov:
            res["actor_obs_value_head"] = val_metrics(vov)
        if use_raw:
            res["critic_raw_value_ptie"] = val_metrics(vcrr)
            res["actor_obs_raw_value_head"] = val_metrics(vobr)
        return res

    if diag_mode == "bot":
        return _run_diag_play("bot", 0)
    if diag_mode == "self":
        return _run_diag_play("self", 5000)
    return {
        "self_play": _run_diag_play("self", 5000),
        "vs_greedy_bot": _run_diag_play("bot", 0),
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 2 Comprehensive Fair Blind Evaluation Suite")
    ap.add_argument("--main-ckpt", default="../checkpoints/s2_main_2026_m1_28M.flax_model")
    ap.add_argument("--meta", default="", help="Optional *_meta.json path for main-ckpt (default: auto-load <main_ckpt_stem>_meta.json)")
    ap.add_argument("--opp-meta", default="", help="Optional *_meta.json path for wave2/wave1/exp3 opponents when main and opp architectures differ")
    ap.add_argument("--wave2-ckpt", default="../checkpoints/s2_main_2026_upd469.flax_model")
    ap.add_argument("--wave1-ckpt", default="../checkpoints/s2_main_2026_wave1_u400.flax_model")
    ap.add_argument("--exp3-ckpt", default="../checkpoints/s2_exp3_2026.flax_model")
    ap.add_argument("--legacy-ckpt", default="checkpoints/0546_22750M.flax_model")
    ap.add_argument("--include-legacy", action="store_true", default=False, help="Include cross-domain 0546 legacy comparison separately")
    ap.add_argument("--decode-mode", default="both", choices=["argmax", "sample", "both"])
    ap.add_argument("--diag-mode", default="both", choices=["bot", "self", "both"])
    ap.add_argument("--compare-critic-reset", action="store_true", default=False)
    ap.add_argument("--episodes-bot", type=int, default=200)
    ap.add_argument("--pairs-main", type=int, default=10, help="Paired cross-deck CRN deals per deck vs primary opp")
    ap.add_argument("--mirror-pairs", type=int, default=10, help="Paired identical-deck mirror CRN deals per deck vs primary opp")
    ap.add_argument("--pairs-sec", type=int, default=5, help="Paired CRN deals per deck vs secondary opps")
    ap.add_argument("--diag-episodes", type=int, default=200)
    ap.add_argument("--seed-base-offset", type=int, default=0, help="Added to all matchup seed bases for independent multi-seed evals")
    ap.add_argument("--seed-stride", type=int, default=100, help="Per-deck seed stride for CRN pairs (e.g. 997 for fresh seeds)")
    ap.add_argument("--skip-bots", action="store_true", default=False)
    ap.add_argument("--skip-diag", action="store_true", default=False)
    ap.add_argument("--mirror-only", action="store_true", default=False)
    ap.add_argument("--no-choose-turn-order", action="store_true", default=False, help="Disable coin-toss turn choice so seat0/1 strictly alternate 50/50 G1/G2")
    ap.add_argument("--toggle-domain-rand", action="store_true", default=False, help="Enable toggle_domain_rand (AUTO/ON/OFF) inside Belief diagnostics")
    ap.add_argument("--decks-limit", type=int, default=0, help="If >0, limit evaluation to first N sorted decks (smoke test)")
    ap.add_argument("--out-json", default="../tools/s2_m1_eval_results.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    scripts_dir = repo / "scripts"
    os.chdir(scripts_dir)

    def res_p(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (scripts_dir / pp).resolve()

    main_p = res_p(args.main_ckpt)
    if args.meta.strip():
        meta_p = res_p(args.meta.strip())
    else:
        auto_main_mp = main_p.parent / f"{main_p.stem}_meta.json"
        meta_p = auto_main_mp if auto_main_mp.exists() else res_p("../checkpoints/s2_main_2026_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    print(
        f"[S2-EVAL] MAIN={main_p.name} | META={meta_p.name} | layers={meta.get('m1', {}).get('num_layers')} "
        f"| n_hist={meta.get('n_history_actions')} | h_cls={meta.get('history_actor_classes', 3)} "
        f"| threat_bank={meta.get('threat_bank', 'v2')} | local_rel={meta.get('use_action_local_rel', False)}",
        flush=True,
    )

    _, deck_names = init_ygopro("YGOPro-v1", "english", str(repo / "assets/deck_md_2026"), str(scripts_dir / "code_list.txt"), return_deck_names=True)
    deck_names = sorted(deck_names)
    if args.decks_limit > 0:
        deck_names = deck_names[:args.decks_limit]
    prior_p = Path(meta.get("prior_file", "../assets/embeddings/md_card_priors_bge_256.npz"))
    if not prior_p.is_absolute():
        prior_p = (scripts_dir / prior_p).resolve()
    priors = load_card_priors(str(prior_p), str(scripts_dir / "code_list.txt"))

    def _load_meta_for_ckpt(ckpt_p: Path, explicit_meta: str, fallback_meta: Dict[str, Any]) -> Dict[str, Any]:
        if explicit_meta.strip():
            mp = res_p(explicit_meta.strip())
            if mp.exists():
                return json.loads(mp.read_text(encoding="utf-8"))
        auto_mp = ckpt_p.parent / f"{ckpt_p.stem}_meta.json"
        if auto_mp.exists():
            return json.loads(auto_mp.read_text(encoding="utf-8"))
        return fallback_meta

    m_main = LoadedS2Model("s2", main_p, priors=priors, meta=meta, deck_hint=deck_names[0])

    opp_meta_default = _load_meta_for_ckpt(main_p, args.opp_meta, meta) if args.opp_meta.strip() else None

    results: Dict[str, Any] = {
        "main_ckpt": str(main_p.name),
        "main_meta": str(meta_p.name),
        "opp_meta": str(res_p(args.opp_meta).name) if args.opp_meta.strip() else "auto_or_main",
        "decks": deck_names,
        "num_decks": len(deck_names),
        "decode_mode": args.decode_mode,
        "matchups": {},
        "cross_domain_matchups": {},
    }

    def run_log(tag: str, fn, bucket: str = "matchups"):
        t0 = time.perf_counter()
        r = fn()
        r["elapsed_s"] = round(time.perf_counter() - t0, 2)
        results[bucket][tag] = r
        extra = ""
        if r.get("paired"):
            extra = f" | sweeps={r['m1_swept']}-{r['m2_swept']} split={r['splits']} p={r['mcnemar_p']:.4g}"
        ci = r.get("wilson_ci_95", [0.0, 1.0])
        warn = " [LOW_N<200]" if r.get("low_sample_warning") else ""
        print(
            f"[S2-EVAL] {tag}: WR={r['win_rate']*100:.2f}% (CI95=[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%], "
            f"W/L/D={r['wins']}/{r['losses']}/{r['draws']}, s0={r['seat0_win_rate']*100:.1f}%, s1={r['seat1_win_rate']*100:.1f}%), "
            f"len={r['avg_len']}, dt={r['elapsed_s']}s{extra}{warn}",
            flush=True,
        )

    ep_bot_deck = max(2, args.episodes_bot // len(deck_names))
    if ep_bot_deck % 2 != 0:
        ep_bot_deck += 1

    modes = ["argmax", "sample"] if args.decode_mode == "both" else [args.decode_mode]
    main_stem = main_p.stem
    s_off = int(args.seed_base_offset)
    s_stride = int(args.seed_stride)
    if not args.skip_bots:
        for dm in modes:
            stoch = (dm == "sample")
            sfx = "" if dm == "argmax" else "_sample"
            run_log(f"{main_stem}_vs_RandomBot{sfx}", lambda s=stoch: eval_vs_bot(m_main, deck_names, "random", episodes_per_deck=ep_bot_deck, seed_base=11000 + s_off, stochastic=s))
            run_log(f"{main_stem}_vs_GreedyBot{sfx}", lambda s=stoch: eval_vs_bot(m_main, deck_names, "bot", episodes_per_deck=ep_bot_deck, seed_base=13000 + s_off, stochastic=s))

    w2_p = res_p(args.wave2_ckpt) if args.wave2_ckpt.strip() else None
    if w2_p is not None and w2_p.exists():
        w2_meta = opp_meta_default if opp_meta_default is not None else _load_meta_for_ckpt(w2_p, "", meta)
        m_w2 = LoadedS2Model("s2", w2_p, priors=priors, meta=w2_meta, deck_hint=deck_names[0])
        opp_stem = w2_p.stem
        for dm in modes:
            stoch = (dm == "sample")
            sfx = "" if dm == "argmax" else "_sample"
            if not args.mirror_only and args.pairs_main > 0:
                run_log(
                    f"{main_stem}_vs_{opp_stem}_cross_CRN{sfx}",
                    lambda s=stoch: eval_paired_crn(m_main, m_w2, deck_names, pairs_per_deck=args.pairs_main, seed_base=21000 + s_off, choose_turn_order=(not args.no_choose_turn_order), stochastic=s, mirror=False, seed_stride=s_stride),
                )
            if args.mirror_pairs > 0:
                run_log(
                    f"{main_stem}_vs_{opp_stem}_mirror_CRN{sfx}",
                    lambda s=stoch: eval_paired_crn(m_main, m_w2, deck_names, pairs_per_deck=args.mirror_pairs, seed_base=41000 + s_off, choose_turn_order=(not args.no_choose_turn_order), stochastic=s, mirror=True, seed_stride=s_stride),
                )
        del m_w2

    w1_p = res_p(args.wave1_ckpt) if (not args.mirror_only and args.pairs_sec > 0 and args.wave1_ckpt.strip()) else None
    if w1_p is not None and w1_p.exists():
        w1_meta = opp_meta_default if opp_meta_default is not None else _load_meta_for_ckpt(w1_p, "", meta)
        m_w1 = LoadedS2Model("s2", w1_p, priors=priors, meta=w1_meta, deck_hint=deck_names[0])
        opp_stem = w1_p.stem
        for dm in modes:
            stoch = (dm == "sample")
            sfx = "" if dm == "argmax" else "_sample"
            run_log(f"{main_stem}_vs_{opp_stem}_cross_CRN{sfx}", lambda s=stoch: eval_paired_crn(m_main, m_w1, deck_names, pairs_per_deck=args.pairs_sec, seed_base=24000 + s_off, stochastic=s, mirror=False, seed_stride=s_stride))
        del m_w1

    exp3_p = res_p(args.exp3_ckpt) if (not args.mirror_only and args.pairs_sec > 0 and args.exp3_ckpt.strip()) else None
    if exp3_p is not None and exp3_p.exists():
        exp3_meta = opp_meta_default if opp_meta_default is not None else _load_meta_for_ckpt(exp3_p, "", meta)
        m_exp3 = LoadedS2Model("s2", exp3_p, priors=priors, meta=exp3_meta, deck_hint=deck_names[0])
        opp_stem = exp3_p.stem
        for dm in modes:
            stoch = (dm == "sample")
            sfx = "" if dm == "argmax" else "_sample"
            run_log(f"{main_stem}_vs_{opp_stem}_cross_CRN{sfx}", lambda s=stoch: eval_paired_crn(m_main, m_exp3, deck_names, pairs_per_deck=args.pairs_sec, seed_base=27000 + s_off, stochastic=s, mirror=False, seed_stride=s_stride))
        del m_exp3

    if args.include_legacy:
        leg_p = res_p(args.legacy_ckpt)
        if leg_p.exists():
            m_leg = LoadedS2Model("legacy", leg_p, priors=None, meta=None, deck_hint=deck_names[0])
            r_leg = eval_paired_crn(m_main, m_leg, deck_names, pairs_per_deck=args.pairs_sec, seed_base=31000 + s_off, choose_turn_order=False, stochastic=False, seed_stride=s_stride)
            r_leg["cross_domain_legacy"] = True
            r_leg["caveat"] = "Legacy 0546_22750M treats 2026 cards (cid>=1000) as OOB/unknown tokens with choose_turn_order=False; not valid for generational skill comparison."
            results["cross_domain_matchups"][f"{main_stem}_vs_0546_Legacy_CRN"] = r_leg
            print(f"[S2-EVAL:CROSS-DOMAIN] vs 0546_Legacy_CRN: WR={r_leg['win_rate']*100:.2f}% (OOB cross-domain reference only)", flush=True)
            del m_leg

    if not args.skip_diag and args.diag_episodes > 0:
        print("\n=== Running Held-Out S2 Belief, Deck-Conditioned AUROC & PTIE Calibration Diagnostics ===", flush=True)
        # Lock cross-wave diagnostic seed to a constant (90000) so wave-over-wave AUROC/BSS/ECE are strictly apples-to-apples!
        results["diagnostics"] = eval_s2_diagnostics(
            m_main, repo, deck_names=deck_names, num_episodes=args.diag_episodes, seed_base=90000,
            diag_mode=args.diag_mode, compare_critic_reset=args.compare_critic_reset,
            toggle_domain_rand=args.toggle_domain_rand,
        )
        print(json.dumps(results["diagnostics"], indent=2), flush=True)

    out_p = res_p(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved S2-M1 evaluation results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

