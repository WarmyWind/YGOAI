#!/usr/bin/env python3
"""Offline Read-Only P5 v2 Contingent Full-T1 Synthesizer & Ceiling Probe.

Strictly offline and read-only (ZERO changes to cleanba_p3_league.py, ZERO C++ ABI changes).
Implements Codex Long-Chain Combo Blueprint v2:
  1. Zero hand-crafted combo recipes: explores full T1 (up to 80 steps) via policy prior +
     semantic step equivalence + board_cycle_key (NO raw_prefix) cycle pruning & novelty.
  2. Multi-niche elite pool per locked-seed Go-1st hand (up to 8 distinct elites + W15 argmax):
     - Top-3 solitary-ceiling (frozen W15 Critic V_raw at T1 End Phase)
     - Top-2 low-summon early-disruption (<= 4 summons: Nibiru/Maxx C safe niche)
     - Top-2 distinct first-semantic-action openings (Ash/Imperm-bait niche)
     - Top-1 max resource-diversity endboard
     - Plus W15 pure argmax baseline (candidate #0) for exact CRN paired Delta-J.
  3. Real 20-deck pool sampling (0.5 * Nash_W15 + 0.5 * Uniform) from real .ydk files +
     20% stratified handtrap-bearing opening hands with exact hypergeometric IS weights.
  4. Pain-point HT stress: frozen privileged W15 Critic ranks legal T1 HT windows by
     Delta_i = max(0, V(pass) - V(HT)) and fires single-point HT at Top-1 painful window
     (logging Top-3 mean cut-loss); Maxx "C"/Fuwalos uses exact stop-vs-continue max(W_stop, W_cont).
  5. >= 16 CRN paired full T2+ rollouts per candidate with batched GPU Actor inference across
     multiple concurrent hands, computing coherent CVaR-25 utility J(tau), paired bootstrap 95% CI,
     and lightweight (<50 MB) first-divergence provenance archive for winning hands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "microsoft" in platform.release().lower():
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false",
    )

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO / "ygoenv"), str(REPO), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from s2_eval import LoadedS2Model  # noqa: E402
from ygoai.rl.jax.hl_gauss import HLGaussTransform  # noqa: E402
from ygoai.utils import init_ygopro, load_card_priors  # noqa: E402
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession  # noqa: E402
import ygoenv.ygopro as yg  # noqa: E402

OBS_KEYS = ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")

TARGET_6_DECKS = ["Lunalight", "Yummy", "Unchained", "Dracotail", "Branded", "Maliss"]

# Exact Wave 15 20x20 Meta Nash support (docs/STATE.md & results/nash_w15_20x20.json)
NASH_W15_WEIGHTS: Dict[str, float] = {
    "ChaosRitual": 0.500,
    "DarkMagicianChaosRitual": 0.375,
    "Blitzclique": 0.125,
}

# Real MD 2026 handtraps split into draw-based vs single-point interruption
DRAW_HANDTRAPS: Set[int] = {
    23434538,  # Maxx "C"
    42141493,  # Mulcharmy Fuwalos
}
POINT_HANDTRAPS: Set[int] = {
    14558127,  # Ash Blossom
    97268402,  # Effect Veiler
    59438930,  # Ghost Ogre
    73642296,  # Ghost Belle
    94145021,  # Droll & Lock Bird
    27204311,  # Nibiru
    10045474,  # Infinite Impermanence
    40366667,  # Dominus Impulse
    6325660,   # Dominus Spark
    24508238,  # D.D. Crow
    38814750,  # PSY-Framegear Gamma
}
ALL_HANDTRAPS: Set[int] = DRAW_HANDTRAPS | POINT_HANDTRAPS


def parse_ydk(path: Path) -> Tuple[List[int], List[int]]:
    main_c: List[int] = []
    extra_c: List[int] = []
    sec = None
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#main"):
            sec = "main"
        elif s.startswith("#extra"):
            sec = "extra"
        elif s.startswith("!side"):
            sec = "side"
        elif s.isdigit():
            c = int(s)
            if sec == "main":
                main_c.append(c)
            elif sec == "extra":
                extra_c.append(c)
    return main_c, extra_c


def load_deck_pool(deck_dir: Path) -> Dict[str, Dict[str, Any]]:
    pool: Dict[str, Dict[str, Any]] = {}
    ydks = sorted(deck_dir.glob("*.ydk"))
    n_decks = len(ydks)
    assert n_decks == 20, f"Expected 20 canonical decks in {deck_dir}, got {n_decks}"
    for p in ydks:
        name = p.stem
        mc, ec = parse_ydk(p)
        n_m = len(mc)
        k_ht = sum(1 for c in mc if c in ALL_HANDTRAPS)
        k_draw = sum(1 for c in mc if c in DRAW_HANDTRAPS)
        k_pt = sum(1 for c in mc if c in POINT_HANDTRAPS)
        # Exact hypergeometric probability of opening >= 1 real handtrap in 5 cards
        if n_m >= 5 and (n_m - k_ht) >= 5:
            p_ht = 1.0 - (math.comb(n_m - k_ht, 5) / math.comb(n_m, 5))
        else:
            p_ht = 1.0 if k_ht > 0 else 0.0
        w_pool = 0.5 * NASH_W15_WEIGHTS.get(name, 0.0) + 0.5 * (1.0 / n_decks)
        pool[name] = {
            "name": name,
            "main": mc,
            "extra": ec,
            "n_main": n_m,
            "k_ht": k_ht,
            "k_draw": k_draw,
            "k_pt": k_pt,
            "p_ht": p_ht,
            "w_pool": w_pool,
        }
    tot_w = sum(d["w_pool"] for d in pool.values())
    for d in pool.values():
        d["w_pool"] /= tot_w
    return pool


def sample_crn_scenarios(
    pool: Dict[str, Dict[str, Any]],
    k_eval: int,
    seed: int,
    strat_ht_count: int = 3,
) -> List[Dict[str, Any]]:
    """Sample k_eval real CRN opponent scenarios from 0.5*Nash + 0.5*Uniform + stratified HT with exact IS weights."""
    rng = np.random.default_rng(seed)
    names = sorted(pool.keys())
    probs = np.array([pool[n]["w_pool"] for n in names], dtype=np.float64)
    probs /= probs.sum()

    # Exact HT-conditioned deck distribution for stratified oversampling
    ht_probs = np.array([pool[n]["w_pool"] * pool[n]["p_ht"] for n in names], dtype=np.float64)
    p_ht_pool = float(ht_probs.sum())
    if p_ht_pool > 1e-9:
        ht_deck_probs = ht_probs / p_ht_pool
    else:
        ht_deck_probs = probs.copy()

    n_uncond = max(1, k_eval - strat_ht_count)
    q_strat = float(k_eval - n_uncond) / float(k_eval)
    q_uncond = float(n_uncond) / float(k_eval)

    # Exact IS weights under mixture q(x) = q_uncond * p(x) + q_strat * p(x | HT)
    # If x has HT:     p(x)/q(x) = 1 / (q_uncond + q_strat / p_ht_pool)
    # If x has no HT:  p(x)/q(x) = 1 / q_uncond
    w_if_ht = 1.0 / max(q_uncond + (q_strat / max(p_ht_pool, 1e-9)), 1e-9)
    w_if_no_ht = 1.0 / max(q_uncond, 1e-9)

    scenarios: List[Dict[str, Any]] = []
    for j in range(k_eval):
        is_strat_slot = (j >= n_uncond)
        if is_strat_slot:
            dname = str(rng.choice(names, p=ht_deck_probs))
        else:
            dname = str(rng.choice(names, p=probs))
        mc = list(pool[dname]["main"])
        # Draw real 5-card hand; if stratified slot, rejection-sample until >=1 HT (always succeeds quickly)
        for _attempt in range(64):
            perm = rng.permutation(len(mc))
            hand = [mc[int(i)] for i in perm[:5]]
            rem = [mc[int(i)] for i in perm[5:]]
            has_ht = any(c in ALL_HANDTRAPS for c in hand)
            if (not is_strat_slot) or has_ht or pool[dname]["k_ht"] == 0:
                break
        has_draw_ht = any(c in DRAW_HANDTRAPS for c in hand)
        has_point_ht = any(c in POINT_HANDTRAPS for c in hand)
        raw_w = w_if_ht if (has_draw_ht or has_point_ht) else w_if_no_ht
        scenarios.append({
            "idx": j,
            "opp_deck": dname,
            "opp_hand": hand,
            "opp_deck_rem": rem,
            "rng_seed": int(rng.integers(1, 2**31 - 1)),
            "has_draw_ht": has_draw_ht,
            "has_point_ht": has_point_ht,
            "has_ht": (has_draw_ht or has_point_ht),
            "is_strat_slot": is_strat_slot,
            "is_weight": raw_w,
        })
    w_sum = sum(s["is_weight"] for s in scenarios)
    for s in scenarios:
        s["is_weight"] /= max(w_sum, 1e-12)
    return scenarios


def slice_obs_row(obs_batch: Dict[str, np.ndarray], row: int) -> Dict[str, np.ndarray]:
    return {k: obs_batch[k][row] for k in OBS_KEYS}


def stack_obs_rows(rows: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.stack([r[k] for r in rows], axis=0) for k in OBS_KEYS}


def board_cycle_key(obs_row: Dict[str, np.ndarray], nopt: int) -> str:
    """Canonical board + legal-action state digest (strictly excludes raw_prefix!).

    Detects intra-path Yummy empty spinning & permutation loops while preserving
    differences in cards, positions, card_ext (HOPT/negated/counts), dyn, global, and legal actions.
    """
    h = hashlib.blake2b(digest_size=16)
    cards = obs_row["cards_"]
    cext = obs_row["card_ext_"]
    mask = obs_row["mask_"]
    # Keep ONLY own cards (ctrl==0) or public opponent cards (mask!=0 or non-hidden) so cycle key is leak-free
    # Columns: [0:2]=id, [2]=loc, [3]=seq, [4]=ctrl, [5]=pos, [6]=ovl...
    valid_rows = []
    for i in range(cards.shape[0]):
        c_id = (int(cards[i, 0]) << 8) | int(cards[i, 1])
        loc = int(cards[i, 2])
        ctrl = int(cards[i, 4])
        if c_id == 0 and loc == 0:
            continue
        if ctrl == 1 and int(mask[i, 0]) == 0 and loc in (1, 2, 6):
            continue
        # Canonicalize out arbitrary hand/GY seq ordering while keeping zone/pos/ctrl/ext
        pos = int(cards[i, 5])
        seq_keep = int(cards[i, 3]) if loc in (3, 4) else 0
        valid_rows.append((ctrl, loc, seq_keep, c_id, pos, cards[i, 6:].tobytes(), cext[i].tobytes()))
    valid_rows.sort()
    for vr in valid_rows:
        h.update(f"{vr[0]}:{vr[1]}:{vr[2]}:{vr[3]}:{vr[4]}|".encode("ascii"))
        h.update(vr[5])
        h.update(vr[6])
    h.update(b"G:")
    h.update(obs_row["global_"].tobytes())
    h.update(b"D:")
    h.update(obs_row["dyn_"].tobytes())
    # Exact legal action fingerprint
    acts = obs_row["actions_"][: max(1, int(nopt))]
    act_fp = sorted(
        (
            int(acts[i, 3]),  # msg_id
            int(acts[i, 4]),  # verb
            (int(acts[i, 1]) << 8) | int(acts[i, 2]),  # card_id
            int(acts[i, 6]),  # phase
            int(acts[i, 10]),  # place
        )
        for i in range(acts.shape[0])
    )
    h.update(str(act_fp).encode("ascii"))
    return h.hexdigest()


def board_resource_signature(obs_row: Dict[str, np.ndarray]) -> Tuple[int, int, int, int, int]:
    """Return (own_monsters, own_ed_monsters, own_st, own_hand, my_turn_summons) for niche selection."""
    cards = obs_row["cards_"]
    n_mon = n_ed = n_st = n_hand = 0
    for i in range(cards.shape[0]):
        c_id = (int(cards[i, 0]) << 8) | int(cards[i, 1])
        loc = int(cards[i, 2])
        ctrl = int(cards[i, 4])
        if ctrl != 0 or (c_id == 0 and loc == 0):
            continue
        if loc == 2:
            n_hand += 1
        elif loc == 3:
            n_mon += 1
            # Extra deck monster types (Fusion/Synchro/Xyz/Link) indicated in card type bits or seq/pos;
            # approximate non-trivial board body count cleanly via cards[i, 6:] / dyn_[9] (sp summons)
        elif loc == 4:
            n_st += 1
    dyn = obs_row["dyn_"]
    my_summons = int(dyn[8]) if dyn.shape[0] > 8 else 0
    n_ed = int(dyn[9]) if dyn.shape[0] > 9 else 0
    return (n_mon, n_ed, n_st, n_hand, my_summons)


def find_cancel_or_end_action(obs_row: Dict[str, np.ndarray], nopt: int) -> int:
    """For Maxx 'C' / Fuwalos stop-branch: cancel optional chains, prefer Set S/T or End Phase in MP1."""
    acts = obs_row["actions_"][: max(1, int(nopt))]
    msgs = acts[:, 3]
    verbs = acts[:, 4]
    phases = acts[:, 6]
    # Cancel / decline optional prompt (verb==9)
    cancels = np.nonzero(verbs == 9)[0]
    if len(cancels) > 0:
        return int(cancels[0])
    # End phase (phase==3) in IDLECMD (msg==1)
    ends = np.nonzero((msgs == 1) & (phases == 3))[0]
    if len(ends) > 0:
        return int(ends[0])
    # Set S/T (verb==1) only if no direct End Phase? Prefer End Phase first above!
    return 0


def find_first_non_cancel_action(obs_row: Dict[str, np.ndarray], nopt: int) -> Optional[int]:
    """Return index of first non-cancel action (e.g. firing a handtrap on opponent turn)."""
    acts = obs_row["actions_"][: max(1, int(nopt))]
    verbs = acts[:, 4]
    non_c = np.nonzero(verbs != 9)[0]
    if len(non_c) > 0:
        return int(non_c[0])
    return None


def find_pass_action(obs_row: Dict[str, np.ndarray], nopt: int) -> int:
    acts = obs_row["actions_"][: max(1, int(nopt))]
    cancels = np.nonzero(acts[:, 4] == 9)[0]
    if len(cancels) > 0:
        return int(cancels[0])
    return int(max(0, nopt - 1))


def is_t1_complete(obs_row: Dict[str, np.ndarray], done: bool, tp: int) -> bool:
    if done:
        return True
    turn = int(obs_row["global_"][4])
    if turn >= 2:
        return True
    # Also check global_[7] (is_my_turn): if turn==1 and phase==End(9) or tp switches to opponent after MP1
    return False


class BatchedW15Evaluator:
    """Batched GPU Actor (PTIE masked) + Privileged Critic (V_raw) inference with fixed-bucket JIT shapes."""

    def __init__(self, ckpt_path: Path, prior_path: Path, code_list: Path):
        meta_path = ckpt_path.with_name(f"{ckpt_path.stem}_meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        priors = load_card_priors(str(prior_path), str(code_list))
        self.model = LoadedS2Model("s2", ckpt_path, priors=priors, meta=meta, deck_hint="Maliss")
        self.hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51, sigma_ratio=0.75)
        self.rnn_dim = int(self.model.model_args.rnn_channels)
        self.buckets = (8, 32, 64, 128, 256, 512, 1024)

        # Single compiled Actor step (uses agent_masked_train -> info_mask=True -> 100% PTIE leak-free on oppo_info=True!)
        @jax.jit
        def _actor_step(obs_b, rs_b):
            rets = self.model.agent_masked_train.apply(
                self.model.actor_vars,
                obs_b,
                rs_b,
                None,
                train=False,
                return_belief=False,
                return_obs_value=True,
                return_raw_value=True,
            )
            new_rs = rets[0]
            logits = rets[1].astype(jnp.float32)
            raw_v = self.hl.logits_to_value(rets[4]) if (len(rets) >= 5 and rets[4] is not None) else self.hl.logits_to_value(rets[3])
            return new_rs, logits, raw_v

        @jax.jit
        def _critic_val(obs_b):
            B = obs_b["global_"].shape[0]
            rs_c = self.model.critic_agent.init_rnn_state(B)
            oc = jnp.zeros((B, 8), jnp.float32) if self.model.model_args.use_critic_opp_cond else None
            rets = self.model.critic_agent.apply(
                self.model.critic_vars,
                obs_b,
                rs_c,
                None,
                train=False,
                return_raw_value=True,
                opp_cond=oc,
            )
            raw_v = self.hl.logits_to_value(rets[2]) if (len(rets) >= 3 and rets[2] is not None) else self.hl.logits_to_value(rets[1])
            return raw_v

        self._actor_step_jit = _actor_step
        self._critic_val_jit = _critic_val

    def warmup_buckets(self, sample_obs_row: Dict[str, np.ndarray]) -> float:
        """Pre-compile XLA buckets before timing starts so PhaseProfiler reflects true steady-state %."""
        tw0 = time.perf_counter()
        rs0 = self.zero_rstate()
        for b in self.buckets:
            obs_l = [sample_obs_row] * b
            rs_l = [rs0] * b
            self.actor_forward_batch(obs_l, rs_l)
            if b <= 256:
                self.critic_value_batch(obs_l)
        return time.perf_counter() - tw0

    def zero_rstate(self) -> np.ndarray:
        return np.zeros((self.rnn_dim,), dtype=np.float32)

    def _pick_bucket(self, n: int) -> int:
        for b in self.buckets:
            if n <= b:
                return b
        return self.buckets[-1]

    def actor_forward_batch(
        self,
        obs_rows: List[Dict[str, np.ndarray]],
        rstates: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """Run PTIE-masked Actor on arbitrary list length via padded power-of-2 buckets (avoids XLA recompilation)."""
        n = len(obs_rows)
        if n == 0:
            return [], np.zeros((0, 96), np.float32), np.zeros((0,), np.float32)
        out_rs: List[np.ndarray] = []
        out_lg = []
        out_v = []
        max_b = self.buckets[-1]
        for s in range(0, n, max_b):
            chunk_obs = obs_rows[s : s + max_b]
            chunk_rs = rstates[s : s + max_b]
            m = len(chunk_obs)
            b = self._pick_bucket(m)
            pad = b - m
            if pad > 0:
                chunk_obs = chunk_obs + [chunk_obs[-1]] * pad
                chunk_rs = chunk_rs + [chunk_rs[-1]] * pad
            ob_np = stack_obs_rows(chunk_obs)
            rs_np = np.stack(chunk_rs, axis=0)
            rs_in = jnp.asarray(rs_np, dtype=jnp.bfloat16)
            nrs, lg, rv = self._actor_step_jit(
                {k: jnp.asarray(v) for k, v in ob_np.items()},
                rs_in,
            )
            nrs_np = np.asarray(nrs, dtype=np.float32)[:m]
            lg_np = np.asarray(lg, dtype=np.float32)[:m]
            rv_np = np.asarray(rv, dtype=np.float32)[:m]
            out_rs.extend([nrs_np[i] for i in range(m)])
            out_lg.append(lg_np)
            out_v.append(rv_np)
        return out_rs, np.concatenate(out_lg, axis=0), np.concatenate(out_v, axis=0)

    def critic_value_batch(self, obs_rows: List[Dict[str, np.ndarray]]) -> np.ndarray:
        """Run privileged W15 Critic V_raw on branch observations (oppo_info=True) using fixed buckets."""
        n = len(obs_rows)
        if n == 0:
            return np.zeros((0,), np.float32)
        out_v = []
        max_b = self.buckets[-1]
        for s in range(0, n, max_b):
            chunk = obs_rows[s : s + max_b]
            m = len(chunk)
            b = self._pick_bucket(m)
            if b > m:
                chunk = chunk + [chunk[-1]] * (b - m)
            ob_np = stack_obs_rows(chunk)
            rv = self._critic_val_jit({k: jnp.asarray(v) for k, v in ob_np.items()})
            out_v.append(np.asarray(rv, dtype=np.float32)[:m])
        return np.concatenate(out_v, axis=0)


class PhaseProfiler:
    """Fine-grained wall-clock breakdown separating T1 synthesis vs T2+ CRN evaluation."""

    def __init__(self) -> None:
        self.phases: Dict[str, Dict[str, float]] = {
            "t1_synth": self._empty(),
            "t2_eval": self._empty(),
            "t2_confirm": self._empty(),
        }

    @staticmethod
    def _empty() -> Dict[str, float]:
        return {
            "wall_s": 0.0,
            "t_spawn_replay_s": 0.0,
            "t_clone_s": 0.0,
            "t_step_s": 0.0,
            "t_gpu_infer_s": 0.0,
            "n_spawns": 0.0,
            "n_clones": 0.0,
            "n_steps": 0.0,
            "n_gpu_calls": 0.0,
            "n_gpu_states": 0.0,
        }

    def add(self, phase: str, key: str, dt: float, count_key: Optional[str] = None, count: int = 0) -> None:
        p = self.phases[phase]
        p[key] += float(dt)
        if count_key is not None:
            p[count_key] += float(count)

    def _summarize_bucket(self, b: Dict[str, float]) -> Dict[str, Any]:
        wall = max(float(b["wall_s"]), 1e-9)
        t_sp = float(b["t_spawn_replay_s"])
        t_cl = float(b["t_clone_s"])
        t_st = float(b["t_step_s"])
        t_gp = float(b["t_gpu_infer_s"])
        t_py = max(0.0, wall - (t_sp + t_cl + t_st + t_gp))
        return {
            "wall_s": round(wall, 2),
            "t_spawn_replay_s": round(t_sp, 2),
            "t_clone_s": round(t_cl, 2),
            "t_step_s": round(t_st, 2),
            "t_gpu_infer_s": round(t_gp, 2),
            "t_py_overhead_s": round(t_py, 2),
            "pct": {
                "spawn_replay": round(100.0 * t_sp / wall, 2),
                "clone": round(100.0 * t_cl / wall, 2),
                "replay_plus_clone": round(100.0 * (t_sp + t_cl) / wall, 2),
                "step": round(100.0 * t_st / wall, 2),
                "gpu_infer": round(100.0 * t_gp / wall, 2),
                "py_overhead": round(100.0 * t_py / wall, 2),
            },
            "counts": {
                "spawns": int(b["n_spawns"]),
                "clones": int(b["n_clones"]),
                "steps": int(b["n_steps"]),
                "gpu_calls": int(b["n_gpu_calls"]),
                "gpu_states": int(b["n_gpu_states"]),
            },
        }

    def report(self) -> Dict[str, Any]:
        tot = self._empty()
        for p in self.phases.values():
            for k in tot:
                tot[k] += p[k]
        return {
            "t1_synth": self._summarize_bucket(self.phases["t1_synth"]),
            "t2_eval": self._summarize_bucket(self.phases["t2_eval"]),
            "t2_confirm": self._summarize_bucket(self.phases["t2_confirm"]),
            "total": self._summarize_bucket(tot),
        }


def reset_to_p0_mp1(sess: YGOSearchSession, my_deck: str, opp_deck: str, hand_seed: int) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Reset locked-seed Go-1st game and silently pass any accidental opp Draw/Standby prompt so tp==0 MP1."""
    obs, info = sess.reset(my_deck, opp_deck, fixed_seed=hand_seed)
    guard = 0
    while int(info["to_play"]) == 1 and guard < 16:
        p_act = find_pass_action(obs, int(info["num_options"]))
        obs, _, done, info = sess.step(p_act)
        guard += 1
        if done:
            break
    return obs, info


def synthesize_t1_elites_batch(
    ev: BatchedW15Evaluator,
    deck_pool: Dict[str, Dict[str, Any]],
    hand_specs: List[Tuple[str, int]],
    beam_width: int = 36,
    max_t1_steps: int = 80,
    num_threads: int = 12,
    prof: Optional[PhaseProfiler] = None,
) -> List[Dict[str, Any]]:
    """Engine A: Zero-recipe multi-niche full-T1 synthesizer across a batch of concurrent hands.

    Runs pure W15 argmax baseline PLUS multi-niche beam exploration to Turn-1 End Phase,
    with exact board_cycle_key cycle pruning (no raw_prefix) and semantic-step equivalence guard.
    """
    _t_phase0 = time.perf_counter()
    n_h = len(hand_specs)
    # Use a deterministic no-HT dummy hand from ChaosRitual during T1 exploration so solitary T1 lines complete cleanly
    cr_main = deck_pool["ChaosRitual"]["main"]
    no_ht_cards = [c for c in cr_main if c not in ALL_HANDTRAPS]
    dummy_opp_hand = (no_ht_cards[:5] if len(no_ht_cards) >= 5 else cr_main[:5])
    dummy_opp_rem = [c for c in cr_main]
    for c in dummy_opp_hand:
        if c in dummy_opp_rem:
            dummy_opp_rem.remove(c)

    sessions = [
        YGOSearchSession(
            d, "ChaosRitual", max_options=96, max_cards=64, n_history_actions=128,
            choose_turn_order=False, public_event_history=True, deck_order_critic=True,
            num_threads=max(2, num_threads // max(1, min(n_h, 4))),
        )
        for d, _ in hand_specs
    ]

    # Track per-hand search state
    # Each active branch stores: bidx, obs, nopt, tp, done, rstate, actions(List[int]),
    #   visited_keys(Set[str]), first_sem_act(Optional[Tuple]), is_baseline(bool), cum_logp(float), nov_score(float)
    active_per_hand: List[List[Dict[str, Any]]] = [[] for _ in range(n_h)]
    completed_per_hand: List[List[Dict[str, Any]]] = [[] for _ in range(n_h)]
    baseline_per_hand: List[Optional[Dict[str, Any]]] = [None for _ in range(n_h)]
    seen_global_keys: List[Dict[str, int]] = [defaultdict(int) for _ in range(n_h)]

    for hi, (dname, hseed) in enumerate(hand_specs):
        _ts = time.perf_counter()
        reset_to_p0_mp1(sessions[hi], dname, "ChaosRitual", hseed)
        # Spawn 2 identical root branches: branch 0 = pure W15 argmax baseline, branch 1 = beam exploration root
        b = sessions[hi].spawn_determinized_branches(
            0,
            [dummy_opp_hand, dummy_opp_hand],
            [[], []],
            [dummy_opp_rem, dummy_opp_rem],
            [hseed ^ 0x5A5A5A, hseed ^ 0x5A5A5A],
            [-1, -1],
        )
        if prof is not None:
            prof.add("t1_synth", "t_spawn_replay_s", time.perf_counter() - _ts, "n_spawns", 2)
        for bi in (0, 1):
            ob = slice_obs_row(b["obs"], bi)
            no = int(b["num_options"][bi])
            tp = int(b["to_plays"][bi])
            dn = bool(b["dones"][bi])
            ck = board_cycle_key(ob, no)
            active_per_hand[hi].append({
                "bidx": bi,
                "obs": ob,
                "nopt": no,
                "tp": tp,
                "done": dn,
                "rstate": ev.zero_rstate(),
                "actions": [],
                "visited": {ck},
                "first_sem": None,
                "is_baseline": (bi == 0),
                "score": 0.0,
                "nov": 0.0,
            })

    # Step up to max_t1_steps in lockstep across all concurrent hands (single batched GPU forward per step!)
    for step_i in range(max_t1_steps):
        # First collect all branches needing GPU policy inference (tp == 0 and nopt > 1)
        gpu_refs: List[Tuple[int, int]] = []
        gpu_obs: List[Dict[str, np.ndarray]] = []
        gpu_rs: List[np.ndarray] = []
        for hi in range(n_h):
            for bi_pos, br in enumerate(active_per_hand[hi]):
                if br["tp"] == 0 and br["nopt"] > 1 and not br["done"]:
                    gpu_refs.append((hi, bi_pos))
                    gpu_obs.append(br["obs"])
                    gpu_rs.append(br["rstate"])

        if not gpu_refs and all(len(a) == 0 for a in active_per_hand):
            break

        if gpu_refs:
            _tg = time.perf_counter()
            new_rs_list, logits_arr, v_arr = ev.actor_forward_batch(gpu_obs, gpu_rs)
            if prof is not None:
                prof.add("t1_synth", "t_gpu_infer_s", time.perf_counter() - _tg, "n_gpu_calls", 1)
                prof.add("t1_synth", "n_gpu_states", float(len(gpu_obs)))
        else:
            new_rs_list, logits_arr, v_arr = [], np.zeros((0, 96), np.float32), np.zeros((0,), np.float32)

        # Map GPU outputs back to branches
        gpu_map: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, float]] = {}
        for idx, ref in enumerate(gpu_refs):
            gpu_map[ref] = (new_rs_list[idx], logits_arr[idx], float(v_arr[idx]))

        # Advance each hand's active branches (step in place for 1st action, clone_branches for extra branching!)
        for hi in range(n_h):
            act_list = active_per_hand[hi]
            if not act_list:
                continue
            sess = sessions[hi]

            # Count current non-baseline branches to decide whether we have branching headroom
            n_beam_cur = sum(1 for br in act_list if not br["is_baseline"])
            headroom = max(0, beam_width - n_beam_cur)

            clone_srcs: List[int] = []
            clone_acts: List[int] = []
            clone_meta: List[Dict[str, Any]] = []

            step_idxs: List[int] = []
            step_acts: List[int] = []
            step_meta: List[Dict[str, Any]] = []

            for bi_pos, br in enumerate(act_list):
                if br["done"]:
                    continue
                if br["tp"] == 1:
                    # Opponent passes during solitary T1 exploration
                    pa = find_pass_action(br["obs"], br["nopt"])
                    step_idxs.append(br["bidx"])
                    step_acts.append(pa)
                    br["actions"].append(pa)
                    step_meta.append(br)
                    continue
                if br["nopt"] <= 1:
                    # Forced single-option move (exact semantic collapse!)
                    step_idxs.append(br["bidx"])
                    step_acts.append(0)
                    br["actions"].append(0)
                    step_meta.append(br)
                    continue

                nrs, lg, rv = gpu_map[(hi, bi_pos)]
                br["rstate"] = nrs
                no = br["nopt"]
                lg_valid = lg[:no].copy()
                # Softmax probs over legal actions
                lg_shift = lg_valid - float(np.max(lg_valid))
                probs = np.exp(lg_shift)
                probs /= max(float(np.sum(probs)), 1e-12)
                ord_a = np.argsort(-lg_valid)
                a0 = int(ord_a[0])

                msg_id = int(br["obs"]["actions_"][0, 3])
                if br["is_baseline"]:
                    # Pure W15 argmax baseline: never branches!
                    if br["first_sem"] is None and msg_id not in (11, 12):
                        c_id = (int(br["obs"]["actions_"][a0, 1]) << 8) | int(br["obs"]["actions_"][a0, 2])
                        br["first_sem"] = (int(br["obs"]["actions_"][a0, 4]), c_id)
                    step_idxs.append(br["bidx"])
                    step_acts.append(a0)
                    br["actions"].append(a0)
                    br["score"] = rv
                    step_meta.append(br)
                    continue

                # Exploration branch: decide whether to fork at semantic branch points
                # Collapse PLACE(11)/POSITION(12) (exact semantic step guard)
                is_trivial_sub = (msg_id in (11, 12))
                # Tempered softmax (T=2.5) prevents sharp W15 (ent=0.25) from choking alternative combo starters
                lg_temp = (lg_valid - float(np.max(lg_valid))) / 2.5
                probs_t = np.exp(lg_temp)
                probs_t /= max(float(np.sum(probs_t)), 1e-12)
                cands = [a0]
                if (not is_trivial_sub) and headroom > 0 and no >= 2:
                    # Fork top-2/3 legal moves aggressively in T1 so beam actually uncovers low-prior combo lines!
                    max_extra = 2 if step_i < 45 else 1
                    seen_cids = {(int(br["obs"]["actions_"][a0, 1]) << 8) | int(br["obs"]["actions_"][a0, 2])}
                    for rk in range(1, min(no, 8)):
                        ak = int(ord_a[rk])
                        if len(cands) - 1 >= min(max_extra, headroom):
                            break
                        cid_k = (int(br["obs"]["actions_"][ak, 1]) << 8) | int(br["obs"]["actions_"][ak, 2])
                        # Always take rank 1 if headroom allows; take rank 2..7 if competitive under T=2.5 or distinct card early in T1
                        if rk == 1 or probs_t[ak] >= 0.04 or (step_i < 20 and cid_k not in seen_cids and rk <= 4):
                            cands.append(ak)
                            seen_cids.add(cid_k)
                    # Early-to-mid T1: also ensure we try an End-Phase low-summon pass if legal & 1..4 summons
                    if step_i >= 4 and step_i <= 40 and len(cands) - 1 < headroom:
                        acts_m = br["obs"]["actions_"][:no]
                        ends = np.nonzero((acts_m[:, 3] == 1) & (acts_m[:, 6] == 3))[0]
                        if len(ends) > 0:
                            ae = int(ends[0])
                            _, _, _, _, my_sum = board_resource_signature(br["obs"])
                            if ae not in cands and 1 <= my_sum <= 4:
                                cands.append(ae)

                # Record extra clones BEFORE stepping source branch in place (E-02 C++ rule!)
                for ak in cands[1:]:
                    if headroom <= 0:
                        break
                    headroom -= 1
                    clone_srcs.append(br["bidx"])
                    clone_acts.append(ak)
                    fsem = br["first_sem"]
                    if fsem is None and not is_trivial_sub:
                        c_id = (int(br["obs"]["actions_"][ak, 1]) << 8) | int(br["obs"]["actions_"][ak, 2])
                        fsem = (int(br["obs"]["actions_"][ak, 4]), c_id)
                    clone_meta.append({
                        "rstate": br["rstate"].copy(),
                        "actions": list(br["actions"]) + [ak],
                        "visited": set(br["visited"]),
                        "first_sem": fsem,
                        "is_baseline": False,
                        "score": rv + 0.05 * math.log(max(float(probs[ak]), 1e-6)),
                        "nov": br["nov"],
                    })

                if br["first_sem"] is None and not is_trivial_sub:
                    c_id = (int(br["obs"]["actions_"][a0, 1]) << 8) | int(br["obs"]["actions_"][a0, 2])
                    br["first_sem"] = (int(br["obs"]["actions_"][a0, 4]), c_id)
                step_idxs.append(br["bidx"])
                step_acts.append(a0)
                br["actions"].append(a0)
                br["score"] = rv
                step_meta.append(br)

            # CRITICAL E-02 INVARIANT: ALWAYS call clone_branches BEFORE step_branches_subset!
            new_active: List[Dict[str, Any]] = []
            if clone_srcs:
                _tc = time.perf_counter()
                cl_res = sess.clone_branches(clone_srcs, clone_acts)
                if prof is not None:
                    prof.add("t1_synth", "t_clone_s", time.perf_counter() - _tc, "n_clones", len(clone_srcs))
                cl_bidxs = cl_res["branch_indices"]
                for i_c, cm in enumerate(clone_meta):
                    if not bool(cl_res["ok"][i_c]):
                        continue
                    ob = slice_obs_row(cl_res["obs"], i_c)
                    no = int(cl_res["num_options"][i_c])
                    tp = int(cl_res["to_plays"][i_c])
                    dn = bool(cl_res["dones"][i_c])
                    cm["bidx"] = int(cl_bidxs[i_c])
                    cm["obs"] = ob
                    cm["nopt"] = no
                    cm["tp"] = tp
                    cm["done"] = dn
                    new_active.append(cm)

            if step_idxs:
                _tst = time.perf_counter()
                st_res = sess.step_branches_subset(step_idxs, step_acts)
                if prof is not None:
                    prof.add("t1_synth", "t_step_s", time.perf_counter() - _tst, "n_steps", len(step_idxs))
                for i_s, sm in enumerate(step_meta):
                    if not bool(st_res["ok"][i_s]):
                        continue
                    sm["obs"] = slice_obs_row(st_res["obs"], i_s)
                    sm["nopt"] = int(st_res["num_options"][i_s])
                    sm["tp"] = int(st_res["to_plays"][i_s])
                    sm["done"] = bool(st_res["dones"][i_s])
                    new_active.append(sm)

            # Check T1 completion & board_cycle_key intra-path cycle pruning!
            still_active: List[Dict[str, Any]] = []
            for br in new_active:
                ck = board_cycle_key(br["obs"], br["nopt"])
                if is_t1_complete(br["obs"], br["done"], br["tp"]):
                    br["end_key"] = ck
                    br["res_sig"] = board_resource_signature(br["obs"])
                    if br["is_baseline"]:
                        baseline_per_hand[hi] = br
                    else:
                        completed_per_hand[hi].append(br)
                    continue
                if br["is_baseline"]:
                    still_active.append(br)
                    continue
                # Prune intra-path cycle immediately (kills Yummy empty spinning!)
                if br["tp"] == 0 and br["nopt"] > 1:
                    if ck in br["visited"]:
                        continue
                    br["visited"].add(ck)
                    seen_global_keys[hi][ck] += 1
                    # Novelty bonus ONLY for genuinely new board state (1 / sqrt(visit_cnt))
                    br["nov"] = 1.0 / math.sqrt(float(seen_global_keys[hi][ck]))
                still_active.append(br)

            # Multi-niche beam pruning if still_active exceeds beam_width + 1
            base_brs = [b for b in still_active if b["is_baseline"]]
            exp_brs = [b for b in still_active if not b["is_baseline"]]
            if len(exp_brs) > beam_width:
                # Keep top by (value + 0.15 * novelty), preserving diverse first_sem & low-summon niches
                exp_brs.sort(key=lambda x: -(x["score"] + 0.15 * x["nov"]))
                kept: List[Dict[str, Any]] = []
                used_idx: Set[int] = set()
                # Reserve 1 slot per unique first_sem (up to 8)
                seen_fsem: Set[Any] = set()
                for idx_e, eb in enumerate(exp_brs):
                    if eb["first_sem"] not in seen_fsem and len(seen_fsem) < 8:
                        seen_fsem.add(eb["first_sem"])
                        kept.append(eb)
                        used_idx.add(idx_e)
                # Fill remaining beam slots
                for idx_e, eb in enumerate(exp_brs):
                    if len(kept) >= beam_width:
                        break
                    if idx_e not in used_idx:
                        kept.append(eb)
                        used_idx.add(idx_e)
                exp_brs = kept
            active_per_hand[hi] = base_brs + exp_brs

    # Handle any baseline that didn't finish within max_t1_steps (mark incomplete)
    for hi in range(n_h):
        for br in active_per_hand[hi]:
            if br["is_baseline"] and baseline_per_hand[hi] is None:
                br["end_key"] = board_cycle_key(br["obs"], br["nopt"])
                br["res_sig"] = board_resource_signature(br["obs"])
                baseline_per_hand[hi] = br
        sessions[hi].clear_branches()

    # Batch-evaluate ALL completed distinct T1 endboards with frozen W15 Critic V_raw!
    dedup_per_hand: List[List[Dict[str, Any]]] = []
    critic_obs: List[Dict[str, np.ndarray]] = []
    critic_refs: List[Tuple[int, int]] = []

    for hi in range(n_h):
        by_key: Dict[str, Dict[str, Any]] = {}
        for br in completed_per_hand[hi]:
            ek = br["end_key"]
            if ek not in by_key or len(br["actions"]) < len(by_key[ek]["actions"]):
                by_key[ek] = br
        dlist = list(by_key.values())
        dedup_per_hand.append(dlist)
        for ci, cbr in enumerate(dlist):
            critic_refs.append((hi, ci))
            critic_obs.append(cbr["obs"])

    if critic_obs:
        # Note: at Turn 2 start, obs is from opponent's view (tp==1), so player 0's V = -V_critic(tp==1) or +V_critic(tp==0)!
        _tg = time.perf_counter()
        cv_raw = ev.critic_value_batch(critic_obs)
        if prof is not None:
            prof.add("t1_synth", "t_gpu_infer_s", time.perf_counter() - _tg, "n_gpu_calls", 1)
            prof.add("t1_synth", "n_gpu_states", float(len(critic_obs)))
        for idx, (hi, ci) in enumerate(critic_refs):
            br = dedup_per_hand[hi][ci]
            v_p0 = float(cv_raw[idx]) if br["tp"] == 0 else -float(cv_raw[idx])
            br["critic_v"] = v_p0

    # Select Multi-Niche Elite Pool (up to max_elites distinct elites + baseline #0, preserving ALL 4 niches!)
    results: List[Dict[str, Any]] = []
    max_total_cands = 7  # baseline + 2 solitary + 2 low-summon + 1 alt-starter + 1 resource-div (preserves all 4 niches)
    for hi, (dname, hseed) in enumerate(hand_specs):
        base = baseline_per_hand[hi]
        dlist = dedup_per_hand[hi]
        elites: List[Dict[str, Any]] = []
        used_keys: Set[str] = set()

        if base is not None:
            base["niche"] = "baseline_w15"
            elites.append(base)
            used_keys.add(base["end_key"])

        def _try_add(cand: Dict[str, Any], niche_name: str) -> bool:
            if len(elites) >= max_total_cands:
                return False
            if cand["end_key"] in used_keys:
                return False
            cand["niche"] = niche_name
            elites.append(cand)
            used_keys.add(cand["end_key"])
            return True

        # Niche 1: Top-2 solitary ceiling (highest Critic V_raw)
        by_v = sorted(dlist, key=lambda x: -x.get("critic_v", -2.0))
        added_n1 = 0
        for c in by_v:
            if added_n1 >= 2:
                break
            if _try_add(c, "niche1_solitary_ceiling"):
                added_n1 += 1

        # Niche 2: Top-2 low-summon early-disruption (my_turn_summons <= 4)
        low_sum = [c for c in by_v if c["res_sig"][4] <= 4]
        added_n2 = 0
        for c in low_sum:
            if added_n2 >= 2:
                break
            if _try_add(c, "niche2_low_summon_safe"):
                added_n2 += 1

        # Niche 3: Top-1 distinct first-semantic-action line (Ash/Imperm bait opening)
        used_fsem = {e.get("first_sem") for e in elites}
        for c in by_v:
            if c.get("first_sem") not in used_fsem:
                if _try_add(c, "niche3_alt_starter"):
                    used_fsem.add(c.get("first_sem"))
                    break

        # Niche 4: Top-1 max resource-diversity endboard (L1 distance on res_sig[:4])
        rem_cands = [c for c in by_v if c["end_key"] not in used_keys]
        if rem_cands and len(elites) < max_total_cands:
            def _div_score(c):
                rs = c["res_sig"][:4]
                if not elites:
                    return 0.0
                return min(sum(abs(rs[k] - e["res_sig"][k]) for k in range(4)) for e in elites) + 0.5 * c.get("critic_v", 0.0)
            rem_cands.sort(key=lambda x: -_div_score(x))
            _try_add(rem_cands[0], "niche4_resource_div")

        # Fill up to max_total_cands if needed with next highest V
        for c in by_v:
            if len(elites) >= max_total_cands:
                break
            _try_add(c, "niche_extra_v")

        results.append({
            "deck": dname,
            "hand_seed": hseed,
            "n_completed_raw": len(completed_per_hand[hi]),
            "n_distinct_endboards": len(dlist),
            "elites": elites,
        })
    if prof is not None:
        prof.add("t1_synth", "wall_s", time.perf_counter() - _t_phase0)
    return results


def evaluate_elites_crn_t2plus(
    ev: BatchedW15Evaluator,
    deck_pool: Dict[str, Dict[str, Any]],
    synth_batch: List[Dict[str, Any]],
    k_eval: int = 16,
    strat_ht_count: int = 3,
    max_game_steps: int = 360,
    num_threads: int = 12,
    prof: Optional[PhaseProfiler] = None,
    phase_name: str = "t2_eval",
    scenario_seed_xor: int = 0x13579BDF,
    executor: Optional[ThreadPoolExecutor] = None,
) -> List[Dict[str, Any]]:
    """Evaluate all multi-niche elites across >=16 real 20-deck CRN scenarios with pain-point HT + Maxx C stop-vs-continue."""
    _t_phase0 = time.perf_counter()
    n_h = len(synth_batch)
    hand_scenarios: List[List[Dict[str, Any]]] = []
    for hb in synth_batch:
        sc = sample_crn_scenarios(deck_pool, k_eval=k_eval, seed=hb["hand_seed"] ^ scenario_seed_xor, strat_ht_count=strat_ht_count)
        hand_scenarios.append(sc)

    # Build job specs and spawn in parallel across ThreadPoolExecutor (GIL-released C++ reset + spawn!)
    job_specs: List[Tuple[int, Dict[str, Any], str, List[Dict[str, Any]]]] = []
    for hi, hb in enumerate(synth_batch):
        by_opp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sc in hand_scenarios[hi]:
            by_opp[sc["opp_deck"]].append(sc)
        for opp_deck, sc_list in by_opp.items():
            job_specs.append((hi, hb, opp_deck, sc_list))

    sess_thr = 2 if (executor is not None and len(job_specs) >= 4) else max(2, num_threads // 4)

    def _init_job(spec):
        hi, hb, opp_deck, sc_list = spec
        elites = hb["elites"]
        sess = YGOSearchSession(
            hb["deck"], opp_deck, max_options=96, max_cards=64, n_history_actions=128,
            choose_turn_order=False, public_event_history=True, deck_order_critic=True,
            num_threads=sess_thr,
        )
        reset_to_p0_mp1(sess, hb["deck"], opp_deck, hb["hand_seed"])
        opp_h, opp_st, opp_d, seeds, racts = [], [], [], [], []
        branch_recs: List[Dict[str, Any]] = []
        for sc in sc_list:
            for ci, el in enumerate(elites):
                opp_h.append(sc["opp_hand"])
                opp_st.append([])
                opp_d.append(sc["opp_deck_rem"])
                seeds.append(sc["rng_seed"])
                racts.append(-1)
                branch_recs.append({
                    "hi": hi,
                    "ci": ci,
                    "sc_idx": sc["idx"],
                    "sc": sc,
                    "plan": el["actions"],
                    "plan_pos": 0,
                    "mode": "replay_t1",  # replay_t1 | play_free | stop_t1
                    "bidx": len(branch_recs),
                    "rs0": ev.zero_rstate(),
                    "rs1": ev.zero_rstate(),
                    "done": False,
                    "winner": -1,
                    "tp": 0,
                    "nopt": 1,
                    "obs": None,
                    "ht_windows": [],
                    "ht_fired": False,
                    "draw_ht_fired": False,
                    "is_stop_clone": False,
                    "parent_key": (hi, ci, sc["idx"]),
                    "cut_deltas": [],
                })
        res = sess.spawn_determinized_branches(0, opp_h, opp_st, opp_d, seeds, racts)
        for bi, br in enumerate(branch_recs):
            br["obs"] = slice_obs_row(res["obs"], bi)
            br["nopt"] = int(res["num_options"][bi])
            br["tp"] = int(res["to_plays"][bi])
            br["done"] = bool(res["dones"][bi]) or (not bool(res["ok"][bi]))
            br["winner"] = int(res["winners"][bi])
        return {"sess": sess, "branches": branch_recs, "hi": hi}

    _ts = time.perf_counter()
    if executor is not None and len(job_specs) > 1:
        jobs = list(executor.map(_init_job, job_specs))
    else:
        jobs = [_init_job(sp) for sp in job_specs]
    if prof is not None:
        prof.add(phase_name, "t_spawn_replay_s", time.perf_counter() - _ts, "n_spawns", sum(len(j["branches"]) for j in jobs))

    # Step ALL rollout branches across ALL jobs in lockstep with batched GPU inference!
    # Pain-point HT handling during Turn 1:
    #   When a replay_t1 branch hits an opponent HT window (tp==1, nopt>=2, turn==1, not ht_fired):
    #     - If opp holds Maxx "C"/Fuwalos (has_draw_ht) and a non-cancel action is available:
    #         clone 2 sub-branches: (a) continue line after HT fires, (b) stop_t1 after HT fires!
    #     - If opp holds single-point HT (has_point_ht):
    #         clone (fire_HT) branch while main branch continues (pass) so we collect up to 3 legal
    #         HT interruption windows along T1, evaluate Critic V(pass) - V(fire_HT) in batch to pick
    #         the #1 most painful window & log Top-3 mean cut-loss Delta_i!
    pain_probes: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = defaultdict(list)

    for gstep in range(max_game_steps):
        # Gather all branches needing Actor GPU inference
        gpu_refs: List[Tuple[int, int]] = []
        gpu_obs: List[Dict[str, np.ndarray]] = []
        gpu_rs: List[np.ndarray] = []
        any_alive = False

        for ji, job in enumerate(jobs):
            for bi, br in enumerate(job["branches"]):
                if br["done"]:
                    continue
                any_alive = True
                # Does this branch need GPU actor inference?
                turn = int(br["obs"]["global_"][4])
                if br["mode"] == "replay_t1" and turn == 1:
                    if br["tp"] == 0 and br["plan_pos"] < len(br["plan"]):
                        # Following scripted candidate T1 action (if still valid) -> no GPU needed unless out of range
                        if br["plan"][br["plan_pos"]] < br["nopt"]:
                            continue
                    if br["tp"] == 1:
                        # Handled by HT / pass logic below
                        continue
                if br["mode"] == "stop_t1" and turn == 1 and br["tp"] == 0:
                    # Immediate T1 stop mode (cancel / End Phase)
                    continue
                if br["nopt"] <= 1:
                    continue
                gpu_refs.append((ji, bi))
                gpu_obs.append(br["obs"])
                gpu_rs.append(br["rs0"] if br["tp"] == 0 else br["rs1"])

        if not any_alive:
            break

        if gpu_refs:
            _tg = time.perf_counter()
            nrs_list, lg_arr, _ = ev.actor_forward_batch(gpu_obs, gpu_rs)
            if prof is not None:
                prof.add(phase_name, "t_gpu_infer_s", time.perf_counter() - _tg, "n_gpu_calls", 1)
                prof.add(phase_name, "n_gpu_states", float(len(gpu_obs)))
        else:
            nrs_list, lg_arr = [], np.zeros((0, 96), np.float32)

        gpu_act_map: Dict[Tuple[int, int], int] = {}
        for idx, (ji, bi) in enumerate(gpu_refs):
            br = jobs[ji]["branches"][bi]
            if br["tp"] == 0:
                br["rs0"] = nrs_list[idx]
            else:
                br["rs1"] = nrs_list[idx]
            gpu_act_map[(ji, bi)] = int(np.argmax(lg_arr[idx, : br["nopt"]]))

        # Plan clones & steps per job on main thread (dict logic is ~0.1ms), then execute C++ calls in parallel!
        pending_clones: List[Tuple[int, List[int], List[int], List[Dict[str, Any]]]] = []
        pending_steps: List[Tuple[int, List[int], List[int], List[int]]] = []

        for ji, job in enumerate(jobs):
            brs = job["branches"]
            clone_srcs: List[int] = []
            clone_acts: List[int] = []
            clone_meta: List[Dict[str, Any]] = []
            step_idxs: List[int] = []
            step_acts: List[int] = []
            step_pos: List[int] = []

            for bi, br in enumerate(brs):
                if br["done"]:
                    continue
                turn = int(br["obs"]["global_"][4])
                if turn >= 2 and br["mode"] != "play_free":
                    br["mode"] = "play_free"

                if br["mode"] == "replay_t1" and turn == 1:
                    if br["tp"] == 0:
                        if br["plan_pos"] < len(br["plan"]) and br["plan"][br["plan_pos"]] < br["nopt"]:
                            a = br["plan"][br["plan_pos"]]
                            br["plan_pos"] += 1
                        else:
                            br["mode"] = "play_free"
                            a = gpu_act_map.get((ji, bi), 0) if br["nopt"] > 1 else 0
                        step_idxs.append(br["bidx"])
                        step_acts.append(a)
                        step_pos.append(bi)
                    else:
                        p_act = find_pass_action(br["obs"], br["nopt"])
                        fire_act = find_first_non_cancel_action(br["obs"], br["nopt"])
                        sc = br["sc"]
                        if fire_act is not None and br["nopt"] >= 2:
                            if sc["has_draw_ht"] and not br["draw_ht_fired"]:
                                br["draw_ht_fired"] = True
                                br["mode"] = "play_free"
                                clone_srcs.append(br["bidx"])
                                clone_acts.append(fire_act)
                                clone_meta.append({
                                    **{k: v for k, v in br.items() if k not in ("rs0", "rs1", "plan", "ht_windows", "cut_deltas")},
                                    "rs0": br["rs0"].copy(),
                                    "rs1": br["rs1"].copy(),
                                    "plan": br["plan"],
                                    "ht_windows": [],
                                    "cut_deltas": [],
                                    "mode": "stop_t1",
                                    "is_stop_clone": True,
                                    "draw_ht_fired": True,
                                })
                                step_idxs.append(br["bidx"])
                                step_acts.append(fire_act)
                                step_pos.append(bi)
                                continue
                            if sc["has_point_ht"] and not br["ht_fired"] and len(pain_probes[br["parent_key"]]) < 3:
                                clone_srcs.append(br["bidx"])
                                clone_acts.append(fire_act)
                                clone_meta.append({
                                    **{k: v for k, v in br.items() if k not in ("rs0", "rs1", "plan", "ht_windows", "cut_deltas")},
                                    "rs0": br["rs0"].copy(),
                                    "rs1": br["rs1"].copy(),
                                    "plan": br["plan"],
                                    "ht_windows": [],
                                    "cut_deltas": [],
                                    "mode": "play_free",
                                    "ht_fired": True,
                                    "is_pain_probe": True,
                                    "pass_obs_ref": br["obs"],
                                })
                        step_idxs.append(br["bidx"])
                        step_acts.append(p_act)
                        step_pos.append(bi)
                elif br["mode"] == "stop_t1" and turn == 1:
                    if br["tp"] == 0:
                        a = find_cancel_or_end_action(br["obs"], br["nopt"])
                    else:
                        a = gpu_act_map.get((ji, bi), 0) if br["nopt"] > 1 else 0
                    step_idxs.append(br["bidx"])
                    step_acts.append(a)
                    step_pos.append(bi)
                else:
                    a = gpu_act_map.get((ji, bi), 0) if br["nopt"] > 1 else 0
                    step_idxs.append(br["bidx"])
                    step_acts.append(a)
                    step_pos.append(bi)

            if clone_srcs:
                pending_clones.append((ji, clone_srcs, clone_acts, clone_meta))
            if step_idxs:
                pending_steps.append((ji, step_idxs, step_acts, step_pos))

        # E-02: Execute ALL clone_branches BEFORE step_branches_subset (parallelized across sessions!)
        if pending_clones:
            _tc = time.perf_counter()
            if executor is not None and len(pending_clones) > 1:
                cl_outs = list(executor.map(lambda it: jobs[it[0]]["sess"].clone_branches(it[1], it[2]), pending_clones))
            else:
                cl_outs = [jobs[it[0]]["sess"].clone_branches(it[1], it[2]) for it in pending_clones]
            if prof is not None:
                prof.add(phase_name, "t_clone_s", time.perf_counter() - _tc, "n_clones", sum(len(it[1]) for it in pending_clones))
            for (ji, _, _, clone_meta), cl_res in zip(pending_clones, cl_outs):
                brs = jobs[ji]["branches"]
                cl_bidxs = cl_res["branch_indices"]
                for i_c, cm in enumerate(clone_meta):
                    cm["bidx"] = int(cl_bidxs[i_c])
                    cm["obs"] = slice_obs_row(cl_res["obs"], i_c)
                    cm["nopt"] = int(cl_res["num_options"][i_c])
                    cm["tp"] = int(cl_res["to_plays"][i_c])
                    cm["done"] = bool(cl_res["dones"][i_c]) or (not bool(cl_res["ok"][i_c]))
                    cm["winner"] = int(cl_res["winners"][i_c])
                    if cm.get("is_pain_probe"):
                        cm["fire_obs_snap"] = cm["obs"]
                        cm["fire_tp_snap"] = cm["tp"]
                        pain_probes[cm["parent_key"]].append(cm)
                    brs.append(cm)

        if pending_steps:
            _tst = time.perf_counter()
            if executor is not None and len(pending_steps) > 1:
                st_outs = list(executor.map(lambda it: jobs[it[0]]["sess"].step_branches_subset(it[1], it[2]), pending_steps))
            else:
                st_outs = [jobs[it[0]]["sess"].step_branches_subset(it[1], it[2]) for it in pending_steps]
            if prof is not None:
                prof.add(phase_name, "t_step_s", time.perf_counter() - _tst, "n_steps", sum(len(it[1]) for it in pending_steps))
            for (ji, _, _, step_pos), st_res in zip(pending_steps, st_outs):
                brs = jobs[ji]["branches"]
                for i_s, bi in enumerate(step_pos):
                    br = brs[bi]
                    br["obs"] = slice_obs_row(st_res["obs"], i_s)
                    br["nopt"] = int(st_res["num_options"][i_s])
                    br["tp"] = int(st_res["to_plays"][i_s])
                    br["done"] = bool(st_res["dones"][i_s]) or (not bool(st_res["ok"][i_s]))
                    br["winner"] = int(st_res["winners"][i_s])
                    for pp in pain_probes.get(br["parent_key"], ()):
                        if "pass_obs_snap" not in pp:
                            pp["pass_obs_snap"] = br["obs"]
                            pp["pass_tp_snap"] = br["tp"]

    # Batch-evaluate frozen W15 Critic V_raw on all pain-point HT probe snapshots to compute exact Delta_i!
    probe_obs: List[Dict[str, np.ndarray]] = []
    probe_meta: List[Tuple[Dict[str, Any], str]] = []
    for pkey, plist in pain_probes.items():
        for pp in plist:
            if "pass_obs_snap" in pp and "fire_obs_snap" in pp:
                probe_obs.append(pp["pass_obs_snap"])
                probe_meta.append((pp, "pass"))
                probe_obs.append(pp["fire_obs_snap"])
                probe_meta.append((pp, "fire"))
    if probe_obs:
        _tg = time.perf_counter()
        pv = ev.critic_value_batch(probe_obs)
        if prof is not None:
            prof.add(phase_name, "t_gpu_infer_s", time.perf_counter() - _tg, "n_gpu_calls", 1)
            prof.add(phase_name, "n_gpu_states", float(len(probe_obs)))
        for idx, (pp, kind) in enumerate(probe_meta):
            tp_s = pp["pass_tp_snap"] if kind == "pass" else pp["fire_tp_snap"]
            v_p0 = float(pv[idx]) if tp_s == 0 else -float(pv[idx])
            pp[f"v_{kind}"] = v_p0
        for pkey, plist in pain_probes.items():
            for pp in plist:
                if "v_pass" in pp and "v_fire" in pp:
                    # Rescale [-1, 1] -> [0, 1] win-prob drop
                    pp["delta_i"] = max(0.0, 0.5 * (pp["v_pass"] - pp["v_fire"]))
                else:
                    pp["delta_i"] = 0.0

    # Aggregate outcomes per (hand, candidate, scenario)
    # Note: for undecided games at max_game_steps, bootstrap with 0.5*(V_critic + 1.0)
    undecided_obs: List[Dict[str, np.ndarray]] = []
    undecided_brs: List[Dict[str, Any]] = []
    for job in jobs:
        for br in job["branches"]:
            if not br["done"]:
                undecided_obs.append(br["obs"])
                undecided_brs.append(br)
    if undecided_obs:
        _tg = time.perf_counter()
        uv = ev.critic_value_batch(undecided_obs)
        if prof is not None:
            prof.add(phase_name, "t_gpu_infer_s", time.perf_counter() - _tg, "n_gpu_calls", 1)
            prof.add(phase_name, "n_gpu_states", float(len(undecided_obs)))
        for idx, br in enumerate(undecided_brs):
            v_p0 = float(uv[idx]) if br["tp"] == 0 else -float(uv[idx])
            br["boot_w"] = float(np.clip(0.5 * (v_p0 + 1.0), 0.0, 1.0))

    def _branch_win_prob(br: Dict[str, Any]) -> float:
        if br["done"]:
            if br["winner"] == 0:
                return 1.0
            if br["winner"] == 1:
                return 0.0
            return 0.5
        return float(br.get("boot_w", 0.5))

    # Organize branches by (hi, ci, sc_idx)
    grouped: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        for br in job["branches"]:
            grouped[br["parent_key"]].append(br)
        job["sess"].clear_branches()

    hand_reports: List[Dict[str, Any]] = []
    for hi, hb in enumerate(synth_batch):
        elites = hb["elites"]
        scs = hand_scenarios[hi]
        cand_summaries: List[Dict[str, Any]] = []
        for ci, el in enumerate(elites):
            ws: List[float] = []
            is_ws: List[float] = []
            deltas: List[float] = []
            for sc in scs:
                key = (hi, ci, sc["idx"])
                brs_k = grouped[key]
                p_list = pain_probes.get(key, [])
                if sc["has_point_ht"] and p_list:
                    # Pick #1 most painful legal HT window for rollout outcome, and mean of Top-3 deltas for cut-loss!
                    p_sorted = sorted(p_list, key=lambda x: -x.get("delta_i", 0.0))
                    w_val = _branch_win_prob(p_sorted[0])
                    deltas.append(float(np.mean([p.get("delta_i", 0.0) for p in p_sorted[:3]])))
                elif sc["has_draw_ht"] and len(brs_k) >= 2:
                    # Exact Maxx "C"/Fuwalos optimal stopping: max(W_stop, W_continue), ZERO hand-crafted draw penalty!
                    w_val = max(_branch_win_prob(b) for b in brs_k)
                else:
                    # Base rollout (non-HT or HT didn't trigger)
                    base_b = [b for b in brs_k if not b.get("is_pain_probe") and not b.get("is_stop_clone")]
                    w_val = _branch_win_prob(base_b[0] if base_b else brs_k[0])
                ws.append(w_val)
                is_ws.append(float(sc["is_weight"]))

            w_arr = np.array(ws, dtype=np.float64)
            wt_arr = np.array(is_ws, dtype=np.float64)
            wt_arr /= max(wt_arr.sum(), 1e-12)
            ew = float(np.sum(wt_arr * w_arr))
            # Stratum-level coherent CVaR_25 across natural matchup risk strata (No-HT / Point-HT / Draw-HT / Top-Nash).
            # Avoids the binary Bernoulli degeneracy where sample CVaR_25 == 0 identically whenever WR <= 75%!
            strata_vals: List[float] = []
            for st_mask in (
                [not s["has_ht"] for s in scs],
                [s["has_point_ht"] for s in scs],
                [s["has_draw_ht"] for s in scs],
                [s["opp_deck"] in NASH_W15_WEIGHTS for s in scs],
            ):
                idxs = [ii for ii, flg in enumerate(st_mask) if flg]
                if idxs:
                    w_sub = wt_arr[idxs]
                    strata_vals.append(float(np.sum(w_sub * w_arr[idxs]) / max(np.sum(w_sub), 1e-12)))
            cvar_low25 = float(min(strata_vals)) if strata_vals else ew
            mean_delta = float(np.mean(deltas)) if deltas else 0.0
            j_score = 0.75 * ew + 0.25 * cvar_low25 - 0.10 * mean_delta

            cand_summaries.append({
                "cand_idx": ci,
                "niche": el.get("niche", "unknown"),
                "n_actions": len(el["actions"]),
                "res_sig": list(el.get("res_sig", (0, 0, 0, 0, 0))),
                "critic_v_t1": round(float(el.get("critic_v", 0.0)), 4),
                "ew_t2plus": round(ew, 4),
                "cvar_low25": round(cvar_low25, 4),
                "mean_cut_delta": round(mean_delta, 4),
                "J": round(j_score, 4),
                "actions": el["actions"],
                "end_key": el.get("end_key", ""),
            })

        base_c = cand_summaries[0]
        best_c = max(cand_summaries, key=lambda x: x["J"])
        # Extract first divergence step t_div between tau_W15 and tau_star (Codex v2 #3: ZERO binary localization needed!)
        a_base = base_c["actions"]
        a_best = best_c["actions"]
        t_div = -1
        for ti in range(min(len(a_base), len(a_best))):
            if a_base[ti] != a_best[ti]:
                t_div = ti
                break
        if t_div < 0 and len(a_base) != len(a_best):
            t_div = min(len(a_base), len(a_best))

        hand_reports.append({
            "deck": hb["deck"],
            "hand_seed": hb["hand_seed"],
            "n_completed_raw": hb["n_completed_raw"],
            "n_distinct_endboards": hb["n_distinct_endboards"],
            "n_elites": len(cand_summaries),
            "baseline_J": base_c["J"],
            "baseline_WR": base_c["ew_t2plus"],
            "best_J": best_c["J"],
            "best_WR": best_c["ew_t2plus"],
            "best_niche": best_c["niche"],
            "delta_J": round(best_c["J"] - base_c["J"], 4),
            "delta_WR": round(best_c["ew_t2plus"] - base_c["ew_t2plus"], 4),
            "t_div": t_div,
            "a_plus": int(a_best[t_div]) if (0 <= t_div < len(a_best)) else -1,
            "a_minus": int(a_base[t_div]) if (0 <= t_div < len(a_base)) else -1,
            "tau_w15_actions": a_base,
            "tau_star_actions": a_best,
            "candidates_compact": [{k: v for k, v in c.items() if k != "actions"} for c in cand_summaries],
        })
    if prof is not None:
        prof.add(phase_name, "wall_s", time.perf_counter() - _t_phase0)
    return hand_reports


def paired_bootstrap_ci(vals: Sequence[float], n_boot: int = 4000, seed: int = 2026) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(description="Offline Read-Only P5 v2 Contingent Full-T1 Ceiling Probe")
    ap.add_argument("--ckpt", default="checkpoints/s4_d512_8l_w15_phaseC_ws16.flax_model")
    ap.add_argument("--decks", default=",".join(TARGET_6_DECKS))
    ap.add_argument("--hands-per-deck", type=int, default=100)
    ap.add_argument("--batch-hands", type=int, default=6, help="Concurrent hands per GPU batch")
    ap.add_argument("--beam-width", type=int, default=32)
    ap.add_argument("--k-eval", type=int, default=16, help="CRN paired T2+ selection rollouts per candidate (v2 >= 16)")
    ap.add_argument("--k-confirm", type=int, default=16, help="Fresh unseen CRN confirmation rollouts (tau_star vs tau_W15) for zero selection bias")
    ap.add_argument("--strat-ht-count", type=int, default=3)
    ap.add_argument("--max-t1-steps", type=int, default=180)
    ap.add_argument("--max-game-steps", type=int, default=380)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=710000)
    ap.add_argument("--out-json", default="runs_s2/p5_v2_ceiling_probe_w15.json")
    ap.add_argument("--out-prov", default="runs_s2/p5_v2_provenance_w15.jsonl")
    args = ap.parse_args()

    assert args.k_eval >= 16, "Codex v2 mandate: k_eval MUST be >= 16 CRN T2+ rollouts per elite!"

    t0 = time.perf_counter()
    os.chdir(str(REPO / "scripts"))
    init_ygopro("YGOPro-v1", "english", "../assets/deck_md_2026", "code_list.txt")
    yg.reset_profile_stats()

    deck_pool = load_deck_pool(REPO / "assets/deck_md_2026")
    target_decks = [d.strip() for d in args.decks.split(",") if d.strip()]
    for d in target_decks:
        assert d in deck_pool, f"Unknown deck: {d}"

    ev = BatchedW15Evaluator(
        REPO / args.ckpt,
        REPO / "assets/embeddings/md_card_priors_bge_256.npz",
        REPO / "scripts/code_list.txt",
    )

    # Pre-compile all XLA buckets BEFORE steady-state profiling timer starts
    _tmp_sess = YGOSearchSession(target_decks[0], "ChaosRitual", max_options=96, max_cards=64, n_history_actions=128, choose_turn_order=False, public_event_history=True, deck_order_critic=True, num_threads=2)
    _w_obs, _ = reset_to_p0_mp1(_tmp_sess, target_decks[0], "ChaosRitual", args.seed_base)
    jit_warmup_s = ev.warmup_buckets(_w_obs)
    del _tmp_sess
    print(f"[P5-v2] XLA bucket warmup complete in {jit_warmup_s:.1f}s (excluded from steady-state profiler).", flush=True)
    t0 = time.perf_counter()

    out_json = REPO / args.out_json
    out_prov = REPO / args.out_prov
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_prov.parent.mkdir(parents=True, exist_ok=True)
    if out_prov.exists():
        out_prov.unlink()

    canon_offset = {d: i * 10000 for i, d in enumerate(TARGET_6_DECKS)}
    all_reports: List[Dict[str, Any]] = []
    n_prov_written = 0
    prof = PhaseProfiler()
    executor = ThreadPoolExecutor(max_workers=6)

    for d_idx, dname in enumerate(target_decks):
        td0 = time.perf_counter()
        deck_reps: List[Dict[str, Any]] = []
        d_off = canon_offset.get(dname, d_idx * 10000)
        hand_list = [(dname, args.seed_base + d_off + h) for h in range(args.hands_per_deck)]
        for s in range(0, len(hand_list), args.batch_hands):
            batch_specs = hand_list[s : s + args.batch_hands]
            tb = time.perf_counter()
            synth_b = synthesize_t1_elites_batch(
                ev, deck_pool, batch_specs,
                beam_width=args.beam_width, max_t1_steps=args.max_t1_steps, num_threads=args.num_threads,
                prof=prof,
            )
            reps_b = evaluate_elites_crn_t2plus(
                ev, deck_pool, synth_b,
                k_eval=args.k_eval, strat_ht_count=args.strat_ht_count,
                max_game_steps=args.max_game_steps, num_threads=args.num_threads,
                prof=prof, phase_name="t2_eval", scenario_seed_xor=0x13579BDF, executor=executor,
            )
            # Zero-Selection-Bias Held-Out CRN Confirmation on ONLY 2 lines (tau_W15 vs tau_star) across fresh unseen games!
            if args.k_confirm > 0:
                conf_synth: List[Dict[str, Any]] = []
                conf_map: List[int] = []
                for ri, (sb, rb) in enumerate(zip(synth_b, reps_b)):
                    if rb["t_div"] >= 0 and rb["delta_J"] > 1e-4:
                        # Find exact winning elite object
                        best_el = None
                        for el in sb["elites"]:
                            if el["actions"] == rb["tau_star_actions"]:
                                best_el = el
                                break
                        if best_el is not None and best_el is not sb["elites"][0]:
                            conf_synth.append({
                                "deck": sb["deck"],
                                "hand_seed": sb["hand_seed"],
                                "n_completed_raw": sb["n_completed_raw"],
                                "n_distinct_endboards": sb["n_distinct_endboards"],
                                "elites": [sb["elites"][0], best_el],
                            })
                            conf_map.append(ri)
                if conf_synth:
                    conf_reps = evaluate_elites_crn_t2plus(
                        ev, deck_pool, conf_synth,
                        k_eval=args.k_confirm, strat_ht_count=args.strat_ht_count,
                        max_game_steps=args.max_game_steps, num_threads=args.num_threads,
                        prof=prof, phase_name="t2_confirm", scenario_seed_xor=0x55AA55AA, executor=executor,
                    )
                    for ci_m, cr in zip(conf_map, conf_reps):
                        # cr["candidates_compact"][0] is baseline_w15, [1] is selected tau_star!
                        c0, c1 = cr["candidates_compact"][0], cr["candidates_compact"][1]
                        reps_b[ci_m]["confirm_base_WR"] = c0["ew_t2plus"]
                        reps_b[ci_m]["confirm_best_WR"] = c1["ew_t2plus"]
                        reps_b[ci_m]["confirm_delta_WR"] = round(c1["ew_t2plus"] - c0["ew_t2plus"], 4)
                        reps_b[ci_m]["confirm_base_J"] = c0["J"]
                        reps_b[ci_m]["confirm_best_J"] = c1["J"]
                        reps_b[ci_m]["confirm_delta_J"] = round(c1["J"] - c0["J"], 4)
                for rb in reps_b:
                    if "confirm_delta_WR" not in rb:
                        rb["confirm_base_WR"] = rb["baseline_WR"]
                        rb["confirm_best_WR"] = rb["baseline_WR"]
                        rb["confirm_delta_WR"] = 0.0
                        rb["confirm_base_J"] = rb["baseline_J"]
                        rb["confirm_best_J"] = rb["baseline_J"]
                        rb["confirm_delta_J"] = 0.0
            else:
                for rb in reps_b:
                    rb["confirm_base_WR"] = rb["baseline_WR"]
                    rb["confirm_best_WR"] = rb["best_WR"]
                    rb["confirm_delta_WR"] = rb["delta_WR"]
                    rb["confirm_base_J"] = rb["baseline_J"]
                    rb["confirm_best_J"] = rb["best_J"]
                    rb["confirm_delta_J"] = rb["delta_J"]

            deck_reps.extend(reps_b)
            all_reports.extend(reps_b)
            # Stream lightweight provenance for confirmed winning hands (select dJ>=0.12 & confirm_dJ>=0.0 & J>=0.45)
            with out_prov.open("a", encoding="utf-8") as fp:
                for r in reps_b:
                    if r["delta_J"] >= 0.12 and r["confirm_delta_J"] >= 0.0 and r["best_J"] >= 0.45 and r["t_div"] >= 0:
                        prov_row = {
                            "deck": r["deck"],
                            "hand_seed": r["hand_seed"],
                            "baseline_J": r["baseline_J"],
                            "best_J": r["best_J"],
                            "delta_J": r["delta_J"],
                            "confirm_delta_J": r["confirm_delta_J"],
                            "baseline_WR": r["baseline_WR"],
                            "best_WR": r["best_WR"],
                            "delta_WR": r["delta_WR"],
                            "confirm_delta_WR": r["confirm_delta_WR"],
                            "best_niche": r["best_niche"],
                            "t_div": r["t_div"],
                            "a_plus": r["a_plus"],
                            "a_minus": r["a_minus"],
                            "tau_w15_actions": r["tau_w15_actions"],
                            "tau_star_actions": r["tau_star_actions"],
                        }
                        fp.write(json.dumps(prov_row) + "\n")
                        n_prov_written += 1

            el_all = time.perf_counter() - t0
            sph = el_all / max(1, len(all_reports))
            d_dj = float(np.mean([r["confirm_delta_J"] for r in deck_reps]))
            d_dwr = float(np.mean([r["confirm_delta_WR"] for r in deck_reps])) * 100.0
            sel_dwr = float(np.mean([r["delta_WR"] for r in deck_reps])) * 100.0
            if (len(deck_reps) % max(args.batch_hands, 12) == 0) or (len(deck_reps) == len(hand_list)):
                print(
                    f"[P5-v2] {dname:10s} {len(deck_reps):3d}/{len(hand_list)} | "
                    f"batch={time.perf_counter()-tb:.1f}s amort={sph:.2f}s/hand | "
                    f"CONF dJ={d_dj:+.4f} dWR={d_dwr:+.2f}pp (sel={sel_dwr:+.2f}pp) | prov={n_prov_written}",
                    flush=True,
                )

        # Save incremental checkpoint summary after each deck (BOTH selection & ZERO-BIAS confirmation!)
        sel_dj_m, sel_dj_lo, sel_dj_hi = paired_bootstrap_ci([r["delta_J"] for r in all_reports])
        sel_dwr_m, sel_dwr_lo, sel_dwr_hi = paired_bootstrap_ci([r["delta_WR"] for r in all_reports])
        dj_m, dj_lo, dj_hi = paired_bootstrap_ci([r["confirm_delta_J"] for r in all_reports])
        dwr_m, dwr_lo, dwr_hi = paired_bootstrap_ci([r["confirm_delta_WR"] for r in all_reports])
        per_deck_sum = {}
        for dn in target_decks:
            sub = [r for r in all_reports if r["deck"] == dn]
            if not sub:
                continue
            m_j, lo_j, hi_j = paired_bootstrap_ci([r["confirm_delta_J"] for r in sub])
            m_w, lo_w, hi_w = paired_bootstrap_ci([r["confirm_delta_WR"] for r in sub])
            sm_w, _, _ = paired_bootstrap_ci([r["delta_WR"] for r in sub])
            niche_counts = defaultdict(int)
            for r in sub:
                if r["confirm_delta_J"] > 1e-4:
                    niche_counts[r["best_niche"]] += 1
            per_deck_sum[dn] = {
                "n_hands": len(sub),
                "confirm_base_WR_pct": round(float(np.mean([r["confirm_base_WR"] for r in sub])) * 100.0, 2),
                "confirm_best_WR_pct": round(float(np.mean([r["confirm_best_WR"] for r in sub])) * 100.0, 2),
                "confirm_delta_WR_pp": round(m_w * 100.0, 2),
                "confirm_delta_WR_ci95_pp": [round(lo_w * 100.0, 2), round(hi_w * 100.0, 2)],
                "select_delta_WR_pp": round(sm_w * 100.0, 2),
                "confirm_delta_J": round(m_j, 4),
                "confirm_delta_J_ci95": [round(lo_j, 4), round(hi_j, 4)],
                "mean_distinct_endboards": round(float(np.mean([r["n_distinct_endboards"] for r in sub])), 2),
                "confirmed_winning_niches": dict(niche_counts),
            }

        ps = yg.get_profile_stats()
        elapsed_s = time.perf_counter() - t0
        decks_up = sum(1 for v in per_deck_sum.values() if v["confirm_delta_WR_pp"] > 0.0)
        decks_ge8 = sum(1 for v in per_deck_sum.values() if v["confirm_delta_WR_pp"] >= 8.0)
        gate_pass = bool(
            (elapsed_s / max(1, len(all_reports)) <= 15.0)
            and (int(ps.get("lua_errors", 0)) == 0)
            and (dj_m >= 0.05)
            and (dj_lo >= 0.02)
            and (dwr_m * 100.0 >= 5.0)
            and (decks_up >= min(4, len(per_deck_sum)))
            and (decks_ge8 >= min(2, len(per_deck_sum)))
        )

        summary = {
            "ckpt": args.ckpt,
            "k_eval": args.k_eval,
            "k_confirm": args.k_confirm,
            "beam_width": args.beam_width,
            "jit_warmup_s": round(jit_warmup_s, 1),
            "total_hands_done": len(all_reports),
            "elapsed_s": round(elapsed_s, 1),
            "amortized_s_per_hand": round(elapsed_s / max(1, len(all_reports)), 2),
            "est_600_hands_hours": round((elapsed_s / max(1, len(all_reports))) * 600.0 / 3600.0, 2),
            "lua_errors": int(ps.get("lua_errors", 0)),
            "provenance_winning_hands": n_prov_written,
            "global_confirm_unbiased": {
                "base_WR_pct": round(float(np.mean([r["confirm_base_WR"] for r in all_reports])) * 100.0, 2),
                "best_WR_pct": round(float(np.mean([r["confirm_best_WR"] for r in all_reports])) * 100.0, 2),
                "delta_WR_pp": round(dwr_m * 100.0, 2),
                "delta_WR_ci95_pp": [round(dwr_lo * 100.0, 2), round(dwr_hi * 100.0, 2)],
                "delta_J": round(dj_m, 4),
                "delta_J_ci95": [round(dj_lo, 4), round(dj_hi, 4)],
                "decks_up": decks_up,
                "decks_ge_8pp": decks_ge8,
            },
            "global_select_in_sample": {
                "delta_WR_pp": round(sel_dwr_m * 100.0, 2),
                "delta_WR_ci95_pp": [round(sel_dwr_lo * 100.0, 2), round(sel_dwr_hi * 100.0, 2)],
                "delta_J": round(sel_dj_m, 4),
                "delta_J_ci95": [round(sel_dj_lo, 4), round(sel_dj_hi, 4)],
            },
            "v2_ceiling_gate_pass": gate_pass,
            "timing_breakdown": prof.report(),
            "per_deck": per_deck_sum,
        }
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== [DECK DONE {dname}] elapsed_deck={time.perf_counter()-td0:.1f}s | {json.dumps(per_deck_sum[dname])} ===", flush=True)

    executor.shutdown(wait=True)
    print("=== P5 v2 CEILING PROBE COMPLETE ===")
    print(out_json.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
