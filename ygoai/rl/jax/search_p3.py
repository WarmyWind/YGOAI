"""M3.3/P4.5 Two-Stage Adaptive Hybrid Search: Open-World BeliefWorldSampler + Fast Gumbel/LBS."""
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ygoai.deck.hypergeom import STAPLE_CANDIDATE_CODES
from ygoai.rl.jax.belief import OPEN_THREAT_BANK_V2, OPEN_THREAT_BANK_V3, TRACKED_STAPLE_CODES

DECK_ORDER = ["CenturIon", "Labrynth", "SkyStrikerAce", "TenyiSword", "Voiceless"]
HANDTRAP_SET = {c for c, _, ht in OPEN_THREAT_BANK_V3 if ht} | {
    c for c, v in STAPLE_CANDIDATE_CODES.items() if v.get("role") == "handtrap"
}
SETTABLE_STAPLE_CODES = {
    10045474,  # Infinite Impermanence
    65681983,  # Crossout Designator
    24224830,  # Called by the Grave
    24299458,  # Forbidden Droplet
    8267140,   # Cosmic Cyclone
    98338152,  # Widow Anchor
    15693423,  # Evenly Matched
    48130397,  # Super Polymerization
    41420027,  # Solemn Judgment
    30748475,  # Destructive Daruma Karma Cannon
    83326048,  # Dimensional Barrier
}


def _read_ydk(path: Path) -> Tuple[List[int], List[int]]:
    main, extra = [], []
    sec = None
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#main"):
            sec = "main"
        elif s.startswith("#extra"):
            sec = "extra"
        elif s.startswith("!side"):
            sec = "side"
        elif s.isdigit():
            if sec == "main":
                main.append(int(s))
            elif sec == "extra":
                extra.append(int(s))
    return main, extra


class BeliefWorldSampler:
    """Open-World Bayesian Archetype + Belief-Tilted World Sampler for MD Decks."""

    def __init__(
        self,
        repo: Path,
        deck_dir: Optional[Path] = None,
        deck_names: Optional[List[str]] = None,
        tech_pool_codes: Optional[List[int]] = None,
        strict_closed_world: bool = False,
        threat_bank_codes: Optional[List[int]] = None,
    ):
        d_dir = deck_dir if deck_dir is not None else (repo / "assets/deck_md")
        if deck_names is None:
            discovered = [p.stem for p in sorted(d_dir.glob("*.ydk")) if not p.stem.startswith("_")]
            # Preserve canonical order when matching default 5 decks
            if set(DECK_ORDER).issubset(set(discovered)) and len(discovered) == len(DECK_ORDER):
                self.deck_names = list(DECK_ORDER)
            else:
                self.deck_names = discovered if discovered else list(DECK_ORDER)
        else:
            self.deck_names = list(deck_names)

        self.strict_closed_world = bool(strict_closed_world)
        self.main_decks: Dict[str, List[int]] = {}
        self.extra_decks: Dict[str, List[int]] = {}
        self.main_counts: Dict[str, Counter] = {}
        self.all_counts: Dict[str, Counter] = {}
        self.known_codes = set()
        for d in self.deck_names:
            main, extra = _read_ydk(d_dir / f"{d}.ydk")
            self.main_decks[d] = main
            self.extra_decks[d] = extra
            self.main_counts[d] = Counter(main)
            self.all_counts[d] = Counter(main + extra)
            self.known_codes.update(main)
            self.known_codes.update(extra)

        default_tech = set(STAPLE_CANDIDATE_CODES.keys()) | {c for c, _ in TRACKED_STAPLE_CODES} | {
            c for c, _, _ in OPEN_THREAT_BANK_V3
        }
        if tech_pool_codes is not None:
            default_tech |= set(int(c) for c in tech_pool_codes)
        self.tech_pool: set = default_tech

        # Tracked staple code ordering for variable-length threat vectors (12-dim v1, 22-dim v2, or 30-dim v3)
        if threat_bank_codes is not None:
            self.threat_codes = [int(c) for c in threat_bank_codes]
        else:
            self.threat_codes = [c for c, _ in TRACKED_STAPLE_CODES]
        self.threat_code_to_idx: Dict[int, int] = {c: i for i, c in enumerate(self.threat_codes)}
        self.v2_code_to_idx: Dict[int, int] = {c: i for i, (c, _, _) in enumerate(OPEN_THREAT_BANK_V2)}
        self.v3_code_to_idx: Dict[int, int] = {c: i for i, (c, _, _) in enumerate(OPEN_THREAT_BANK_V3)}

        # Signature cards: appear in exactly 1 archetype template and NOT in generic tech_pool
        code_arch_freq: Counter = Counter()
        for d in self.deck_names:
            for c in self.all_counts[d].keys():
                code_arch_freq[c] += 1
        self.signature_codes = {
            c for c, f in code_arch_freq.items() if f == 1 and c not in self.tech_pool
        }

        self.all_lookup_codes = self.known_codes | self.tech_pool
        self.is_spell_trap: Dict[int, bool] = {}
        self.is_monster: Dict[int, bool] = {}
        conn = sqlite3.connect(str(repo / "assets/locale/en/cards.cdb"))
        for code, ctype in conn.execute("SELECT id, type FROM datas"):
            if int(code) in self.all_lookup_codes:
                self.is_spell_trap[int(code)] = bool(int(ctype) & 0x6)
                self.is_monster[int(code)] = bool(int(ctype) & 0x1)
        conn.close()
        self.tech_pool_valid = [c for c in sorted(self.tech_pool) if c in self.is_spell_trap]

    def _align_deck_probs(self, deck_probs: np.ndarray) -> np.ndarray:
        n = len(self.deck_names)
        dp = np.asarray(deck_probs, dtype=np.float64).ravel()
        if len(dp) == n:
            return np.maximum(dp, 1e-6)
        if len(dp) > n:
            return np.maximum(dp[:n], 1e-6)
        out = np.full(n, 1e-3, dtype=np.float64)
        out[: len(dp)] = np.maximum(dp, 1e-6)
        return out

    def _compatible_deck_probs(self, opp_public_codes: List[int], deck_probs: np.ndarray) -> np.ndarray:
        filter_set = self.known_codes if self.strict_closed_world else self.all_lookup_codes
        pub = Counter(int(c) for c in opp_public_codes if int(c) in filter_set)
        n = len(self.deck_names)
        compat = np.ones(n, dtype=np.float64)

        if self.strict_closed_world:
            for i, d_name in enumerate(self.deck_names):
                dc = self.all_counts[d_name]
                for code, cnt in pub.items():
                    if dc[code] < cnt:
                        compat[i] = 0.0
                        break
        else:
            for i, d_name in enumerate(self.deck_names):
                dc = self.all_counts[d_name]
                for code, cnt in pub.items():
                    excess = cnt - dc[code]
                    if excess > 0:
                        penalty = 0.08 if (code in self.signature_codes) else 0.85
                        compat[i] *= penalty ** min(excess, 6)

        p = self._align_deck_probs(deck_probs) * compat
        s = float(p.sum())
        if s <= 1e-12:
            cs = float(compat.sum())
            if cs > 1e-12:
                return compat / cs
            return np.ones(n, dtype=np.float64) / max(1, n)
        return p / s

    def _weighted_sample_indices(self, weights: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
        n = len(weights)
        if k <= 0 or n == 0:
            return np.zeros((0,), dtype=np.int64)
        k = min(k, n)
        w = np.maximum(weights, 1e-6)
        p = w / w.sum()
        return rng.choice(n, size=k, replace=False, p=p)

    def _code_threat_prob(self, code: int, tp: np.ndarray) -> Optional[float]:
        n_track = len(tp) - 2
        if n_track >= 26:
            idx = self.v3_code_to_idx.get(code)
            if idx is not None and idx < n_track:
                return float(tp[idx])
        if n_track >= 18:
            idx = self.v2_code_to_idx.get(code)
            if idx is not None and idx < n_track:
                return float(tp[idx])
        idx = self.threat_code_to_idx.get(code)
        if idx is not None and idx < n_track:
            return float(tp[idx])
        return None

    def sample_worlds(
        self,
        public_state: dict,
        deck_probs: np.ndarray,
        threat_probs: np.ndarray,
        num_worlds: int,
        rng: np.random.Generator,
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[int]]:
        hand_list, st_list, _mz_list, _ex_list, deck_list, seeds = self.sample_worlds_full(
            public_state, deck_probs, threat_probs, num_worlds, rng
        )
        return hand_list, st_list, deck_list, seeds

    def sample_worlds_full(
        self,
        public_state: dict,
        deck_probs: np.ndarray,
        threat_probs: np.ndarray,
        num_worlds: int,
        rng: np.random.Generator,
        toggle_dyn: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[List[int]], List[List[int]], List[int]]:
        opp_pub = [int(c) for c in public_state["opp_public_codes"]]
        opp_pub_counter = Counter(c for c in opp_pub if c in (self.known_codes if self.strict_closed_world else self.all_lookup_codes))
        h_cnt = int(public_state["opp_hand_hidden_count"])
        st_cnt = int(public_state["opp_set_st_count"])
        mz_cnt = int(public_state.get("opp_set_mzone_count", 0))
        ex_cnt = int(public_state.get("opp_extra_hidden_count", 0))
        dk_cnt = int(public_state["opp_deck_count"])
        can_set_st = bool(public_state.get("can_replace_set_st", False))

        compat_probs = self._compatible_deck_probs(opp_pub, deck_probs)
        tp = np.clip(np.asarray(threat_probs, dtype=np.float64), 0.02, 0.98)
        p_any_ht = float(tp[-2]) if len(tp) >= 2 else 0.5
        p_fd_st = float(tp[-1]) if len(tp) >= 1 else 0.5

        # Candidate virtual open-world tech staples signaled as likely by BeliefHead
        extra_tech_cands: List[int] = []
        if not self.strict_closed_world:
            n_track = max(0, len(tp) - 2)
            if n_track >= 26:
                code_list = [c for c, _, _ in OPEN_THREAT_BANK_V3[:n_track]]
            elif n_track >= 18:
                code_list = [c for c, _, _ in OPEN_THREAT_BANK_V2[:n_track]]
            else:
                code_list = self.threat_codes[:n_track]
            scored_tech = []
            for idx, c in enumerate(code_list):
                if c in self.is_spell_trap and float(tp[idx]) > 0.25:
                    scored_tech.append((float(tp[idx]), c))
            scored_tech.sort(reverse=True)
            extra_tech_cands = [c for _, c in scored_tech[:4]]

        hand_list, st_list, mzone_list, extra_list, deck_list, seeds = [], [], [], [], [], []
        for _ in range(num_worlds):
            d_idx = int(rng.choice(len(self.deck_names), p=compat_probs))
            d_name = self.deck_names[d_idx]
            rem_counter = self.main_counts[d_name].copy()
            for code, cnt in opp_pub_counter.items():
                if code in rem_counter:
                    rem_counter[code] = max(0, rem_counter[code] - cnt)

            # Open-world augmentation: inject virtual unseen tech threats if template didn't include them
            if not self.strict_closed_world and extra_tech_cands:
                injected = 0
                for tc in extra_tech_cands:
                    if rem_counter.get(tc, 0) == 0 and opp_pub_counter.get(tc, 0) == 0:
                        prob = self._code_threat_prob(tc, tp) or 0.3
                        if rng.random() < prob * 0.6:
                            rem_counter[tc] = 1
                            injected += 1
                            if injected >= 2:
                                break

            unseen: List[int] = []
            for code, cnt in rem_counter.items():
                if cnt > 0:
                    unseen.extend([code] * cnt)
            needed = h_cnt + st_cnt + mz_cnt + dk_cnt
            if len(unseen) < needed:
                pad_src = self.main_decks[d_name] if self.strict_closed_world else (
                    self.main_decks[d_name] + (self.tech_pool_valid or [])
                )
                while len(unseen) < needed:
                    unseen.append(int(pad_src[int(rng.integers(0, len(pad_src)))]))

            if h_cnt > 0:
                w_h = np.ones(len(unseen), dtype=np.float64)
                td22 = int(toggle_dyn[0]) if toggle_dyn is not None else 0
                td23 = int(toggle_dyn[1]) if toggle_dyn is not None else 0
                silent_5th = bool(td23 & 16)
                flashed_recent = bool(td22 & 0x01)
                flashed_5th = bool(td22 & 0x08)
                # P1 Fix: Center belief log-odds around true hypergeometric base probability p_base(k, N, h)
                # instead of constant 0.5 (which systematically down-weighted 3-of handtraps with prior 0.338 < 0.50!).
                n_unseen = len(unseen)
                unseen_counts = Counter(unseen)

                def _hyp_at_least_one(k_copies: int, draw_n: Optional[int] = None) -> float:
                    dn = h_cnt if draw_n is None else int(draw_n)
                    if k_copies <= 0 or n_unseen <= 0 or dn <= 0:
                        return 0.02
                    if k_copies > n_unseen - dn:
                        return 0.98
                    p0 = 1.0
                    for _i in range(dn):
                        p0 *= float(n_unseen - k_copies - _i) / float(n_unseen - _i)
                    return float(np.clip(1.0 - p0, 0.02, 0.98))

                def _logit(pv: float) -> float:
                    pc = float(np.clip(pv, 0.02, 0.98))
                    return float(np.log(pc / (1.0 - pc)))

                n_ht_unseen = sum(1 for _c in unseen if _c in HANDTRAP_SET)
                p_any_base = _hyp_at_least_one(n_ht_unseen, draw_n=h_cnt)
                any_ht_tilt = float(np.clip(np.exp(0.55 * (_logit(p_any_ht) - _logit(p_any_base))), 0.45, 2.2))
                union_draw_n = h_cnt + (st_cnt if can_set_st else 0)

                for j, code in enumerate(unseen):
                    p_c = self._code_threat_prob(code, tp)
                    if p_c is not None:
                        # P0-4 Fix: SETTABLE_STAPLE_CODES are supervised on hand U set_st in belief.py;
                        # match baseline draw count (h_cnt + st_cnt) to eliminate hand-only hypergeom mismatch.
                        dn_c = union_draw_n if (code in SETTABLE_STAPLE_CODES and st_cnt > 0) else h_cnt
                        p_b = _hyp_at_least_one(unseen_counts.get(code, 1), draw_n=dn_c)
                        w_h[j] *= float(np.clip(np.exp(1.15 * (_logit(p_c) - _logit(p_b))), 0.25, 4.0))
                    if code in HANDTRAP_SET:
                        w_h[j] *= any_ht_tilt
                        if flashed_recent:
                            w_h[j] *= 1.30
                    if code == 27204311:  # Nibiru, the Primal Being
                        if silent_5th:
                            w_h[j] *= 0.12  # 8.2x empirical drop (non-zero to respect Toggle OFF bluffs)
                        elif flashed_5th:
                            w_h[j] *= 2.8
                picked_h = set(self._weighted_sample_indices(w_h, h_cnt, rng).tolist())
                w_hand = [unseen[j] for j in sorted(picked_h)]
                unseen = [unseen[j] for j in range(len(unseen)) if j not in picked_h]
            else:
                w_hand = []

            if can_set_st and st_cnt > 0:
                st_cands = [j for j, c in enumerate(unseen) if self.is_spell_trap.get(c, False)]
                if len(st_cands) >= st_cnt:
                    n_unseen_st = len(unseen)
                    unseen_st_counts: Dict[int, int] = {}
                    for _c in unseen:
                        unseen_st_counts[_c] = unseen_st_counts.get(_c, 0) + 1
                    w_st = np.ones(len(st_cands), dtype=np.float64)
                    for k_i, u_idx in enumerate(st_cands):
                        c = unseen[u_idx]
                        p_c = self._code_threat_prob(c, tp) if c in SETTABLE_STAPLE_CODES else None
                        if p_c is not None and n_unseen_st > 0:
                            kc = unseen_st_counts.get(c, 1)
                            dn_st = min(n_unseen_st, max(1, h_cnt + st_cnt))
                            if kc > n_unseen_st - dn_st:
                                p_b_st = 0.98
                            else:
                                _p0 = 1.0
                                for _ii in range(dn_st):
                                    _p0 *= float(n_unseen_st - kc - _ii) / float(n_unseen_st - _ii)
                                p_b_st = float(np.clip(1.0 - _p0, 0.02, 0.98))
                            pc_c = float(np.clip(p_c, 0.02, 0.98))
                            lo_c = float(np.log(pc_c / (1.0 - pc_c)))
                            lo_b = float(np.log(p_b_st / (1.0 - p_b_st)))
                            # P0-4 Fix: hypergeom-centered log-odds tilt (removed dead constant p_fd_st multiplier)
                            w_st[k_i] *= float(np.clip(np.exp(1.15 * (lo_c - lo_b)), 0.25, 4.0))
                    picked_local = self._weighted_sample_indices(w_st, st_cnt, rng)
                    picked_st = {st_cands[x] for x in picked_local.tolist()}
                    w_st_codes = [unseen[j] for j in sorted(picked_st)]
                    unseen = [unseen[j] for j in range(len(unseen)) if j not in picked_st]
                else:
                    w_st_codes = [unseen[j] for j in st_cands] if st_cands else []
            else:
                w_st_codes = []

            if can_set_st and mz_cnt > 0:
                mz_cands = [j for j, c in enumerate(unseen) if self.is_monster.get(c, False)]
                if len(mz_cands) >= mz_cnt:
                    picked_mz = set(rng.choice(mz_cands, size=mz_cnt, replace=False).tolist())
                    w_mz_codes = [unseen[j] for j in sorted(picked_mz)]
                    unseen = [unseen[j] for j in range(len(unseen)) if j not in picked_mz]
                elif mz_cands:
                    w_mz_codes = [unseen[j] for j in mz_cands]
                else:
                    mon_src = [c for c in self.main_decks[d_name] if self.is_monster.get(c, False)] or self.main_decks[d_name]
                    w_mz_codes = [int(mon_src[int(rng.integers(0, len(mon_src)))]) for _ in range(mz_cnt)]
            else:
                w_mz_codes = []

            w_ex_codes: List[int] = []
            if ex_cnt > 0 and self.extra_decks.get(d_name):
                ex_pool = list(self.extra_decks[d_name])
                for c, cnt in opp_pub_counter.items():
                    removed = 0
                    while removed < cnt and c in ex_pool:
                        ex_pool.remove(c)
                        removed += 1
                if not ex_pool:
                    ex_pool = list(self.extra_decks[d_name])
                rng.shuffle(ex_pool)
                w_ex_codes = [ex_pool[i % len(ex_pool)] for i in range(ex_cnt)]

            rng.shuffle(unseen)
            w_deck = unseen[:dk_cnt]
            hand_list.append(w_hand)
            st_list.append(w_st_codes)
            mzone_list.append(w_mz_codes)
            extra_list.append(w_ex_codes)
            deck_list.append(w_deck)
            seeds.append(int(rng.integers(1, 2**31 - 1)))

        return hand_list, st_list, mzone_list, extra_list, deck_list, seeds


def _slice_obs(obs: dict, idxs: np.ndarray) -> dict:
    return {k: (v[idxs] if v is not None else None) for k, v in obs.items()}


class HybridSearchAgent:
    """
    Two-Stage Adaptive Hybrid Search over YGOSearchSession:
      - Selective Search Gate triggers only on uncertain/branching decisions
      - Stage 0 Coin-Toss (`obs['dyn_'][15] == 1`) passes straight to Policy-Only
      - Stage 1 (Turn <= 1 Going 1st): Gumbel Sequential Halving MCTS (true subset Halving)
      - Stage 2 (Turn 2+ / Going 2nd): Shared-Root Open-World Learned Belief Search
    Optimizations:
      1) Nucleus candidate pruning (`top_p_cand`) cuts wasted tail branches
      2) Dual static JIT buckets (`b_small`, `b_full`) + pre-allocated pad buffers
      3) Active-subset Stage-2 Halving via `sess.step_branches_subset(...)` + parallel `clear_branches()`
      4) Noise floor `q_span_floor` prevents tiny critic variance from flipping strong priors
    """

    def __init__(
        self,
        actor_root,
        actor_masked,
        actor_vars,
        critic,
        critic_vars,
        hl_gauss,
        world_sampler: BeliefWorldSampler,
        tau_p: float = 0.85,
        tau_m: float = 0.50,
        tau_h: float = 0.35,
        m_t1: int = 6,
        k_t1: int = 4,
        d1_t1: int = 2,
        d2_t1: int = 2,
        m_lbs: int = 4,
        k_lbs: int = 4,
        d_lbs: int = 3,
        c_scale: float = 2.0,
        cvar_alpha: float = 0.2,
        max_replay_ms: float = 250.0,
        top_p_cand: float = 0.96,
        q_span_floor: float = 0.30,
        use_subset_halving: bool = True,
        use_dual_bucket_jit: bool = True,
        obs_val_blend: float = 0.0,
        has_obs_value: bool = False,
        use_raw_value_head: Optional[bool] = None,
        use_critic_opp_cond: Optional[bool] = None,
        t1_only: bool = False,
        leaf_value_mode: str = "auto",
        max_root_abs_v: float = 0.88,
        skip_msg_ids: Tuple[int, ...] = (),
    ):
        self.skip_msg_ids = tuple(int(x) for x in skip_msg_ids)
        self.actor_root = actor_root
        self.actor_masked = actor_masked
        self.actor_vars = actor_vars
        self.critic = critic
        self.critic_vars = critic_vars
        self.hl = hl_gauss
        self.sampler = world_sampler
        self.use_raw_value_head = (
            bool(getattr(critic, "use_raw_value_head", False))
            if use_raw_value_head is None
            else bool(use_raw_value_head)
        )
        self.use_critic_opp_cond = (
            bool(getattr(critic, "use_critic_opp_cond", False))
            if use_critic_opp_cond is None
            else bool(use_critic_opp_cond)
        )

        self.tau_p = tau_p
        self.tau_m = tau_m
        self.tau_h = tau_h
        self.m_t1 = m_t1
        self.k_t1 = k_t1
        self.d1_t1 = d1_t1
        self.d2_t1 = d2_t1
        self.m_lbs = m_lbs
        self.k_lbs = k_lbs
        self.d_lbs = d_lbs
        self.c_scale = c_scale
        self.cvar_alpha = cvar_alpha
        self.max_replay_ms = max_replay_ms
        self.top_p_cand = top_p_cand
        self.q_span_floor = q_span_floor
        self.use_subset_halving = use_subset_halving
        self.use_dual_bucket_jit = use_dual_bucket_jit
        self.obs_val_blend = obs_val_blend
        self.has_obs_value = has_obs_value
        self.t1_only = bool(t1_only)
        self.max_root_abs_v = float(max_root_abs_v)
        _cr_type = str(getattr(critic, "critic_rnn_type", "") or getattr(critic, "rnn_type", "gru")).lower()
        self.critic_has_rnn = (_cr_type != "none")
        if leaf_value_mode == "auto":
            # Stateless (no-RNN) PTIE Critic has 0 state mismatch (+0.07 BSS over ObsRawValue);
            # GRU Critics suffer -0.16 BSS collapse at zero-init state, so prefer synchronized Actor-carry ObsRawValue!
            self.leaf_value_mode = "obs_raw_carry" if (self.critic_has_rnn and has_obs_value) else "ptie_critic"
        else:
            self.leaf_value_mode = str(leaf_value_mode)

        self.b_max = max(m_t1 * k_t1, m_lbs * k_lbs)
        self.b_small = min(12, self.b_max)
        buckets = sorted({self.b_small, self.b_max}) if use_dual_bucket_jit else [self.b_max]
        self._buckets = buckets
        self._buf_pools: Dict[int, dict] = {}
        self._vec_pools: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        use_raw_v = self.use_raw_value_head
        use_opp_c = self.use_critic_opp_cond
        use_ov_root = bool(self.has_obs_value and self.max_root_abs_v < 0.999)

        @jax.jit
        def root_forward(obs, rstate, done):
            b_obs = jax.tree.map(lambda x: x[None, ...], obs)
            if use_ov_root:
                rets = actor_root.apply(
                    actor_vars, b_obs, rstate, jnp.array([done]), None,
                    train=False, return_belief=True, return_obs_value=True, return_raw_value=use_raw_v,
                )
                rn, logits, (th_l, dk_l) = rets[0], rets[1], rets[2]
                v_l = rets[4] if (use_raw_v and len(rets) >= 5) else rets[3]
                v_r = hl_gauss.logits_to_value(v_l)[0]
            else:
                rn, logits, (th_l, dk_l) = actor_root.apply(
                    actor_vars, b_obs, rstate, jnp.array([done]), None, train=False, return_belief=True
                )
                v_r = jnp.float32(0.0)
            return rn, logits[0], jax.nn.sigmoid(th_l[0]), jax.nn.softmax(dk_l[0]), v_r

        self._root_forward = root_forward
        self._branch_actor_fns = {}
        self._branch_critic_fns = {}
        self._branch_obs_val_fns = {}

        for b_sz in buckets:
            @jax.jit
            def _b_actor(obs, r_pair, dones, mains):
                rn_pair, logits = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains, train=False, return_belief=False
                )
                return rn_pair, logits.argmax(axis=-1)

            @jax.jit
            def _b_critic(obs, mains):
                n_b = obs["global_"].shape[0]
                rs0 = critic.init_rnn_state(n_b)
                if use_opp_c:
                    oc = (
                        jnp.zeros((n_b, 8), dtype=jnp.float32)
                        .at[:, 0].set(1.0)
                        .at[:, 1].set(mains.astype(jnp.float32))
                    )
                else:
                    oc = None
                c_rets = critic.apply(
                    critic_vars, obs, rs0, None, train=False, return_raw_value=use_raw_v, opp_cond=oc
                )
                # Determinized search branches have oppo_info=True -> PTIE CriticRawValueHead
                v_logits = c_rets[2] if (use_raw_v and len(c_rets) > 2) else c_rets[1]
                return hl_gauss.logits_to_value(v_logits)

            @jax.jit
            def _b_obs_val(obs, r_pair, dones, mains):
                a_rets = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains,
                    train=False, return_belief=False,
                    return_obs_value=True, return_raw_value=use_raw_v,
                )
                # a_rets = (rn_pair, logits, obs_val[, obs_raw_val])
                # P0-2 Fix: RNNAgentP2 returns (rstate, logits, belief=None, obs_val[, obs_raw_val])
                v_logits = a_rets[4] if (use_raw_v and len(a_rets) >= 5 and a_rets[4] is not None) else a_rets[3]
                return hl_gauss.logits_to_value(v_logits)

            self._branch_actor_fns[b_sz] = _b_actor
            self._branch_critic_fns[b_sz] = _b_critic
            self._branch_obs_val_fns[b_sz] = _b_obs_val

    def _select_bucket(self, b: int) -> int:
        for bk in self._buckets:
            if b <= bk:
                return bk
        return self._buckets[-1]

    def _get_tls(self):
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        return tls

    def _pad_obs_into(self, obs: dict, b_size: int) -> dict:
        cur_b = obs["global_"].shape[0]
        if cur_b == b_size:
            return obs
        tls = self._get_tls()
        pools = getattr(tls, "buf_pools", None)
        if pools is None:
            pools = {}
            tls.buf_pools = pools
        pool = pools.get(b_size)
        if pool is None or any(k not in pool for k, v in obs.items() if v is not None):
            pool = {}
            for k, v in obs.items():
                if v is not None:
                    pool[k] = np.zeros((b_size,) + v.shape[1:], dtype=v.dtype)
            pools[b_size] = pool
        for k, v in obs.items():
            if v is not None:
                buf = pool[k]
                buf[:cur_b] = v
                buf[cur_b:] = 0
        return pool

    def _pad_dones_mains(self, dones: np.ndarray, mains: np.ndarray, b_size: int) -> Tuple[np.ndarray, np.ndarray]:
        cur_b = dones.shape[0]
        if cur_b == b_size:
            return dones, mains
        tls = self._get_tls()
        vpools = getattr(tls, "vec_pools", None)
        if vpools is None:
            vpools = {}
            tls.vec_pools = vpools
        pair = vpools.get(b_size)
        if pair is None:
            pair = (np.zeros(b_size, dtype=bool), np.ones(b_size, dtype=bool))
            vpools[b_size] = pair
        d_buf, m_buf = pair
        d_buf[:cur_b] = dones
        d_buf[cur_b:] = False
        m_buf[:cur_b] = mains
        m_buf[cur_b:] = True
        return d_buf, m_buf

    def init_rnn_state(self, batch_size: int = 1):
        return jax.device_put(self.actor_root.init_rnn_state(batch_size))

    def should_trigger(self, root_logits: np.ndarray) -> Tuple[bool, np.ndarray, float, float, float]:
        legal = root_logits > -1e6
        n_legal = int(np.sum(legal))
        if n_legal < 2:
            probs = np.zeros_like(root_logits)
            probs[int(np.argmax(root_logits))] = 1.0
            return False, probs, 1.0, 1.0, 0.0
        safe_l = np.where(legal, root_logits - np.max(root_logits[legal]), -1e9)
        exp_l = np.where(legal, np.exp(np.clip(safe_l, -40.0, 0.0)), 0.0)
        probs = exp_l / max(float(exp_l.sum()), 1e-12)
        sorted_p = np.sort(probs[legal])[::-1]
        top1 = float(sorted_p[0])
        margin = float(sorted_p[0] - sorted_p[1])
        ent = -float(np.sum(np.where(probs > 1e-12, probs * np.log(np.maximum(probs, 1e-12)), 0.0)))
        trig = (top1 < self.tau_p) or (margin < self.tau_m) or (ent > self.tau_h)
        return trig, probs, top1, margin, ent

    def _eval_leaves(self, cur: dict, term_seen: np.ndarray, term_val: np.ndarray, my_side: int, rs_b=None) -> np.ndarray:
        B = len(cur["dones"])
        bk = self._select_bucket(B)
        obs_pad = self._pad_obs_into(cur["obs"], bk)
        tp_arr = np.asarray(cur["to_plays"], dtype=np.int32)
        dones_b, mains_b = self._pad_dones_mains(
            np.asarray(cur["dones"], dtype=bool),
            tp_arr == my_side,
            bk,
        )
        if self.leaf_value_mode == "obs_raw_carry" and rs_b is not None and self.has_obs_value:
            v_raw = np.asarray(
                self._branch_obs_val_fns[bk](obs_pad, rs_b, jnp.asarray(dones_b), jnp.asarray(mains_b)),
                dtype=np.float32,
            )[:B]
        else:
            v_raw = np.asarray(self._branch_critic_fns[bk](obs_pad, jnp.asarray(mains_b)), dtype=np.float32)[:B]
        leaf_v = np.where(tp_arr == my_side, v_raw, -v_raw)
        return np.where(term_seen, term_val, leaf_v)

    def _pad_rstate_pair(self, rs_pair, bk: int):
        r_my, r_opp = rs_pair
        cur_b = jax.tree.leaves(r_my)[0].shape[0]
        if cur_b == bk:
            return rs_pair
        pad = bk - cur_b
        return jax.tree.map(lambda x: jnp.pad(x, ((0, pad), (0, 0))), rs_pair)

    def _step_rollout(
        self,
        sess,
        cur: dict,
        rs_pair,
        term_seen: np.ndarray,
        term_val: np.ndarray,
        ply1_wins: np.ndarray,
        my_side: int,
        extra_plies: int,
        record_initial: bool = False,
        active_indices: Optional[List[int]] = None,
    ):
        B = len(cur["dones"])
        bk = self._select_bucket(B)

        def _record_done(out, is_ply1: bool = False):
            d_arr = np.asarray(out["dones"], dtype=bool)
            w_arr = np.asarray(out["winners"], dtype=np.int32)
            for i in range(B):
                if d_arr[i] and not term_seen[i]:
                    term_seen[i] = True
                    if w_arr[i] == 0 or w_arr[i] == 1:
                        won = (w_arr[i] == my_side)
                        term_val[i] = 1.0 if won else -1.0
                        if is_ply1 and won:
                            ply1_wins[i] = True
                    else:
                        term_val[i] = 0.0

        if record_initial:
            _record_done(cur, is_ply1=True)

        rs_b = self._pad_rstate_pair(rs_pair, bk)
        actor_fn = self._branch_actor_fns[bk]

        for _ in range(extra_plies):
            if np.all(term_seen):
                break
            dones_b, mains_b = self._pad_dones_mains(
                np.asarray(cur["dones"], dtype=bool),
                np.asarray(cur["to_plays"], dtype=np.int32) == my_side,
                bk,
            )
            obs_pad = self._pad_obs_into(cur["obs"], bk)
            rs_b, acts_j = actor_fn(obs_pad, rs_b, jnp.asarray(dones_b), jnp.asarray(mains_b))
            acts_list = np.asarray(acts_j[:B], dtype=np.int32).tolist()
            if active_indices is not None:
                cur = sess.step_branches_subset(active_indices, acts_list)
            else:
                cur = sess.step_branches(acts_list)
            _record_done(cur, is_ply1=False)

        vals = self._eval_leaves(cur, term_seen, term_val, my_side, rs_b=rs_b)
        rs_trim = jax.tree.map(lambda x: x[:B], rs_b)
        return cur, rs_trim, term_seen, term_val, ply1_wins, vals

    def select_action(
        self,
        sess,
        obs: dict,
        rstate,
        done: bool,
        my_side: int,
        num_options: int,
        rng: np.random.Generator,
        gumbel_temp: float = 0.0,
    ) -> Tuple[jax.Array, int, np.ndarray, float, dict]:
        t0 = time.perf_counter()
        rs_next, root_logits_j, th_p_j, dk_p_j, v_root_j = self._root_forward(obs, rstate, done)
        root_logits = np.asarray(root_logits_j, dtype=np.float32)
        v_root = float(v_root_j)
        trig, prior_probs, top1, margin, ent = self.should_trigger(root_logits)

        greedy_act = int(np.argmax(root_logits))
        meta = {
            "triggered": False,
            "greedy_act": greedy_act,
            "chosen_act": greedy_act,
            "top1_prob": top1,
            "margin": margin,
            "entropy": ent,
            "root_v": round(v_root, 4),
            "stage": "none",
            "search_ms": 0.0,
        }
        if ("dyn_" in obs) and (obs["dyn_"] is not None) and (int(obs["dyn_"][15]) == 1):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "coin_toss_passthrough"}
        if self.skip_msg_ids and ("actions_" in obs) and (obs["actions_"] is not None):
            if int(obs["actions_"][0, 3]) in self.skip_msg_ids:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "msg_id_skip"}
        if not trig or done:
            return rs_next, greedy_act, prior_probs, v_root, meta
        if self.has_obs_value and self.max_root_abs_v < 0.999 and abs(v_root) > self.max_root_abs_v:
            # Never skip winning Battle Phase / Lethal windows (3..7=Battle; act 6/7=Attack, ph_chg 1=ToBP)
            phase_now = int(obs["global_"][5]) if ("global_" in obs and obs["global_"] is not None) else 0
            a_raw = np.asarray(obs["actions_"]) if ("actions_" in obs and obs["actions_"] is not None) else None
            in_lethal_win = (v_root > 0.0) and (
                (3 <= phase_now <= 7)
                or (a_raw is not None and bool(np.any((a_raw[:, 4] == 6) | (a_raw[:, 4] == 7) | (a_raw[:, 7] == 1))))
            )
            if not in_lethal_win:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "decided_skip"}

        ps = sess.get_public_state(my_side)
        if (
            (int(ps.get("opp_set_st_count", 0)) > 0 or int(ps.get("opp_set_mzone_count", 0)) > 0)
            and not bool(ps.get("can_replace_set_st", False))
        ):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "unsafe_set_skip"}
        if float(ps.get("cum_replay_ms", 0.0)) > self.max_replay_ms:
            return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "replay_budget_skip"}
        turn = int(ps["turn"])
        first_seat = int(ps.get("first_seat", -1))
        if first_seat in (0, 1):
            is_t1_first = (turn <= 1) and (first_seat == my_side)
        else:
            is_t1_first = (turn <= 1) and (int(obs["global_"][6]) == 1)

        legal_idxs = np.where(root_logits > -1e6)[0]
        if len(legal_idxs) < 2:
            return rs_next, greedy_act, prior_probs, 0.0, meta

        scores_cand = root_logits[legal_idxs]
        if gumbel_temp > 0.0:
            u = np.clip(rng.uniform(1e-6, 1.0 - 1e-6, size=len(legal_idxs)), 1e-6, 1.0 - 1e-6)
            gumbel = -np.log(-np.log(u))
            scores_cand = scores_cand + gumbel_temp * gumbel
        order = np.argsort(-scores_cand)

        if is_t1_first:
            m_cap = min(len(legal_idxs), self.m_t1)
            K = self.k_t1
            stage = "gumbel_t1"
            d1, d2 = self.d1_t1, self.d2_t1
        else:
            if self.t1_only:
                return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "t1_only_skip"}
            m_cap = min(len(legal_idxs), self.m_lbs)
            K = self.k_lbs
            stage = "lbs"
            d1, d2 = self.d_lbs - 1, 0

        if gumbel_temp <= 0.0 and self.top_p_cand < 1.0 and m_cap > 2:
            sorted_probs = prior_probs[legal_idxs[order[:m_cap]]]
            cump = np.cumsum(sorted_probs)
            m_nuc = int(np.searchsorted(cump, self.top_p_cand)) + 1
            m = max(2, min(m_cap, m_nuc))
        else:
            m = m_cap

        cand_acts = [int(legal_idxs[i]) for i in order[:m]]
        th_p = np.asarray(th_p_j, dtype=np.float32)
        dk_p = np.asarray(dk_p_j, dtype=np.float32)
        tog_dyn = (
            (int(obs["dyn_"][22]), int(obs["dyn_"][23]))
            if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24)
            else None
        )
        wh, wst, wmz, wex, wdk, wseeds = self.sampler.sample_worlds_full(ps, dk_p, th_p, K, rng, toggle_dyn=tog_dyn)

        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in cand_acts:
            for k_i in range(K):
                b_hands.append(wh[k_i])
                b_sts.append(wst[k_i])
                b_mzs.append(wmz[k_i])
                b_exs.append(wex[k_i])
                b_dks.append(wdk[k_i])
                b_seeds.append(wseeds[k_i])
                b_roots.append(a_i)

        B = len(b_roots)
        t_spawn0 = time.perf_counter()
        spawn_out = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        spawn_ms = (time.perf_counter() - t_spawn0) * 1000.0

        # Initialize 2-player RNN pair on exact B: r_my carries root memory post-root-forward
        r_my_b = jnp.broadcast_to(rs_next, (B, rs_next.shape[-1]))
        r_opp_b = jnp.zeros_like(r_my_b)
        rs_pair = (r_my_b, r_opp_b)
        term_seen = np.zeros(B, dtype=bool)
        term_val = np.zeros(B, dtype=np.float32)
        ply1_wins = np.zeros(B, dtype=bool)

        cur, rs_pair, term_seen, term_val, ply1_wins, vals1 = self._step_rollout(
            sess, spawn_out, rs_pair, term_seen, term_val, ply1_wins, my_side, extra_plies=d1, record_initial=True
        )
        vals_mat = vals1.reshape((m, K))
        wins_mat = ply1_wins.reshape((m, K))
        q1 = (1.0 - self.cvar_alpha) * np.mean(vals_mat, axis=1) + self.cvar_alpha * np.min(vals_mat, axis=1)

        if d2 > 0 and m > 2:
            keep_m = max(2, (m + 1) // 2)
            top_indices = np.argsort(-q1)[:keep_m]
            if self.use_subset_halving and hasattr(sess, "step_branches_subset"):
                sub_pos_list = [int(a_i) * K + k_i for a_i in top_indices for k_i in range(K)]
                sub_pos_np = np.asarray(sub_pos_list, dtype=np.int32)
                sub_cur = {
                    "obs": _slice_obs(cur["obs"], sub_pos_np),
                    "rewards": cur["rewards"][sub_pos_np],
                    "dones": cur["dones"][sub_pos_np],
                    "to_plays": cur["to_plays"][sub_pos_np],
                    "winners": cur["winners"][sub_pos_np],
                    "num_options": cur["num_options"][sub_pos_np],
                    "ok": cur["ok"][sub_pos_np],
                }
                sub_rs = jax.tree.map(lambda x: x[jnp.asarray(sub_pos_np)], rs_pair)
                _, _, _, _, _, vals2_sub = self._step_rollout(
                    sess,
                    sub_cur,
                    sub_rs,
                    term_seen[sub_pos_np].copy(),
                    term_val[sub_pos_np].copy(),
                    ply1_wins[sub_pos_np].copy(),
                    my_side,
                    extra_plies=d2,
                    record_initial=False,
                    active_indices=sub_pos_list,
                )
                vals2_mat = vals2_sub.reshape((keep_m, K))
                q2_sub = (1.0 - self.cvar_alpha) * np.mean(vals2_mat, axis=1) + self.cvar_alpha * np.min(vals2_mat, axis=1)
                q_scores = q1.copy()
                for local_idx, orig_idx in enumerate(top_indices):
                    q_scores[orig_idx] = q2_sub[local_idx]
            else:
                _, _, _, _, _, vals2 = self._step_rollout(
                    sess, cur, rs_pair, term_seen, term_val, ply1_wins, my_side, extra_plies=d2, record_initial=False
                )
                vals2_mat = vals2.reshape((m, K))
                q2_all = (1.0 - self.cvar_alpha) * np.mean(vals2_mat, axis=1) + self.cvar_alpha * np.min(vals2_mat, axis=1)
                q_scores = q1.copy()
                for idx in top_indices:
                    q_scores[idx] = q2_all[idx]
        else:
            q_scores = q1

        sess.clear_branches()

        all_win = np.all(wins_mat, axis=1)
        if np.any(all_win):
            best_pos = int(np.argmax(all_win.astype(np.float32) * 100.0 + q_scores))
            chosen_act = cand_acts[best_pos]
            pi_search = np.zeros_like(prior_probs)
            pi_search[chosen_act] = 1.0
            meta.update({
                "triggered": True,
                "chosen_act": chosen_act,
                "stage": stage + "_lethal",
                "search_ms": (time.perf_counter() - t0) * 1000.0,
                "spawn_ms": round(spawn_ms, 2),
                "turn": turn,
                "step_count": int(ps.get("step_count", 0)),
                "q_scores": [float(x) for x in q_scores],
                "cand_acts": cand_acts,
            })
            return rs_next, chosen_act, pi_search, float(q_scores[best_pos]), meta

        q_min, q_max = float(np.min(q_scores)), float(np.max(q_scores))
        q_span = max(q_max - q_min, self.q_span_floor)
        q_norm = (q_scores - np.mean(q_scores)) / q_span

        imp_logits = root_logits.copy()
        cand_l0 = root_logits[cand_acts]
        cand_imp = cand_l0 + self.c_scale * q_norm
        imp_logits[cand_acts] = cand_imp

        legal_mask = imp_logits > -1e6
        shift_l = np.where(legal_mask, imp_logits - np.max(imp_logits[legal_mask]), -1e9)
        exp_imp = np.where(legal_mask, np.exp(np.clip(shift_l, -40.0, 0.0)), 0.0)
        pi_search = exp_imp / max(float(exp_imp.sum()), 1e-12)

        chosen_act = cand_acts[int(np.argmax(cand_imp))]
        meta.update({
            "triggered": True,
            "chosen_act": chosen_act,
            "stage": stage,
            "search_ms": (time.perf_counter() - t0) * 1000.0,
            "spawn_ms": round(spawn_ms, 2),
            "turn": turn,
            "step_count": int(ps.get("step_count", 0)),
            "q_scores": [float(x) for x in q_scores],
            "cand_acts": cand_acts,
        })
        return rs_next, chosen_act, pi_search, float(np.max(q_scores)), meta


def build_selection_aligned_exit_pi(
    prior_probs: np.ndarray,
    cand_acts: List[int],
    q_scores: np.ndarray,
    c_prior: float,
    exit_temp: float = 0.035,
    q_temp_legacy: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build ExIt distillation target strictly order-aligned with live search selection.

    Live selection maximizes `final_scores = q_scores + c_prior * log(prior_probs[cand_acts])`.
    Previously, `imp_logits = (q_scores - max)/q_temp + log_p` amplified log-prior weight by
    `q_temp / c_prior` (2.5x-5.0x), inverting rankings on low-prior search discoveries.
    Using `softmax((final_scores - max)/exit_temp)` strictly preserves `argmax(pi_search) == chosen_act`.
    Returns `(pi_search, pi_search_legacy, final_scores, chosen_act)`.
    """
    q_arr = np.asarray(q_scores, dtype=np.float64)
    log_p = np.log(np.maximum(np.asarray(prior_probs, dtype=np.float64)[cand_acts], 1e-8))
    final_scores = q_arr + float(c_prior) * log_p
    best_pos = int(np.argmax(final_scores))
    chosen_act = int(cand_acts[best_pos])

    et = max(float(exit_temp), 1e-4)
    imp_logits = (final_scores - float(np.max(final_scores))) / et
    imp_e = np.exp(np.clip(imp_logits, -40.0, 0.0))
    imp_p = imp_e / max(float(imp_e.sum()), 1e-12)
    pi_search = np.zeros_like(prior_probs, dtype=np.float32)
    for idx_c, act_c in enumerate(cand_acts):
        pi_search[int(act_c)] = np.float32(imp_p[idx_c])

    leg_logits = (q_arr - float(np.max(q_arr))) / max(float(q_temp_legacy), 1e-3) + log_p
    leg_logits = leg_logits - float(np.max(leg_logits))
    leg_e = np.exp(np.clip(leg_logits, -40.0, 0.0))
    leg_p = leg_e / max(float(leg_e.sum()), 1e-12)
    pi_legacy = np.zeros_like(prior_probs, dtype=np.float32)
    for idx_c, act_c in enumerate(cand_acts):
        pi_legacy[int(act_c)] = np.float32(leg_p[idx_c])

    return pi_search, pi_legacy, final_scores.astype(np.float32), chosen_act


class MultiDepthTreeSearchAgent(HybridSearchAgent):
    """
    Phase 3C-v2: Zero-Recompile Multi-Depth Expectiminimax / Beam-PUCT Tree Search.

    Spawns `F` parallel copies per `(root_action a_i, belief_world w_k)` in a single
    `spawn_determinized_branches` call, skips trivial forced moves (`top1 >= fork_tau`),
    and dynamically splits active slot groups at genuine decision forks into binary subtrees:
      - MAX backup at our own decision forks (discovers multi-ply combo follow-ups)
      - Risk-sensitive Soft-Minimax backup at opponent forks (plays around Ash/Imperm/Nibiru)
      - Leaf evaluation via stateless 2L PTIE Critic (`CriticBSS ~0.76`, `0.000` carry mismatch)
      - Direct calibrated Q-value selection `Q_tree(a) + c_prior * log_pi(a)` + ExIt targets.
    """

    def __init__(
        self,
        *args,
        tree_forks: int = 4,
        tree_plies: int = 6,
        fork_tau: float = 0.88,
        c_prior: float = 0.04,
        opp_pessimism: float = 0.50,
        q_temp: float = 0.10,
        exit_temp: float = 0.035,
        dynamic_risk: bool = False,
        risk_v_hi: float = 0.55,
        risk_v_lo: float = -0.55,
        t1_deep_combo: bool = False,
        **kwargs,
    ):
        self.tree_forks = max(1, int(tree_forks))
        self.tree_plies = max(1, int(tree_plies))
        self.fork_tau = float(fork_tau)
        self.c_prior = float(c_prior)
        self.opp_pessimism = float(opp_pessimism)
        self.q_temp = float(q_temp)
        self.exit_temp = float(exit_temp)
        self.dynamic_risk = bool(dynamic_risk)
        self.risk_v_hi = float(risk_v_hi)
        self.risk_v_lo = float(risk_v_lo)
        self.t1_deep_combo = bool(t1_deep_combo)
        super().__init__(*args, **kwargs)

        # Override static JIT buckets to accommodate B = m * K (lazy root) .. m * K * tree_forks
        b_init = max(self.m_t1 * self.k_t1, self.m_lbs * self.k_lbs)
        self.b_max = b_init * self.tree_forks
        self.b_small = min(max(16, 2 * self.k_lbs * self.tree_forks), self.b_max)
        buckets = sorted({b_init, self.b_small, self.b_max}) if self.use_dual_bucket_jit else [self.b_max]
        self._buckets = buckets
        self._buf_pools = {}
        self._vec_pools = {}
        self._branch_actor_logits_fns = {}
        self._branch_critic_fns = {}
        self._branch_obs_val_fns = {}

        actor_masked = self.actor_masked
        actor_vars = self.actor_vars
        critic = self.critic
        critic_vars = self.critic_vars
        hl_gauss = self.hl
        use_raw_v = self.use_raw_value_head
        use_opp_c = self.use_critic_opp_cond

        for b_sz in buckets:
            @jax.jit
            def _b_actor_logits(obs, r_pair, dones, mains):
                rn_pair, logits = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains, train=False, return_belief=False
                )
                return rn_pair, logits

            @jax.jit
            def _b_critic(obs, mains):
                n_b = obs["global_"].shape[0]
                rs0 = critic.init_rnn_state(n_b)
                if use_opp_c:
                    oc = (
                        jnp.zeros((n_b, 8), dtype=jnp.float32)
                        .at[:, 0].set(1.0)
                        .at[:, 1].set(mains.astype(jnp.float32))
                    )
                else:
                    oc = None
                c_rets = critic.apply(
                    critic_vars, obs, rs0, None, train=False, return_raw_value=use_raw_v, opp_cond=oc
                )
                v_logits = c_rets[2] if (use_raw_v and len(c_rets) > 2) else c_rets[1]
                return hl_gauss.logits_to_value(v_logits)

            @jax.jit
            def _b_obs_val(obs, r_pair, dones, mains):
                a_rets = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains,
                    train=False, return_belief=False,
                    return_obs_value=True, return_raw_value=use_raw_v,
                )
                # P0-2 Fix: RNNAgentP2 returns (rstate, logits, belief=None, obs_val[, obs_raw_val])
                v_logits = a_rets[4] if (use_raw_v and len(a_rets) >= 5 and a_rets[4] is not None) else a_rets[3]
                return hl_gauss.logits_to_value(v_logits)

            self._branch_actor_logits_fns[b_sz] = _b_actor_logits
            self._branch_critic_fns[b_sz] = _b_critic
            self._branch_obs_val_fns[b_sz] = _b_obs_val

    def select_action(
        self,
        sess,
        obs: dict,
        rstate,
        done: bool,
        my_side: int,
        num_options: int,
        rng: np.random.Generator,
        gumbel_temp: float = 0.0,
    ) -> Tuple[jax.Array, int, np.ndarray, float, dict]:
        t0 = time.perf_counter()
        rs_next, root_logits_j, th_p_j, dk_p_j, v_root_j = self._root_forward(obs, rstate, done)
        root_logits = np.asarray(root_logits_j, dtype=np.float32)
        v_root = float(v_root_j)
        trig, prior_probs, top1, margin, ent = self.should_trigger(root_logits)

        greedy_act = int(np.argmax(root_logits))
        meta = {
            "triggered": False,
            "greedy_act": greedy_act,
            "chosen_act": greedy_act,
            "top1_prob": top1,
            "margin": margin,
            "entropy": ent,
            "root_v": round(v_root, 4),
            "stage": "none",
            "search_ms": 0.0,
            "max_forks": 0,
            "min_forks": 0,
        }
        if ("dyn_" in obs) and (obs["dyn_"] is not None) and (int(obs["dyn_"][15]) == 1):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "coin_toss_passthrough"}
        if self.skip_msg_ids and ("actions_" in obs) and (obs["actions_"] is not None):
            if int(obs["actions_"][0, 3]) in self.skip_msg_ids:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "msg_id_skip"}
        if not trig or done:
            return rs_next, greedy_act, prior_probs, v_root, meta
        if self.has_obs_value and self.max_root_abs_v < 0.999 and abs(v_root) > self.max_root_abs_v:
            # Never skip winning Battle Phase / Lethal windows (3..7=Battle; act 6/7=Attack, ph_chg 1=ToBP)
            phase_now = int(obs["global_"][5]) if ("global_" in obs and obs["global_"] is not None) else 0
            a_raw = np.asarray(obs["actions_"]) if ("actions_" in obs and obs["actions_"] is not None) else None
            in_lethal_win = (v_root > 0.0) and (
                (3 <= phase_now <= 7)
                or (a_raw is not None and bool(np.any((a_raw[:, 4] == 6) | (a_raw[:, 4] == 7) | (a_raw[:, 7] == 1))))
            )
            if not in_lethal_win:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "decided_skip"}

        ps = sess.get_public_state(my_side)
        if (
            (int(ps.get("opp_set_st_count", 0)) > 0 or int(ps.get("opp_set_mzone_count", 0)) > 0)
            and not bool(ps.get("can_replace_set_st", False))
        ):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "unsafe_set_skip"}
        if float(ps.get("cum_replay_ms", 0.0)) > self.max_replay_ms:
            return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "replay_budget_skip"}
        turn = int(ps["turn"])
        first_seat = int(ps.get("first_seat", -1))
        if first_seat in (0, 1):
            is_t1_first = (turn <= 1) and (first_seat == my_side)
        else:
            is_t1_first = (turn <= 1) and (int(obs["global_"][6]) == 1)

        legal_idxs = np.where(root_logits > -1e6)[0]
        if len(legal_idxs) < 2:
            return rs_next, greedy_act, prior_probs, 0.0, meta

        scores_cand = root_logits[legal_idxs]
        if gumbel_temp > 0.0:
            u = np.clip(rng.uniform(1e-6, 1.0 - 1e-6, size=len(legal_idxs)), 1e-6, 1.0 - 1e-6)
            gumbel = -np.log(-np.log(u))
            scores_cand = scores_cand + gumbel_temp * gumbel
        order = np.argsort(-scores_cand)

        if is_t1_first:
            m_cap = min(len(legal_idxs), self.m_t1)
            K = min(self.k_t1, 3) if self.t1_deep_combo else self.k_t1
            eff_plies = max(self.tree_plies, 10) if self.t1_deep_combo else self.tree_plies
            stage = "tree_v2_t1"
        else:
            if self.t1_only:
                return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "t1_only_skip"}
            m_cap = min(len(legal_idxs), self.m_lbs)
            K = self.k_lbs
            eff_plies = self.tree_plies
            stage = "tree_v2_mid"

        if gumbel_temp <= 0.0 and self.top_p_cand < 1.0 and m_cap > 2:
            sorted_probs = prior_probs[legal_idxs[order[:m_cap]]]
            cump = np.cumsum(sorted_probs)
            m_nuc = int(np.searchsorted(cump, self.top_p_cand)) + 1
            m = max(2, min(m_cap, m_nuc))
        else:
            m = m_cap

        cand_acts = [int(legal_idxs[i]) for i in order[:m]]
        is_t1_under_mc = bool(
            is_t1_first and "dyn_" in obs and obs["dyn_"].shape[-1] > 30 and (int(obs["dyn_"][30]) & 0x0A) != 0
        )
        if is_t1_under_mc and len(cand_acts) < len(legal_idxs) and "actions_" in obs:
            # P0-5 Fix: Under Maxx "C" / Fuwalos on T1, ALWAYS guarantee End Phase (phase==3) or Cancel (act==9)
            # is evaluated in cand_acts so greedy prior never prunes the stop/pass line!
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            cand_set = set(cand_acts)
            for idx_o in order[m:]:
                ai = int(legal_idxs[idx_o])
                if ai < a_arr.shape[0] and (int(a_arr[ai, 7]) == 3 or int(a_arr[ai, 4]) == 9) and ai not in cand_set:
                    cand_acts[-1] = ai
                    break
        if self.t1_deep_combo and is_t1_first and (not is_t1_under_mc) and len(cand_acts) < len(legal_idxs) and "actions_" in obs:
            # Wave 5 Turn-1 Combo Discovery: guarantee highest-prior missed SpSummon/Summon/Activate extender is expanded!
            # Exact ActionAct enum (ygopro.h): 3=SpSummon, 4=Summon, 8=Activate
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            cand_set = set(cand_acts)
            for idx_o in order[m:]:
                ai = int(legal_idxs[idx_o])
                if ai < a_arr.shape[0] and int(a_arr[ai, 4]) in (3, 4, 8) and ai not in cand_set:
                    if len(cand_acts) < m_cap:
                        cand_acts.append(ai)
                        m = len(cand_acts)
                    else:
                        cand_acts[-1] = ai
                    break
        th_p = np.asarray(th_p_j, dtype=np.float32)
        dk_p = np.asarray(dk_p_j, dtype=np.float32)
        tog_dyn = (
            (int(obs["dyn_"][22]), int(obs["dyn_"][23]))
            if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24)
            else None
        )
        wh, wst, wmz, wex, wdk, wseeds = self.sampler.sample_worlds_full(ps, dk_p, th_p, K, rng, toggle_dyn=tog_dyn)

        F = self.tree_forks
        use_lazy = (F > 1) and hasattr(sess, "clone_branches") and hasattr(sess, "step_branches_subset")
        if use_lazy:
            return self._select_action_lazy_tree(
                sess=sess, my_side=my_side, rs_next=rs_next, prior_probs=prior_probs,
                v_root=v_root, cand_acts=cand_acts, wh=wh, wst=wst, wmz=wmz, wex=wex,
                wdk=wdk, wseeds=wseeds, K=K, F=F, eff_plies=eff_plies, stage=stage,
                turn=turn, ps=ps, meta=meta, t0=t0, is_t1_under_mc=is_t1_under_mc,
            )

        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in cand_acts:
            for k_i in range(K):
                for _ in range(F):
                    b_hands.append(wh[k_i])
                    b_sts.append(wst[k_i])
                    b_mzs.append(wmz[k_i])
                    b_exs.append(wex[k_i])
                    b_dks.append(wdk[k_i])
                    b_seeds.append(wseeds[k_i])
                    b_roots.append(a_i)

        B = len(b_roots)
        t_spawn0 = time.perf_counter()
        cur = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        spawn_ms = (time.perf_counter() - t_spawn0) * 1000.0

        bk = self._select_bucket(B)
        r_my_b = jnp.broadcast_to(rs_next, (B, rs_next.shape[-1]))
        r_opp_b = jnp.zeros_like(r_my_b)
        rs_b = self._pad_rstate_pair((r_my_b, r_opp_b), bk)

        term_seen = np.zeros(B, dtype=bool)
        term_val = np.zeros(B, dtype=np.float32)

        def _record_done(out):
            d_arr = np.asarray(out["dones"], dtype=bool)
            w_arr = np.asarray(out["winners"], dtype=np.int32)
            for i in range(B):
                if d_arr[i] and not term_seen[i]:
                    term_seen[i] = True
                    if w_arr[i] == 0 or w_arr[i] == 1:
                        term_val[i] = 1.0 if (w_arr[i] == my_side) else -1.0
                    else:
                        term_val[i] = 0.0

        _record_done(cur)

        # Each (a_i, w_k) root pair starts with node_id = a_i * K + k_i owning F identical slots
        active_groups: List[Tuple[int, List[int]]] = [
            (gid, list(range(gid * F, (gid + 1) * F))) for gid in range(m * K)
        ]
        final_leaf_groups: Dict[int, List[int]] = {}
        fork_records: List[Tuple[int, int, int, bool, float, float]] = []
        next_nid = m * K
        n_max_forks = 0
        n_min_forks = 0

        actor_logits_fn = self._branch_actor_logits_fns[bk]
        for _ply in range(eff_plies):
            if np.all(term_seen):
                break
            tp_arr = np.asarray(cur["to_plays"], dtype=np.int32)
            dones_b, mains_b = self._pad_dones_mains(
                np.asarray(cur["dones"], dtype=bool),
                tp_arr == my_side,
                bk,
            )
            obs_pad = self._pad_obs_into(cur["obs"], bk)
            rs_b, logits_j = actor_logits_fn(obs_pad, rs_b, jnp.asarray(dones_b), jnp.asarray(mains_b))
            logits_np = np.asarray(logits_j[:B], dtype=np.float32)

            acts_list = [0] * B
            next_groups: List[Tuple[int, List[int]]] = []
            for nid, slots in active_groups:
                s0 = slots[0]
                if term_seen[s0]:
                    final_leaf_groups[nid] = slots
                    continue
                row_l = logits_np[s0]
                legal_s = np.where(row_l > -1e6)[0]
                if len(legal_s) == 0:
                    acts_list[s0] = 0
                    next_groups.append((nid, slots))
                    continue
                if len(legal_s) == 1:
                    a1 = int(legal_s[0])
                    for s in slots:
                        acts_list[s] = a1
                    next_groups.append((nid, slots))
                    continue
                l_leg = row_l[legal_s]
                l_shift = l_leg - float(np.max(l_leg))
                e_leg = np.exp(np.clip(l_shift, -40.0, 0.0))
                p_leg = e_leg / max(float(e_leg.sum()), 1e-12)
                top2_ord = np.argsort(-p_leg)[:2]
                a1 = int(legal_s[top2_ord[0]])
                a2 = int(legal_s[top2_ord[1]])
                p1 = float(p_leg[top2_ord[0]])
                p2 = float(p_leg[top2_ord[1]])

                if len(slots) >= 2 and p1 < self.fork_tau:
                    mid = len(slots) // 2
                    s_left = slots[:mid]
                    s_right = slots[mid:]
                    for s in s_left:
                        acts_list[s] = a1
                    for s in s_right:
                        acts_list[s] = a2
                    c0 = next_nid
                    c1 = next_nid + 1
                    next_nid += 2
                    is_mine = bool(tp_arr[s0] == my_side)
                    if is_mine:
                        n_max_forks += 1
                    else:
                        n_min_forks += 1
                    p_sum = max(p1 + p2, 1e-12)
                    fork_records.append((nid, c0, c1, is_mine, p1 / p_sum, p2 / p_sum))
                    next_groups.append((c0, s_left))
                    next_groups.append((c1, s_right))
                else:
                    for s in slots:
                        acts_list[s] = a1
                    next_groups.append((nid, slots))

            cur = sess.step_branches(acts_list)
            _record_done(cur)
            active_groups = next_groups

        leaf_vals = self._eval_leaves(cur, term_seen, term_val, my_side, rs_b=rs_b)
        sess.clear_branches()

        node_val: Dict[int, float] = {}
        for nid, slots in active_groups:
            node_val[nid] = float(np.mean(leaf_vals[slots]))
        for nid, slots in final_leaf_groups.items():
            node_val[nid] = float(np.mean(leaf_vals[slots]))
        return self._finalize_tree_backup(
            node_val, fork_records, cand_acts, K, prior_probs, v_root, rs_next,
            stage, turn, ps, meta, t0, spawn_ms, n_max_forks, n_min_forks, n_branches=B,
        )

    def _select_action_lazy_tree(
        self, sess, my_side, rs_next, prior_probs, v_root, cand_acts,
        wh, wst, wmz, wex, wdk, wseeds, K, F, eff_plies, stage, turn, ps, meta, t0,
        is_t1_under_mc: bool = False,
    ):
        m = len(cand_acts)
        B0 = m * K
        B_cap = B0 * F
        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in cand_acts:
            for k_i in range(K):
                b_hands.append(wh[k_i]); b_sts.append(wst[k_i]); b_mzs.append(wmz[k_i])
                b_exs.append(wex[k_i]); b_dks.append(wdk[k_i]); b_seeds.append(wseeds[k_i])
                b_roots.append(a_i)

        t_sp0 = time.perf_counter()
        cur0 = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        spawn_ms = (time.perf_counter() - t_sp0) * 1000.0

        obs_cur = {k: np.zeros((B_cap,) + v.shape[1:], dtype=v.dtype) for k, v in cur0["obs"].items()}
        for k, v in cur0["obs"].items():
            obs_cur[k][:B0] = v
        dones_cur = np.zeros(B_cap, dtype=bool)
        tp_cur = np.zeros(B_cap, dtype=np.int32)
        win_cur = np.zeros(B_cap, dtype=np.int32)
        dones_cur[:B0] = np.asarray(cur0["dones"], dtype=bool)
        tp_cur[:B0] = np.asarray(cur0["to_plays"], dtype=np.int32)
        win_cur[:B0] = np.asarray(cur0["winners"], dtype=np.int32)
        cur_B = B0

        rs_dtype = rs_next.dtype
        rs_dim = int(rs_next.shape[-1])
        rs_my = np.zeros((B_cap, rs_dim), dtype=np.float32)
        rs_opp = np.zeros((B_cap, rs_dim), dtype=np.float32)
        rs_my[:B0] = np.asarray(rs_next, dtype=np.float32)

        term_seen = np.zeros(B_cap, dtype=bool)
        term_val = np.zeros(B_cap, dtype=np.float32)

        def _mark_done(b_idx: int) -> bool:
            if dones_cur[b_idx]:
                if not term_seen[b_idx]:
                    term_seen[b_idx] = True
                    w = int(win_cur[b_idx])
                    term_val[b_idx] = (1.0 if w == my_side else -1.0) if w in (0, 1) else 0.0
                return True
            return False

        active_nodes: List[Tuple[int, int, int]] = []
        final_leaf_branch: Dict[int, int] = {}
        for gid in range(B0):
            if _mark_done(gid):
                final_leaf_branch[gid] = gid
            else:
                active_nodes.append((gid, gid, F))

        fork_records: List[Tuple[int, int, int, bool, float, float]] = []
        next_nid = B0
        n_max_forks = 0
        n_min_forks = 0
        # P0-5 + P1 Fix: (1) Forced micro-steps (len(legal)==1 or MSG_SELECT_PLACE==11) receive up to 6 free plies
        # so eff_plies covers real decisions; (2) Under T1 Maxx "C"/Fuwalos, branches still inside Turn 1 get up to
        # +8 alignment plies so Extend branches face Opponent Turn 2 just like Pass/End branches (eliminates horizon bias!).
        max_loop_plies = eff_plies + (10 if is_t1_under_mc else 6)
        node_real_plies: Dict[int, int] = {nid: 0 for nid, _, _ in active_nodes}
        node_opp_t2_plies: Dict[int, int] = {nid: 0 for nid, _, _ in active_nodes}

        for _ply in range(max_loop_plies):
            if not active_nodes:
                break
            # Retire nodes that have completed their target real-ply (and under-MC Turn-2 alignment) budget
            still_active: List[Tuple[int, int, int]] = []
            for nid, b_idx, budget in active_nodes:
                rp = node_real_plies.get(nid, 0)
                if rp >= eff_plies:
                    if is_t1_under_mc:
                        b_turn = int(obs_cur["global_"][b_idx, 4])
                        if b_turn <= 1 or node_opp_t2_plies.get(nid, 0) < 4:
                            still_active.append((nid, b_idx, budget))
                        else:
                            final_leaf_branch[nid] = b_idx
                    else:
                        final_leaf_branch[nid] = b_idx
                else:
                    still_active.append((nid, b_idx, budget))
            active_nodes = still_active
            if not active_nodes:
                break
            n_act = len(active_nodes)
            act_b = np.asarray([b for _, b, _ in active_nodes], dtype=np.int32)
            bk = self._select_bucket(n_act)
            obs_act = {k: v[act_b] for k, v in obs_cur.items()}
            obs_pad = self._pad_obs_into(obs_act, bk)
            tp_act = tp_cur[act_b]
            dones_b, mains_b = self._pad_dones_mains(dones_cur[act_b], tp_act == my_side, bk)
            rs_in = self._pad_rstate_pair(
                (jnp.asarray(rs_my[act_b], dtype=rs_dtype), jnp.asarray(rs_opp[act_b], dtype=rs_dtype)), bk
            )
            (rn_my, rn_opp), logits_j = self._branch_actor_logits_fns[bk](
                obs_pad, rs_in, jnp.asarray(dones_b), jnp.asarray(mains_b)
            )
            rs_my[act_b] = np.asarray(rn_my[:n_act], dtype=np.float32)
            rs_opp[act_b] = np.asarray(rn_opp[:n_act], dtype=np.float32)
            logits_np = np.asarray(logits_j[:n_act], dtype=np.float32)

            step_idxs: List[int] = []
            step_acts: List[int] = []
            stepped_nodes: List[Tuple[int, int, int]] = []
            clone_srcs: List[int] = []
            clone_acts: List[int] = []
            cloned_nodes: List[Tuple[int, int, int]] = []

            for i_loc, (nid, b_idx, budget) in enumerate(active_nodes):
                row_l = logits_np[i_loc]
                legal_s = np.where(row_l > -1e6)[0]
                branch_msg_id = int(obs_cur["actions_"][b_idx, 0, 3]) if "actions_" in obs_cur else 0
                is_forced_micro = (len(legal_s) <= 1) or (branch_msg_id == 11)
                cur_rp = node_real_plies.get(nid, 0) + (0 if is_forced_micro else 1)
                cur_ot2 = node_opp_t2_plies.get(nid, 0) + (
                    1 if (is_t1_under_mc and int(obs_cur["global_"][b_idx, 4]) >= 2 and tp_cur[b_idx] != my_side) else 0
                )
                if len(legal_s) == 0:
                    node_real_plies[nid] = cur_rp; node_opp_t2_plies[nid] = cur_ot2
                    step_idxs.append(b_idx); step_acts.append(0)
                    stepped_nodes.append((nid, b_idx, budget))
                    continue
                if len(legal_s) == 1:
                    node_real_plies[nid] = cur_rp; node_opp_t2_plies[nid] = cur_ot2
                    step_idxs.append(b_idx); step_acts.append(int(legal_s[0]))
                    stepped_nodes.append((nid, b_idx, budget))
                    continue
                l_leg = row_l[legal_s]
                e_leg = np.exp(np.clip(l_leg - float(np.max(l_leg)), -40.0, 0.0))
                p_leg = e_leg / max(float(e_leg.sum()), 1e-12)
                top2_ord = np.argsort(-p_leg)[:2]
                a1, a2 = int(legal_s[top2_ord[0]]), int(legal_s[top2_ord[1]])
                p1, p2 = float(p_leg[top2_ord[0]]), float(p_leg[top2_ord[1]])

                if budget >= 2 and p1 < self.fork_tau and branch_msg_id != 11 and cur_rp <= eff_plies:
                    mid = budget // 2
                    c0, c1 = next_nid, next_nid + 1
                    next_nid += 2
                    is_mine = bool(tp_cur[b_idx] == my_side)
                    if is_mine:
                        n_max_forks += 1
                    else:
                        n_min_forks += 1
                    p_sum = max(p1 + p2, 1e-12)
                    fork_records.append((nid, c0, c1, is_mine, p1 / p_sum, p2 / p_sum))
                    node_real_plies[c0] = cur_rp; node_opp_t2_plies[c0] = cur_ot2
                    node_real_plies[c1] = cur_rp; node_opp_t2_plies[c1] = cur_ot2
                    step_idxs.append(b_idx); step_acts.append(a1)
                    stepped_nodes.append((c0, b_idx, mid))
                    clone_srcs.append(b_idx); clone_acts.append(a2)
                    cloned_nodes.append((c1, b_idx, budget - mid))
                else:
                    node_real_plies[nid] = cur_rp; node_opp_t2_plies[nid] = cur_ot2
                    step_idxs.append(b_idx); step_acts.append(a1)
                    stepped_nodes.append((nid, b_idx, budget))

            next_active: List[Tuple[int, int, int]] = []
            # CRITICAL: clone BEFORE stepping parents so parent specs & action_remap_ reflect S_t
            if clone_srcs:
                t_cl0 = time.perf_counter()
                cl_out = sess.clone_branches(clone_srcs, clone_acts)
                spawn_ms += (time.perf_counter() - t_cl0) * 1000.0
                new_bs = np.asarray(cl_out["branch_indices"], dtype=np.int32)
                cl_d = np.asarray(cl_out["dones"], dtype=bool)
                cl_tp = np.asarray(cl_out["to_plays"], dtype=np.int32)
                cl_w = np.asarray(cl_out["winners"], dtype=np.int32)
                for ci, (c1_nid, src_b, rem_b) in enumerate(cloned_nodes):
                    nb = int(new_bs[ci])
                    if nb >= cur_B:
                        cur_B = nb + 1
                    rs_my[nb] = rs_my[src_b]
                    rs_opp[nb] = rs_opp[src_b]
                    for k, v in cl_out["obs"].items():
                        obs_cur[k][nb] = v[ci]
                    dones_cur[nb] = cl_d[ci]
                    tp_cur[nb] = cl_tp[ci]
                    win_cur[nb] = cl_w[ci]
                    if _mark_done(nb):
                        final_leaf_branch[c1_nid] = nb
                    else:
                        next_active.append((c1_nid, nb, rem_b))

            if step_idxs:
                st_out = sess.step_branches_subset(step_idxs, step_acts)
                st_d = np.asarray(st_out["dones"], dtype=bool)
                st_tp = np.asarray(st_out["to_plays"], dtype=np.int32)
                st_w = np.asarray(st_out["winners"], dtype=np.int32)
                for si, (snid, sb, sbud) in enumerate(stepped_nodes):
                    for k, v in st_out["obs"].items():
                        obs_cur[k][sb] = v[si]
                    dones_cur[sb] = st_d[si]
                    tp_cur[sb] = st_tp[si]
                    win_cur[sb] = st_w[si]
                    if _mark_done(sb):
                        final_leaf_branch[snid] = sb
                    else:
                        next_active.append((snid, sb, sbud))

            active_nodes = next_active

        for nid, b_idx, _ in active_nodes:
            final_leaf_branch[nid] = b_idx

        cur_eval = {
            "obs": {k: v[:cur_B] for k, v in obs_cur.items()},
            "dones": dones_cur[:cur_B],
            "to_plays": tp_cur[:cur_B],
        }
        bk_eval = self._select_bucket(cur_B)
        rs_eval = self._pad_rstate_pair(
            (jnp.asarray(rs_my[:cur_B], dtype=rs_dtype), jnp.asarray(rs_opp[:cur_B], dtype=rs_dtype)), bk_eval
        )
        leaf_vals = self._eval_leaves(cur_eval, term_seen[:cur_B], term_val[:cur_B], my_side, rs_b=rs_eval)
        sess.clear_branches()

        node_val = {nid: float(leaf_vals[b_idx]) for nid, b_idx in final_leaf_branch.items()}
        return self._finalize_tree_backup(
            node_val, fork_records, cand_acts, K, prior_probs, v_root, rs_next,
            stage, turn, ps, meta, t0, spawn_ms, n_max_forks, n_min_forks, n_branches=cur_B,
        )

    def _finalize_tree_backup(
        self, node_val, fork_records, cand_acts, K, prior_probs, v_root, rs_next,
        stage, turn, ps, meta, t0, spawn_ms, n_max_forks, n_min_forks, n_branches: int = 0,
    ):
        m = len(cand_acts)
        meta["n_branches"] = int(n_branches)

        # Lethal-preserving gentle dynamic risk schedule driven strictly by masked root_v (zero leakage):
        #   - Leading (root_v > risk_v_hi): gentle anti-throw pessimism + CVaR (preserves lethal lines!)
        #   - Behind  (root_v < risk_v_lo): play-to-outs reduced pessimism + upside blend
        eff_opp_pess = self.opp_pessimism
        eff_cvar = self.cvar_alpha
        opt_bonus = 0.0
        if self.dynamic_risk and self.has_obs_value:
            v_r = float(np.clip(v_root, -1.0, 1.0))
            if v_r > self.risk_v_hi:
                t_hi = min(1.0, (v_r - self.risk_v_hi) / max(0.90 - self.risk_v_hi, 0.10))
                eff_opp_pess = self.opp_pessimism + t_hi * max(0.0, 0.62 - self.opp_pessimism)
                eff_cvar = self.cvar_alpha + t_hi * max(0.0, 0.35 - self.cvar_alpha)
            elif v_r < self.risk_v_lo:
                t_lo = min(1.0, (self.risk_v_lo - v_r) / max(self.risk_v_lo - (-0.90), 0.10))
                eff_opp_pess = self.opp_pessimism * (1.0 - 0.55 * t_lo)
                eff_cvar = max(0.05, self.cvar_alpha * (1.0 - 0.80 * t_lo))
                opt_bonus = 0.12 * t_lo

        # Bottom-up Expectiminimax backup
        for pid, c0, c1, is_mine, p1_n, p2_n in reversed(fork_records):
            v0 = node_val[c0]
            v1 = node_val[c1]
            if is_mine:
                b0 = v0 + 0.005 * float(np.log(max(p1_n, 1e-6)))
                b1 = v1 + 0.005 * float(np.log(max(p2_n, 1e-6)))
                node_val[pid] = v0 if b0 >= b1 else v1
            else:
                v_exp = p1_n * v0 + p2_n * v1
                v_min = min(v0, v1)
                node_val[pid] = (1.0 - eff_opp_pess) * v_exp + eff_opp_pess * v_min

        vals_mat = np.zeros((m, K), dtype=np.float32)
        for a_idx in range(m):
            for k_idx in range(K):
                vals_mat[a_idx, k_idx] = node_val[a_idx * K + k_idx]

        # Lethal-preserving CVaR: np.min worst-world sensitivity is critical Going 1st to play around 1-in-K handtraps
        mean_v = np.mean(vals_mat, axis=1)
        min_v = np.min(vals_mat, axis=1)
        lethal_frac = np.mean(vals_mat >= 0.999, axis=1)
        cand_cvar = np.where((lethal_frac >= 0.5) & (mean_v >= 0.80), min(eff_cvar, self.cvar_alpha), eff_cvar)
        w_mean = np.maximum(0.0, 1.0 - cand_cvar - opt_bonus)
        q_scores = w_mean * mean_v + cand_cvar * min_v
        if opt_bonus > 0.0:
            # Top-2 trimmed upper mean reduces single-world OOD value-head outlier noise vs raw np.max
            top_u = np.mean(np.sort(vals_mat, axis=1)[:, -2:], axis=1) if K >= 2 else np.max(vals_mat, axis=1)
            q_scores = q_scores + opt_bonus * top_u

        # Guaranteed lethal override (all worlds win even under opponent MIN response!)
        all_win = np.all(vals_mat >= 0.999, axis=1)
        if np.any(all_win):
            best_pos = int(np.argmax(all_win.astype(np.float32) * 100.0 + q_scores))
            chosen_act = cand_acts[best_pos]
            pi_search = np.zeros_like(prior_probs)
            pi_search[chosen_act] = 1.0
            meta.update({
                "triggered": True,
                "chosen_act": chosen_act,
                "stage": stage + "_lethal",
                "search_ms": (time.perf_counter() - t0) * 1000.0,
                "spawn_ms": round(spawn_ms, 2),
                "turn": turn,
                "step_count": int(ps.get("step_count", 0)),
                "q_scores": [float(x) for x in q_scores],
                "cand_acts": cand_acts,
                "max_forks": n_max_forks,
                "min_forks": n_min_forks,
            })
            return rs_next, chosen_act, pi_search, float(q_scores[best_pos]), meta

        # P0-1 Fix: Selection-aligned ExIt target (strictly preserves argmax(pi_search) == chosen_act)
        pi_search, pi_legacy, final_scores, chosen_act = build_selection_aligned_exit_pi(
            prior_probs, cand_acts, q_scores, self.c_prior,
            exit_temp=self.exit_temp, q_temp_legacy=self.q_temp,
        )
        p_sorted = np.sort(pi_search[cand_acts])[::-1]
        top2_margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else float(p_sorted[0])

        meta.update({
            "triggered": True,
            "chosen_act": chosen_act,
            "stage": stage,
            "search_ms": (time.perf_counter() - t0) * 1000.0,
            "spawn_ms": round(spawn_ms, 2),
            "turn": turn,
            "step_count": int(ps.get("step_count", 0)),
            "q_scores": [float(x) for x in q_scores],
            "final_scores": [float(x) for x in final_scores],
            "cand_priors": [float(prior_probs[a]) for a in cand_acts],
            "cand_acts": cand_acts,
            "pi_search_legacy": pi_legacy,
            "top2_margin": top2_margin,
            "max_forks": n_max_forks,
            "min_forks": n_min_forks,
        })
        return rs_next, chosen_act, pi_search, float(np.max(q_scores)), meta


class _PUCTNode:
    """Internal node for batched adversarial two-player Information-Set PUCT."""
    __slots__ = (
        "branch_idx", "to_play", "is_terminal", "term_val", "v_crit",
        "cand_acts", "cand_priors", "children", "N", "W",
        "rs_my_after", "rs_opp_after", "ply", "depth",
    )

    def __init__(
        self,
        branch_idx: int,
        to_play: int,
        is_terminal: bool,
        term_val: float,
        v_crit: float,
        cand_acts: List[int],
        cand_priors: List[float],
        rs_my_after: Optional[np.ndarray],
        rs_opp_after: Optional[np.ndarray],
        ply: int,
        depth: int,
    ):
        self.branch_idx = int(branch_idx)
        self.to_play = int(to_play)
        self.is_terminal = bool(is_terminal)
        self.term_val = float(term_val)
        self.v_crit = float(v_crit)
        self.cand_acts = cand_acts
        self.cand_priors = cand_priors
        self.children: Dict[int, "_PUCTNode"] = {}
        self.N = 1
        self.W = float(term_val if is_terminal else v_crit)
        self.rs_my_after = rs_my_after
        self.rs_opp_after = rs_opp_after
        self.ply = int(ply)
        self.depth = int(depth)


class ISPUCTSearchAgent(MultiDepthTreeSearchAgent):
    """
    Phase 3: True Iterative Batched Adversarial Information-Set PUCT + Sequential Halving.

    Key upgrades over flat lazy-tree `MultiDepthTreeSearchAgent` (`tree_v2`):
      1) Two-stage root Sequential Halving (`m_init -> m_keep`) + World Doubling (`k_screen -> k_worlds`):
         screens wide root candidates (`m_init=6`) on `k_screen=4` worlds, eliminates weak moves,
         then doubles to `k_worlds=8` shared CRN Belief worlds on the top `m_keep=3` finalists.
         When `m <= m_keep`, skips Stage 1 completely (0 redundant spawns).
      2) Forced-Move Chain Compression (`forced_tau`, `max_forced_chain`): fast-forwards forced
         single-option / high-confidence triggers in-place via `step_branches_subset` (zero clones),
         so every PUCT tree level is a genuine strategic fork spanning 12-24 real game plies.
      3) Batched Two-Player Adversarial PUCT (`puct_waves` waves, up to `max_children=4` non-binary
         branches per node, KataGo-style FPU) + in-place last-child slot reuse (saves 25-50% clones).
      4) Bottom-up Expectiminimax backup over the explored PUCT tree prevents low-N exploration
         blunders from diluting winning lines while respecting worst-case opponent punishes.
    """

    def __init__(
        self,
        *args,
        m_keep: int = 3,
        k_screen: int = 4,
        screen_plies: int = 2,
        puct_waves: int = 8,
        c_puct: float = 1.15,
        fpu_reduction: float = 0.15,
        max_children: int = 4,
        child_top_p: float = 0.95,
        min_child_prob: float = 0.02,
        forced_tau: float = 0.94,
        max_forced_chain: int = 6,
        max_total_plies: int = 24,
        max_total_branches: int = 224,
        **kwargs,
    ):
        self.m_keep = max(2, int(m_keep))
        self.k_screen = max(2, int(k_screen))
        self.screen_plies = max(1, int(screen_plies))
        self.puct_waves = max(1, int(puct_waves))
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.max_children = max(2, int(max_children))
        self.child_top_p = float(child_top_p)
        self.min_child_prob = float(min_child_prob)
        self.forced_tau = float(forced_tau)
        self.max_forced_chain = max(0, int(max_forced_chain))
        self.max_total_plies = max(6, int(max_total_plies))
        self.max_total_branches = max(32, int(max_total_branches))
        # Override tree_forks=1 in super().__init__ so we build clean compact static JIT buckets <= max(m*k_s, m_keep*k_f)
        kwargs["tree_forks"] = 1
        super().__init__(*args, **kwargs)

        b_stage1 = max(self.m_t1, self.m_lbs) * min(self.k_screen, max(self.k_t1, self.k_lbs))
        b_stage2 = self.m_keep * max(self.k_t1, self.k_lbs)
        b_peak = max(8, b_stage1, b_stage2)
        raw_bks = [4, 8, 16, 24, 32, b_peak]
        buckets = sorted({b for b in raw_bks if b <= b_peak} | {b_peak})
        self._buckets = buckets
        self.b_max = b_peak
        self._buf_pools = {}
        self._vec_pools = {}
        self._branch_actor_logits_fns = {}
        self._branch_critic_fns = {}
        self._branch_obs_val_fns = {}

        actor_masked = self.actor_masked
        actor_vars = self.actor_vars
        critic = self.critic
        critic_vars = self.critic_vars
        hl_gauss = self.hl
        use_raw_v = self.use_raw_value_head
        use_opp_c = self.use_critic_opp_cond

        for b_sz in buckets:
            @jax.jit
            def _b_actor_logits(obs, r_pair, dones, mains):
                rn_pair, logits = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains, train=False, return_belief=False
                )
                return rn_pair, logits

            @jax.jit
            def _b_critic(obs, mains):
                n_b = obs["global_"].shape[0]
                rs0 = critic.init_rnn_state(n_b)
                if use_opp_c:
                    oc = (
                        jnp.zeros((n_b, 8), dtype=jnp.float32)
                        .at[:, 0].set(1.0)
                        .at[:, 1].set(mains.astype(jnp.float32))
                    )
                else:
                    oc = None
                c_rets = critic.apply(
                    critic_vars, obs, rs0, None, train=False, return_raw_value=use_raw_v, opp_cond=oc
                )
                v_logits = c_rets[2] if (use_raw_v and len(c_rets) > 2) else c_rets[1]
                return hl_gauss.logits_to_value(v_logits)

            @jax.jit
            def _b_obs_val(obs, r_pair, dones, mains):
                a_rets = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains,
                    train=False, return_belief=False,
                    return_obs_value=True, return_raw_value=use_raw_v,
                )
                # P0-2 Fix: RNNAgentP2 returns (rstate, logits, belief=None, obs_val[, obs_raw_val])
                v_logits = a_rets[4] if (use_raw_v and len(a_rets) >= 5 and a_rets[4] is not None) else a_rets[3]
                return hl_gauss.logits_to_value(v_logits)

            self._branch_actor_logits_fns[b_sz] = _b_actor_logits
            self._branch_critic_fns[b_sz] = _b_critic
            self._branch_obs_val_fns[b_sz] = _b_obs_val

    def _extract_cand_children(self, row_l: np.ndarray) -> Tuple[List[int], List[float], bool]:
        """Return (cand_acts, renormalized_priors, is_forced) from a single logits vector."""
        legal_s = np.where(row_l > -1e6)[0]
        if len(legal_s) == 0:
            return [], [], False
        if len(legal_s) == 1:
            return [int(legal_s[0])], [1.0], True
        l_leg = row_l[legal_s]
        e_leg = np.exp(np.clip(l_leg - float(np.max(l_leg)), -40.0, 0.0))
        p_leg = e_leg / max(float(e_leg.sum()), 1e-12)
        ord_s = np.argsort(-p_leg)
        top1_p = float(p_leg[ord_s[0]])
        if top1_p >= self.forced_tau:
            return [int(legal_s[ord_s[0]])], [1.0], True

        c_acts: List[int] = []
        c_probs: List[float] = []
        cum = 0.0
        for idx_o in ord_s[: self.max_children]:
            p_i = float(p_leg[idx_o])
            if len(c_acts) >= 2 and (cum >= self.child_top_p or p_i < self.min_child_prob):
                break
            c_acts.append(int(legal_s[idx_o]))
            c_probs.append(p_i)
            cum += p_i
        p_sum = max(sum(c_probs), 1e-12)
        c_probs = [p / p_sum for p in c_probs]
        return c_acts, c_probs, False

    def _init_and_compress_nodes(
        self,
        sess,
        obs_dict: dict,
        dones_arr: np.ndarray,
        tp_arr: np.ndarray,
        win_arr: np.ndarray,
        ok_arr: np.ndarray,
        branch_idxs: List[int],
        rs_my_in: np.ndarray,
        rs_opp_in: np.ndarray,
        base_plies: List[int],
        base_depths: List[int],
        my_side: int,
        rs_dtype,
        max_fc: int,
    ) -> List[_PUCTNode]:
        """Batch-run Actor + in-place Forced-Move Chain Compression + Critic eval for N newly spawned/cloned branches."""
        N = len(branch_idxs)
        obs_cur = {k: v.copy() for k, v in obs_dict.items()}
        dones_cur = np.asarray(dones_arr, dtype=bool).copy()
        tp_cur = np.asarray(tp_arr, dtype=np.int32).copy()
        win_cur = np.asarray(win_arr, dtype=np.int32).copy()
        ok_cur = np.asarray(ok_arr, dtype=bool).copy()
        rs_my_cur = rs_my_in.copy()
        rs_opp_cur = rs_opp_in.copy()
        rs_my_pre = rs_my_in.copy()
        rs_opp_pre = rs_opp_in.copy()
        cur_plies = list(base_plies)

        nodes: List[Optional[_PUCTNode]] = [None] * N
        active: List[int] = []
        need_critic: List[int] = []
        cand_map: Dict[int, Tuple[List[int], List[float]]] = {}

        for i in range(N):
            if dones_cur[i] or (not ok_cur[i]):
                w = int(win_cur[i])
                tv = (1.0 if w == my_side else -1.0) if (ok_cur[i] and w in (0, 1)) else 0.0
                nodes[i] = _PUCTNode(
                    branch_idx=-1, to_play=int(tp_cur[i]), is_terminal=True, term_val=tv,
                    v_crit=tv, cand_acts=[], cand_priors=[], rs_my_after=None, rs_opp_after=None,
                    ply=cur_plies[i], depth=base_depths[i],
                )
            else:
                active.append(i)

        for fc_step in range(max_fc + 1):
            if not active:
                break
            n_act = len(active)
            act_np = np.asarray(active, dtype=np.int32)
            bk = self._select_bucket(n_act)
            obs_sub = {k: v[act_np] for k, v in obs_cur.items()}
            obs_pad = self._pad_obs_into(obs_sub, bk)
            tp_sub = tp_cur[act_np]
            dones_b, mains_b = self._pad_dones_mains(dones_cur[act_np], tp_sub == my_side, bk)
            rs_my_pre[act_np] = rs_my_cur[act_np]
            rs_opp_pre[act_np] = rs_opp_cur[act_np]
            rs_in = self._pad_rstate_pair(
                (jnp.asarray(rs_my_cur[act_np], dtype=rs_dtype), jnp.asarray(rs_opp_cur[act_np], dtype=rs_dtype)),
                bk,
            )
            (rn_my, rn_opp), logits_j = self._branch_actor_logits_fns[bk](
                obs_pad, rs_in, jnp.asarray(dones_b), jnp.asarray(mains_b)
            )
            rs_my_cur[act_np] = np.asarray(rn_my[:n_act], dtype=np.float32)
            rs_opp_cur[act_np] = np.asarray(rn_opp[:n_act], dtype=np.float32)
            logits_np = np.asarray(logits_j[:n_act], dtype=np.float32)

            step_slots: List[int] = []
            step_bidxs: List[int] = []
            step_acts: List[int] = []
            for loc, i in enumerate(active):
                c_acts, c_probs, is_forced = self._extract_cand_children(logits_np[loc])
                if is_forced and fc_step < max_fc and cur_plies[i] < self.max_total_plies:
                    step_slots.append(i)
                    step_bidxs.append(branch_idxs[i])
                    step_acts.append(c_acts[0])
                    cur_plies[i] += 1
                else:
                    cand_map[i] = (c_acts, c_probs)
                    need_critic.append(i)

            if not step_slots:
                break
            st_out = sess.step_branches_subset(step_bidxs, step_acts)
            st_d = np.asarray(st_out["dones"], dtype=bool)
            st_tp = np.asarray(st_out["to_plays"], dtype=np.int32)
            st_w = np.asarray(st_out["winners"], dtype=np.int32)
            st_ok = np.asarray(st_out["ok"], dtype=bool)
            next_active: List[int] = []
            for loc_s, i in enumerate(step_slots):
                for k, v in st_out["obs"].items():
                    obs_cur[k][i] = v[loc_s]
                dones_cur[i] = st_d[loc_s]
                tp_cur[i] = st_tp[loc_s]
                win_cur[i] = st_w[loc_s]
                ok_cur[i] = st_ok[loc_s]
                if dones_cur[i] or (not ok_cur[i]):
                    w = int(win_cur[i])
                    tv = (1.0 if w == my_side else -1.0) if (ok_cur[i] and w in (0, 1)) else 0.0
                    nodes[i] = _PUCTNode(
                        branch_idx=-1, to_play=int(tp_cur[i]), is_terminal=True, term_val=tv,
                        v_crit=tv, cand_acts=[], cand_priors=[], rs_my_after=None, rs_opp_after=None,
                        ply=cur_plies[i], depth=base_depths[i],
                    )
                else:
                    next_active.append(i)
            active = next_active

        if need_critic:
            nc = len(need_critic)
            nc_np = np.asarray(need_critic, dtype=np.int32)
            bk_c = self._select_bucket(nc)
            cur_c = {
                "obs": {k: v[nc_np] for k, v in obs_cur.items()},
                "dones": dones_cur[nc_np],
                "to_plays": tp_cur[nc_np],
            }
            rs_eval = None
            if self.leaf_value_mode == "obs_raw_carry":
                rs_eval = self._pad_rstate_pair(
                    (jnp.asarray(rs_my_pre[nc_np], dtype=rs_dtype), jnp.asarray(rs_opp_pre[nc_np], dtype=rs_dtype)),
                    bk_c,
                )
            v_vals = self._eval_leaves(
                cur_c, np.zeros(nc, dtype=bool), np.zeros(nc, dtype=np.float32), my_side, rs_b=rs_eval
            )
            for loc_c, i in enumerate(need_critic):
                c_acts, c_probs = cand_map[i]
                nodes[i] = _PUCTNode(
                    branch_idx=branch_idxs[i] if c_acts else -1,
                    to_play=int(tp_cur[i]),
                    is_terminal=False,
                    term_val=0.0,
                    v_crit=float(v_vals[loc_c]),
                    cand_acts=c_acts,
                    cand_priors=c_probs,
                    rs_my_after=rs_my_cur[i].copy(),
                    rs_opp_after=rs_opp_cur[i].copy(),
                    ply=cur_plies[i],
                    depth=base_depths[i],
                )

        return nodes  # type: ignore[return-value]

    def _screen_root_candidates(
        self,
        sess,
        my_side: int,
        rs_next,
        prior_probs: np.ndarray,
        cand_acts: List[int],
        wh, wst, wmz, wex, wdk, wseeds,
        K_s: int,
        eff_cvar: float,
    ) -> Tuple[List[int], np.ndarray, float]:
        """Stage-1 wide screen on K_s worlds (0 clones) to select top m_keep finalists."""
        m = len(cand_acts)
        B0 = m * K_s
        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in cand_acts:
            for k_i in range(K_s):
                b_hands.append(wh[k_i]); b_sts.append(wst[k_i]); b_mzs.append(wmz[k_i])
                b_exs.append(wex[k_i]); b_dks.append(wdk[k_i]); b_seeds.append(wseeds[k_i])
                b_roots.append(a_i)

        t_sp0 = time.perf_counter()
        cur = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        sp_ms = (time.perf_counter() - t_sp0) * 1000.0

        rs_dtype = rs_next.dtype
        rs_dim = int(rs_next.shape[-1])
        rs_my = np.broadcast_to(np.asarray(rs_next, dtype=np.float32), (B0, rs_dim)).copy()
        rs_opp = np.zeros((B0, rs_dim), dtype=np.float32)

        obs_cur = {k: v.copy() for k, v in cur["obs"].items()}
        dones_cur = np.asarray(cur["dones"], dtype=bool).copy()
        tp_cur = np.asarray(cur["to_plays"], dtype=np.int32).copy()
        win_cur = np.asarray(cur["winners"], dtype=np.int32).copy()
        ok_cur = np.asarray(cur["ok"], dtype=bool).copy()
        term_seen = dones_cur | (~ok_cur)
        term_val = np.zeros(B0, dtype=np.float32)
        for i in range(B0):
            if term_seen[i]:
                w = int(win_cur[i])
                term_val[i] = (1.0 if w == my_side else -1.0) if (ok_cur[i] and w in (0, 1)) else 0.0

        rs_my_pre = rs_my.copy()
        rs_opp_pre = rs_opp.copy()
        for _ in range(self.screen_plies):
            act_idx = np.where(~term_seen)[0]
            if len(act_idx) == 0:
                break
            n_act = len(act_idx)
            bk = self._select_bucket(n_act)
            obs_sub = {k: v[act_idx] for k, v in obs_cur.items()}
            obs_pad = self._pad_obs_into(obs_sub, bk)
            tp_sub = tp_cur[act_idx]
            dones_b, mains_b = self._pad_dones_mains(dones_cur[act_idx], tp_sub == my_side, bk)
            rs_my_pre[act_idx] = rs_my[act_idx]
            rs_opp_pre[act_idx] = rs_opp[act_idx]
            rs_in = self._pad_rstate_pair(
                (jnp.asarray(rs_my[act_idx], dtype=rs_dtype), jnp.asarray(rs_opp[act_idx], dtype=rs_dtype)), bk
            )
            (rn_my, rn_opp), logits_j = self._branch_actor_logits_fns[bk](
                obs_pad, rs_in, jnp.asarray(dones_b), jnp.asarray(mains_b)
            )
            rs_my[act_idx] = np.asarray(rn_my[:n_act], dtype=np.float32)
            rs_opp[act_idx] = np.asarray(rn_opp[:n_act], dtype=np.float32)
            acts = np.argmax(np.asarray(logits_j[:n_act], dtype=np.float32), axis=-1).astype(np.int32).tolist()
            st_out = sess.step_branches_subset(act_idx.astype(np.int32).tolist(), acts)
            st_d = np.asarray(st_out["dones"], dtype=bool)
            st_tp = np.asarray(st_out["to_plays"], dtype=np.int32)
            st_w = np.asarray(st_out["winners"], dtype=np.int32)
            st_ok = np.asarray(st_out["ok"], dtype=bool)
            for loc, bi in enumerate(act_idx.tolist()):
                for k, v in st_out["obs"].items():
                    obs_cur[k][bi] = v[loc]
                dones_cur[bi] = st_d[loc]
                tp_cur[bi] = st_tp[loc]
                win_cur[bi] = st_w[loc]
                ok_cur[bi] = st_ok[loc]
                if dones_cur[bi] or (not ok_cur[bi]):
                    term_seen[bi] = True
                    w = int(win_cur[bi])
                    term_val[bi] = (1.0 if w == my_side else -1.0) if (ok_cur[bi] and w in (0, 1)) else 0.0

        bk_e = self._select_bucket(B0)
        rs_eval = None
        if self.leaf_value_mode == "obs_raw_carry":
            rs_eval = self._pad_rstate_pair(
                (jnp.asarray(rs_my_pre, dtype=rs_dtype), jnp.asarray(rs_opp_pre, dtype=rs_dtype)), bk_e
            )
        vals = self._eval_leaves(
            {"obs": obs_cur, "dones": dones_cur, "to_plays": tp_cur},
            term_seen, term_val, my_side, rs_b=rs_eval,
        )
        sess.clear_branches()

        v_mat = vals.reshape((m, K_s))
        q_scr = (1.0 - eff_cvar) * np.mean(v_mat, axis=1) + eff_cvar * np.min(v_mat, axis=1)
        log_p = np.log(np.maximum(prior_probs[cand_acts], 1e-8))
        rank_scores = q_scr + self.c_prior * log_p
        keep_ord = np.argsort(-rank_scores)[: self.m_keep].tolist()
        return keep_ord, q_scr, sp_ms

    def select_action(
        self,
        sess,
        obs: dict,
        rstate,
        done: bool,
        my_side: int,
        num_options: int,
        rng: np.random.Generator,
        gumbel_temp: float = 0.0,
    ) -> Tuple[jax.Array, int, np.ndarray, float, dict]:
        t0 = time.perf_counter()
        rs_next, root_logits_j, th_p_j, dk_p_j, v_root_j = self._root_forward(obs, rstate, done)
        root_logits = np.asarray(root_logits_j, dtype=np.float32)
        v_root = float(v_root_j)
        trig, prior_probs, top1, margin, ent = self.should_trigger(root_logits)

        greedy_act = int(np.argmax(root_logits))
        meta = {
            "triggered": False,
            "greedy_act": greedy_act,
            "chosen_act": greedy_act,
            "top1_prob": top1,
            "margin": margin,
            "entropy": ent,
            "root_v": round(v_root, 4),
            "stage": "none",
            "search_ms": 0.0,
            "max_forks": 0,
            "min_forks": 0,
        }
        if ("dyn_" in obs) and (obs["dyn_"] is not None) and (int(obs["dyn_"][15]) == 1):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "coin_toss_passthrough"}
        if self.skip_msg_ids and ("actions_" in obs) and (obs["actions_"] is not None):
            if int(obs["actions_"][0, 3]) in self.skip_msg_ids:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "msg_id_skip"}
        if not trig or done:
            return rs_next, greedy_act, prior_probs, v_root, meta
        if self.has_obs_value and self.max_root_abs_v < 0.999 and abs(v_root) > self.max_root_abs_v:
            phase_now = int(obs["global_"][5]) if ("global_" in obs and obs["global_"] is not None) else 0
            a_raw = np.asarray(obs["actions_"]) if ("actions_" in obs and obs["actions_"] is not None) else None
            in_lethal_win = (v_root > 0.0) and (
                (3 <= phase_now <= 7)
                or (a_raw is not None and bool(np.any((a_raw[:, 4] == 6) | (a_raw[:, 4] == 7) | (a_raw[:, 7] == 1))))
            )
            if not in_lethal_win:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "decided_skip"}

        ps = sess.get_public_state(my_side)
        if (
            (int(ps.get("opp_set_st_count", 0)) > 0 or int(ps.get("opp_set_mzone_count", 0)) > 0)
            and not bool(ps.get("can_replace_set_st", False))
        ):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "unsafe_set_skip"}
        if float(ps.get("cum_replay_ms", 0.0)) > self.max_replay_ms:
            return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "replay_budget_skip"}

        turn = int(ps["turn"])
        first_seat = int(ps.get("first_seat", -1))
        if first_seat in (0, 1):
            is_t1_first = (turn <= 1) and (first_seat == my_side)
        else:
            is_t1_first = (turn <= 1) and (int(obs["global_"][6]) == 1)

        legal_idxs = np.where(root_logits > -1e6)[0]
        if len(legal_idxs) < 2:
            return rs_next, greedy_act, prior_probs, 0.0, meta

        scores_cand = root_logits[legal_idxs]
        if gumbel_temp > 0.0:
            u = np.clip(rng.uniform(1e-6, 1.0 - 1e-6, size=len(legal_idxs)), 1e-6, 1.0 - 1e-6)
            gumbel = -np.log(-np.log(u))
            scores_cand = scores_cand + gumbel_temp * gumbel
        order = np.argsort(-scores_cand)

        if is_t1_first:
            m_cap = min(len(legal_idxs), self.m_t1)
            K_final = self.k_t1
            stage = "puct_v1_t1"
        else:
            if self.t1_only:
                return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "t1_only_skip"}
            m_cap = min(len(legal_idxs), self.m_lbs)
            K_final = self.k_lbs
            stage = "puct_v1_mid"

        if gumbel_temp <= 0.0 and self.top_p_cand < 1.0 and m_cap > 2:
            sorted_probs = prior_probs[legal_idxs[order[:m_cap]]]
            cump = np.cumsum(sorted_probs)
            m_nuc = int(np.searchsorted(cump, self.top_p_cand)) + 1
            m_init = max(2, min(m_cap, m_nuc))
        else:
            m_init = m_cap

        cand_acts_all = [int(legal_idxs[i]) for i in order[:m_init]]
        is_t1_under_mc = bool(
            is_t1_first and "dyn_" in obs and obs["dyn_"].shape[-1] > 30 and (int(obs["dyn_"][30]) & 0x0A) != 0
        )
        if is_t1_under_mc and len(cand_acts_all) < len(legal_idxs) and "actions_" in obs:
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            cand_set = set(cand_acts_all)
            for idx_o in order[m_init:]:
                ai = int(legal_idxs[idx_o])
                if ai < a_arr.shape[0] and (int(a_arr[ai, 7]) == 3 or int(a_arr[ai, 4]) == 9) and ai not in cand_set:
                    cand_acts_all[-1] = ai
                    break
        th_p = np.asarray(th_p_j, dtype=np.float32)
        dk_p = np.asarray(dk_p_j, dtype=np.float32)
        tog_dyn = (
            (int(obs["dyn_"][22]), int(obs["dyn_"][23]))
            if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24)
            else None
        )
        wh, wst, wmz, wex, wdk, wseeds = self.sampler.sample_worlds_full(ps, dk_p, th_p, K_final, rng, toggle_dyn=tog_dyn)

        # Dynamic risk schedule (zero leakage, strictly from masked root_v)
        eff_opp_pess = self.opp_pessimism
        eff_cvar = self.cvar_alpha
        opt_bonus = 0.0
        if self.dynamic_risk and self.has_obs_value:
            v_r = float(np.clip(v_root, -1.0, 1.0))
            if v_r > self.risk_v_hi:
                t_hi = min(1.0, (v_r - self.risk_v_hi) / max(0.90 - self.risk_v_hi, 0.10))
                eff_opp_pess = self.opp_pessimism + t_hi * max(0.0, 0.62 - self.opp_pessimism)
                eff_cvar = self.cvar_alpha + t_hi * max(0.0, 0.35 - self.cvar_alpha)
            elif v_r < self.risk_v_lo:
                t_lo = min(1.0, (self.risk_v_lo - v_r) / max(self.risk_v_lo - (-0.90), 0.10))
                eff_opp_pess = self.opp_pessimism * (1.0 - 0.55 * t_lo)
                eff_cvar = max(0.05, self.cvar_alpha * (1.0 - 0.80 * t_lo))
                opt_bonus = 0.12 * t_lo

        spawn_ms = 0.0
        q_screen_all: Optional[np.ndarray] = None
        if m_init > self.m_keep:
            K_s = min(self.k_screen, K_final)
            keep_ord, q_screen_all, sp1_ms = self._screen_root_candidates(
                sess, my_side, rs_next, prior_probs, cand_acts_all,
                wh, wst, wmz, wex, wdk, wseeds, K_s, eff_cvar,
            )
            spawn_ms += sp1_ms
            finalist_acts = [cand_acts_all[i] for i in keep_ord]
            finalist_orig_idxs = keep_ord
        else:
            finalist_acts = list(cand_acts_all)
            finalist_orig_idxs = list(range(m_init))

        m_f = len(finalist_acts)
        T = m_f * K_final
        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in finalist_acts:
            for k_i in range(K_final):
                b_hands.append(wh[k_i]); b_sts.append(wst[k_i]); b_mzs.append(wmz[k_i])
                b_exs.append(wex[k_i]); b_dks.append(wdk[k_i]); b_seeds.append(wseeds[k_i])
                b_roots.append(a_i)

        t_sp2 = time.perf_counter()
        cur0 = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        spawn_ms += (time.perf_counter() - t_sp2) * 1000.0

        rs_dtype = rs_next.dtype
        rs_dim = int(rs_next.shape[-1])
        rs_my0 = np.broadcast_to(np.asarray(rs_next, dtype=np.float32), (T, rs_dim)).copy()
        rs_opp0 = np.zeros((T, rs_dim), dtype=np.float32)

        roots = self._init_and_compress_nodes(
            sess=sess,
            obs_dict=cur0["obs"],
            dones_arr=cur0["dones"],
            tp_arr=cur0["to_plays"],
            win_arr=cur0["winners"],
            ok_arr=cur0["ok"],
            branch_idxs=list(range(T)),
            rs_my_in=rs_my0,
            rs_opp_in=rs_opp0,
            base_plies=[1] * T,
            base_depths=[0] * T,
            my_side=my_side,
            rs_dtype=rs_dtype,
            max_fc=self.max_forced_chain,
        )

        total_branches_used = T
        n_my_exp = 0
        n_opp_exp = 0
        n_inplace_reuse = 0
        max_depth_reached = 0
        max_ply_reached = max((r.ply for r in roots), default=1)

        for _wave in range(self.puct_waves):
            clone_reqs: List[Tuple[_PUCTNode, int, float, List[_PUCTNode]]] = []
            inplace_reqs: List[Tuple[_PUCTNode, int, float, List[_PUCTNode]]] = []
            rebackup_paths: List[Tuple[List[_PUCTNode], float]] = []

            for root in roots:
                path: List[_PUCTNode] = [root]
                u = root
                while True:
                    if u.is_terminal or (not u.cand_acts) or (u.ply >= self.max_total_plies):
                        rebackup_paths.append((path, u.term_val if u.is_terminal else u.v_crit))
                        break

                    is_mine = (u.to_play == my_side)
                    visited_p = 0.0
                    for a_k, p_k in zip(u.cand_acts, u.cand_priors):
                        if a_k in u.children:
                            visited_p += p_k
                    v_self = u.v_crit if is_mine else -u.v_crit
                    fpu = v_self - self.fpu_reduction * float(np.sqrt(max(0.0, visited_p)))
                    sqrt_n = float(np.sqrt(max(1.0, float(u.N))))

                    best_score = -1e18
                    best_act = -1
                    best_p = 0.0
                    can_clone_more = (total_branches_used + len(clone_reqs) < self.max_total_branches)
                    for a_k, p_k in zip(u.cand_acts, u.cand_priors):
                        ch = u.children.get(a_k)
                        if ch is not None:
                            q_pov = (ch.W / ch.N) if is_mine else -(ch.W / ch.N)
                            sc = q_pov + self.c_puct * p_k * sqrt_n / (1.0 + ch.N)
                        else:
                            if u.branch_idx < 0:
                                continue
                            is_last = (len(u.children) + 1 >= len(u.cand_acts))
                            if (not is_last) and (not can_clone_more):
                                continue
                            sc = fpu + self.c_puct * p_k * sqrt_n
                        if sc > best_score:
                            best_score = sc
                            best_act = a_k
                            best_p = p_k

                    if best_act < 0:
                        rebackup_paths.append((path, u.v_crit))
                        break
                    if best_act in u.children:
                        u = u.children[best_act]
                        path.append(u)
                        continue

                    if len(u.children) + 1 >= len(u.cand_acts):
                        inplace_reqs.append((u, best_act, best_p, path))
                    else:
                        clone_reqs.append((u, best_act, best_p, path))
                    break

            for path_rb, val_rb in rebackup_paths:
                for nd in path_rb:
                    nd.N += 1
                    nd.W += val_rb

            if (not clone_reqs) and (not inplace_reqs):
                break

            # Build combined new-children batch; CRITICAL: clone_branches BEFORE step_branches_subset!
            comb_meta: List[Tuple[_PUCTNode, int, List[_PUCTNode]]] = []
            comb_bidxs: List[int] = []
            comb_obs_chunks: List[dict] = []
            comb_dones: List[np.ndarray] = []
            comb_tps: List[np.ndarray] = []
            comb_wins: List[np.ndarray] = []
            comb_oks: List[np.ndarray] = []
            comb_rs_my: List[np.ndarray] = []
            comb_rs_opp: List[np.ndarray] = []
            comb_plies: List[int] = []
            comb_depths: List[int] = []

            if clone_reqs:
                t_cl0 = time.perf_counter()
                cl_out = sess.clone_branches(
                    [u.branch_idx for u, _, _, _ in clone_reqs],
                    [a for _, a, _, _ in clone_reqs],
                )
                spawn_ms += (time.perf_counter() - t_cl0) * 1000.0
                new_bs = np.asarray(cl_out["branch_indices"], dtype=np.int32).tolist()
                total_branches_used += len(clone_reqs)
                comb_obs_chunks.append(cl_out["obs"])
                comb_dones.append(np.asarray(cl_out["dones"], dtype=bool))
                comb_tps.append(np.asarray(cl_out["to_plays"], dtype=np.int32))
                comb_wins.append(np.asarray(cl_out["winners"], dtype=np.int32))
                comb_oks.append(np.asarray(cl_out["ok"], dtype=bool))
                for (u, act_c, _p_c, path_c), nb in zip(clone_reqs, new_bs):
                    comb_meta.append((u, act_c, path_c))
                    comb_bidxs.append(int(nb))
                    comb_rs_my.append(u.rs_my_after)  # type: ignore[arg-type]
                    comb_rs_opp.append(u.rs_opp_after)  # type: ignore[arg-type]
                    comb_plies.append(u.ply + 1)
                    comb_depths.append(u.depth + 1)

            if inplace_reqs:
                in_bidxs = [u.branch_idx for u, _, _, _ in inplace_reqs]
                st_out = sess.step_branches_subset(in_bidxs, [a for _, a, _, _ in inplace_reqs])
                n_inplace_reuse += len(inplace_reqs)
                comb_obs_chunks.append(st_out["obs"])
                comb_dones.append(np.asarray(st_out["dones"], dtype=bool))
                comb_tps.append(np.asarray(st_out["to_plays"], dtype=np.int32))
                comb_wins.append(np.asarray(st_out["winners"], dtype=np.int32))
                comb_oks.append(np.asarray(st_out["ok"], dtype=bool))
                for (u, act_c, _p_c, path_c), sb in zip(inplace_reqs, in_bidxs):
                    u.branch_idx = -1  # live C++ slot transferred cleanly to its final child
                    comb_meta.append((u, act_c, path_c))
                    comb_bidxs.append(int(sb))
                    comb_rs_my.append(u.rs_my_after)  # type: ignore[arg-type]
                    comb_rs_opp.append(u.rs_opp_after)  # type: ignore[arg-type]
                    comb_plies.append(u.ply + 1)
                    comb_depths.append(u.depth + 1)

            if len(comb_obs_chunks) == 1:
                comb_obs = comb_obs_chunks[0]
                c_dones = comb_dones[0]
                c_tps = comb_tps[0]
                c_wins = comb_wins[0]
                c_oks = comb_oks[0]
            else:
                comb_obs = {k: np.concatenate([ch[k] for ch in comb_obs_chunks], axis=0) for k in comb_obs_chunks[0]}
                c_dones = np.concatenate(comb_dones, axis=0)
                c_tps = np.concatenate(comb_tps, axis=0)
                c_wins = np.concatenate(comb_wins, axis=0)
                c_oks = np.concatenate(comb_oks, axis=0)

            new_nodes = self._init_and_compress_nodes(
                sess=sess,
                obs_dict=comb_obs,
                dones_arr=c_dones,
                tp_arr=c_tps,
                win_arr=c_wins,
                ok_arr=c_oks,
                branch_idxs=comb_bidxs,
                rs_my_in=np.stack(comb_rs_my, axis=0),
                rs_opp_in=np.stack(comb_rs_opp, axis=0),
                base_plies=comb_plies,
                base_depths=comb_depths,
                my_side=my_side,
                rs_dtype=rs_dtype,
                max_fc=self.max_forced_chain,
            )

            for (parent, act_c, path_c), ch_node in zip(comb_meta, new_nodes):
                parent.children[act_c] = ch_node
                if parent.to_play == my_side:
                    n_my_exp += 1
                else:
                    n_opp_exp += 1
                if ch_node.depth > max_depth_reached:
                    max_depth_reached = ch_node.depth
                if ch_node.ply > max_ply_reached:
                    max_ply_reached = ch_node.ply
                val_bp = ch_node.term_val if ch_node.is_terminal else ch_node.v_crit
                for nd in path_c:
                    nd.N += 1
                    nd.W += val_bp

        sess.clear_branches()

        # Bottom-up Visit-Regularized Expectiminimax backup over each explored PUCT tree
        def _backup_val(node: _PUCTNode) -> float:
            if node.is_terminal:
                return node.term_val
            if not node.children:
                return node.v_crit
            c_vals = []
            for a_k, p_k in zip(node.cand_acts, node.cand_priors):
                ch = node.children.get(a_k)
                if ch is not None:
                    v_rec = _backup_val(ch)
                    if (not ch.is_terminal) and (node.to_play == my_side):
                        # Empirical-Bayes shrinkage prevents single-visit (N=1) noisy Critic spikes from hijacking MAX
                        v_eff = (float(ch.N) * v_rec + 0.5 * node.v_crit) / (float(ch.N) + 0.5)
                    else:
                        v_eff = v_rec
                    c_vals.append((p_k, v_eff))
            if not c_vals:
                return node.v_crit
            if node.to_play == my_side:
                best_v = c_vals[0][1]
                best_sc = best_v + 0.005 * float(np.log(max(c_vals[0][0], 1e-6)))
                for p_k, v_k in c_vals[1:]:
                    sc_k = v_k + 0.005 * float(np.log(max(p_k, 1e-6)))
                    if sc_k > best_sc:
                        best_sc = sc_k
                        best_v = v_k
                return best_v
            # Opponent node: preserve unexpanded prior mass at node.v_crit so 1-child expansion never ignores handtraps
            p_exp = sum(p_k for p_k, _ in c_vals)
            p_unexp = max(0.0, 1.0 - p_exp)
            p_tot = max(p_exp + p_unexp, 1e-12)
            v_exp = (sum(p_k * v_k for p_k, v_k in c_vals) + p_unexp * node.v_crit) / p_tot
            v_min = min(v_k for _, v_k in c_vals)
            if p_unexp > 0.10:
                v_min = min(v_min, node.v_crit)
            return (1.0 - eff_opp_pess) * v_exp + eff_opp_pess * v_min

        vals_mat = np.zeros((m_f, K_final), dtype=np.float32)
        for i_f in range(m_f):
            for k_i in range(K_final):
                vals_mat[i_f, k_i] = _backup_val(roots[i_f * K_final + k_i])

        mean_v = np.mean(vals_mat, axis=1)
        min_v = np.min(vals_mat, axis=1)
        lethal_frac = np.mean(vals_mat >= 0.999, axis=1)
        cand_cvar = np.where((lethal_frac >= 0.5) & (mean_v >= 0.80), min(eff_cvar, self.cvar_alpha), eff_cvar)
        w_mean = np.maximum(0.0, 1.0 - cand_cvar - opt_bonus)
        q_final = w_mean * mean_v + cand_cvar * min_v
        if opt_bonus > 0.0:
            top_u = np.mean(np.sort(vals_mat, axis=1)[:, -2:], axis=1) if K_final >= 2 else np.max(vals_mat, axis=1)
            q_final = q_final + opt_bonus * top_u

        # Build unified q_scores across all m_init screened actions for clean ExIt pi_search targets
        if q_screen_all is not None:
            q_all = np.minimum(q_screen_all, float(np.min(q_final)) - 0.05).astype(np.float32)
            for loc_f, orig_i in enumerate(finalist_orig_idxs):
                q_all[orig_i] = q_final[loc_f]
        else:
            q_all = q_final.astype(np.float32)

        all_win = np.all(vals_mat >= 0.999, axis=1)
        if np.any(all_win):
            best_f = int(np.argmax(all_win.astype(np.float32) * 100.0 + q_final))
            chosen_act = finalist_acts[best_f]
            pi_search = np.zeros_like(prior_probs)
            pi_search[chosen_act] = 1.0
            meta.update({
                "triggered": True,
                "chosen_act": chosen_act,
                "stage": stage + "_lethal",
                "search_ms": (time.perf_counter() - t0) * 1000.0,
                "spawn_ms": round(spawn_ms, 2),
                "turn": turn,
                "step_count": int(ps.get("step_count", 0)),
                "q_scores": [float(x) for x in q_all],
                "cand_acts": cand_acts_all,
                "max_forks": n_my_exp,
                "min_forks": n_opp_exp,
                "n_branches": total_branches_used,
                "n_inplace_reuse": n_inplace_reuse,
                "max_depth": max_depth_reached,
                "max_ply": max_ply_reached,
            })
            return rs_next, chosen_act, pi_search, float(q_final[best_f]), meta

        # P0-1 Fix: Selection-aligned ExIt target strictly supported on Stage-2 finalists
        pi_search, pi_legacy, final_scores, chosen_act = build_selection_aligned_exit_pi(
            prior_probs, finalist_acts, q_final, self.c_prior,
            exit_temp=self.exit_temp, q_temp_legacy=self.q_temp,
        )
        p_sorted = np.sort(pi_search[finalist_acts])[::-1]
        top2_margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else float(p_sorted[0])

        meta.update({
            "triggered": True,
            "chosen_act": chosen_act,
            "stage": stage,
            "search_ms": (time.perf_counter() - t0) * 1000.0,
            "spawn_ms": round(spawn_ms, 2),
            "turn": turn,
            "step_count": int(ps.get("step_count", 0)),
            "q_scores": [float(x) for x in q_final],
            "final_scores": [float(x) for x in final_scores],
            "cand_priors": [float(prior_probs[a]) for a in finalist_acts],
            "cand_acts": finalist_acts,
            "pi_search_legacy": pi_legacy,
            "top2_margin": top2_margin,
            "max_forks": n_my_exp,
            "min_forks": n_opp_exp,
            "n_branches": total_branches_used,
            "n_inplace_reuse": n_inplace_reuse,
            "max_depth": max_depth_reached,
            "max_ply": max_ply_reached,
        })
        return rs_next, chosen_act, pi_search, float(np.max(q_final)), meta


class SequentialHalvingTreeSearchAgent(MultiDepthTreeSearchAgent):
    """
    Phase 3B (`tree_v3_sh`): Two-Stage Sequential Halving + Independent World Doubling
    + Trimmed CVaR + Optional 3-Way High-Uncertainty Forking on top of Lazy Expectiminimax.

    Reviewer-audited safeguards:
      1) Forced Top-1 Prior Survival: greedy/top-1 prior action is ALWAYS protected into Stage 2
         (`finalists = [a_prior_top1] + top_(m_keep-1)(other Stage-1 cands)`), preventing
         K_s=4 screening noise from eliminating core Turn-1 combo starters.
      2) Zero Selection Bias (Independent Worlds): Stage 2 draws `K_f` (e.g. 12) FRESH shared CRN
         Belief worlds independent of Stage 1's `K_s` (e.g. 4) screening worlds.
      3) Trimmed CVaR (`mean` of worst `cvar_tail_k` of `K_f` worlds, e.g. 2/12 = 16.7% tail)
         with lethal-preserving protection reduces single-world god-hand `np.min` variance.
      4) Scale-Consistent `pi_search`: strictly supported on Stage-2 finalists (never mixing
         Stage-1 K=4/p=6 Q-values with Stage-2 K=12/p=10 Q-values).
    """

    def __init__(
        self,
        *args,
        m_keep: int = 3,
        k_screen: int = 4,
        screen_forks: int = 2,
        screen_plies: int = 6,
        c_prior_s1: float = 0.055,
        cvar_tail_k: int = 2,
        enable_3way_fork: bool = False,
        three_way_scope: str = "",
        t1_strict_cvar: bool = False,
        fork3_p12_thresh: float = 0.85,
        fork3_p3_min: float = 0.08,
        **kwargs,
    ):
        self.m_keep = max(2, int(m_keep))
        self.k_screen = max(2, int(k_screen))
        self.screen_forks = max(1, int(screen_forks))
        self.screen_plies = max(1, int(screen_plies))
        self.c_prior_s1 = float(c_prior_s1)
        self.cvar_tail_k = max(1, int(cvar_tail_k))
        self.enable_3way_fork = bool(enable_3way_fork)
        scope = (three_way_scope or "").strip().lower()
        if scope not in ("none", "non_t1", "all"):
            scope = "all" if self.enable_3way_fork else "none"
        self.three_way_scope = scope
        self.t1_strict_cvar = bool(t1_strict_cvar)
        self.fork3_p12_thresh = float(fork3_p12_thresh)
        self.fork3_p3_min = float(fork3_p3_min)

        real_tree_forks = max(1, int(kwargs.get("tree_forks", 6)))
        kwargs["tree_forks"] = 1  # prevent super() from building oversized m_init * K_f * F buckets
        super().__init__(*args, **kwargs)
        self.tree_forks = real_tree_forks

        m_init_max = max(self.m_t1, self.m_lbs)
        k_fin_max = max(self.k_t1, self.k_lbs)
        b_s2_root = min(m_init_max, self.m_keep) * k_fin_max
        b_s2_peak = b_s2_root * self.tree_forks
        if self.m_keep >= m_init_max:
            # Single-stage mode (tree_v3_hybrid): 4 compact static buckets, zero Stage-1 overhead
            b_peak = max(8, b_s2_peak)
            b_2x = min(b_peak, b_s2_root * 2)
            b_mid = min(b_peak, (b_2x + b_peak) // 2)
            buckets = sorted({b for b in (b_s2_root, b_2x, b_mid, b_peak) if b > 0})
        else:
            k_s_eff = min(self.k_screen, k_fin_max)
            b_s1_root = m_init_max * k_s_eff
            b_s1_peak = b_s1_root * self.screen_forks
            b_peak = max(8, b_s1_peak, b_s2_peak)
            b_mid = max(b_s1_peak, (b_s2_root + b_s2_peak) // 2)
            buckets = sorted({b for b in (b_s1_root, b_s2_root, b_s1_peak, b_mid, b_peak) if b > 0})
        self._buckets = buckets
        self.b_max = b_peak
        self._buf_pools = {}
        self._vec_pools = {}
        self._branch_actor_logits_fns = {}
        self._branch_critic_fns = {}
        self._branch_obs_val_fns = {}

        actor_masked = self.actor_masked
        actor_vars = self.actor_vars
        critic = self.critic
        critic_vars = self.critic_vars
        hl_gauss = self.hl
        use_raw_v = self.use_raw_value_head
        use_opp_c = self.use_critic_opp_cond

        for b_sz in buckets:
            @jax.jit
            def _b_actor_logits(obs, r_pair, dones, mains):
                rn_pair, logits = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains, train=False, return_belief=False
                )
                return rn_pair, logits

            @jax.jit
            def _b_critic(obs, mains):
                n_b = obs["global_"].shape[0]
                rs0 = critic.init_rnn_state(n_b)
                if use_opp_c:
                    oc = (
                        jnp.zeros((n_b, 8), dtype=jnp.float32)
                        .at[:, 0].set(1.0)
                        .at[:, 1].set(mains.astype(jnp.float32))
                    )
                else:
                    oc = None
                c_rets = critic.apply(
                    critic_vars, obs, rs0, None, train=False, return_raw_value=use_raw_v, opp_cond=oc
                )
                v_logits = c_rets[2] if (use_raw_v and len(c_rets) > 2) else c_rets[1]
                return hl_gauss.logits_to_value(v_logits)

            @jax.jit
            def _b_obs_val(obs, r_pair, dones, mains):
                a_rets = actor_masked.apply(
                    actor_vars, obs, r_pair, dones, mains,
                    train=False, return_belief=False,
                    return_obs_value=True, return_raw_value=use_raw_v,
                )
                # P0-2 Fix: RNNAgentP2 returns (rstate, logits, belief=None, obs_val[, obs_raw_val])
                v_logits = a_rets[4] if (use_raw_v and len(a_rets) >= 5 and a_rets[4] is not None) else a_rets[3]
                return hl_gauss.logits_to_value(v_logits)

            self._branch_actor_logits_fns[b_sz] = _b_actor_logits
            self._branch_critic_fns[b_sz] = _b_critic
            self._branch_obs_val_fns[b_sz] = _b_obs_val

    def _compute_dynamic_risk(self, v_root: float) -> Tuple[float, float, float]:
        eff_opp_pess = self.opp_pessimism
        eff_cvar = self.cvar_alpha
        opt_bonus = 0.0
        if self.dynamic_risk and self.has_obs_value:
            v_r = float(np.clip(v_root, -1.0, 1.0))
            if v_r > self.risk_v_hi:
                t_hi = min(1.0, (v_r - self.risk_v_hi) / max(0.90 - self.risk_v_hi, 0.10))
                eff_opp_pess = self.opp_pessimism + t_hi * max(0.0, 0.62 - self.opp_pessimism)
                eff_cvar = self.cvar_alpha + t_hi * max(0.0, 0.35 - self.cvar_alpha)
            elif v_r < self.risk_v_lo:
                t_lo = min(1.0, (self.risk_v_lo - v_r) / max(self.risk_v_lo - (-0.90), 0.10))
                eff_opp_pess = self.opp_pessimism * (1.0 - 0.55 * t_lo)
                eff_cvar = max(0.05, self.cvar_alpha * (1.0 - 0.80 * t_lo))
                opt_bonus = 0.12 * t_lo
        return eff_opp_pess, eff_cvar, opt_bonus

    def _run_lazy_tree_stage(
        self,
        sess,
        my_side: int,
        rs_next,
        cand_acts: List[int],
        wh, wst, wmz, wex, wdk, wseeds,
        K: int,
        F: int,
        eff_plies: int,
        eff_opp_pess: float,
        allow_3way: bool,
    ) -> Tuple[np.ndarray, float, int, int, int, int]:
        """Run one full lazy expectiminimax stage and return (vals_mat[m,K], spawn_ms, n_max, n_min, n_3way, cur_B)."""
        m = len(cand_acts)
        B0 = m * K
        B_cap = B0 * F
        b_hands, b_sts, b_mzs, b_exs, b_dks, b_seeds, b_roots = [], [], [], [], [], [], []
        for a_i in cand_acts:
            for k_i in range(K):
                b_hands.append(wh[k_i]); b_sts.append(wst[k_i]); b_mzs.append(wmz[k_i])
                b_exs.append(wex[k_i]); b_dks.append(wdk[k_i]); b_seeds.append(wseeds[k_i])
                b_roots.append(a_i)

        t_sp0 = time.perf_counter()
        cur0 = sess.spawn_determinized_branches(
            my_side, b_hands, b_sts, b_dks, b_seeds, b_roots,
            opp_set_mzone_list=b_mzs, opp_extra_list=b_exs,
        )
        spawn_ms = (time.perf_counter() - t_sp0) * 1000.0

        obs_cur = {k: np.zeros((B_cap,) + v.shape[1:], dtype=v.dtype) for k, v in cur0["obs"].items()}
        for k, v in cur0["obs"].items():
            obs_cur[k][:B0] = v
        dones_cur = np.zeros(B_cap, dtype=bool)
        tp_cur = np.zeros(B_cap, dtype=np.int32)
        win_cur = np.zeros(B_cap, dtype=np.int32)
        dones_cur[:B0] = np.asarray(cur0["dones"], dtype=bool)
        tp_cur[:B0] = np.asarray(cur0["to_plays"], dtype=np.int32)
        win_cur[:B0] = np.asarray(cur0["winners"], dtype=np.int32)
        cur_B = B0

        rs_dtype = rs_next.dtype
        rs_dim = int(rs_next.shape[-1])
        rs_my = np.zeros((B_cap, rs_dim), dtype=np.float32)
        rs_opp = np.zeros((B_cap, rs_dim), dtype=np.float32)
        rs_my[:B0] = np.asarray(rs_next, dtype=np.float32)

        term_seen = np.zeros(B_cap, dtype=bool)
        term_val = np.zeros(B_cap, dtype=np.float32)

        def _mark_done(b_idx: int) -> bool:
            if dones_cur[b_idx]:
                if not term_seen[b_idx]:
                    term_seen[b_idx] = True
                    w = int(win_cur[b_idx])
                    term_val[b_idx] = (1.0 if w == my_side else -1.0) if w in (0, 1) else 0.0
                return True
            return False

        active_nodes: List[Tuple[int, int, int]] = []
        final_leaf_branch: Dict[int, int] = {}
        for gid in range(B0):
            if _mark_done(gid):
                final_leaf_branch[gid] = gid
            else:
                active_nodes.append((gid, gid, F))

        # Generalized fork_records: (parent_nid, [(child_nid, p_norm), ...], is_mine)
        fork_records: List[Tuple[int, List[Tuple[int, float]], bool]] = []
        next_nid = B0
        n_max_forks = 0
        n_min_forks = 0
        n_3way_forks = 0

        for _ply in range(eff_plies):
            if not active_nodes:
                break
            n_act = len(active_nodes)
            act_b = np.asarray([b for _, b, _ in active_nodes], dtype=np.int32)
            bk = self._select_bucket(n_act)
            obs_act = {k: v[act_b] for k, v in obs_cur.items()}
            obs_pad = self._pad_obs_into(obs_act, bk)
            tp_act = tp_cur[act_b]
            dones_b, mains_b = self._pad_dones_mains(dones_cur[act_b], tp_act == my_side, bk)
            rs_in = self._pad_rstate_pair(
                (jnp.asarray(rs_my[act_b], dtype=rs_dtype), jnp.asarray(rs_opp[act_b], dtype=rs_dtype)), bk
            )
            (rn_my, rn_opp), logits_j = self._branch_actor_logits_fns[bk](
                obs_pad, rs_in, jnp.asarray(dones_b), jnp.asarray(mains_b)
            )
            rs_my[act_b] = np.asarray(rn_my[:n_act], dtype=np.float32)
            rs_opp[act_b] = np.asarray(rn_opp[:n_act], dtype=np.float32)
            logits_np = np.asarray(logits_j[:n_act], dtype=np.float32)

            step_idxs: List[int] = []
            step_acts: List[int] = []
            stepped_nodes: List[Tuple[int, int, int]] = []
            clone_srcs: List[int] = []
            clone_acts: List[int] = []
            cloned_nodes: List[Tuple[int, int, int]] = []

            for i_loc, (nid, b_idx, budget) in enumerate(active_nodes):
                row_l = logits_np[i_loc]
                legal_s = np.where(row_l > -1e6)[0]
                if len(legal_s) == 0:
                    step_idxs.append(b_idx); step_acts.append(0)
                    stepped_nodes.append((nid, b_idx, budget))
                    continue
                if len(legal_s) == 1:
                    step_idxs.append(b_idx); step_acts.append(int(legal_s[0]))
                    stepped_nodes.append((nid, b_idx, budget))
                    continue

                l_leg = row_l[legal_s]
                e_leg = np.exp(np.clip(l_leg - float(np.max(l_leg)), -40.0, 0.0))
                p_leg = e_leg / max(float(e_leg.sum()), 1e-12)
                top_ord = np.argsort(-p_leg)[:3]
                a1 = int(legal_s[top_ord[0]])
                p1 = float(p_leg[top_ord[0]])
                a2 = int(legal_s[top_ord[1]])
                p2 = float(p_leg[top_ord[1]])

                branch_msg_id = int(obs_cur["actions_"][b_idx, 0, 3]) if "actions_" in obs_cur else 0
                do_3way = (
                    allow_3way
                    and branch_msg_id != 11
                    and budget >= 3
                    and len(top_ord) >= 3
                    and p1 < self.fork_tau
                    and (p1 + p2) < self.fork3_p12_thresh
                    and float(p_leg[top_ord[2]]) >= self.fork3_p3_min
                )
                if do_3way:
                    a3 = int(legal_s[top_ord[2]])
                    p3 = float(p_leg[top_ord[2]])
                    # Balanced 3-way split: F=6 -> (2,2,2), F=5 -> (2,2,1), F=4 -> (2,1,1), F=3 -> (1,1,1)
                    b2 = max(1, budget // 3)
                    b1 = max(1, (budget - b2) // 2)
                    b0 = budget - b1 - b2
                    c0, c1, c2 = next_nid, next_nid + 1, next_nid + 2
                    next_nid += 3
                    is_mine = bool(tp_cur[b_idx] == my_side)
                    if is_mine:
                        n_max_forks += 1
                    else:
                        n_min_forks += 1
                    n_3way_forks += 1
                    p_sum = max(p1 + p2 + p3, 1e-12)
                    fork_records.append((nid, [(c0, p1 / p_sum), (c1, p2 / p_sum), (c2, p3 / p_sum)], is_mine))
                    step_idxs.append(b_idx); step_acts.append(a1)
                    stepped_nodes.append((c0, b_idx, b0))
                    clone_srcs.append(b_idx); clone_acts.append(a2)
                    cloned_nodes.append((c1, b_idx, b1))
                    clone_srcs.append(b_idx); clone_acts.append(a3)
                    cloned_nodes.append((c2, b_idx, b2))
                elif budget >= 2 and p1 < self.fork_tau and branch_msg_id != 11:
                    mid = budget // 2
                    c0, c1 = next_nid, next_nid + 1
                    next_nid += 2
                    is_mine = bool(tp_cur[b_idx] == my_side)
                    if is_mine:
                        n_max_forks += 1
                    else:
                        n_min_forks += 1
                    p_sum = max(p1 + p2, 1e-12)
                    fork_records.append((nid, [(c0, p1 / p_sum), (c1, p2 / p_sum)], is_mine))
                    step_idxs.append(b_idx); step_acts.append(a1)
                    stepped_nodes.append((c0, b_idx, mid))
                    clone_srcs.append(b_idx); clone_acts.append(a2)
                    cloned_nodes.append((c1, b_idx, budget - mid))
                else:
                    step_idxs.append(b_idx); step_acts.append(a1)
                    stepped_nodes.append((nid, b_idx, budget))

            next_active: List[Tuple[int, int, int]] = []
            # CRITICAL: clone BEFORE stepping parents so parent state reflects S_t
            if clone_srcs:
                t_cl0 = time.perf_counter()
                cl_out = sess.clone_branches(clone_srcs, clone_acts)
                spawn_ms += (time.perf_counter() - t_cl0) * 1000.0
                new_bs = np.asarray(cl_out["branch_indices"], dtype=np.int32)
                cl_d = np.asarray(cl_out["dones"], dtype=bool)
                cl_tp = np.asarray(cl_out["to_plays"], dtype=np.int32)
                cl_w = np.asarray(cl_out["winners"], dtype=np.int32)
                for ci, (c_nid, src_b, rem_b) in enumerate(cloned_nodes):
                    nb = int(new_bs[ci])
                    if nb >= cur_B:
                        cur_B = nb + 1
                    rs_my[nb] = rs_my[src_b]
                    rs_opp[nb] = rs_opp[src_b]
                    for k, v in cl_out["obs"].items():
                        obs_cur[k][nb] = v[ci]
                    dones_cur[nb] = cl_d[ci]
                    tp_cur[nb] = cl_tp[ci]
                    win_cur[nb] = cl_w[ci]
                    if _mark_done(nb):
                        final_leaf_branch[c_nid] = nb
                    else:
                        next_active.append((c_nid, nb, rem_b))

            if step_idxs:
                st_out = sess.step_branches_subset(step_idxs, step_acts)
                st_d = np.asarray(st_out["dones"], dtype=bool)
                st_tp = np.asarray(st_out["to_plays"], dtype=np.int32)
                st_w = np.asarray(st_out["winners"], dtype=np.int32)
                for si, (snid, sb, sbud) in enumerate(stepped_nodes):
                    for k, v in st_out["obs"].items():
                        obs_cur[k][sb] = v[si]
                    dones_cur[sb] = st_d[si]
                    tp_cur[sb] = st_tp[si]
                    win_cur[sb] = st_w[si]
                    if _mark_done(sb):
                        final_leaf_branch[snid] = sb
                    else:
                        next_active.append((snid, sb, sbud))

            active_nodes = next_active

        for nid, b_idx, _ in active_nodes:
            final_leaf_branch[nid] = b_idx

        cur_eval = {
            "obs": {k: v[:cur_B] for k, v in obs_cur.items()},
            "dones": dones_cur[:cur_B],
            "to_plays": tp_cur[:cur_B],
        }
        bk_eval = self._select_bucket(cur_B)
        rs_eval = self._pad_rstate_pair(
            (jnp.asarray(rs_my[:cur_B], dtype=rs_dtype), jnp.asarray(rs_opp[:cur_B], dtype=rs_dtype)), bk_eval
        )
        leaf_vals = self._eval_leaves(cur_eval, term_seen[:cur_B], term_val[:cur_B], my_side, rs_b=rs_eval)
        sess.clear_branches()

        node_val = {nid: float(leaf_vals[b_idx]) for nid, b_idx in final_leaf_branch.items()}
        for pid, children, is_mine in reversed(fork_records):
            if is_mine:
                best_v = node_val[children[0][0]]
                best_sc = best_v + 0.005 * float(np.log(max(children[0][1], 1e-6)))
                for cid, p_n in children[1:]:
                    vc = node_val[cid]
                    sc = vc + 0.005 * float(np.log(max(p_n, 1e-6)))
                    if sc > best_sc:
                        best_sc = sc
                        best_v = vc
                node_val[pid] = best_v
            else:
                v_exp = sum(p_n * node_val[cid] for cid, p_n in children)
                v_min = min(node_val[cid] for cid, _ in children)
                node_val[pid] = (1.0 - eff_opp_pess) * v_exp + eff_opp_pess * v_min

        vals_mat = np.zeros((m, K), dtype=np.float32)
        for a_idx in range(m):
            for k_idx in range(K):
                vals_mat[a_idx, k_idx] = node_val[a_idx * K + k_idx]
        return vals_mat, spawn_ms, n_max_forks, n_min_forks, n_3way_forks, cur_B

    def _aggregate_worlds(
        self, vals_mat: np.ndarray, eff_cvar: float, opt_bonus: float, tail_k: int
    ) -> np.ndarray:
        K = vals_mat.shape[1]
        tk = max(1, min(int(tail_k), K))
        sorted_v = np.sort(vals_mat, axis=1)
        mean_v = np.mean(vals_mat, axis=1)
        tail_v = np.mean(sorted_v[:, :tk], axis=1)
        lethal_frac = np.mean(vals_mat >= 0.999, axis=1)
        cand_cvar = np.where((lethal_frac >= 0.5) & (mean_v >= 0.80), min(eff_cvar, self.cvar_alpha), eff_cvar)
        w_mean = np.maximum(0.0, 1.0 - cand_cvar - opt_bonus)
        q_scores = w_mean * mean_v + cand_cvar * tail_v
        if opt_bonus > 0.0:
            top_k = min(max(2, tk), K)
            top_u = np.mean(sorted_v[:, -top_k:], axis=1)
            q_scores = q_scores + opt_bonus * top_u
        return q_scores

    def select_action(
        self,
        sess,
        obs: dict,
        rstate,
        done: bool,
        my_side: int,
        num_options: int,
        rng: np.random.Generator,
        gumbel_temp: float = 0.0,
    ) -> Tuple[jax.Array, int, np.ndarray, float, dict]:
        t0 = time.perf_counter()
        rs_next, root_logits_j, th_p_j, dk_p_j, v_root_j = self._root_forward(obs, rstate, done)
        root_logits = np.asarray(root_logits_j, dtype=np.float32)
        v_root = float(v_root_j)
        trig, prior_probs, top1, margin, ent = self.should_trigger(root_logits)

        greedy_act = int(np.argmax(root_logits))
        meta = {
            "triggered": False,
            "greedy_act": greedy_act,
            "chosen_act": greedy_act,
            "top1_prob": top1,
            "margin": margin,
            "entropy": ent,
            "root_v": round(v_root, 4),
            "stage": "none",
            "search_ms": 0.0,
            "max_forks": 0,
            "min_forks": 0,
        }
        if ("dyn_" in obs) and (obs["dyn_"] is not None) and (int(obs["dyn_"][15]) == 1):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "coin_toss_passthrough"}
        if self.skip_msg_ids and ("actions_" in obs) and (obs["actions_"] is not None):
            if int(obs["actions_"][0, 3]) in self.skip_msg_ids:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "msg_id_skip"}
        if not trig or done:
            return rs_next, greedy_act, prior_probs, v_root, meta
        if self.has_obs_value and self.max_root_abs_v < 0.999 and abs(v_root) > self.max_root_abs_v:
            phase_now = int(obs["global_"][5]) if ("global_" in obs and obs["global_"] is not None) else 0
            a_raw = np.asarray(obs["actions_"]) if ("actions_" in obs and obs["actions_"] is not None) else None
            in_lethal_win = (v_root > 0.0) and (
                (3 <= phase_now <= 7)
                or (a_raw is not None and bool(np.any((a_raw[:, 4] == 6) | (a_raw[:, 4] == 7) | (a_raw[:, 7] == 1))))
            )
            if not in_lethal_win:
                return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "decided_skip"}

        ps = sess.get_public_state(my_side)
        if (
            (int(ps.get("opp_set_st_count", 0)) > 0 or int(ps.get("opp_set_mzone_count", 0)) > 0)
            and not bool(ps.get("can_replace_set_st", False))
        ):
            return rs_next, greedy_act, prior_probs, v_root, {**meta, "stage": "unsafe_set_skip"}
        if float(ps.get("cum_replay_ms", 0.0)) > self.max_replay_ms:
            return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "replay_budget_skip"}

        turn = int(ps["turn"])
        first_seat = int(ps.get("first_seat", -1))
        if first_seat in (0, 1):
            is_t1_first = (turn <= 1) and (first_seat == my_side)
        else:
            is_t1_first = (turn <= 1) and (int(obs["global_"][6]) == 1)

        legal_idxs = np.where(root_logits > -1e6)[0]
        if len(legal_idxs) < 2:
            return rs_next, greedy_act, prior_probs, 0.0, meta

        scores_cand = root_logits[legal_idxs]
        if gumbel_temp > 0.0:
            u = np.clip(rng.uniform(1e-6, 1.0 - 1e-6, size=len(legal_idxs)), 1e-6, 1.0 - 1e-6)
            gumbel = -np.log(-np.log(u))
            scores_cand = scores_cand + gumbel_temp * gumbel
        order = np.argsort(-scores_cand)

        if is_t1_first:
            m_cap = min(len(legal_idxs), self.m_t1)
            K_final = self.k_t1
            stage = "tree_v3_sh_t1"
        else:
            if self.t1_only:
                return rs_next, greedy_act, prior_probs, 0.0, {**meta, "stage": "t1_only_skip"}
            m_cap = min(len(legal_idxs), self.m_lbs)
            K_final = self.k_lbs
            stage = "tree_v3_sh_mid"

        if gumbel_temp <= 0.0 and self.top_p_cand < 1.0 and m_cap > 2:
            sorted_probs = prior_probs[legal_idxs[order[:m_cap]]]
            cump = np.cumsum(sorted_probs)
            m_nuc = int(np.searchsorted(cump, self.top_p_cand)) + 1
            m_init = max(2, min(m_cap, m_nuc))
        else:
            m_init = m_cap

        cand_acts_all = [int(legal_idxs[i]) for i in order[:m_init]]
        is_t1_under_mc = bool(
            is_t1_first and "dyn_" in obs and obs["dyn_"].shape[-1] > 30 and (int(obs["dyn_"][30]) & 0x0A) != 0
        )
        if is_t1_under_mc and len(cand_acts_all) < len(legal_idxs) and "actions_" in obs:
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            cand_set = set(cand_acts_all)
            for idx_o in order[m_init:]:
                ai = int(legal_idxs[idx_o])
                if ai < a_arr.shape[0] and (int(a_arr[ai, 7]) == 3 or int(a_arr[ai, 4]) == 9) and ai not in cand_set:
                    cand_acts_all[-1] = ai
                    break
        th_p = np.asarray(th_p_j, dtype=np.float32)
        dk_p = np.asarray(dk_p_j, dtype=np.float32)
        tog_dyn = (
            (int(obs["dyn_"][22]), int(obs["dyn_"][23]))
            if ("dyn_" in obs and obs["dyn_"].shape[-1] >= 24)
            else None
        )
        eff_opp_pess, eff_cvar, opt_bonus = self._compute_dynamic_risk(v_root)

        spawn_ms = 0.0
        n_max_forks = 0
        n_min_forks = 0
        n_3way_forks = 0
        n_branches_tot = 0

        # Stage 1: Wide screen when m_init > m_keep (guaranteed survival of greedy top-1 prior action)
        if m_init > self.m_keep:
            K_s = min(self.k_screen, K_final)
            wh1, wst1, wmz1, wex1, wdk1, wseeds1 = self.sampler.sample_worlds_full(
                ps, dk_p, th_p, K_s, rng, toggle_dyn=tog_dyn
            )
            vals_s1, sp1_ms, mx1, mn1, tw1, nb1 = self._run_lazy_tree_stage(
                sess=sess, my_side=my_side, rs_next=rs_next, cand_acts=cand_acts_all,
                wh=wh1, wst=wst1, wmz=wmz1, wex=wex1, wdk=wdk1, wseeds=wseeds1,
                K=K_s, F=self.screen_forks, eff_plies=self.screen_plies,
                eff_opp_pess=eff_opp_pess, allow_3way=False,
            )
            spawn_ms += sp1_ms
            n_max_forks += mx1
            n_min_forks += mn1
            n_3way_forks += tw1
            n_branches_tot += nb1

            q_s1 = self._aggregate_worlds(vals_s1, eff_cvar, opt_bonus, tail_k=1)
            log_p_s1 = np.log(np.maximum(prior_probs[cand_acts_all], 1e-8))
            rank_s1 = q_s1 + self.c_prior_s1 * log_p_s1

            # Safeguard #1: Always keep greedy/top-1 prior action + best (m_keep - 1) other candidates
            prot_act = greedy_act if greedy_act in cand_acts_all else cand_acts_all[0]
            other_idxs = [i for i, a in enumerate(cand_acts_all) if a != prot_act]
            other_idxs.sort(key=lambda i: -float(rank_s1[i]))
            finalist_acts = [prot_act] + [cand_acts_all[i] for i in other_idxs[: self.m_keep - 1]]
        else:
            finalist_acts = list(cand_acts_all)

        # Stage 2 (or Single-Stage tree_v3_hybrid when m_init <= m_keep): Independent fresh K_final CRN worlds
        allow_3way_s2 = (
            (self.three_way_scope == "all")
            or (self.three_way_scope == "non_t1" and not is_t1_first)
        )
        wh2, wst2, wmz2, wex2, wdk2, wseeds2 = self.sampler.sample_worlds_full(
            ps, dk_p, th_p, K_final, rng, toggle_dyn=tog_dyn
        )
        vals_mat, sp2_ms, mx2, mn2, tw2, nb2 = self._run_lazy_tree_stage(
            sess=sess, my_side=my_side, rs_next=rs_next, cand_acts=finalist_acts,
            wh=wh2, wst=wst2, wmz=wmz2, wex=wex2, wdk=wdk2, wseeds=wseeds2,
            K=K_final, F=self.tree_forks, eff_plies=self.tree_plies + (6 if is_t1_under_mc else 0),
            eff_opp_pess=eff_opp_pess, allow_3way=allow_3way_s2,
        )
        spawn_ms += sp2_ms
        n_max_forks += mx2
        n_min_forks += mn2
        n_3way_forks += tw2
        n_branches_tot += nb2

        # Safeguard #2: Turn-order-adaptive Trimmed CVaR (strict min Going-1st T1, trimmed tail Going-2nd/midgame)
        if K_final <= 4 or (self.t1_strict_cvar and is_t1_first):
            eff_tail_k = 1
        else:
            eff_tail_k = min(self.cvar_tail_k, max(1, K_final // 3))
        q_scores = self._aggregate_worlds(vals_mat, eff_cvar, opt_bonus, tail_k=eff_tail_k)

        # Guaranteed lethal override
        all_win = np.all(vals_mat >= 0.999, axis=1)
        if np.any(all_win):
            best_pos = int(np.argmax(all_win.astype(np.float32) * 100.0 + q_scores))
            chosen_act = finalist_acts[best_pos]
            pi_search = np.zeros_like(prior_probs)
            pi_search[chosen_act] = 1.0
            meta.update({
                "triggered": True,
                "chosen_act": chosen_act,
                "stage": stage + "_lethal",
                "search_ms": (time.perf_counter() - t0) * 1000.0,
                "spawn_ms": round(spawn_ms, 2),
                "turn": turn,
                "step_count": int(ps.get("step_count", 0)),
                "q_scores": [float(x) for x in q_scores],
                "cand_acts": finalist_acts,
                "max_forks": n_max_forks,
                "min_forks": n_min_forks,
                "n_3way_forks": n_3way_forks,
                "n_branches": n_branches_tot,
            })
            return rs_next, chosen_act, pi_search, float(q_scores[best_pos]), meta

        # P0-1 Fix: Selection-aligned ExIt target strictly supported on Stage-2 finalists
        pi_search, pi_legacy, final_scores, chosen_act = build_selection_aligned_exit_pi(
            prior_probs, finalist_acts, q_scores, self.c_prior,
            exit_temp=self.exit_temp, q_temp_legacy=self.q_temp,
        )
        p_sorted = np.sort(pi_search[finalist_acts])[::-1]
        top2_margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else float(p_sorted[0])

        meta.update({
            "triggered": True,
            "chosen_act": chosen_act,
            "stage": stage,
            "search_ms": (time.perf_counter() - t0) * 1000.0,
            "spawn_ms": round(spawn_ms, 2),
            "turn": turn,
            "step_count": int(ps.get("step_count", 0)),
            "q_scores": [float(x) for x in q_scores],
            "final_scores": [float(x) for x in final_scores],
            "cand_priors": [float(prior_probs[a]) for a in finalist_acts],
            "cand_acts": finalist_acts,
            "pi_search_legacy": pi_legacy,
            "top2_margin": top2_margin,
            "max_forks": n_max_forks,
            "min_forks": n_min_forks,
            "n_3way_forks": n_3way_forks,
            "n_branches": n_branches_tot,
        })
        return rs_next, chosen_act, pi_search, float(np.max(q_scores)), meta
