"""League & AlphaStar PFSP Opponent Pool Manager with CPU parameter cache and Elo tracking."""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import flax
import jax
import numpy as np


def compute_elo_update(r_a: float, r_b: float, score_a: float, k: float = 16.0):
    exp_a = 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))
    delta = k * (score_a - exp_a)
    return r_a + delta, r_b - delta


@dataclass
class LeagueOpponent:
    name: str
    kind: str  # "seed", "exploiter", "snapshot"
    ckpt_path: str
    actor_vars_cpu: Any = field(repr=False)
    elo: float = 1500.0
    ema_wr: float = 0.5
    games: int = 0
    wins: int = 0
    draws: int = 0
    per_deck_wins: Dict[int, float] = field(default_factory=dict)
    per_deck_games: Dict[int, int] = field(default_factory=dict)
    per_deck_ema_wr: Dict[int, float] = field(default_factory=dict)
    per_deck_ema_fast: Dict[int, float] = field(default_factory=dict)
    per_deck_ema_slow: Dict[int, float] = field(default_factory=dict)
    per_matchup_wins: Dict[str, float] = field(default_factory=dict)
    per_matchup_games: Dict[str, int] = field(default_factory=dict)
    created_update: int = 0
    content_sha256: str = ""

    def win_rate(self) -> float:
        return self.wins / self.games if self.games > 0 else 0.5

    def to_summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "ckpt_path": self.ckpt_path,
            "created_update": int(self.created_update),
            "content_sha256": str(self.content_sha256),
            "elo": round(float(self.elo), 2),
            "ema_wr": round(float(self.ema_wr), 4),
            "games": int(self.games),
            "wins": int(self.wins),
            "draws": int(self.draws),
            "win_rate": round(float(self.win_rate()), 4),
            "per_deck_games": {str(d): int(g) for d, g in sorted(self.per_deck_games.items())},
            "per_deck_wins": {str(d): round(float(w), 4) for d, w in sorted(self.per_deck_wins.items())},
            "per_deck_wr": {
                str(d): round(self.per_deck_wins.get(d, 0) / g, 4)
                for d, g in sorted(self.per_deck_games.items())
                if g > 0
            },
            "per_deck_ema_wr": {
                str(d): round(float(v), 4)
                for d, v in sorted(self.per_deck_ema_wr.items())
            },
            "per_deck_ema_fast": {
                str(d): round(float(v), 4)
                for d, v in sorted(self.per_deck_ema_fast.items())
            },
            "per_deck_ema_slow": {
                str(d): round(float(v), 4)
                for d, v in sorted(self.per_deck_ema_slow.items())
            },
            "per_matchup_games": {str(m): int(g) for m, g in sorted(self.per_matchup_games.items()) if g > 0},
            "per_matchup_wins": {str(m): round(float(self.per_matchup_wins.get(m, 0.0)), 4) for m, g in sorted(self.per_matchup_games.items()) if g > 0},
            "per_matchup_wr": {
                m: round(self.per_matchup_wins.get(m, 0) / g, 4)
                for m, g in sorted(self.per_matchup_games.items())
                if g > 0
            },
        }


def _strip_embed0_cpu(actor_vars):
    """Move actor variables to host NumPy/CPU and drop large frozen Embed_0 copy."""
    v = jax.device_get(actor_vars)
    p = flax.core.unfreeze(v["params"])
    if "EncoderP2_0" in p and "CardLookup" in p["EncoderP2_0"] and "Embed_0" in p["EncoderP2_0"]["CardLookup"]:
        p["EncoderP2_0"] = dict(p["EncoderP2_0"])
        p["EncoderP2_0"]["CardLookup"] = dict(p["EncoderP2_0"]["CardLookup"])
        p["EncoderP2_0"]["CardLookup"]["Embed_0"] = dict(p["EncoderP2_0"]["CardLookup"]["Embed_0"])
        p["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = None
    return {"params": p, "batch_stats": v.get("batch_stats", {})}


def _make_actor_lite_payload(actor_vars):
    """Build compact serialization payload for actor params by shrinking frozen Embed_0 to 0-len array."""
    v = jax.device_get(actor_vars)
    p = flax.core.unfreeze(v["params"])
    if "EncoderP2_0" in p and "CardLookup" in p["EncoderP2_0"] and "Embed_0" in p["EncoderP2_0"]["CardLookup"]:
        p["EncoderP2_0"] = dict(p["EncoderP2_0"])
        p["EncoderP2_0"]["CardLookup"] = dict(p["EncoderP2_0"]["CardLookup"])
        p["EncoderP2_0"]["CardLookup"]["Embed_0"] = dict(p["EncoderP2_0"]["CardLookup"]["Embed_0"])
        p["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = np.zeros((0,), dtype=np.float32)
    return {"params": p, "batch_stats": v.get("batch_stats", {})}


def _attach_gpu_embed0(actor_vars_cpu, shared_gpu_embed0, device):
    """Put lightweight trainable actor params onto GPU and attach shared frozen Embed_0."""
    v = jax.device_put({"params": actor_vars_cpu["params"], "batch_stats": actor_vars_cpu.get("batch_stats", {})}, device)
    p = flax.core.unfreeze(v["params"])
    if shared_gpu_embed0 is not None and "EncoderP2_0" in p and "CardLookup" in p["EncoderP2_0"]:
        p["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0
    return {"params": p, "batch_stats": v["batch_stats"]}


class LeagueManager:
    """Manages opponent pool checkpoints in CPU RAM and AlphaStar PFSP sampling."""

    def __init__(
        self,
        actor_template: Any,
        critic_template: Any,
        shared_gpu_embed0: Any = None,
        device: Any = None,
        pfsp_p: float = 2.0,
        pfsp_floor: float = 0.05,
        ema_decay: float = 0.98,
    ):
        self.actor_template = actor_template
        self.critic_template = critic_template
        self.shared_gpu_embed0 = shared_gpu_embed0
        self.device = device
        self.pfsp_p = float(pfsp_p)
        self.pfsp_floor = float(pfsp_floor)
        self.ema_decay = float(ema_decay)
        self.main_elo: float = 1500.0
        self.opponents: Dict[str, LeagueOpponent] = {}
        self._actor_lite_template = _make_actor_lite_payload(actor_template)

    def load_actor_from_ckpt(self, ckpt_path: str) -> Any:
        with open(ckpt_path, "rb") as f:
            raw = f.read()
        if str(ckpt_path).endswith(".actor_lite"):
            try:
                loaded_actor = flax.serialization.from_bytes(self._actor_lite_template, raw)
                return _strip_embed0_cpu(loaded_actor)
            except ValueError:
                from ygoai.rl.jax.agent_p2 import warmstart_merge_params
                raw_dict = flax.serialization.msgpack_restore(raw)
                merged, _ = warmstart_merge_params(flax.core.unfreeze(self._actor_lite_template), raw_dict)
                return _strip_embed0_cpu(merged)
        tmpl = {"actor": self.actor_template, "critic": self.critic_template}
        try:
            loaded = flax.serialization.from_bytes(tmpl, raw)
            return _strip_embed0_cpu(loaded["actor"])
        except ValueError:
            from ygoai.rl.jax.agent_p2 import warmstart_merge_params
            raw_dict = flax.serialization.msgpack_restore(raw)
            raw_actor = raw_dict["actor"] if isinstance(raw_dict, dict) and "actor" in raw_dict else raw_dict
            merged, _ = warmstart_merge_params(flax.core.unfreeze(self.actor_template), raw_actor)
            return _strip_embed0_cpu(merged)

    def upsert_opponent_from_ckpt(
        self,
        name: str,
        kind: str,
        ckpt_path: str,
        elo: Optional[float] = None,
        created_update: int = 0,
        content_sha256: str = "",
    ) -> Optional[bool]:
        """
        Load actor checkpoint and insert or hot-swap existing opponent weights.
        Returns:
          True  -> newly added opponent
          False -> existing opponent genuinely hot-swapped (content hash changed)
          None  -> content hash identical (no-op; preserves ema_wr & stats!)
        """
        existing = self.opponents.get(name)
        if existing is not None and content_sha256 and existing.content_sha256 == content_sha256:
            existing.ckpt_path = str(ckpt_path)
            return None
        actor_cpu = self.load_actor_from_ckpt(ckpt_path)
        if existing is not None:
            existing.actor_vars_cpu = actor_cpu
            existing.ckpt_path = str(ckpt_path)
            existing.content_sha256 = str(content_sha256)
            # Only blend ema_wr toward 0.5 when weights genuinely changed!
            existing.ema_wr = 0.5 * float(existing.ema_wr) + 0.25
            if existing.created_update <= 0 and created_update > 0:
                existing.created_update = int(created_update)
            return False
        self.opponents[name] = LeagueOpponent(
            name=name,
            kind=kind,
            ckpt_path=str(ckpt_path),
            actor_vars_cpu=actor_cpu,
            elo=float(elo if elo is not None else self.main_elo),
            ema_wr=0.5,
            created_update=int(created_update),
            content_sha256=str(content_sha256),
        )
        return True

    def add_opponent_from_ckpt(
        self, name: str, kind: str, ckpt_path: str, elo: Optional[float] = None, created_update: int = 0
    ) -> LeagueOpponent:
        actor_cpu = self.load_actor_from_ckpt(ckpt_path)
        opp = LeagueOpponent(
            name=name,
            kind=kind,
            ckpt_path=str(ckpt_path),
            actor_vars_cpu=actor_cpu,
            elo=float(elo if elo is not None else self.main_elo),
            ema_wr=0.5,
            created_update=int(created_update),
        )
        self.opponents[name] = opp
        return opp

    def add_opponent_vars(
        self, name: str, kind: str, ckpt_path: str, actor_vars: Any, elo: Optional[float] = None, created_update: int = 0
    ) -> LeagueOpponent:
        opp = LeagueOpponent(
            name=name,
            kind=kind,
            ckpt_path=str(ckpt_path),
            actor_vars_cpu=_strip_embed0_cpu(actor_vars),
            elo=float(elo if elo is not None else self.main_elo),
            ema_wr=0.5,
            created_update=int(created_update),
        )
        self.opponents[name] = opp
        return opp

    def pfsp_probabilities(self) -> Dict[str, float]:
        if not self.opponents:
            return {}
        names = list(self.opponents.keys())
        weights = np.array(
            [max(0.0, 1.0 - self.opponents[n].ema_wr) ** self.pfsp_p + self.pfsp_floor for n in names],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        return {n: float(p) for n, p in zip(names, probs)}

    def sample_opponent(self, rng: Optional[np.random.Generator] = None) -> LeagueOpponent:
        probs_map = self.pfsp_probabilities()
        names = list(probs_map.keys())
        probs = np.array([probs_map[n] for n in names], dtype=np.float64)
        idx = int(rng.choice(len(names), p=probs)) if rng is not None else int(np.random.choice(len(names), p=probs))
        return self.opponents[names[idx]]

    def get_gpu_actor_vars(self, opp_name: str, device: Any = None, shared_embed0: Any = None):
        opp = self.opponents[opp_name]
        dev = device or self.device
        emb = shared_embed0 if shared_embed0 is not None else self.shared_gpu_embed0
        return _attach_gpu_embed0(opp.actor_vars_cpu, emb, dev)

    def get_opp_cond_features(self, opp_name: Optional[str]) -> np.ndarray:
        """Continuous 5-dim opponent features (zero in self-play for s2_m2_50m compatibility)."""
        if opp_name is None or opp_name not in self.opponents:
            return np.zeros((5,), dtype=np.float32)
        opp = self.opponents[opp_name]
        return np.array(
            [
                2.0 * (float(opp.ema_wr) - 0.5),
                float(np.clip((float(opp.elo) - float(self.main_elo)) / 400.0, -1.0, 1.0)),
                1.0 if opp.kind in ("seed", "anchor", "fixed") else 0.0,
                1.0 if opp.kind == "snapshot" else 0.0,
                1.0 if opp.kind == "external" else 0.0,
            ],
            dtype=np.float32,
        )

    def archetype_sampling_weights(
        self,
        num_decks: int,
        power: float = 1.5,
        floor: float = 0.08,
        uniform_mix: float = 0.30,
        mode: str = "uniform",
        meta_prior: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Compute deck sampling weights according to `mode` ('uniform', 'learning_progress', 'meta_prior', 'legacy_inv_wr')."""
        n = max(1, int(num_decks))
        u = np.ones(n, dtype=np.float64) / n
        if mode == "uniform" or not self.opponents:
            return u
        mix = float(np.clip(uniform_mix, 0.0, 1.0))
        if mode == "meta_prior":
            if meta_prior is not None and len(meta_prior) == n:
                mp = np.maximum(0.0, np.asarray(meta_prior, dtype=np.float64))
                if mp.sum() > 0:
                    mp = mp / mp.sum()
                    out = (1.0 - mix) * mp + mix * u
                    return out / out.sum()
            return u
        if mode == "learning_progress":
            lp_sum = np.zeros(n, dtype=np.float64)
            cnt = np.zeros(n, dtype=np.float64)
            for opp in self.opponents.values():
                for d, ef in opp.per_deck_ema_fast.items():
                    if 0 <= int(d) < n:
                        es = opp.per_deck_ema_slow.get(d, 0.5)
                        lp_sum[int(d)] += abs(float(ef) - float(es))
                        cnt[int(d)] += 1.0
            avg_lp = np.where(cnt > 0, lp_sum / np.maximum(cnt, 1.0), 0.0)
            lp_sig = np.maximum(0.0, avg_lp) ** power
            lp_mean = float(lp_sig.mean())
            if lp_mean > 1e-12:
                lp_sig = lp_sig / lp_mean
            raw = lp_sig + floor
            lp_p = raw / raw.sum()
            out = (1.0 - mix) * lp_p + mix * u
            return out / out.sum()
        w_sum = np.zeros(n, dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        for opp in self.opponents.values():
            for d, ew in opp.per_deck_ema_wr.items():
                if 0 <= int(d) < n:
                    w_sum[int(d)] += float(ew)
                    cnt[int(d)] += 1.0
        avg_ew = np.where(cnt > 0, w_sum / np.maximum(cnt, 1.0), 0.5)
        raw = np.maximum(0.0, 1.0 - avg_ew) ** power + floor
        weak_p = raw / raw.sum()
        out = (1.0 - mix) * weak_p + mix * u
        return out / out.sum()

    def prune_snapshots(self, max_snapshots: int = 12) -> int:
        """Prune excess old snapshots using recency-biased log-age retention over created_update.

        Repeatedly removes the interior snapshot with the smallest neighbor span in log(age)
        space (where age = max(1, u_newest - u_i)), guaranteeing dense retention of recent
        milestones and geometrically thinned retention of older history even under sequential pruning.
        """
        if max_snapshots <= 0:
            return 0
        snaps = [n for n, o in self.opponents.items() if o.kind == "snapshot"]
        if len(snaps) <= max_snapshots:
            return 0
        snaps_sorted = sorted(snaps, key=lambda n: (int(self.opponents[n].created_update), n))
        kept = list(snaps_sorted)
        u_max = max(int(self.opponents[n].created_update) for n in kept)
        n_newest = min(4, max(1, max_snapshots - 1))
        removed: List[str] = []
        while len(kept) > max_snapshots:
            m = len(kept)
            # Protect index 0 (oldest anchor) and the last n_newest snapshots
            end_excl = max(1, m - n_newest)
            if end_excl <= 1:
                # Fallback if max_snapshots <= n_newest + 1: drop index 1 (or 0)
                drop_idx = 1 if m > 2 else 0
            else:
                ages = [max(1.0, float(u_max - int(self.opponents[n].created_update))) for n in kept]
                log_ages = [float(np.log(a)) for a in ages]
                # Smallest (log_age[i-1] - log_age[i+1]) => most redundant snapshot in log-age space
                drop_idx = min(
                    range(1, end_excl),
                    key=lambda i: (log_ages[i - 1] - log_ages[i + 1], int(self.opponents[kept[i]].created_update)),
                )
            removed.append(kept.pop(drop_idx))
        for n in removed:
            del self.opponents[n]
        return len(removed)

    def record_result(
        self,
        opp_name: str,
        main_won: Any,
        deck_idx: Optional[int] = None,
        k_elo: float = 16.0,
        opp_deck_idx: Optional[int] = None,
    ):
        opp = self.opponents.get(opp_name)
        if opp is None:
            return
        score = float(1.0 if main_won is True else (0.0 if main_won is False else main_won))
        score = max(0.0, min(1.0, score))
        opp.games += 1
        if abs(score - 0.5) < 1e-6:
            opp.draws += 1
        elif score > 0.5:
            opp.wins += 1
        opp.ema_wr = self.ema_decay * opp.ema_wr + (1.0 - self.ema_decay) * score
        # D4 + M5: Never mutate Elo of frozen historical snapshots/anchors/seeds/static external benchmarks;
        # only dynamic `"live_peer"` opponents update Elo alongside main.
        new_main_elo, new_opp_elo = compute_elo_update(self.main_elo, opp.elo, score, k=k_elo)
        self.main_elo = new_main_elo
        if opp.kind not in ("seed", "snapshot", "fixed", "anchor", "external"):
            opp.elo = new_opp_elo
        if deck_idx is not None:
            d = int(deck_idx)
            opp.per_deck_games[d] = opp.per_deck_games.get(d, 0) + 1
            opp.per_deck_wins[d] = opp.per_deck_wins.get(d, 0.0) + score
            prev_ema = opp.per_deck_ema_wr.get(d, 0.5)
            opp.per_deck_ema_wr[d] = self.ema_decay * prev_ema + (1.0 - self.ema_decay) * score
            prev_fast = opp.per_deck_ema_fast.get(d, 0.5)
            opp.per_deck_ema_fast[d] = 0.90 * prev_fast + 0.10 * score
            prev_slow = opp.per_deck_ema_slow.get(d, 0.5)
            opp.per_deck_ema_slow[d] = 0.99 * prev_slow + 0.01 * score
            if opp_deck_idx is not None:
                m_key = f"{d}_vs_{int(opp_deck_idx)}"
                opp.per_matchup_games[m_key] = opp.per_matchup_games.get(m_key, 0) + 1
                opp.per_matchup_wins[m_key] = opp.per_matchup_wins.get(m_key, 0.0) + score

    def save_state(self, path: str, deck_weight_mode: str = "uniform", deck_weight_uniform_mix: float = 0.30):
        probs = self.pfsp_probabilities()
        max_d = max([max(o.per_deck_ema_wr.keys(), default=4) for o in self.opponents.values()], default=4) + 1
        arch_w = self.archetype_sampling_weights(max_d, uniform_mix=deck_weight_uniform_mix, mode=deck_weight_mode)
        payload = {
            "main_elo": round(float(self.main_elo), 2),
            "pfsp_p": self.pfsp_p,
            "pfsp_floor": self.pfsp_floor,
            "deck_weight_mode": str(deck_weight_mode),
            "archetype_weakness_weights": [round(float(x), 4) for x in arch_w],
            "opponents": [
                {**opp.to_summary(), "pfsp_prob": round(probs.get(opp.name, 0.0), 4)}
                for opp in self.opponents.values()
            ],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = p.with_suffix(".json.tmp")
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_p.replace(p)

    def load_state(
        self,
        path: str,
        snapshot_dirs: Optional[Sequence[str]] = None,
    ) -> Dict[str, int]:
        """
        Restore LeagueManager Elo, opponent EMA/per-deck stats, and saved self-snapshots across preemptions.
        Returns summary counts {'restored_stats': ..., 'restored_snapshots': ..., 'missing_snapshots': ...}.
        """
        p = Path(path)
        if not p.exists():
            return {"restored_stats": 0, "restored_snapshots": 0, "missing_snapshots": 0}
        payload = json.loads(p.read_text(encoding="utf-8"))
        if "main_elo" in payload:
            self.main_elo = float(payload["main_elo"])
        search_dirs = [Path(d) for d in (snapshot_dirs or ()) if d]
        restored_stats = 0
        restored_snaps = 0
        missing_snaps = 0

        def _apply_stats(opp: LeagueOpponent, entry: Dict[str, Any]):
            opp.elo = float(entry.get("elo", opp.elo))
            opp.ema_wr = float(entry.get("ema_wr", opp.ema_wr))
            opp.games = int(entry.get("games", opp.games))
            opp.wins = int(entry.get("wins", opp.wins))
            opp.draws = int(entry.get("draws", opp.draws))
            if int(entry.get("created_update", 0)) > 0:
                opp.created_update = int(entry["created_update"])
            if entry.get("content_sha256"):
                opp.content_sha256 = str(entry["content_sha256"])
            for k, v in (entry.get("per_deck_games") or {}).items():
                opp.per_deck_games[int(k)] = int(v)
            for k, v in (entry.get("per_deck_wins") or {}).items():
                opp.per_deck_wins[int(k)] = float(v)
            for k, v in (entry.get("per_deck_ema_wr") or {}).items():
                opp.per_deck_ema_wr[int(k)] = float(v)
            for k, v in (entry.get("per_deck_ema_fast") or {}).items():
                opp.per_deck_ema_fast[int(k)] = float(v)
            for k, v in (entry.get("per_deck_ema_slow") or {}).items():
                opp.per_deck_ema_slow[int(k)] = float(v)
            for k, v in (entry.get("per_matchup_games") or {}).items():
                opp.per_matchup_games[str(k)] = int(v)
            for k, v in (entry.get("per_matchup_wins") or {}).items():
                opp.per_matchup_wins[str(k)] = float(v)

        for entry in payload.get("opponents") or []:
            name = str(entry.get("name", ""))
            kind = str(entry.get("kind", "external"))
            if not name:
                continue
            if name in self.opponents:
                _apply_stats(self.opponents[name], entry)
                restored_stats += 1
                continue
            if kind == "snapshot":
                cand_paths: List[Path] = []
                raw_ck = str(entry.get("ckpt_path", "")).strip()
                if raw_ck:
                    cand_paths.append(Path(raw_ck))
                    base_fn = Path(raw_ck).name
                    for sd in search_dirs:
                        cand_paths.append(sd / base_fn)
                for sd in search_dirs:
                    cand_paths.append(sd / f"{name}.actor_lite")
                    cand_paths.append(sd / f"{name}.flax_model")
                found_p = next((cp for cp in cand_paths if cp.exists() and cp.stat().st_size > 0), None)
                if found_p is not None:
                    opp = self.add_opponent_from_ckpt(
                        name, "snapshot", str(found_p),
                        elo=float(entry.get("elo", self.main_elo)),
                        created_update=int(entry.get("created_update", 0)),
                    )
                    _apply_stats(opp, entry)
                    restored_snaps += 1
                else:
                    missing_snaps += 1
        return {
            "restored_stats": restored_stats,
            "restored_snapshots": restored_snaps,
            "missing_snapshots": missing_snaps,
        }
