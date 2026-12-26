#!/usr/bin/env python3
"""Deep read-only quality, hygiene, and stratification auditor for ExIt search shards (.npz).

Strictly READ-ONLY and NON-DESTRUCTIVE (never mutates shards, never filters by z_outcome).
Works both with NumPy (fast path) and pure Python stdlib (zero-dependency fallback on Windows).

Audits:
  1. File integrity, SHA256 dedup, rstate dimension (expect 512), NaN/Inf, msg_id in (5, 11).
  2. Cross-file & intra-file exact state deduplication via compact state fingerprint.
  3. Exact tree_v2 vs tree_v3_hybrid sample share (target ~70/30).
  4. Stratified analysis:
       - T1-Go1st UNDER MC/Fuw  (turn==1, is_go1st==1, is_my_turn==1, dyn[:,30] & 0x0A != 0)
       - T1-Go1st NO-MC         (turn==1, is_go1st==1, is_my_turn==1, dyn[:,30] & 0x0A == 0)
       - T1-OppTurn (Handtraps) (turn==1, is_my_turn==0)
       - Turn>=2 MyTurn         (turn>=2, is_my_turn==1)
       - Turn>=2 OppTurn        (turn>=2, is_my_turn==0)
     Per stratum: N, z_pos_frac, z_mean, v_search_mean, v_search vs z_outcome Pearson r,
     high-confidence contradiction rate (v_search > +0.5 yet z_outcome < -0.5, and vice versa),
     pi_search entropy/top1, and exact pi_search probability mass on:
       - Cancel/Pass/End (act==9 or phase==3 or finish==1)
       - Extend (SpSummon act==3 or Activate act==8)
       - Set/MSet (act in (1, 5))
  5. Per-20-archetype coverage (flagging key decks: ClownCrew, Lunalight, Yummy, SkyStriker, Maliss, Dracotail).
"""
from __future__ import annotations

import argparse
import array
import ast
import hashlib
import json
import math
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
    HAS_NP = True
except ImportError:
    np = None
    HAS_NP = False

CANON_20_DECKS: List[str] = [
    "Artmage", "Blitzclique", "Branded", "BrandedChaosRitual", "ChaosRitual",
    "ClownCrew", "DarkMagician", "DarkMagicianChaosRitual", "Dracotail", "Elfnote",
    "ElfnoteKewlTune", "Invoked", "Lunalight", "Maliss", "Rikka",
    "SacredBeast", "SkyStriker", "Unchained", "Witchcrafter", "Yummy",
]
WATCH_DECKS = ("ClownCrew", "Lunalight", "Yummy", "SkyStriker", "Maliss", "Dracotail")

REQUIRED_KEYS = (
    "cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_",
    "rstate", "pi_search", "v_search", "z_outcome", "info_deck", "info_to_play", "is_search",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_npy_header(fp) -> Tuple[Tuple[int, ...], str, bool]:
    magic = fp.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError(f"Bad npy magic: {magic!r}")
    major, minor = struct.unpack("<BB", fp.read(2))
    if major == 1:
        hlen = struct.unpack("<H", fp.read(2))[0]
    elif major in (2, 3):
        hlen = struct.unpack("<I", fp.read(4))[0]
    else:
        raise ValueError(f"Unsupported npy version {major}.{minor}")
    hdr = ast.literal_eval(fp.read(hlen).decode("latin1").strip())
    return tuple(hdr["shape"]), str(hdr["descr"]), bool(hdr["fortran_order"])


def _read_npy_stdlib(zf: zipfile.ZipFile, name: str) -> Tuple[Tuple[int, ...], str, bytes]:
    with zf.open(name, "r") as fp:
        shape, descr, f_ord = _read_npy_header(fp)
        if f_ord:
            raise ValueError(f"Fortran-order array unsupported in stdlib reader: {name}")
        raw = fp.read()
    return shape, descr, raw


def _classify_source(fname: str) -> str:
    low = fname.lower()
    if "treev3" in low or "hybrid" in low or "v3hyb" in low:
        return "tree_v3_hybrid"
    if "treev2" in low:
        return "tree_v2"
    if "puct" in low:
        return "puct_v1"
    return "other"


class StratumAcc:
    def __init__(self) -> None:
        self.n = 0
        self.z_sum = 0.0
        self.z_sq = 0.0
        self.z_pos = 0
        self.z_neg = 0
        self.v_sum = 0.0
        self.v_sq = 0.0
        self.vz_sum = 0.0
        self.contra_hi = 0  # v_search > +0.5 and z_outcome < -0.5
        self.contra_lo = 0  # v_search < -0.5 and z_outcome > +0.5
        self.pi_ent_sum = 0.0
        self.pi_top1_sum = 0.0
        self.p_cancel_sum = 0.0
        self.p_extend_sum = 0.0
        self.p_set_sum = 0.0
        self.n_has_cancel_opt = 0
        self.p_cancel_when_avail_sum = 0.0
        self.n_top1_cancel_when_avail = 0
        self.n_top1_extend_when_avail = 0

    def add(
        self,
        v: float,
        z: float,
        ent: float,
        top1: float,
        p_cancel: float,
        p_extend: float,
        p_set: float,
        has_cancel: bool,
        top1_is_cancel: bool,
        top1_is_extend: bool,
    ) -> None:
        self.n += 1
        self.z_sum += z
        self.z_sq += z * z
        if z > 0.5:
            self.z_pos += 1
        elif z < -0.5:
            self.z_neg += 1
        self.v_sum += v
        self.v_sq += v * v
        self.vz_sum += v * z
        if v > 0.5 and z < -0.5:
            self.contra_hi += 1
        elif v < -0.5 and z > 0.5:
            self.contra_lo += 1
        self.pi_ent_sum += ent
        self.pi_top1_sum += top1
        self.p_cancel_sum += p_cancel
        self.p_extend_sum += p_extend
        self.p_set_sum += p_set
        if has_cancel:
            self.n_has_cancel_opt += 1
            self.p_cancel_when_avail_sum += p_cancel
            if top1_is_cancel:
                self.n_top1_cancel_when_avail += 1
            elif top1_is_extend:
                self.n_top1_extend_when_avail += 1

    def to_dict(self) -> Dict[str, Any]:
        n = self.n
        if n == 0:
            return {"n": 0}
        zm = self.z_sum / n
        vm = self.v_sum / n
        z_var = max(0.0, self.z_sq / n - zm * zm)
        v_var = max(0.0, self.v_sq / n - vm * vm)
        cov = self.vz_sum / n - vm * zm
        corr = cov / math.sqrt(v_var * z_var) if (v_var > 1e-12 and z_var > 1e-12) else 0.0
        nc = self.n_has_cancel_opt
        return {
            "n": n,
            "z_pos_frac": round(self.z_pos / n, 4),
            "z_neg_frac": round(self.z_neg / n, 4),
            "z_mean": round(zm, 4),
            "v_search_mean": round(vm, 4),
            "v_search_std": round(math.sqrt(v_var), 4),
            "v_z_corr": round(corr, 4),
            "contra_v_hi_z_loss": round(self.contra_hi / n, 4),
            "contra_v_lo_z_win": round(self.contra_lo / n, 4),
            "pi_entropy": round(self.pi_ent_sum / n, 4),
            "pi_top1": round(self.pi_top1_sum / n, 4),
            "p_cancel_pass": round(self.p_cancel_sum / n, 4),
            "p_extend_ss_act": round(self.p_extend_sum / n, 4),
            "p_set_mset": round(self.p_set_sum / n, 4),
            "cancel_avail_n": nc,
            "p_cancel_when_avail": round(self.p_cancel_when_avail_sum / nc, 4) if nc else None,
            "top1_cancel_when_avail": round(self.n_top1_cancel_when_avail / nc, 4) if nc else None,
            "top1_extend_when_avail": round(self.n_top1_extend_when_avail / nc, 4) if nc else None,
        }


def _audit_one_file(
    path: Path,
    seen_fps: set,
    global_strata: Dict[str, StratumAcc],
    by_src_strata: Dict[str, Dict[str, StratumAcc]],
    deck_counts: Dict[int, int],
    deck_under_mc_counts: Dict[int, int],
    deck_z_sum: Dict[int, float],
) -> Dict[str, Any]:
    src = _classify_source(path.name)
    fhash = _sha256_file(path)
    fsize = path.stat().st_size

    summary_p = path.with_name(path.stem + "_summary.json")
    companion_summary = None
    if summary_p.exists():
        try:
            companion_summary = json.loads(summary_p.read_text(encoding="utf-8"))
        except Exception:
            companion_summary = None

    with zipfile.ZipFile(path, "r") as zf:
        znames = {n[:-4] if n.endswith(".npy") else n for n in zf.namelist()}
        missing = [k for k in REQUIRED_KEYS if k not in znames]
        if missing:
            return {
                "file": path.name,
                "source": src,
                "size_mb": round(fsize / 1e6, 2),
                "sha256_16": fhash[:16],
                "error": f"missing_keys={missing}",
            }

        # Read headers & arrays via stdlib (fast, zero-dependency, uniform across Win/Linux)
        rs_shape, rs_descr, rs_raw = _read_npy_stdlib(zf, "rstate.npy")
        pi_shape, _, pi_raw = _read_npy_stdlib(zf, "pi_search.npy")
        vs_shape, _, vs_raw = _read_npy_stdlib(zf, "v_search.npy")
        zs_shape, _, zs_raw = _read_npy_stdlib(zf, "z_outcome.npy")
        gl_shape, _, gl_raw = _read_npy_stdlib(zf, "global_.npy")
        dy_shape, _, dy_raw = _read_npy_stdlib(zf, "dyn_.npy")
        ac_shape, _, ac_raw = _read_npy_stdlib(zf, "actions_.npy")
        ca_shape, _, ca_raw = _read_npy_stdlib(zf, "cards_.npy")
        dk_shape, _, dk_raw = _read_npy_stdlib(zf, "info_deck.npy")
        tp_shape, _, tp_raw = _read_npy_stdlib(zf, "info_to_play.npy")

    n = int(vs_shape[0])
    rs_dim = int(rs_shape[1]) if len(rs_shape) >= 2 else -1
    n_opts = int(pi_shape[1])
    gl_dim = int(gl_shape[1])
    dy_dim = int(dy_shape[1])
    ac_opts = int(ac_shape[1])
    ac_feat = int(ac_shape[2])
    ca_stride = int(ca_shape[1]) * int(ca_shape[2])
    ac_row_stride = ac_opts * ac_feat

    # Convert numeric 1D arrays
    vs_arr = array.array("f")
    vs_arr.frombytes(vs_raw)
    zs_arr = array.array("f")
    zs_arr.frombytes(zs_raw)
    pi_arr = array.array("f")
    pi_arr.frombytes(pi_raw)
    rs_arr = array.array("f")
    rs_arr.frombytes(rs_raw)
    dk_arr = array.array("i")
    dk_arr.frombytes(dk_raw)
    tp_arr = array.array("i")
    tp_arr.frombytes(tp_raw)

    # Check NaN / Inf quickly
    nan_v = sum(1 for x in vs_arr if not math.isfinite(x))
    nan_z = sum(1 for x in zs_arr if not math.isfinite(x))
    nan_pi = sum(1 for x in pi_arr if not math.isfinite(x))
    nan_rs = sum(1 for x in rs_arr if not math.isfinite(x))
    rs_zero_rows = 0
    for i in range(n):
        base = i * rs_dim
        if rs_dim > 0 and all(rs_arr[base + j] == 0.0 for j in range(0, rs_dim, max(1, rs_dim // 16))):
            if all(rs_arr[base + j] == 0.0 for j in range(rs_dim)):
                rs_zero_rows += 1

    gl_mv = memoryview(gl_raw)
    dy_mv = memoryview(dy_raw)
    ac_mv = memoryview(ac_raw)
    ca_mv = memoryview(ca_raw)

    bad_msg_cnt = 0
    bad_pi_sum_cnt = 0
    intra_dups = 0
    cross_dups = 0
    local_fps = set()
    file_strata: Dict[str, StratumAcc] = defaultdict(StratumAcc)

    for i in range(n):
        g_off = i * gl_dim
        d_off = i * dy_dim
        a_off = i * ac_row_stride
        c_off = i * ca_stride

        # Compact exact state fingerprint (global + dyn + cards + first 16 actions)
        fp_h = hashlib.blake2b(digest_size=12)
        fp_h.update(gl_mv[g_off : g_off + gl_dim])
        fp_h.update(dy_mv[d_off : d_off + dy_dim])
        fp_h.update(ca_mv[c_off : c_off + ca_stride])
        fp_h.update(ac_mv[a_off : a_off + min(16, ac_opts) * ac_feat])
        fp = fp_h.digest()
        if fp in local_fps:
            intra_dups += 1
        else:
            local_fps.add(fp)
            if fp in seen_fps:
                cross_dups += 1
            else:
                seen_fps.add(fp)

        turn = gl_mv[g_off + 4]
        is_go1st = gl_mv[g_off + 6]
        is_my_turn = gl_mv[g_off + 7]
        ling = dy_mv[d_off + 30] if dy_dim > 30 else 0
        under_mc = (ling & 0x0A) != 0

        msg0 = ac_mv[a_off + 3]
        if msg0 in (5, 11):
            bad_msg_cnt += 1

        pi_off = i * n_opts
        p_sum = 0.0
        ent = 0.0
        top1_p = -1.0
        top1_j = -1
        p_cancel = 0.0
        p_extend = 0.0
        p_set = 0.0
        has_cancel = False

        for j in range(n_opts):
            msg_j = ac_mv[a_off + j * ac_feat + 3]
            if msg_j == 0:
                break
            pj = pi_arr[pi_off + j]
            p_sum += pj
            if pj > 1e-12:
                ent -= pj * math.log(pj)
            if pj > top1_p:
                top1_p = pj
                top1_j = j
            act_j = ac_mv[a_off + j * ac_feat + 4]
            fin_j = ac_mv[a_off + j * ac_feat + 5]
            ph_j = ac_mv[a_off + j * ac_feat + 7]
            is_cancel_j = (act_j == 9) or (ph_j == 3) or (fin_j == 1)
            is_extend_j = act_j in (3, 8)
            is_set_j = act_j in (1, 5)
            if is_cancel_j:
                has_cancel = True
                p_cancel += pj
            elif is_extend_j:
                p_extend += pj
            elif is_set_j:
                p_set += pj

        if abs(p_sum - 1.0) > 1e-2:
            bad_pi_sum_cnt += 1

        top1_is_cancel = False
        top1_is_extend = False
        if top1_j >= 0:
            t_act = ac_mv[a_off + top1_j * ac_feat + 4]
            t_fin = ac_mv[a_off + top1_j * ac_feat + 5]
            t_ph = ac_mv[a_off + top1_j * ac_feat + 7]
            top1_is_cancel = (t_act == 9) or (t_ph == 3) or (t_fin == 1)
            top1_is_extend = (not top1_is_cancel) and (t_act in (3, 8))

        if turn == 1 and is_my_turn == 1 and is_go1st == 1:
            sk = "T1_Go1st_UnderMC" if under_mc else "T1_Go1st_NoMC"
        elif turn == 1 and is_my_turn == 0:
            sk = "T1_OppTurn_HT"
        elif turn >= 2 and is_my_turn == 1:
            sk = "T2p_MyTurn_UnderMC" if under_mc else "T2p_MyTurn_NoMC"
        else:
            sk = "T2p_OppTurn"

        v = float(vs_arr[i])
        z = float(zs_arr[i])
        args_tuple = (v, z, ent, max(0.0, top1_p), p_cancel, p_extend, p_set, has_cancel, top1_is_cancel, top1_is_extend)
        file_strata[sk].add(*args_tuple)
        file_strata["ALL"].add(*args_tuple)
        global_strata[sk].add(*args_tuple)
        global_strata["ALL"].add(*args_tuple)
        by_src_strata[src][sk].add(*args_tuple)
        by_src_strata[src]["ALL"].add(*args_tuple)

        # Acting player's archetype index
        tp_i = int(tp_arr[i])
        if 0 <= tp_i <= 1:
            my_dk = int(dk_arr[i * 2 + tp_i])
            deck_counts[my_dk] += 1
            deck_z_sum[my_dk] += z
            if under_mc:
                deck_under_mc_counts[my_dk] += 1

    rec = {
        "file": path.name,
        "source": src,
        "size_mb": round(fsize / 1e6, 2),
        "sha256_16": fhash[:16],
        "n": n,
        "rstate_dim": rs_dim,
        "rstate_all_zero_rows": rs_zero_rows,
        "nan_inf": {"v": nan_v, "z": nan_z, "pi": nan_pi, "rstate": nan_rs},
        "bad_msg_5_11": bad_msg_cnt,
        "bad_pi_sum": bad_pi_sum_cnt,
        "intra_state_dups": intra_dups,
        "cross_state_dups": cross_dups,
        "all_stats": file_strata["ALL"].to_dict(),
        "t1_under_mc": file_strata["T1_Go1st_UnderMC"].to_dict(),
        "t1_no_mc": file_strata["T1_Go1st_NoMC"].to_dict(),
    }
    if companion_summary:
        rec["summary_disagree_rate"] = companion_summary.get("disagree_rate")
        rec["summary_n_games"] = companion_summary.get("n_games")
        rec["summary_n_draws"] = companion_summary.get("n_draws")
        rec["summary_avg_search_ms"] = companion_summary.get("avg_search_ms")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep read-only audit of ExIt search shard .npz directory")
    ap.add_argument("--shard-dir", default="runs_s2/search_shards_w14_r4", help="Directory containing .npz shards")
    ap.add_argument("--out-json", default="", help="Optional JSON report path")
    args = ap.parse_args()

    sdir = Path(args.shard_dir)
    if not sdir.is_absolute():
        sdir = (Path(__file__).resolve().parent.parent / sdir).resolve()
    files = sorted(sdir.glob("*.npz"))
    if not files:
        print(f"[audit] No .npz files found in {sdir}", file=sys.stderr)
        return 1

    seen_fps: set = set()
    seen_file_hashes: Dict[str, str] = {}
    dup_files: List[Tuple[str, str]] = []
    global_strata: Dict[str, StratumAcc] = defaultdict(StratumAcc)
    by_src_strata: Dict[str, Dict[str, StratumAcc]] = defaultdict(lambda: defaultdict(StratumAcc))
    deck_counts: Dict[int, int] = defaultdict(int)
    deck_under_mc_counts: Dict[int, int] = defaultdict(int)
    deck_z_sum: Dict[int, float] = defaultdict(float)

    file_reports: List[Dict[str, Any]] = []
    src_totals: Dict[str, int] = defaultdict(int)
    skipped_active: List[str] = []

    for fp in files:
        try:
            rep = _audit_one_file(
                fp, seen_fps, global_strata, by_src_strata, deck_counts, deck_under_mc_counts, deck_z_sum
            )
        except (zipfile.BadZipFile, PermissionError, OSError, ValueError) as exc:
            skipped_active.append(f"{fp.name} ({type(exc).__name__}: {exc})")
            continue
        file_reports.append(rep)
        fh = rep.get("sha256_16", "")
        if fh in seen_file_hashes:
            dup_files.append((fp.name, seen_file_hashes[fh]))
        else:
            seen_file_hashes[fh] = fp.name
        src_totals[rep["source"]] += int(rep.get("n", 0))

    tot_n = sum(src_totals.values())
    src_shares = {k: round(v / max(1, tot_n), 4) for k, v in sorted(src_totals.items())}

    # Per-archetype coverage table
    per_deck = {}
    for idx, dname in enumerate(CANON_20_DECKS):
        cnt = deck_counts.get(idx, 0)
        mc_c = deck_under_mc_counts.get(idx, 0)
        per_deck[dname] = {
            "n": cnt,
            "share": round(cnt / max(1, tot_n), 4),
            "under_mc_n": mc_c,
            "under_mc_rate": round(mc_c / max(1, cnt), 4) if cnt else 0.0,
            "z_mean": round(deck_z_sum.get(idx, 0.0) / max(1, cnt), 4) if cnt else 0.0,
        }

    report = {
        "shard_dir": str(sdir),
        "reader_mode": "stdlib_zero_dep",
        "files_audited": len(file_reports),
        "skipped_mid_write": skipped_active,
        "exact_duplicate_files": dup_files,
        "total_samples": tot_n,
        "unique_state_fingerprints": len(seen_fps),
        "unique_state_ratio": round(len(seen_fps) / max(1, tot_n), 4),
        "source_totals": dict(sorted(src_totals.items())),
        "source_shares": src_shares,
        "global_strata": {k: global_strata[k].to_dict() for k in ("ALL", "T1_Go1st_UnderMC", "T1_Go1st_NoMC", "T1_OppTurn_HT", "T2p_MyTurn_UnderMC", "T2p_MyTurn_NoMC", "T2p_OppTurn")},
        "by_source_all": {src: st["ALL"].to_dict() for src, st in sorted(by_src_strata.items())},
        "by_source_t1_under_mc": {src: st["T1_Go1st_UnderMC"].to_dict() for src, st in sorted(by_src_strata.items())},
        "per_deck": per_deck,
        "files": file_reports,
    }

    print(f"=== ROUND-4 DEEP SHARD AUDIT ({sdir.name}) ===")
    print(f"Files audited: {len(file_reports)} | Skipped mid-write: {len(skipped_active)} | Exact dup files: {len(dup_files)}")
    print(f"Total samples: {tot_n:,} | Unique states: {len(seen_fps):,} ({report['unique_state_ratio']*100:.2f}%)")
    print(f"Source mix:    { {k: f'{v:,} ({src_shares[k]*100:.1f}%)' for k, v in sorted(src_totals.items())} }")
    print("\n--- Per-File Hygiene ---")
    for r in file_reports:
        ni = r.get("nan_inf", {})
        print(
            f"  {r['file']:54s} | {r['source']:14s} | N={r.get('n',0):6,d} | rs={r.get('rstate_dim')} "
            f"(z0={r.get('rstate_all_zero_rows',0)}) | NaN={sum(ni.values())} | msg5/11={r.get('bad_msg_5_11',0)} "
            f"| dup={r.get('intra_state_dups',0)}/{r.get('cross_state_dups',0)} | v_z={r['all_stats'].get('v_z_corr')} "
            f"| sha={r.get('sha256_16')}"
        )
    print("\n--- Stratified Analysis (ALL vs T1-Go1st Under-MC vs No-MC vs T1-Opp vs T2+) ---")
    for sk in ("ALL", "T1_Go1st_UnderMC", "T1_Go1st_NoMC", "T1_OppTurn_HT", "T2p_MyTurn_UnderMC", "T2p_MyTurn_NoMC", "T2p_OppTurn"):
        d = report["global_strata"][sk]
        if d.get("n", 0) == 0:
            print(f"  {sk:20s} | N=0")
            continue
        print(
            f"  {sk:20s} | N={d['n']:6,d} ({d['n']/max(1,tot_n)*100:4.1f}%) | z_pos={d['z_pos_frac']:.3f} v_m={d['v_search_mean']:+.3f} "
            f"r(v,z)={d['v_z_corr']:.3f} | contra_hi={d['contra_v_hi_z_loss']:.3f} | "
            f"pi_Cancel={d['p_cancel_pass']:.3f} pi_Ext={d['p_extend_ss_act']:.3f} pi_Set={d['p_set_mset']:.3f} | "
            f"when_CancelAvail(N={d['cancel_avail_n']}): pC={d['p_cancel_when_avail']} top1C={d['top1_cancel_when_avail']} top1Ext={d['top1_extend_when_avail']}"
        )
    print("\n--- Watch Archetypes (plus min/max across all 20) ---")
    sorted_dk = sorted(per_deck.items(), key=lambda kv: kv[1]["n"])
    low3 = [(k, v["n"], f"{v['share']*100:.2f}%") for k, v in sorted_dk[:3]]
    hi3 = [(k, v["n"], f"{v['share']*100:.2f}%") for k, v in sorted_dk[-3:]]
    print(f"  Lowest-3 coverage:  {low3}")
    print(f"  Highest-3 coverage: {hi3}")
    for wd in WATCH_DECKS:
        v = per_deck[wd]
        print(f"  {wd:16s} | N={v['n']:5,d} ({v['share']*100:4.2f}%) | under_mc={v['under_mc_n']:4d} ({v['under_mc_rate']*100:4.1f}%) | z_mean={v['z_mean']:+.3f}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved audit JSON -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
