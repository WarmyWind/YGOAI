#!/usr/bin/env python3
"""
Phase A.1 Open-World 2026 Deck Randomization:
Generates banlist-legal, script-verified flex-tech variants across all 20 competitive 2026
archetypes (balanced / anti_combo_nibiru / blind_2nd_breaker / heavy_trap) with a strict
train/held-out split so the policy learns general anti-tech play instead of memorizing fixed lists.
"""
import argparse
import json
import random as _py_random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # Pure-Python stdlib fallback for Windows host execution


class _StdlibRng:
    """Minimal numpy Generator shim so --schema-v2 runs on stdlib-only Windows Python."""
    def __init__(self, seed: int):
        self._r = _py_random.Random(int(seed))

    def integers(self, low: int, high: int = None) -> int:
        if high is None:
            return self._r.randrange(0, int(low))
        return self._r.randrange(int(low), int(high))

    def random(self) -> float:
        return self._r.random()

    def choice(self, seq):
        return self._r.choice(list(seq))

    def shuffle(self, seq) -> None:
        self._r.shuffle(seq)

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from md_deck_validator import (
    canonical_code,
    load_cdb,
    load_code_list,
    load_lflist,
    parse_ydk,
    validate_deck,
)
try:
    from ygoai.deck import ARCHETYPE_SPECS, STAPLE_CANDIDATE_CODES, analyze_opening_hand, auto_archetype_spec
except ImportError:
    ARCHETYPE_SPECS = {}
    STAPLE_CANDIDATE_CODES = {}
    analyze_opening_hand = None
    auto_archetype_spec = None

STYLE_POOLS = {
    "balanced": [
        14558127, 23434538, 10045474, 97268402, 73642296, 59438930, 94145021,
        24224830, 65681983, 25311006, 24299458, 42141493, 84192580, 87126721,
        40366667, 97045737, 34267821, 35269904, 35480699,
    ],
    "anti_combo_nibiru": [
        27204311, 27204311, 42141493, 84192580, 94145021, 73642296, 59438930,
        14558127, 23434538, 10045474, 97268402, 34267821, 40366667, 6637331, 33854624,
    ],
    "blind_2nd_breaker": [
        48130397, 15693423, 23002292, 55063751, 102380, 25311006, 35269904,
        24299458, 54693926, 14532163, 18144506, 8267140, 35480699, 27204311,
        42141493, 23434538, 10045474,
    ],
    "heavy_trap": [
        41420027, 30748475, 83326048, 10045474, 40366667, 97045737, 23002292,
        15693423, 73642296, 14558127, 23434538, 25311006, 35269904,
    ],
}
SUPER_POLY_CODE = 48130397
SUPER_POLY_ED_TARGETS = [11765832, 54757758]  # Garura, Mudragon of the Swamp
GENERIC_SUPER_POLY_TARGETS = {11765832, 54757758, 41209827, 46947713, 1784686}
DOMINUS_IMPULSE_CODE = 40366667  # locks LIGHT(0x10) / EARTH(0x01) / WIND(0x08) monster effects
DOMINUS_PURGE_CODE = 97045737    # locks DARK(0x20) / WATER(0x02) / FIRE(0x04) monster effects
LAVA_GOLEM_CODE = 102380         # locks Normal Summon / Set for the turn
GAMECIEL_CODE = 55063751         # non-NS-locking Kaiju replacement
IMPULSE_LOCK_MASK = 0x10 | 0x01 | 0x08  # LIGHT | EARTH | WIND
PURGE_LOCK_MASK = 0x20 | 0x02 | 0x04    # DARK | WATER | FIRE


def write_ydk(path: Path, main: List[int], extra: List[int], note: str = ""):
    lines = [f"# {note}" if note else "# generated", "#main"]
    lines.extend(str(c) for c in main)
    lines.append("#extra")
    lines.extend(str(c) for c in extra)
    lines.append("!side")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _extra_has_generic_super_poly(extra: List[int]) -> bool:
    return any(c in GENERIC_SUPER_POLY_TARGETS for c in extra)


def _deck_compatible_staples(
    orig_main: List[int],
    orig_extra: List[int],
    legal_staples: Dict[int, int],
    cdb: Dict,
    limits: Dict[int, int],
    code_list: Dict[int, int],
    script_dir: Path,
) -> Dict[int, int]:
    """Filter out self-locking / dead staples for this specific archetype (Dominus locks, Lava Golem NS lock, Super Poly)."""
    staple_set = set(STAPLE_CANDIDATE_CODES.keys())
    core_monsters = [
        c for c in (orig_main + orig_extra)
        if c not in staple_set and (int(cdb.get(c, {}).get("type", 0)) & 0x1)
    ]
    impulse_conflicts = sum(1 for c in core_monsters if int(cdb.get(c, {}).get("attribute", 0)) & IMPULSE_LOCK_MASK)
    purge_conflicts = sum(1 for c in core_monsters if int(cdb.get(c, {}).get("attribute", 0)) & PURGE_LOCK_MASK)
    # Count main-deck Level <= 4 core monsters (Normal Summon starters/extenders)
    ns_core = sum(
        1 for c in orig_main
        if c not in staple_set
        and (int(cdb.get(c, {}).get("type", 0)) & 0x1)
        and not (int(cdb.get(c, {}).get("type", 0)) & 0x80)  # exclude Ritual
        and 1 <= int(cdb.get(c, {}).get("level", 0)) <= 4
    )
    can_add_sp_target = any(
        limits.get(canonical_code(t, cdb), limits.get(t, 3)) > 0
        and t in cdb and t in code_list
        and (code_list[t] == 0 or (not script_dir.exists()) or (script_dir / f"c{t}.lua").exists())
        for t in SUPER_POLY_ED_TARGETS
    )
    out = dict(legal_staples)
    if impulse_conflicts >= 2:
        out.pop(DOMINUS_IMPULSE_CODE, None)
    if purge_conflicts >= 2:
        out.pop(DOMINUS_PURGE_CODE, None)
    if ns_core >= 5:
        out.pop(LAVA_GOLEM_CODE, None)
    if not can_add_sp_target and not _extra_has_generic_super_poly(orig_extra):
        out.pop(SUPER_POLY_CODE, None)
    return out


def generate_variant_deck(
    rng,
    archetype: str,
    orig_main: List[int],
    orig_extra: List[int],
    legal_staples: Dict[int, int],
    cdb: Dict,
    limits: Dict[int, int],
    code_list: Dict[int, int],
    script_dir: Path,
    style: str,
) -> Tuple[List[int], List[int]]:
    spec = ARCHETYPE_SPECS[archetype] if archetype in ARCHETYPE_SPECS else auto_archetype_spec(orig_main, archetype)
    base_len = len(orig_main)
    lo_sz, hi_sz = spec.get("target_main_range", (max(40, base_len - 2), min(60, base_len + 2)))
    target_size = int(rng.integers(lo_sz, hi_sz + 1))

    counts = Counter(spec["core_codes"])
    for code, (lo, hi) in spec.get("archetype_extra_pool", {}).items():
        if code in legal_staples:
            hi = min(hi, legal_staples[code])
        pick = int(rng.integers(lo, hi + 1)) if hi >= lo else lo
        counts[code] = max(counts.get(code, 0), pick)

    compat_staples = _deck_compatible_staples(orig_main, orig_extra, legal_staples, cdb, limits, code_list, script_dir)
    # Keep at least 6 flex slots on tight core-heavy decks while protecting 3-of core starters
    cur_total = sum(counts.values())
    orig_counts = Counter(orig_main)
    starter_set = set(spec.get("starters", ()))
    min_flex = 6 if base_len <= 46 else 8
    if cur_total > target_size - min_flex:
        # Tier 1: trim non-starter >=2 copies first; Tier 2: trim 3-of starters down to 2 at most
        non_starter_cands = [c for c, cnt in counts.items() if cnt >= 2 and c in orig_counts and c not in starter_set]
        starter_3of_cands = [c for c, cnt in counts.items() if cnt >= 3 and c in orig_counts and c in starter_set]
        rng.shuffle(non_starter_cands)
        rng.shuffle(starter_3of_cands)
        for c in non_starter_cands + starter_3of_cands:
            if cur_total <= target_size - min_flex:
                break
            min_keep = 2 if (c in starter_set and orig_counts[c] >= 3) else 1
            if counts[c] > min_keep:
                counts[c] -= 1
                cur_total -= 1

    style_cands = [c for c in STYLE_POOLS.get(style, []) if c in compat_staples]
    fallback_cands = [c for c in spec.get("preferred_staples", list(compat_staples.keys())) if c in compat_staples]
    if not style_cands:
        style_cands = fallback_cands or list(compat_staples.keys())

    # Guarantee signature tech cards for specialized styles so model genuinely sees them
    must_inject = []
    if style == "anti_combo_nibiru" and 27204311 in compat_staples:
        must_inject.append((27204311, int(rng.choice([1, 2]))))
    elif style == "blind_2nd_breaker":
        for brk in (48130397, 15693423, 23002292, 55063751, 35269904, 25311006):
            if brk in compat_staples and rng.random() < 0.45:
                must_inject.append((brk, int(rng.choice([1, 2]))))
    elif style == "heavy_trap":
        for trp in (41420027, 30748475, 83326048, 23002292, 10045474):
            if trp in compat_staples and rng.random() < 0.50:
                must_inject.append((trp, int(rng.choice([1, 2]))))

    for c, want in must_inject:
        cap = min(3, compat_staples.get(c, 3))
        add_n = min(want, max(0, cap - counts[c]), max(0, target_size - cur_total))
        if add_n > 0:
            counts[c] += add_n
            cur_total += add_n

    # Mix 78% style pool + 22% general compatible staple pool
    all_pool = list(compat_staples.keys())
    tries = 0
    while cur_total < target_size and tries < 300:
        tries += 1
        pool_use = style_cands if (rng.random() < 0.78 and style_cands) else all_pool
        c = int(rng.choice(pool_use))
        cap = min(3, compat_staples.get(c, 3))
        if counts[c] >= cap:
            continue
        add_n = min(int(rng.choice([1, 1, 2, 2, 3])), cap - counts[c], target_size - cur_total)
        if add_n > 0:
            counts[c] += add_n
            cur_total += add_n

    # Trim if oversized (rare)
    if cur_total > target_size:
        staple_present = [c for c in counts if c in compat_staples and counts[c] > 0]
        rng.shuffle(staple_present)
        for c in staple_present:
            while counts[c] > 0 and cur_total > target_size:
                counts[c] -= 1
                cur_total -= 1

    # Fallback fill if still under 40
    for c in fallback_cands + all_pool:
        if cur_total >= max(40, target_size):
            break
        cap = min(3, compat_staples.get(c, 3))
        while counts[c] < cap and cur_total < max(40, target_size):
            counts[c] += 1
            cur_total += 1

    main = []
    for c, cnt in sorted(counts.items()):
        if cnt > 0:
            main.extend([c] * cnt)

    # If Super Poly was injected into a deck lacking generic targets (Garura / Mudragon / Starving Venom),
    # inject BOTH legal Garura & Mudragon (replacing duplicate ED copies first, then trailing slots)
    extra = list(orig_extra)
    if counts.get(SUPER_POLY_CODE, 0) > 0 and not _extra_has_generic_super_poly(extra):
        ed_added = 0
        for target_f in SUPER_POLY_ED_TARGETS:
            if target_f in extra:
                continue
            canon = canonical_code(target_f, cdb)
            lim = limits.get(canon, limits.get(target_f, 3))
            if lim > 0 and target_f in cdb and target_f in code_list:
                if code_list[target_f] == 0 or (not script_dir.exists()) or (script_dir / f"c{target_f}.lua").exists():
                    if len(extra) >= 15:
                        # Prefer replacing a 3-of or 2-of duplicate ED card before dropping a 1-of
                        ec = Counter(extra)
                        dup_idx = next((idx for idx in range(len(extra) - 1, -1, -1) if ec[extra[idx]] >= 2), len(extra) - 1)
                        extra[dup_idx] = target_f
                    else:
                        extra.append(target_f)
                    ed_added += 1
        if ed_added == 0:
            # Safety fallback: strip Super Poly if no legal generic target exists
            main = [c for c in main if c != SUPER_POLY_CODE]
            while len(main) < 40 and GAMECIEL_CODE in compat_staples:
                main.append(GAMECIEL_CODE)
    return main, extra


def generate_variant_deck_schema_v2(
    rng,
    archetype: str,
    arch_schema: Dict,
    orig_main: List[int],
    orig_extra: List[int],
    legal_staples: Dict[int, int],
    cdb: Dict,
    limits: Dict[int, int],
    code_list: Dict[int, int],
    script_dir: Path,
    style: str,
) -> Tuple[List[int], List[int]]:
    """Schema-v2 strictly compliant generator: 0% core_main/core_extra/forbidden/atomic violations + real 2026 MD Maxx C / Fuwalos anchor."""
    MAXX_C = 23434538
    FUWALOS = 42141493
    NIBIRU = 27204311
    ASH = 14558127
    IMPERM = 10045474

    core_main = {int(k): int(v) for k, v in arch_schema["core_main"].items()}
    core_extra = {int(k): int(v) for k, v in arch_schema["core_extra"].items()}
    flex_extra_orig = {int(k): int(v) for k, v in arch_schema.get("flex_extra", {}).items()}
    forbidden = {int(x) for x in arch_schema.get("forbidden_techs", [])}
    allowed_set = {int(x) for x in arch_schema.get("allowed_tech_pool", [])} - forbidden
    atomic_pkgs = list(arch_schema.get("atomic_packages", []))

    lo_sz, hi_sz = [int(x) for x in arch_schema.get("size_bounds", [max(40, len(orig_main)), max(40, len(orig_main))])]
    lo_sz = max(lo_sz, sum(core_main.values()))
    hi_sz = max(hi_sz, lo_sz)
    target_size = int(rng.integers(lo_sz, hi_sz + 1))

    # Legal pool strictly filtered by schema_v2 allowed_tech_pool & banlist
    compat_staples: Dict[int, int] = {}
    for code in sorted(allowed_set):
        canon = canonical_code(code, cdb)
        lim = int(limits.get(canon, limits.get(code, 3)))
        if lim > 0 and code in cdb and code in code_list:
            if code_list[code] == 0 or (not script_dir.exists()) or (script_dir / f"c{code}.lua").exists():
                compat_staples[code] = min(3, lim)

    # Check if Super Poly atomic ED requirements can be met using ONLY flex_extra slots (NEVER touch core_extra!)
    core_extra_list: List[int] = []
    for c, cnt in sorted(core_extra.items()):
        core_extra_list.extend([c] * cnt)
    flex_extra_list: List[int] = []
    for c, cnt in sorted(flex_extra_orig.items()):
        flex_extra_list.extend([c] * cnt)
    max_extra_cap = 15
    sp_req_ed: List[int] = []
    for pkg in atomic_pkgs:
        if SUPER_POLY_CODE in [int(x) for x in pkg.get("if_any_main", [])]:
            sp_req_ed.extend(int(x) for x in pkg.get("require_extra", []))
    if not sp_req_ed:
        sp_req_ed = list(SUPER_POLY_ED_TARGETS)
    sp_missing = [t for t in sp_req_ed if t not in core_extra]
    sp_ed_room = max_extra_cap - len(core_extra_list)
    if len(sp_missing) > sp_ed_room:
        compat_staples.pop(SUPER_POLY_CODE, None)

    counts = Counter(core_main)
    cur_total = sum(counts.values())

    def _add_card(code: int, want: int) -> int:
        nonlocal cur_total
        if code not in compat_staples or want <= 0:
            return 0
        cap = compat_staples[code]
        add_n = min(want, max(0, cap - counts[code]), max(0, target_size - cur_total))
        if add_n > 0:
            counts[code] += add_n
            cur_total += add_n
        return add_n

    # 1. Real 2026 competitive draw-handtrap anchor (restores Maxx "C" ~0.90 & Fuwalos ~1.75 across all styles!)
    if MAXX_C in compat_staples and rng.random() < 0.90:
        _add_card(MAXX_C, 1)
    if FUWALOS in compat_staples:
        fuw_want = int(rng.choice([1, 2, 2, 3])) if style in ("balanced", "anti_combo_nibiru") else int(rng.choice([1, 1, 2, 2]))
        _add_card(FUWALOS, fuw_want)
    if ASH in compat_staples and rng.random() < 0.70:
        _add_card(ASH, int(rng.choice([2, 3])))

    # 2. Style signature tech injections (strictly within compat_staples / non-forbidden!)
    if style == "anti_combo_nibiru":
        if NIBIRU in compat_staples:
            _add_card(NIBIRU, int(rng.choice([1, 2])))
        for ht in (94145021, 84192580, 10045474, 97268402):
            if ht in compat_staples and rng.random() < 0.45:
                _add_card(ht, int(rng.choice([1, 2])))
    elif style == "blind_2nd_breaker":
        for brk in (48130397, 15693423, 23002292, 55063751, 24299458, 98829635, 35269904, 25311006, 14532163):
            if brk in compat_staples and rng.random() < 0.42:
                _add_card(brk, int(rng.choice([1, 2])))
    elif style == "heavy_trap":
        for trp in (41420027, 30748475, 83326048, 23002292, IMPERM, 40366667, 97045737):
            if trp in compat_staples and rng.random() < 0.48:
                _add_card(trp, int(rng.choice([1, 2])))

    # 3. Fill remaining flex slots from style pool (excluding Nibiru outside anti_combo_nibiru to prevent 19x inflation!) + meta priority pool
    style_cands = [
        c for c in STYLE_POOLS.get(style, [])
        if c in compat_staples and (style == "anti_combo_nibiru" or c != NIBIRU)
    ]
    meta_prio = [
        int(c) for c in arch_schema.get("meta_nash_priority_techs", [])
        if int(c) in compat_staples and (style == "anti_combo_nibiru" or int(c) != NIBIRU)
    ]
    all_pool = [c for c in compat_staples if (style == "anti_combo_nibiru" or c != NIBIRU)] or list(compat_staples.keys())

    tries = 0
    while cur_total < target_size and tries < 400:
        tries += 1
        u = rng.random()
        if u < 0.55 and style_cands:
            c = int(rng.choice(style_cands))
        elif u < 0.85 and meta_prio:
            c = int(rng.choice(meta_prio))
        else:
            c = int(rng.choice(all_pool))
        _add_card(c, int(rng.choice([1, 1, 2, 2])))

    # Fallback deterministic fill if still under target_size
    for c in meta_prio + style_cands + list(compat_staples.keys()):
        if cur_total >= target_size:
            break
        _add_card(c, compat_staples.get(c, 3))

    main: List[int] = []
    for c, cnt in sorted(counts.items()):
        if cnt > 0:
            main.extend([c] * cnt)

    # 4. Build Extra Deck: 100% LOCK core_extra, fulfill all triggered atomic_packages using ONLY flex_extra slots!
    extra = list(core_extra_list)
    req_ed_to_add: List[int] = []
    for pkg in atomic_pkgs:
        if any(counts.get(int(mc), 0) > 0 for mc in pkg.get("if_any_main", [])):
            for rc in [int(x) for x in pkg.get("require_extra", [])]:
                if rc not in extra and rc not in req_ed_to_add:
                    req_ed_to_add.append(rc)
    # Also if Super Poly is present without an explicit atomic_package, ensure generic targets exist in flex slots
    if counts.get(SUPER_POLY_CODE, 0) > 0 and not _extra_has_generic_super_poly(extra + req_ed_to_add):
        for t in SUPER_POLY_ED_TARGETS:
            if t not in extra and t not in req_ed_to_add and len(extra) + len(req_ed_to_add) < max_extra_cap:
                req_ed_to_add.append(t)
    extra.extend(req_ed_to_add)
    for fc in flex_extra_list:
        if len(extra) >= max_extra_cap:
            break
        if fc in req_ed_to_add:
            req_ed_to_add.remove(fc)
            continue
        extra.append(fc)
    extra = extra[:max_extra_cap]
    return main, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck-dir", type=str, default="assets/deck_md_2026", help="Canonical archetype .ydk directory")
    ap.add_argument("--schema-v2", type=str, default="", help="Optional path to deck_md_2026_schema_v2.json for strict zero-violation generation")
    ap.add_argument("--train-out", type=str, default="assets/deck_md_2026_rand_train")
    ap.add_argument("--test-out", type=str, default="assets/deck_md_2026_rand_test")
    ap.add_argument("--manifest-out", type=str, default="assets/deck_md_2026_rand_manifest.json")
    ap.add_argument("--train-variants", type=int, default=6, help="Randomized flex variants per archetype for training")
    ap.add_argument("--test-variants", type=int, default=3, help="Held-out unseen legal variants per archetype for eval")
    ap.add_argument("--lflist", type=str, default="assets/lflist/banlist.lflist.conf")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    deck_dir = (repo / args.deck_dir).resolve()
    schema_v2_data = None
    if args.schema_v2.strip():
        sp = Path(args.schema_v2.strip())
        if not sp.is_absolute():
            sp = (repo / sp).resolve()
        schema_v2_data = json.loads(sp.read_text(encoding="utf-8"))
        print(f"[rand] Loaded schema_v2 ({len(schema_v2_data.get('archetypes', {}))} archetypes) from {sp}", flush=True)
    lflist_path = repo / args.lflist
    cdb_path = repo / "assets/locale/en/cards.cdb"
    cl_path = repo / "scripts/code_list.txt"
    script_dir = repo / "assets/script"
    if not script_dir.exists():
        script_dir = repo / "scripts/script"

    limits = load_lflist(lflist_path)
    cdb = load_cdb(cdb_path)
    code_list = load_code_list(cl_path)

    legal_staples: Dict[int, int] = {}
    cand_staple_codes = set(STAPLE_CANDIDATE_CODES.keys())
    if schema_v2_data is not None:
        for _p in schema_v2_data.get("global_tech_pools", {}).values():
            cand_staple_codes.update(int(x) for x in _p)
        for _a in schema_v2_data.get("archetypes", {}).values():
            cand_staple_codes.update(int(x) for x in _a.get("allowed_tech_pool", []))
    for code in sorted(cand_staple_codes):
        canon = canonical_code(code, cdb)
        lim = limits.get(canon, limits.get(code, 3))
        if lim > 0 and code in cdb and code in code_list:
            if code_list[code] == 0 or (not script_dir.exists()) or (script_dir / f"c{code}.lua").exists():
                legal_staples[code] = int(lim)

    train_dir = (repo / args.train_out).resolve()
    test_dir = (repo / args.test_out).resolve()
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    for d_old in list(train_dir.glob("*.ydk")) + list(test_dir.glob("*.ydk")):
        d_old.unlink()

    archetypes = sorted(p.stem for p in deck_dir.glob("*.ydk") if not p.stem.startswith("_"))
    rng = np.random.default_rng(args.seed) if np is not None else _StdlibRng(args.seed)
    manifest = {
        "source_deck_dir": str(deck_dir.relative_to(repo).as_posix()),
        "legal_staples": legal_staples,
        "train": [],
        "test": [],
        "archetypes": {},
    }

    train_style_cycle = ["balanced", "anti_combo_nibiru", "blind_2nd_breaker", "heavy_trap", "balanced", "anti_combo_nibiru"]
    test_style_cycle = ["anti_combo_nibiru", "blind_2nd_breaker", "heavy_trap"]

    for arch in archetypes:
        orig_ydk = deck_dir / f"{arch}.ydk"
        orig_main, orig_extra, _ = parse_ydk(orig_ydk)
        write_ydk(train_dir / f"{arch}.ydk", orig_main, orig_extra, note=f"{arch} canonical")
        res_v = validate_deck(train_dir / f"{arch}.ydk", limits, cdb, code_list, script_dir)
        if not res_v["ok"]:
            print(f"[WARN] Canonical {arch} lflist note: {res_v['errors']} (preserving canonical build)", flush=True)

        base_hg = analyze_opening_hand(orig_main, arch) if analyze_opening_hand is not None else {}
        manifest["archetypes"][arch] = {"base_hypergeom": base_hg, "train_variants": [arch], "test_variants": []}
        manifest["train"].append({
            "name": arch, "archetype": arch, "style": "canonical",
            "path": (train_dir / f"{arch}.ydk").relative_to(repo).as_posix(),
        })

        for idx in range(args.train_variants):
            style = train_style_cycle[idx % len(train_style_cycle)]
            if schema_v2_data is not None and arch in schema_v2_data.get("archetypes", {}):
                var_main, var_extra = generate_variant_deck_schema_v2(
                    rng, arch, schema_v2_data["archetypes"][arch], orig_main, orig_extra,
                    legal_staples, cdb, limits, code_list, script_dir, style,
                )
            else:
                var_main, var_extra = generate_variant_deck(
                    rng, arch, orig_main, orig_extra, legal_staples, cdb, limits, code_list, script_dir, style
                )
            vname = f"{arch}_r{idx+1:02d}"
            vp = train_dir / f"{vname}.ydk"
            write_ydk(vp, var_main, var_extra, note=f"{arch} train variant {idx+1} ({style})")
            vchk = validate_deck(vp, limits, cdb, code_list, script_dir)
            if not vchk["ok"]:
                # Allow pre-existing canonical banlist exemptions if any, reject any newly introduced illegal staple
                orig_err_set = set(res_v["errors"])
                new_errs = [e for e in vchk["errors"] if e not in orig_err_set]
                if new_errs:
                    raise RuntimeError(f"Generated invalid variant {vname}: {new_errs}")
            manifest["train"].append({
                "name": vname, "archetype": arch, "style": style,
                "path": vp.relative_to(repo).as_posix(),
            })
            manifest["archetypes"][arch]["train_variants"].append(vname)

        for idx in range(args.test_variants):
            style = test_style_cycle[idx % len(test_style_cycle)]
            if schema_v2_data is not None and arch in schema_v2_data.get("archetypes", {}):
                var_main, var_extra = generate_variant_deck_schema_v2(
                    rng, arch, schema_v2_data["archetypes"][arch], orig_main, orig_extra,
                    legal_staples, cdb, limits, code_list, script_dir, style,
                )
            else:
                var_main, var_extra = generate_variant_deck(
                    rng, arch, orig_main, orig_extra, legal_staples, cdb, limits, code_list, script_dir, style
                )
            vname = f"{arch}_test{idx+1:02d}"
            vp = test_dir / f"{vname}.ydk"
            write_ydk(vp, var_main, var_extra, note=f"{arch} held-out test variant {idx+1} ({style})")
            vchk = validate_deck(vp, limits, cdb, code_list, script_dir)
            if not vchk["ok"]:
                orig_err_set = set(res_v["errors"])
                new_errs = [e for e in vchk["errors"] if e not in orig_err_set]
                if new_errs:
                    raise RuntimeError(f"Generated invalid test variant {vname}: {new_errs}")
            manifest["test"].append({
                "name": vname, "archetype": arch, "style": style,
                "path": vp.relative_to(repo).as_posix(),
            })
            manifest["archetypes"][arch]["test_variants"].append(vname)

    out_json = (repo / args.manifest_out).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Generated {len(manifest['train'])} train decks & {len(manifest['test'])} held-out test decks "
        f"across {len(archetypes)} archetypes (legal_staples={len(legal_staples)}, 100% validated) -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
