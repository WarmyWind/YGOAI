#!/usr/bin/env python3
"""
Unified Full-Turn-Horizon Deep Search + Human Formula Combo/OTK Oracle + Mistake Re-analyze.
Covers ALL THREE game stages in one vectorized fixed-seed GPU pipeline:
  1) T1 First-Player Full-Trajectory Deep Search (all the way to Turn-1 End Phase, up to 45 steps)
  2) T2 Going-2nd Board-Break & OTK Mistake Re-analyze (replaying real Turn-1 endboard losses!)
  3) T3+ Comeback / Missed-Lethal OTK Mistake Re-analyze
Exports 13-key search_shards/*.npz 100% compatible with cleanba_p3_league.py & p3_exit_distill.py.
"""
import argparse
import json
import os
import platform
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
    if "microsoft" in platform.release().lower()
    else "",
)

import jax
import jax.numpy as jnp
import numpy as np
import ygoenv

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO / "ygoenv"), str(REPO), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from s2_eval import LoadedS2Model  # noqa: E402
from p4_combo_recipes import (  # noqa: E402
    DUAL_EFFECT_INVERSION_CODES,
    LOC_BANISHED,
    LOC_DECK,
    LOC_GRAVE,
    LOCK_HARD_NO_ED_OR_SS,
    LOCK_TYPE_RESTRICT,
    TurnHOPTTracker,
    _action_card_loc,
    classify_psct_lock,
    classify_psct_opt,
    compute_hopt_bonus,
    compute_sequence_recipe_bonus,
    evaluate_battle_board,
)
from p4_target_board_solver import (  # noqa: E402
    TranspositionFrontier,
    canonical_board_hash,
    run_best_frontier_finisher,
    score_target_board_progress,
)
from ygoai.rl.jax.hl_gauss import HLGaussTransform  # noqa: E402
from ygoai.utils import init_ygopro, load_card_priors  # noqa: E402

# ActionAct enum (ygopro.h:976): 1=Set, 2=Repo, 3=SpSummon, 4=Summon, 5=MSet, 6=Attack, 7=DirectAttack, 8=Activate, 9=Cancel
# ActionPhase enum (ygopro.h:1016): 1=Battle, 2=Main2, 3=End
# phase2id (ygopro.h:936): 0=Draw, 1=Standby, 2=Main1, 3..7=Battle, 8=Main2, 9=End

DEFENSIVE_HANDTRAPS: Set[int] = {
    14558127,  # Ash Blossom
    23434538,  # Maxx "C"
    97268402,  # Effect Veiler
    59438930,  # Ghost Ogre
    73642296,  # Ghost Belle
    94145021,  # Droll & Lock Bird
    42141493,  # Mulcharmy Fuwalos
    27204311,  # Nibiru
    10045474,  # Infinite Impermanence
    40366667,  # Dominus Impulse
    6325660,   # Dominus Spark
    24508238,  # D.D. Crow
    38814750,  # PSY-Framegear Gamma
}

# Interruptive Traps & Quick-Plays: prefer SET (act=1) on empty Turn 1, NEVER shotgun Activate (act=8) on empty opp board!
SET_ONLY_T1_EMPTY: Set[int] = {
    48130397,  # Super Polymerization
    98338152,  # Widow Anchor
    51227866,  # Shark Cannon
    98829635,  # Forbidden Crown
    34433770,  # Lemnisgate!
    10045474,  # Infinite Impermanence
    40366667,  # Dominus Impulse
    6325660,   # Dominus Spark
    68941332,  # Rikka Sheet
    53417695,  # Escape of the Unchained
    80801743,  # Abominable Chamber
    5431722,   # Dracotail Flame
    80208225,  # Dracotail Sting
    17751597,  # Branded Retribution
    44654994,  # Artmage Impasto
    23599634,  # Artmage Pact
    24092792,  # Elfnotes: Rhapsodia of Madness
}

# Priority 10 Combo Decks (exact card codes verified in assets/deck_md_2026/*.ydk)
PRIORITY_COMBO_DECKS: List[str] = [
    "Maliss", "Yummy", "Lunalight", "Unchained", "Rikka",
    "Branded", "Dracotail", "Artmage", "ElfnoteKewlTune", "SkyStriker",
]

# Each deck spec: starters (T1+5.5), bridges (T1+4.2), bosses (T1+3.2), otk_breakers (T2/T3+ +5.0)
COMBO_ORACLE_SPECS: Dict[str, Dict[str, Set[int]]] = {
    "Maliss": {
        "starters": {30118811, 15808381, 32061192, 69272449, 96676583, 68337209, 75500286, 59054773, 1475311},
        "bridges": {
            74567889, 52698008, 59859086, 30342076, 20938824, 3723262,
            95454996, 37458564, 9763474, 24842059, 60303245, 64865, 33854624, 6637331,
        },
        "bosses": {39138610, 21848500, 5043010, 61245672, 29301450, 20726052, 94722358, 57111661},
        "otk_breakers": {86066372, 39138610, 21848500, 5043010, 29301450, 25311006, 95454996},
    },
    "Yummy": {
        "starters": {33907039, 31425736, 68810435, 4215180, 10966439, 12266229, 97631303, 41350417, 88570003},
        "bridges": {
            30581601, 31603289, 67098897, 93192592, 27381364, 66975205,
            93360904, 29369059, 41999284, 34755994, 60303245, 46057733, 78010363,
        },
        "bosses": {84815190, 79606837, 65741786, 59400890, 4891376, 29301450},
        "otk_breakers": {84815190, 4891376, 59400890, 29301450, 67098897, 93192592, 31603289},
    },
    "Lunalight": {
        "starters": {57103969, 8379983, 35618217, 87209160, 81439173, 48444114, 2344618, 11317977, 24094653, 87931906, 58570206},
        "bridges": {
            35763582, 47705572, 83190280, 50546208, 14152693,
            81196066, 85115440, 66011101, 97165977,
        },
        "bosses": {54701958, 24550676, 88753594, 48905153, 91279700, 29301450, 11321089},
        "otk_breakers": {54701958, 24550676, 97165977, 88753594, 58570206, 87931906, 90091224, 66011101},
    },
    "Unchained": {
        "starters": {27412542, 67803035, 31531914, 95136979, 26236560, 31588572, 53624265},
        "bridges": {41165831, 88554436, 68625623, 1966438, 24269961, 94014327, 71607202, 93084621},
        "bosses": {79559912, 67680512, 21419436, 4731783, 29479265, 65330383, 29301450, 53417695, 80801743, 93898740},
        "otk_breakers": {29479265, 98127546, 38342335, 29301450, 93084621, 93039339, 4731783, 21419436},
    },
    "Rikka": {
        "starters": {69164989, 81611932, 71734607, 48686504, 78646298, 76869711, 81439173},
        "bridges": {71002019, 132308, 42651293, 8129306, 60880471, 3828844, 20477370, 21200905, 21903613, 93896655, 6284176},
        "bosses": {9349094, 33779875, 94078362, 29301450, 68941332},
        "otk_breakers": {76869711, 33779875, 94078362, 9349094, 29301450, 69164989},
    },
    "Branded": {
        "starters": {44362883, 62962630, 36637374, 1984618, 29948294, 30271097, 55273560},
        "bridges": {
            95515789, 45883110, 68468459, 25451383, 73819701, 60303688,
            19304410, 19096726, 82489470, 33854624, 87746184, 70534340, 24915933, 41373230, 74405783,
        },
        "bosses": {44146295, 51409648, 76666602, 78397661, 72578374, 33166263, 17751597, 48130397},
        "otk_breakers": {48130397, 44146295, 3410461, 41373230, 51409648, 72578374, 98829635, 30271097},
    },
    "Dracotail": {
        "starters": {6153210, 32548318, 75003700, 7375867, 1498449, 44362883, 1984618, 29948294, 30271097},
        "bridges": {
            44482554, 70871153, 95515789, 45883110, 55273560, 60303688,
            25451383, 73819701, 68468459, 87746184, 24915933, 70369116,
        },
        "bosses": {33760966, 79755671, 44146295, 51409648, 76666602, 78397661, 5431722, 80208225, 17751597},
        "otk_breakers": {33760966, 79755671, 44146295, 3410461, 41373230, 51409648, 72578374, 30271097},
    },
    "Artmage": {
        "starters": {25661743, 97556336, 70488851, 17473466, 26237713, 74733322, 1122030, 51669847, 27285068},
        "bridges": {
            23829452, 10266279, 43871165, 60946049, 97434754, 34541940,
            74011784, 36709484, 14965712, 22125101, 31822037, 53589300, 5914858,
        },
        "bosses": {70636044, 74631897, 27184601, 69946549, 29301450, 44654994, 23599634},
        "otk_breakers": {48130397, 11765832, 54757758, 27118421, 70636044, 74631897, 98462037, 25311006},
    },
    "ElfnoteKewlTune": {
        "starters": {13597785, 72323266, 56651978, 89558743, 8240199, 14442329, 64491754, 16387555, 78058681},
        "bridges": {
            85976588, 12375297, 59581480, 16509007, 89392810,
            17209452, 43904702, 42781164, 88170262, 65961304, 30983281, 68431965, 5559570,
        },
        "bosses": {84815190, 50954680, 42302563, 15665977, 41069676, 19048328, 4891376, 87188910, 24092792},
        "otk_breakers": {84815190, 50954680, 42302563, 87188910, 4891376, 41069676, 15665977},
    },
    "SkyStriker": {
        "starters": {63166095, 32807846, 26077387, 52340444, 37351133, 70368879, 35261759, 20508881, 30271097},
        "bridges": {8491308, 63288573, 63013339, 9726840, 25072579, 98462037, 87746184},
        "bosses": {90673288, 76072561, 29301450, 98338152, 34433770, 51227866, 98829635},
        "otk_breakers": {9726840, 98338152, 34433770, 76072561, 8491308, 63288573, 98462037, 75147529, 51227866, 98829635},
    },
}


def canonical_archetype_name(deck_name: str) -> str:
    """Strip Open-World variant suffixes like __v1 or _r03 -> canonical archetype name."""
    return re.sub(r"_r\d+$", "", deck_name.split("__")[0])


def resolve_oracle_spec(deck_name: str) -> Dict[str, Set[int]]:
    """Map canonical or Open-World variant deck names to archetype combo/OTK specs."""
    base = canonical_archetype_name(deck_name)
    if base in COMBO_ORACLE_SPECS:
        return COMBO_ORACLE_SPECS[base]
    if "Elfnote" in base:
        return COMBO_ORACLE_SPECS["ElfnoteKewlTune"]
    if "Branded" in base:
        return COMBO_ORACLE_SPECS["Branded"]
    if "Yummy" in base or "DarkMagician" in base:
        return COMBO_ORACLE_SPECS["Yummy"]
    return {"starters": set(), "bridges": set(), "bosses": set(), "otk_breakers": set()}


class CardMetaIndex:
    """Fast cid (1-based code_list index) -> code / Extra / Trap / Handtrap / ATK lookup."""

    def __init__(self, repo: Path):
        codes: List[int] = []
        with open(repo / "scripts/code_list.txt", "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    codes.append(int(s.split()[0]))
        n = len(codes) + 1
        self.n_cards = n
        self.cid_to_code = np.zeros(n, dtype=np.int64)
        self.code_to_cid: Dict[int, int] = {}
        self.is_extra = np.zeros(n, dtype=np.bool_)
        self.is_trap = np.zeros(n, dtype=np.bool_)
        self.is_handtrap = np.zeros(n, dtype=np.bool_)
        self.is_set_only_t1 = np.zeros(n, dtype=np.bool_)
        self.atk_k = np.zeros(n, dtype=np.float32)
        self.opt_kind = np.zeros(n, dtype=np.int8)
        self.lock_kind = np.zeros(n, dtype=np.int8)
        self.is_dual_inv = np.zeros(n, dtype=np.bool_)

        conn = sqlite3.connect(str(repo / "assets/locale/en/cards.cdb"))
        rows = {r[0]: (int(r[1]), int(r[2])) for r in conn.execute("SELECT id, type, atk FROM datas")}
        descs = {r[0]: str(r[1] or "") for r in conn.execute("SELECT id, desc FROM texts")}
        conn.close()

        extra_mask = 0x40 | 0x2000 | 0x800000 | 0x4000000
        for cid, code in enumerate(codes, start=1):
            self.cid_to_code[cid] = code
            self.code_to_cid[code] = cid
            self.is_handtrap[cid] = code in DEFENSIVE_HANDTRAPS
            self.is_set_only_t1[cid] = code in SET_ONLY_T1_EMPTY
            self.is_dual_inv[cid] = code in DUAL_EFFECT_INVERSION_CODES
            if code in descs:
                self.opt_kind[cid] = classify_psct_opt(descs[code])
                self.lock_kind[cid] = classify_psct_lock(descs[code])
            r = rows.get(code)
            if r is not None:
                ctype, atk = r
                self.is_extra[cid] = bool(ctype & extra_mask)
                self.is_trap[cid] = bool(ctype & 0x4)
                self.atk_k[cid] = min(max(atk, 0) / 3000.0, 2.0)

def build_line_configs(n_lines: int = 24) -> List[Dict]:
    """Build diverse Turn-Horizon search strategies across N parallel fixed-seed worlds."""
    cfgs: List[Dict] = [{"kind": "baseline", "oracle_w": 0.0, "temp": 0.0, "anti_ep": 0.0, "ed_w": 0.0, "aggro": 0.0}]
    # Lines 1..9: Human Formula Combo / OTK Oracle + 750M hybrid (varying strength & temp)
    oracle_grid = [
        (5.5, 0.00, 6.0, 2.5),
        (4.0, 0.00, 5.0, 2.0),
        (2.5, 0.00, 4.0, 1.5),
        (5.5, 0.35, 6.0, 2.5),
        (4.0, 0.45, 5.0, 2.0),
        (3.0, 0.60, 4.5, 1.8),
        (5.0, 0.75, 6.0, 2.5),
        (2.5, 0.85, 4.0, 1.5),
        (6.5, 0.50, 7.0, 3.0),
    ]
    for ow, tp, aep, edw in oracle_grid:
        cfgs.append({"kind": "oracle", "oracle_w": ow, "temp": tp, "anti_ep": aep, "ed_w": edw, "aggro": 0.4})
    # Lines 10..17: Pure Neural Turn-Horizon Deep Search (all 20 decks + Open-World emergent lines)
    neural_grid = [
        (0.55, 2.5, 1.0),
        (0.70, 3.5, 1.5),
        (0.85, 4.5, 2.0),
        (1.00, 5.0, 2.5),
        (1.15, 5.5, 2.5),
        (1.30, 6.0, 3.0),
        (0.80, 2.0, 0.5),
        (1.05, 3.0, 1.5),
    ]
    for tp, aep, edw in neural_grid:
        cfgs.append({"kind": "neural", "oracle_w": 0.0, "temp": tp, "anti_ep": aep, "ed_w": edw, "aggro": 0.0})
    # Lines 18..23: Aggressive Full-Chain Combo / Break-and-Kill Rollouts
    aggro_grid = [
        (0.25, 6.5, 3.0, 1.2),
        (0.45, 6.5, 3.5, 1.5),
        (0.65, 6.0, 3.0, 1.2),
        (0.85, 6.0, 3.5, 1.5),
        (0.55, 7.0, 4.0, 1.8),
        (0.95, 5.5, 2.5, 1.0),
    ]
    for tp, aep, edw, ag in aggro_grid:
        cfgs.append({"kind": "aggro", "oracle_w": 1.8, "temp": tp, "anti_ep": aep, "ed_w": edw, "aggro": ag})
    while len(cfgs) < n_lines:
        cfgs.append(cfgs[1 + (len(cfgs) % (len(cfgs) - 1))])
    for idx_c, c in enumerate(cfgs):
        c["push_bp"] = (idx_c > 0) and (idx_c % 2 == 0)
        # Dedicated Sequence Recipe + Dynamic HOPT lanes: Lines 1..4 (strict ordered formula), 5..9 (role+HOPT), 10..23 (neural/aggro)
        if 1 <= idx_c <= 4:
            c["recipe_w"] = 1.25 if idx_c <= 2 else 0.90
            c["hopt_w"] = 1.15
        elif 5 <= idx_c <= 9:
            c["recipe_w"] = 0.0
            c["hopt_w"] = 0.85
        else:
            c["recipe_w"] = 0.0
            c["hopt_w"] = 0.40 if (idx_c > 0 and idx_c % 2 == 1) else 0.0
    return cfgs[:n_lines]


def compute_guided_scores(
    logits_row: np.ndarray,
    actions_row: np.ndarray,
    global_row: np.ndarray,
    dyn_row: np.ndarray,
    n_opts: int,
    cfg: Dict,
    spec_cids: Dict[str, Set[int]],
    meta: CardMetaIndex,
    mode: str,  # "t1" or "t2_otk"
    cards_row: Optional[np.ndarray] = None,
    tracker: Optional[TurnHOPTTracker] = None,
    archetype: str = "",
    ed_used_now: int = 0,
    oracle_scale: float = 1.0,
) -> np.ndarray:
    """Compute guided action score vector (750M + Exact Lethal/Battle + Auto PSCT Lock/HOPT + Recipe)."""
    l_valid = logits_row[:n_opts].astype(np.float64).copy()
    if n_opts <= 1 or cfg["kind"] == "baseline":
        return l_valid
    # Wave 7: Order-preserving tanh compression (cap=6.0 -> max pairwise gap 12.0) so raw logits never drown out bonus/temp
    if float(cfg.get("temp", 0.0)) > 1e-4:
        l_valid = 6.0 * np.tanh((l_valid - float(np.mean(l_valid))) / 6.0)

    phase = int(global_row[5])  # 2=Main1, 3..7=Battle, 8=Main2, 9=End
    opp_board = int(global_row[17]) + int(global_row[18])
    chain_len = int(dyn_row[0]) if len(dyn_row) > 0 else 0
    summons_now = int(dyn_row[8]) if len(dyn_row) > 8 else 0
    acts = actions_row[:n_opts]
    msg_id = int(acts[0, 3])
    in_battle = phase in (3, 4, 5, 6, 7)

    ow = float(cfg["oracle_w"]) * float(oracle_scale)
    ed_w = float(cfg["ed_w"])
    aep = float(cfg["anti_ep"])
    ag = float(cfg["aggro"])
    b_info = evaluate_battle_board(cards_row, global_row) if (mode == "t2_otk" and cards_row is not None) else None

    bonus = np.zeros(n_opts, dtype=np.float64)
    has_productive = False
    has_non_lock_play = False
    for j in range(n_opts):
        cid = int(acts[j, 1]) * 256 + int(acts[j, 2])
        act = int(acts[j, 4])
        in_r = 0 < cid < meta.n_cards
        if act in (3, 4, 6, 7, 8) and not (in_r and meta.is_handtrap[cid] and chain_len == 0 and opp_board == 0):
            has_productive = True
            if not (in_r and meta.lock_kind[cid] == LOCK_HARD_NO_ED_OR_SS):
                has_non_lock_play = True

    for j in range(n_opts):
        cid = int(acts[j, 1]) * 256 + int(acts[j, 2])
        act = int(acts[j, 4])
        fin = int(acts[j, 5])
        ph_chg = int(acts[j, 7])
        in_range = 0 < cid < meta.n_cards
        lc, ow_c = _action_card_loc(cards_row, acts, j) if cards_row is not None else (0, 0)

        # P1-1: Exact Lethal / ATK-aware Battle Evaluator (no blind 3-monster ToBP or suicide attacks!)
        if mode == "t2_otk":
            if act == 7:  # DirectAttack
                bonus[j] += 7.5 + 1.0 * ag
            elif act == 6:  # Attack: compare attacker ATK vs opponent minimum board stat!
                atk_j = int(cards_row[int(acts[j, 0]) - 1, 12]) * 256 + int(cards_row[int(acts[j, 0]) - 1, 13]) if (cards_row is not None and 1 <= int(acts[j, 0]) <= cards_row.shape[0]) else int(meta.atk_k[cid] * 3000 if in_range else 0)
                if b_info is None or b_info["opp_mon_cnt"] == 0 or atk_j >= b_info["opp_min_stat"]:
                    bonus[j] += 4.5 + 0.8 * ag + (0.6 * float(meta.atk_k[cid]) if in_range else 0.0)
                else:
                    bonus[j] -= 2.5  # Avoid suiciding weak monster into larger wall!
            elif in_battle and act == 8 and not (in_range and meta.is_handtrap[cid] and opp_board == 0):
                bonus[j] += 6.5  # Preserve Battle-Phase Quick-Play OTK chains (e.g. Linkage!, Lunalight, Forbidden Crown)!
            elif ph_chg == 1 and phase == 2:  # Main1 -> Battle Phase
                if b_info is not None:
                    if b_info["my_atk_cnt"] <= 0:
                        bonus[j] -= 5.0
                    elif b_info["is_exact_lethal"]:
                        bonus[j] += 6.5  # Exact lethal on board -> enter Battle Phase immediately!
                    elif cfg.get("push_bp", False) and b_info["my_atk_sum"] >= max(4500, int(0.75 * b_info["opp_lp"])):
                        bonus[j] += 3.0 if b_info["opp_mon_cnt"] == 0 else 1.5
                    else:
                        bonus[j] += 0.3
                else:
                    bonus[j] += 0.5 if int(global_row[10]) > 0 else -4.0

        # P0-1: Archetype Role Guidance — NEVER blindly boost act==0 on Hand discard / MZone material / opp cards!
        act0_safe = (act == 0) and (lc == LOC_DECK or (lc in (LOC_GRAVE, LOC_BANISHED) and ow_c == 0))
        if ow > 0.0 and in_range:
            if mode == "t1":
                if cid in spec_cids["starters"] and (act in (4, 8, 3) or act0_safe):
                    bonus[j] += (0.65 if act == 0 else 1.00) * ow
                elif cid in spec_cids["bridges"] and (act in (3, 8, 4) or act0_safe):
                    bonus[j] += (0.55 if act == 0 else 0.80) * ow
                elif cid in spec_cids["bosses"] and (act in (3, 4, 1) or (act == 8 and not meta.is_set_only_t1[cid])):
                    # Nibiru awareness (dyn[8] >= 4): prioritize negate boss right before 5th summon!
                    nib_mult = 1.35 if summons_now >= 3 else 1.0
                    bonus[j] += 0.65 * ow * nib_mult
            else:  # t2_otk
                if act == 0 and ow_c == 1 and lc in (3, 4):  # Targeting opponent's field card (removal/negate!)
                    bonus[j] += 2.5 + (1.2 if meta.is_extra[cid] else 0.0)
                elif cid in spec_cids["otk_breakers"] and (act in (3, 8, 4, 6, 7) or act0_safe):
                    bonus[j] += (0.60 if act == 0 else 0.90) * ow
                elif cid in spec_cids["starters"] and (act in (4, 8, 3) or act0_safe):
                    bonus[j] += (0.50 if act == 0 else 0.70) * ow
                elif cid in spec_cids["bridges"] and (act in (3, 8, 4) or act0_safe):
                    bonus[j] += (0.45 if act == 0 else 0.60) * ow

        # P1-2: Automatic PSCT Self-Lock guard (annealed by oracle_scale -> 0.0 when de-scripted)
        if in_range and act in (3, 8) and has_non_lock_play and oracle_scale > 0.0:
            lk = int(meta.lock_kind[cid])
            if lk == LOCK_HARD_NO_ED_OR_SS and ed_used_now < 3:
                bonus[j] -= 6.5 * float(oracle_scale)
            elif lk == LOCK_TYPE_RESTRICT and ed_used_now < 2:
                bonus[j] -= 1.2 * float(oracle_scale)

        # Extra Deck SpSummon & generic combo chain progress
        if act == 3:
            bonus[j] += ed_w * (1.0 if (in_range and meta.is_extra[cid]) else 0.45) + 1.2 * ag
        elif act == 8:
            if in_range and meta.is_handtrap[cid] and chain_len == 0 and opp_board == 0:
                bonus[j] -= 6.5
            elif mode == "t1" and in_range and meta.is_set_only_t1[cid] and opp_board == 0 and chain_len == 0:
                bonus[j] -= 5.5
            else:
                bonus[j] += 0.85 * ag + (0.6 if msg_id == 6 else 0.0)
        elif act == 4:
            bonus[j] += 0.8 * ag + 0.35 * ed_w
        elif act == 1:
            if (mode == "t1" or phase == 8) and in_range and (meta.is_set_only_t1[cid] or meta.is_trap[cid] or cid in spec_cids["bosses"]):
                bonus[j] += 2.2 + 0.45 * ow
        elif act == 9 or fin == 1:
            if msg_id in (2, 6, 7) and chain_len == 0 and opp_board == 0:
                pass
            elif ag > 0.0:
                bonus[j] -= 0.7 * ag

    if has_productive and aep > 0.0:
        for j in range(n_opts):
            ph_chg = int(acts[j, 7])
            if ph_chg == 3:
                bonus[j] -= aep
            elif mode == "t2_otk" and ph_chg == 2 and in_battle:
                bonus[j] -= 0.6 * aep

    if cards_row is not None and tracker is not None:
        hc = int(dyn_row[24]) if len(dyn_row) > 24 else 0
        hw = float(cfg.get("hopt_w", 0.0))
        if hw > 0.0:
            bonus += compute_hopt_bonus(
                cards_row, actions_row, n_opts, tracker,
                meta.opt_kind, meta.is_dual_inv, spec_cids.get("bosses", set()), weight=hw, hint_code=hc,
            )
        rw = float(cfg.get("recipe_w", 0.0)) * float(oracle_scale)
        if rw > 0.0 and archetype:
            bonus += compute_sequence_recipe_bonus(
                archetype, cards_row, actions_row, global_row, n_opts, tracker,
                meta.cid_to_code, meta.code_to_cid, ed_used_now, weight=rw, hint_code=hc, opt_kinds=meta.opt_kind,
            )
    return l_valid + bonus


def select_guided_action(
    logits_row: np.ndarray,
    actions_row: np.ndarray,
    global_row: np.ndarray,
    dyn_row: np.ndarray,
    n_opts: int,
    cfg: Dict,
    spec_cids: Dict[str, Set[int]],
    meta: CardMetaIndex,
    mode: str,
    rng: np.random.Generator,
    cards_row: Optional[np.ndarray] = None,
    tracker: Optional[TurnHOPTTracker] = None,
    archetype: str = "",
    ed_used_now: int = 0,
    oracle_scale: float = 1.0,
) -> int:
    if n_opts <= 1:
        return 0
    scores = compute_guided_scores(
        logits_row, actions_row, global_row, dyn_row, n_opts, cfg, spec_cids, meta, mode,
        cards_row=cards_row, tracker=tracker, archetype=archetype, ed_used_now=ed_used_now, oracle_scale=oracle_scale,
    )
    temp = float(cfg["temp"])
    if temp <= 1e-4 or cfg["kind"] == "baseline":
        return int(np.argmax(scores))
    # Widen early-ply exploration on low-ED combo decks so low-prior starters/Pendulum scales are not pruned
    mix_unif = 0.0
    if (
        mode == "t1"
        and tracker is not None
        and float(cfg.get("recipe_w", 0.0)) == 0.0
        and archetype in ("Lunalight", "Branded", "Unchained", "Dracotail", "Artmage", "ElfnoteKewlTune")
    ):
        ply_now = sum(tracker.act_counts.values()) + sum(tracker.summon_counts.values())
        is_sel_dk = (int(actions_row[0, 3]) == 3) and (cards_row is not None) and any(
            _action_card_loc(cards_row, actions_row[:n_opts], j)[0] == LOC_DECK for j in range(n_opts)
        )
        if ply_now < 4 or (ply_now < 12 and is_sel_dk):
            temp = max(temp, 2.5)
            mix_unif = 0.25
        elif ply_now < 12:
            is_sel_dk = (int(actions_row[0, 3]) == 3) and any(
                (1 <= int(actions_row[j, 0]) <= cards_row.shape[0] and int(cards_row[int(actions_row[j, 0]) - 1, 2]) == LOC_DECK)
                for j in range(n_opts)
            ) if cards_row is not None else False
            temp = max(temp, 2.0 if is_sel_dk else 1.8)
            mix_unif = 0.25 if is_sel_dk else 0.20
    z = (scores - np.max(scores)) / temp
    p = np.exp(np.clip(z, -40.0, 0.0))
    p_sum = np.sum(p)
    if p_sum <= 0.0 or not np.isfinite(p_sum):
        return int(np.argmax(scores))
    probs = p / p_sum
    if mix_unif > 0.0:
        non_ph = (actions_row[:n_opts, 7] == 0)
        if np.any(non_ph):
            unif = non_ph.astype(np.float64) / float(np.sum(non_ph))
        else:
            unif = np.full(n_opts, 1.0 / float(n_opts), dtype=np.float64)
        probs = (1.0 - mix_unif) * probs + mix_unif * unif
    return int(rng.choice(n_opts, p=probs))

def make_spec_cids(deck_name: str, meta: CardMetaIndex) -> Dict[str, Set[int]]:
    raw = resolve_oracle_spec(deck_name)
    out: Dict[str, Set[int]] = {}
    for k, codes in raw.items():
        out[k] = {meta.code_to_cid[c] for c in codes if c in meta.code_to_cid}
    return out


def make_soft_pi_target(logits_row: np.ndarray, chosen_act: int, n_opts: int, max_opts: int, alpha_win: float = 0.85, eps_unif: float = 0.03) -> np.ndarray:
    """0.85 * one_hot(chosen_act) + 0.15 * tanh-compressed prior, blended with eps_unif legal floor."""
    pi = np.zeros((max_opts,), dtype=np.float32)
    if n_opts <= 0:
        return pi
    lv = logits_row[:n_opts].astype(np.float64)
    if n_opts > 1:
        lv = 6.0 * np.tanh((lv - float(np.mean(lv))) / 6.0)
    z = lv - np.max(lv)
    p = np.exp(np.clip(z, -40.0, 0.0))
    ps = np.sum(p)
    prior = (p / ps) if (ps > 0.0 and np.isfinite(ps)) else np.full((n_opts,), 1.0 / n_opts)
    pi_raw = (1.0 - alpha_win) * prior
    if 0 <= chosen_act < n_opts:
        pi_raw[chosen_act] += alpha_win
    if eps_unif > 0.0 and n_opts > 1:
        pi_raw = (1.0 - eps_unif) * pi_raw + (eps_unif / float(n_opts))
    s = float(np.sum(pi_raw))
    if s > 0.0:
        pi[:n_opts] = (pi_raw / s).astype(np.float32)
    return pi


def build_batched_actor_fn(model: LoadedS2Model):
    """Single JITted batched forward pass returning (next_r, logits, obs_val_scalar) for N parallel lines."""
    agent = model.agent
    actor_vars = model.actor_vars
    n_hist = int(model.n_history_actions)
    use_ov = bool(model.model_args.use_obs_value)
    use_raw = bool(model.model_args.use_raw_value_head)
    hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51, sigma_ratio=0.75)

    @jax.jit
    def fwd(obs, rstate, done):
        obs_c = dict(obs)
        if "h_actions_" in obs_c and obs_c["h_actions_"].shape[1] > n_hist:
            obs_c["h_actions_"] = obs_c["h_actions_"][:, :n_hist]
        # Suppress legacy toggle-hide dummy options if present
        if not model.enable_toggle_control and "actions_" in obs_c:
            a_raw = jnp.asarray(obs_c["actions_"])
            hide_m = (a_raw[..., 4] == 9) & (a_raw[..., 9] == 1)
            obs_c["actions_"] = jnp.where(hide_m[..., None], jnp.uint8(0), a_raw)
        rets = agent.apply(
            actor_vars, obs_c, rstate, done, None,
            train=False, return_belief=False,
            return_obs_value=use_ov, return_raw_value=use_raw,
        )
        if use_raw:
            next_r, logits, _b, _ov, obs_raw = rets
            v_sc = hl.logits_to_value(obs_raw)
        elif use_ov:
            next_r, logits, _b, ov = rets
            v_sc = hl.logits_to_value(ov)
        else:
            next_r, logits = rets[:2]
            v_sc = jnp.zeros((logits.shape[0],), dtype=jnp.float32)
        return next_r, logits.astype(jnp.float32), v_sc.astype(jnp.float32)

    return fwd


def _cancel_action_idx(actions_row: np.ndarray, n_opts: int) -> int:
    for j in range(n_opts):
        if int(actions_row[j, 4]) == 9 or int(actions_row[j, 5]) == 1:
            return j
    return 0


def _capture_step_record(obs: dict, env_i: int, rstate_np: np.ndarray, logits_row: np.ndarray, act: int, n_opts: int, deck_pair: np.ndarray, tp_i: int, max_opts: int, alpha_win: float = 0.85) -> tuple:
    return (
        obs["cards_"][env_i].copy(),
        obs["global_"][env_i].copy(),
        obs["dyn_"][env_i].copy() if "dyn_" in obs else np.zeros((48,), dtype=np.uint8),
        obs["actions_"][env_i].copy(),
        obs["h_actions_"][env_i].copy(),
        obs["mask_"][env_i].copy(),
        rstate_np[env_i].astype(np.float32).copy(),
        make_soft_pi_target(logits_row, act, n_opts, max_opts, alpha_win=alpha_win),
        deck_pair.astype(np.int32).copy(),
        np.int32(tp_i),
        obs["card_ext_"][env_i].copy() if "card_ext_" in obs else np.zeros((obs["cards_"][env_i].shape[0], 16), dtype=np.uint8),
    )

def run_stage1_t1_deal(
    model: LoadedS2Model,
    fwd_fn,
    meta: CardMetaIndex,
    d1: str,
    d2: str,
    deal_seed: int,
    n_lines: int,
    num_threads: int,
    line_cfgs: List[Dict],
    solitaire_t1: bool,
    rng: np.random.Generator,
    max_t1_steps: int = 48,
    max_ticks: int = 1200,
    oracle_scale: float = 0.75,
) -> Dict:
    """Run N parallel identical-seed worlds: Turn-1 Combo Search -> Full Turn-2+ rollout vs 750M."""
    spec_cids = make_spec_cids(d1, meta)
    arch_d1 = canonical_archetype_name(d1)
    trackers = [TurnHOPTTracker() for _ in range(n_lines)]
    frontier = TranspositionFrontier(top_b=4)
    env = ygoenv.make(
        task_id="YGOPro-v1", env_type="gymnasium",
        num_envs=n_lines, num_threads=min(num_threads, n_lines),
        fixed_seed=int(deal_seed), deck1=d1, deck2=d2,
        max_options=model.max_options, max_cards=model.max_cards,
        n_history_actions=model.n_history_actions,
        play_mode="self", timeout=2500, oppo_info=False,
        prune_lossless=True, skip_oppo_hidden_tokens=True, greedy_reward=False,
        deck_order_critic=False, choose_turn_order=True,
        public_event_history=model.public_event_history,
        toggle_domain_rand=True,
    )
    obs, info = env.reset()
    tp = np.asarray(info["to_play"], dtype=np.int32)
    r0 = jax.device_put(model.agent.init_rnn_state(n_lines))
    r1 = jax.device_put(model.agent.init_rnn_state(n_lines))
    dones = np.zeros(n_lines, dtype=np.bool_)
    finished = np.zeros(n_lines, dtype=np.bool_)

    won = np.full(n_lines, 0.5, dtype=np.float32)
    is_draw = np.zeros(n_lines, dtype=np.bool_)
    done_turn = np.zeros(n_lines, dtype=np.int32)
    init_ed = np.full(n_lines, -1, dtype=np.int32)
    t1_ed = np.zeros(n_lines, dtype=np.int32)
    t1_mon = np.zeros(n_lines, dtype=np.int32)
    t1_st = np.zeros(n_lines, dtype=np.int32)
    v_t2 = np.zeros(n_lines, dtype=np.float32)
    t1_snapped = np.zeros(n_lines, dtype=np.bool_)
    t2_snapped = np.zeros(n_lines, dtype=np.bool_)
    t3_snapped = np.zeros(n_lines, dtype=np.bool_)

    traj_t1: List[List[tuple]] = [[] for _ in range(n_lines)]
    prefix_to_t2: List[List[int]] = [[] for _ in range(n_lines)]
    prefix_to_t3: List[List[int]] = [[] for _ in range(n_lines)]
    prefix_to_t4: List[List[int]] = [[] for _ in range(n_lines)]
    anchors_p1: List[tuple] = []

    ticks = 0
    try:
        while not np.all(finished) and ticks < max_ticks:
            ticks += 1
            g = np.asarray(obs["global_"], dtype=np.int32)
            dyn = np.asarray(obs["dyn_"], dtype=np.int32) if "dyn_" in obs else np.zeros((n_lines, 48), dtype=np.int32)
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            n_opts_arr = np.asarray(info["num_options"], dtype=np.int32)
            decks_arr = np.asarray(info["deck"], dtype=np.int32)
            is_0 = (tp == 0)

            r0_pre = np.asarray(r0, dtype=np.float32)
            r1_pre = np.asarray(r1, dtype=np.float32)
            r0_n, l0_j, v0_j = fwd_fn(obs, r0, jnp.asarray(dones))
            r1_n, l1_j, v1_j = fwd_fn(obs, r1, jnp.asarray(dones))
            l0 = np.asarray(l0_j, dtype=np.float32)
            l1 = np.asarray(l1_j, dtype=np.float32)
            v0 = np.asarray(v0_j, dtype=np.float32)
            v1 = np.asarray(v1_j, dtype=np.float32)

            m0 = jnp.asarray(is_0)[:, None]
            r0 = jax.tree.map(lambda n, o: jnp.where(m0, n, o), r0_n, r0)
            r1 = jax.tree.map(lambda n, o: jnp.where(m0, o, n), r1_n, r1)

            acts = np.zeros(n_lines, dtype=np.int32)
            for i in range(n_lines):
                if finished[i]:
                    continue
                turn_i = int(g[i, 4])
                no_i = max(1, int(n_opts_arr[i]))
                if init_ed[i] < 0 and turn_i >= 1:
                    init_ed[i] = int(g[i, 14]) if is_0[i] else int(g[i, 21])
                # Snapshot T1 endboard & T2 value right when Turn 2 begins
                if not t1_snapped[i] and turn_i >= 2:
                    t1_snapped[i] = True
                    if is_0[i]:
                        p0_m, p0_s, p0_ed = int(g[i, 10]), int(g[i, 11]), int(g[i, 14])
                        v_t2[i] = float(v0[i])
                    else:
                        p0_m, p0_s, p0_ed = int(g[i, 17]), int(g[i, 18]), int(g[i, 21])
                        v_t2[i] = -float(v1[i])
                    base_ed = int(init_ed[i]) if init_ed[i] >= 0 else 15
                    t1_ed[i] = max(0, base_ed - p0_ed)
                    t1_mon[i] = p0_m
                    t1_st[i] = p0_s
                if not t2_snapped[i] and turn_i >= 3:
                    t2_snapped[i] = True
                if not t3_snapped[i] and turn_i >= 4:
                    t3_snapped[i] = True

                # Coin toss (turn==0): force Seat 0 (d1) to go first while keeping live rstate!
                if turn_i == 0 and no_i == 2:
                    act = 0 if is_0[i] else 1
                elif is_0[i]:
                    trackers[i].reset_if_new_turn(turn_i)
                    if turn_i == 1:
                        ed_now = max(0, (int(init_ed[i]) if init_ed[i] >= 0 else 15) - int(g[i, 14]))
                        # P0-2a: Record live mid-combo frontier only in Main 1 with >=3 options & productive play (plus 2-step rollback)
                        if no_i >= 3 and int(g[i, 5]) == 2 and ed_now >= 1:
                            has_live = any(int(a_arr[i, j, 4]) in (3, 4, 8) and int(a_arr[i, j, 7]) != 3 for j in range(no_i))
                            if has_live:
                                bhash = canonical_board_hash(obs["cards_"][i], trackers[i], int(g[i, 5]), int(a_arr[i, 0, 3]))
                                sc_p, _ = score_target_board_progress(arch_d1, obs["cards_"][i], g[i], ed_now, meta.cid_to_code)
                                frontier.record(bhash, sc_p, ed_now, prefix_to_t2[i])
                        act = select_guided_action(
                            l0[i], a_arr[i], g[i], dyn[i], no_i,
                            line_cfgs[i], spec_cids, meta, mode="t1", rng=rng,
                            cards_row=obs["cards_"][i], tracker=trackers[i],
                            archetype=arch_d1, ed_used_now=ed_now, oracle_scale=oracle_scale,
                        )
                        trackers[i].record_action(a_arr[i], act)
                        if no_i >= 2 and int(a_arr[i, 0, 3]) not in (5, 11) and len(traj_t1[i]) < max_t1_steps:
                            traj_t1[i].append(_capture_step_record(
                                obs, i, r0_pre, l0[i], act, no_i, decks_arr[i], 0, model.max_options,
                            ))
                    else:
                        act = int(np.argmax(l0[i, :no_i]))
                else:
                    if turn_i == 1 and solitaire_t1:
                        act = _cancel_action_idx(a_arr[i], no_i)
                    else:
                        act = int(np.argmax(l1[i, :no_i]))
                        if i == 0 and no_i >= 2 and len(anchors_p1) < 16 and turn_i >= 2:
                            anchors_p1.append(_capture_step_record(
                                obs, i, r1_pre, l1[i], act, no_i, decks_arr[i], 1, model.max_options, alpha_win=0.0,
                            ))
                acts[i] = act
                if not t1_snapped[i]:
                    prefix_to_t2[i].append(int(act))
                if not t2_snapped[i]:
                    prefix_to_t3[i].append(int(act))
                if not t3_snapped[i]:
                    prefix_to_t4[i].append(int(act))

            obs, rew, term, trunc, info = env.step(acts)
            tp_n = np.asarray(info["to_play"], dtype=np.int32)
            dones = np.logical_or(term, trunc)
            for i in range(n_lines):
                if dones[i] and not finished[i]:
                    finished[i] = True
                    done_turn[i] = int(g[i, 4])
                    rv = float(rew[i])
                    if abs(rv) < 1e-6:
                        won[i] = 0.5
                        is_draw[i] = True
                    else:
                        w_seat = int(tp[i]) if rv > 0 else (1 - int(tp[i]))
                        won[i] = 1.0 if w_seat == 0 else 0.0
            tp = tp_n
    finally:
        env.close()

    osc = float(oracle_scale)
    scores = (
        1.00 * won + 0.35 * np.clip(v_t2, -1.0, 1.0)
        + osc * (0.03 * np.minimum(t1_ed, 6) + 0.02 * np.minimum(t1_mon + t1_st, 6))
        - 0.15 * is_draw.astype(np.float32)
    )
    best_i = int(np.argmax(scores))
    return {
        "best_i": best_i, "scores": scores, "won": won, "is_draw": is_draw,
        "t1_ed": t1_ed, "t1_mon": t1_mon, "t1_st": t1_st, "v_t2": v_t2,
        "traj_t1": traj_t1, "prefix_to_t2": prefix_to_t2, "prefix_to_t3": prefix_to_t3, "prefix_to_t4": prefix_to_t4,
        "anchors_p1": anchors_p1, "done_turn": done_turn,
        "frontiers": frontier.frontiers, "tt_dedup": frontier.n_dedup_hits,
    }

def run_stage2_reanalyze_turn(
    model: LoadedS2Model,
    fwd_fn,
    meta: CardMetaIndex,
    d1: str,
    d2: str,
    deal_seed: int,
    prefix_actions: List[int],
    hero_seat: int,
    target_turn: int,
    n_lines: int,
    num_threads: int,
    line_cfgs: List[Dict],
    rng: np.random.Generator,
    max_turn_steps: int = 45,
    max_ticks: int = 1000,
    oracle_scale: float = 0.75,
    otk_only: bool = False,
) -> Optional[Dict]:
    """Mistake-Book Turn-Horizon Re-analyze: replay prefix -> 24-line Breakthrough / OTK search."""
    if not prefix_actions:
        return None
    hero_deck = d1 if hero_seat == 0 else d2
    arch_hero = canonical_archetype_name(hero_deck)
    spec_cids = make_spec_cids(hero_deck, meta)
    trackers = [TurnHOPTTracker() for _ in range(n_lines)]
    env = ygoenv.make(
        task_id="YGOPro-v1", env_type="gymnasium",
        num_envs=n_lines, num_threads=min(num_threads, n_lines),
        fixed_seed=int(deal_seed), deck1=d1, deck2=d2,
        max_options=model.max_options, max_cards=model.max_cards,
        n_history_actions=model.n_history_actions,
        play_mode="self", timeout=2500, oppo_info=False,
        prune_lossless=True, skip_oppo_hidden_tokens=True, greedy_reward=False,
        deck_order_critic=False, choose_turn_order=True,
        public_event_history=model.public_event_history,
        toggle_domain_rand=True,
    )
    obs, info = env.reset()
    tp = np.asarray(info["to_play"], dtype=np.int32)
    r0 = jax.device_put(model.agent.init_rnn_state(n_lines))
    r1 = jax.device_put(model.agent.init_rnn_state(n_lines))
    dones = np.zeros(n_lines, dtype=np.bool_)
    finished = np.zeros(n_lines, dtype=np.bool_)

    won = np.full(n_lines, 0.5, dtype=np.float32)
    done_turn = np.zeros(n_lines, dtype=np.int32)
    v_after = np.zeros(n_lines, dtype=np.float32)
    after_snapped = np.zeros(n_lines, dtype=np.bool_)
    init_ed_hero = np.full(n_lines, -1, dtype=np.int32)
    traj_hero: List[List[tuple]] = [[] for _ in range(n_lines)]

    try:
        # 1) Exact lockstep replay of prefix_actions to arrive at identical Mistake Snapshot & exact rstate
        for pa in prefix_actions:
            is_0 = (tp == 0)
            r0_n, _, _ = fwd_fn(obs, r0, jnp.asarray(dones))
            r1_n, _, _ = fwd_fn(obs, r1, jnp.asarray(dones))
            m0 = jnp.asarray(is_0)[:, None]
            r0 = jax.tree.map(lambda n, o: jnp.where(m0, n, o), r0_n, r0)
            r1 = jax.tree.map(lambda n, o: jnp.where(m0, o, n), r1_n, r1)
            obs, rew, term, trunc, info = env.step(np.full(n_lines, int(pa), dtype=np.int32))
            tp = np.asarray(info["to_play"], dtype=np.int32)
            dones = np.logical_or(term, trunc)
            if np.any(dones):
                return None

        # 2) Batched 24-line Turn-Horizon Breakthrough & OTK search across Main 1 -> Battle -> Main 2/EP -> Game Over
        ticks = 0
        while not np.all(finished) and ticks < max_ticks:
            ticks += 1
            g = np.asarray(obs["global_"], dtype=np.int32)
            dyn = np.asarray(obs["dyn_"], dtype=np.int32) if "dyn_" in obs else np.zeros((n_lines, 48), dtype=np.int32)
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            n_opts_arr = np.asarray(info["num_options"], dtype=np.int32)
            decks_arr = np.asarray(info["deck"], dtype=np.int32)
            is_0 = (tp == 0)

            r0_pre = np.asarray(r0, dtype=np.float32)
            r1_pre = np.asarray(r1, dtype=np.float32)
            r0_n, l0_j, v0_j = fwd_fn(obs, r0, jnp.asarray(dones))
            r1_n, l1_j, v1_j = fwd_fn(obs, r1, jnp.asarray(dones))
            l0 = np.asarray(l0_j, dtype=np.float32)
            l1 = np.asarray(l1_j, dtype=np.float32)
            v0 = np.asarray(v0_j, dtype=np.float32)
            v1 = np.asarray(v1_j, dtype=np.float32)

            m0 = jnp.asarray(is_0)[:, None]
            r0 = jax.tree.map(lambda n, o: jnp.where(m0, n, o), r0_n, r0)
            r1 = jax.tree.map(lambda n, o: jnp.where(m0, o, n), r1_n, r1)

            acts = np.zeros(n_lines, dtype=np.int32)
            for i in range(n_lines):
                if finished[i]:
                    continue
                turn_i = int(g[i, 4])
                no_i = max(1, int(n_opts_arr[i]))
                if not after_snapped[i] and turn_i > target_turn:
                    after_snapped[i] = True
                    v_cur = float(v0[i]) if is_0[i] else float(v1[i])
                    v_after[i] = v_cur if (int(tp[i]) == hero_seat) else -v_cur

                is_hero = (int(tp[i]) == hero_seat)
                l_cur = l0[i] if is_0[i] else l1[i]
                r_pre = r0_pre if is_0[i] else r1_pre
                if is_hero and turn_i == target_turn:
                    if init_ed_hero[i] < 0:
                        init_ed_hero[i] = int(g[i, 14])
                    ed_used_i = max(0, int(init_ed_hero[i]) - int(g[i, 14]))
                    trackers[i].reset_if_new_turn(turn_i)
                    act = select_guided_action(
                        l_cur, a_arr[i], g[i], dyn[i], no_i,
                        line_cfgs[i], spec_cids, meta, mode="t2_otk", rng=rng,
                        cards_row=obs["cards_"][i], tracker=trackers[i],
                        archetype=arch_hero, ed_used_now=ed_used_i, oracle_scale=oracle_scale,
                    )
                    trackers[i].record_action(a_arr[i], act)
                    if no_i >= 2 and int(a_arr[i, 0, 3]) not in (5, 11) and len(traj_hero[i]) < max_turn_steps:
                        traj_hero[i].append(_capture_step_record(
                            obs, i, r_pre, l_cur, act, no_i, decks_arr[i], hero_seat, model.max_options,
                        ))
                else:
                    act = int(np.argmax(l_cur[:no_i]))
                acts[i] = act

            obs, rew, term, trunc, info = env.step(acts)
            tp_n = np.asarray(info["to_play"], dtype=np.int32)
            dones = np.logical_or(term, trunc)
            for i in range(n_lines):
                if dones[i] and not finished[i]:
                    finished[i] = True
                    done_turn[i] = int(g[i, 4])
                    rv = float(rew[i])
                    if abs(rv) < 1e-6:
                        won[i] = 0.5
                    else:
                        w_seat = int(tp[i]) if rv > 0 else (1 - int(tp[i]))
                        won[i] = 1.0 if w_seat == hero_seat else 0.0
                    if not after_snapped[i]:
                        after_snapped[i] = True
                        v_after[i] = 1.0 if won[i] > 0.75 else (-1.0 if won[i] < 0.25 else 0.0)
            tp = tp_n
    finally:
        env.close()

    is_otk = (won > 0.75) & (done_turn == target_turn)
    scores = 1.00 * won + 0.50 * is_otk.astype(np.float32) + 0.35 * np.clip(v_after, -1.0, 1.0)
    best_i = int(np.argmax(scores))
    if won[best_i] < 0.75 or best_i == 0 or not traj_hero[best_i]:
        return None
    if otk_only and not bool(is_otk[best_i]):
        return None
    v_gain = float(v_after[best_i] - v_after[0])
    if not (bool(is_otk[best_i]) or v_gain >= 0.25 or float(v_after[best_i]) >= 0.20):
        return None
    return {
        "best_i": best_i,
        "is_otk": bool(is_otk[best_i]),
        "v_after": float(v_after[best_i]),
        "v_gain": v_gain,
        "base_won": float(won[0]),
        "traj": traj_hero[best_i],
        "hero_deck": hero_deck,
        "target_turn": target_turn,
    }

class ShardBuffer:
    """Exact 13-key search_shards/*.npz buffer compatible with cleanba_p3_league & p3_exit_distill."""

    def __init__(self, out_npz: Path):
        self.out_npz = out_npz
        self.cols: Dict[str, List] = {
            k: [] for k in (
                "cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_",
                "rstate", "pi_search", "v_search", "z_outcome", "info_deck", "info_to_play", "is_search",
            )
        }
        self.extra_cols: Dict[str, List] = {}
        self.n_t1 = 0
        self.n_t2_break = 0
        self.n_otk = 0
        self.n_anchor = 0

    def add_records(self, recs: List[tuple], v_s: float, z_out: float, is_search: int, tag: str, extra: Optional[Dict[str, Any]] = None):
        v_c = np.float32(np.clip(v_s, -1.15, 1.15))
        z_c = np.float32(z_out)
        for rec in recs:
            self.cols["cards_"].append(rec[0])
            ce_r = rec[10] if len(rec) > 10 else np.zeros((rec[0].shape[0], 16), dtype=np.uint8)
            self.cols["card_ext_"].append(ce_r)
            self.cols["global_"].append(rec[1])
            d_r = rec[2]
            if d_r.shape[-1] < 48:
                d_r = np.pad(d_r, (0, 48 - d_r.shape[-1]), mode="constant")
            self.cols["dyn_"].append(d_r)
            self.cols["actions_"].append(rec[3])
            self.cols["h_actions_"].append(rec[4])
            self.cols["mask_"].append(rec[5])
            self.cols["rstate"].append(rec[6])
            self.cols["pi_search"].append(rec[7])
            self.cols["v_search"].append(v_c)
            self.cols["z_outcome"].append(z_c)
            self.cols["info_deck"].append(rec[8])
            self.cols["info_to_play"].append(rec[9])
            self.cols["is_search"].append(np.uint8(is_search))
            if extra:
                for ek, ev in extra.items():
                    self.extra_cols.setdefault(ek, []).append(ev)
        k = len(recs)
        if tag == "t1":
            self.n_t1 += k
        elif tag == "t2_break":
            self.n_t2_break += k
        elif tag == "otk":
            self.n_otk += k
        else:
            self.n_anchor += k

    @property
    def n_search(self) -> int:
        return self.n_t1 + self.n_t2_break + self.n_otk

    def flush(self, tag: str = "final") -> int:
        n_tot = len(self.cols["pi_search"])
        if n_tot == 0:
            return 0
        ds = {
            "cards_": np.stack(self.cols["cards_"]).astype(np.uint8),
            "card_ext_": np.stack(self.cols["card_ext_"]).astype(np.uint8),
            "global_": np.stack(self.cols["global_"]).astype(np.uint8),
            "dyn_": np.stack(self.cols["dyn_"]).astype(np.uint8),
            "actions_": np.stack(self.cols["actions_"]).astype(np.uint8),
            "h_actions_": np.stack(self.cols["h_actions_"]).astype(np.uint8),
            "mask_": np.stack(self.cols["mask_"]).astype(np.uint8),
            "rstate": np.stack(self.cols["rstate"]).astype(np.float32),
            "pi_search": np.stack(self.cols["pi_search"]).astype(np.float32),
            "v_search": np.asarray(self.cols["v_search"], dtype=np.float32),
            "z_outcome": np.asarray(self.cols["z_outcome"], dtype=np.float32),
            "info_deck": np.stack(self.cols["info_deck"]).astype(np.int32),
            "info_to_play": np.asarray(self.cols["info_to_play"], dtype=np.int32),
            "is_search": np.asarray(self.cols["is_search"], dtype=np.uint8),
        }
        for ek, vals in self.extra_cols.items():
            if len(vals) == n_tot:
                arr = np.stack(vals) if isinstance(vals[0], np.ndarray) else np.asarray(vals)
                ds[ek] = arr
        self.out_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = self.out_npz.with_name(f".{self.out_npz.name}.tmp")
        with open(tmp_p, "wb") as f_out:
            np.savez_compressed(f_out, **ds)
        import time as _t
        for _r in range(20):
            try:
                os.replace(tmp_p, self.out_npz)
                break
            except OSError as _e:
                if _r == 19:
                    if str(tag) != "final":
                        print(f"[TurnHorizon flush:{tag}] WARN os.replace skipped (busy lock): {_e}", flush=True)
                        return n_tot
                    raise
                _t.sleep(0.5)
        mb = self.out_npz.stat().st_size / 1e6
        print(
            f"[TurnHorizon flush:{tag}] {self.out_npz.name}: search={self.n_search} "
            f"(T1={self.n_t1}, T2_break={self.n_t2_break}, OTK={self.n_otk}, anc={self.n_anchor}, total={n_tot}, {mb:.2f} MB)",
            flush=True,
        )
        return n_tot

def main():
    ap = argparse.ArgumentParser(description="Unified Turn-Horizon T1 Combo + T2 Breakthrough + OTK Mistake Re-analyze")
    ap.add_argument("--ckpt", type=str, default=str(REPO / "checkpoints/s3_real_6l_750m_ws16.flax_model"))
    ap.add_argument("--meta", type=str, default="")
    ap.add_argument("--deck-dir", type=str, default=str(REPO / "assets/deck_md_2026"))
    ap.add_argument("--out-npz", type=str, default=str(REPO / "runs_s2/search_shards/s3_750m_turn_horizon_local.npz"))
    ap.add_argument("--summary-json", type=str, default="")
    ap.add_argument("--focus-mode", type=str, default="priority_heavy", choices=["priority_only", "priority_heavy", "all20"])
    ap.add_argument("--target-samples", type=int, default=40000)
    ap.add_argument("--max-deals", type=int, default=5000)
    ap.add_argument("--n-lines", type=int, default=24)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--flush-every", type=int, default=20)
    ap.add_argument("--reanalyze-failures", action="store_true", default=True)
    ap.add_argument("--no-reanalyze-failures", dest="reanalyze_failures", action="store_false")
    ap.add_argument("--frontier-finisher", action="store_true", default=True)
    ap.add_argument("--no-frontier-finisher", dest="frontier_finisher", action="store_false")
    ap.add_argument("--solitaire-frac", type=float, default=0.15, help="Fraction of solitaire T1 deals (0.35 override for Lunalight)")
    ap.add_argument("--oracle-scale", type=float, default=0.75, help="Annealable scale on oracle/recipe bonuses (0.0 = pure neural+HOPT+lethal)")
    args = ap.parse_args()

    deck_dir_p = Path(args.deck_dir).resolve()
    ckpt_p = Path(args.ckpt).resolve()
    meta_p = Path(args.meta).resolve() if args.meta else ckpt_p.parent / f"{ckpt_p.stem}_meta.json"
    out_npz_p = Path(args.out_npz).resolve()
    summary_p = Path(args.summary_json).resolve() if args.summary_json else None

    os.chdir(REPO / "scripts")
    _, all_decks = init_ygopro("YGOPro-v1", "english", str(deck_dir_p), str(REPO / "scripts/code_list.txt"), return_deck_names=True)
    all_decks = sorted(all_decks)
    prio_avail = [d for d in all_decks if canonical_archetype_name(d) in set(PRIORITY_COMBO_DECKS)]
    if args.focus_mode == "priority_only" and prio_avail:
        deck_pool = prio_avail
    elif args.focus_mode == "priority_heavy" and prio_avail:
        deck_pool = prio_avail * 3 + all_decks  # ~75% 10 priority combo decks, ~25% all 20 decks
    else:
        deck_pool = all_decks
    rng_pool = np.random.default_rng(424242 + args.seed_offset)
    rng_pool.shuffle(deck_pool)

    meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
    priors = load_card_priors(str(REPO / "assets/embeddings/md_card_priors_bge_256.npz"), str(REPO / "scripts/code_list.txt"))
    model = LoadedS2Model("s2", ckpt_p, priors=priors, meta=meta_d, deck_hint=all_decks[0])
    fwd_fn = build_batched_actor_fn(model)
    card_meta = CardMetaIndex(REPO)
    line_cfgs = build_line_configs(args.n_lines)
    buf = ShardBuffer(out_npz_p)
    rng = np.random.default_rng(133700 + args.seed_offset)

    stats = defaultdict(lambda: {"deals": 0, "base_ed": 0.0, "best_ed": 0.0, "base_wr": 0.0, "best_wr": 0.0, "t1_wins": 0, "re_try": 0, "re_flip": 0, "re_otk": 0})
    t0 = time.perf_counter()
    print(f"[TurnHorizon] ckpt={ckpt_p.name} decks={len(all_decks)} (pool={len(deck_pool)}) n_lines={args.n_lines} target={args.target_samples}", flush=True)

    try:
        for deal_i in range(args.max_deals):
            if buf.n_search >= args.target_samples:
                break
            g_id = deal_i + args.seed_offset
            d1 = deck_pool[g_id % len(deck_pool)]
            d2 = all_decks[(g_id * 7 + 3) % len(all_decks)]
            deal_seed = 910000 + g_id
            base_key = canonical_archetype_name(d1)
            sol_rate = max(float(args.solitaire_frac), 0.35) if base_key == "Lunalight" else float(args.solitaire_frac)
            sol_t1 = (((g_id * 37 + 11) % 100) < int(round(sol_rate * 100)))

            res = run_stage1_t1_deal(
                model, fwd_fn, card_meta, d1, d2, deal_seed,
                args.n_lines, args.num_threads, line_cfgs, sol_t1, rng,
                oracle_scale=args.oracle_scale,
            )
            bi = res["best_i"]
            st = stats[base_key]
            st["deals"] += 1
            st["base_ed"] += float(res["t1_ed"][0])
            st["best_ed"] += float(res["t1_ed"][bi])
            st["base_wr"] += float(res["won"][0])
            st["best_wr"] += float(res["won"][bi])

            # Route-A Stage-2 Best-Frontier Complete Finisher when Stage-1 reached a strong bridge but < 4 ED or not yet winning!
            fin_res = None
            if args.frontier_finisher and res.get("frontiers") and (int(res["t1_ed"][bi]) < 4 or res["won"][bi] < 0.75):
                top_f = res["frontiers"][0]
                if top_f.ed_used >= 1 and len(top_f.prefix) >= 4:
                    fin_res = run_best_frontier_finisher(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        top_f.prefix, sol_t1, rng, n_branches=32, num_threads=args.num_threads,
                        oracle_scale=args.oracle_scale,
                    )
                    # II-2 fix: if unrolled frontier fell short, retry 2-step rollback prefix with live resources!
                    if (fin_res is None or fin_res["won"] < 0.75 or fin_res["t1_ed"] < 4) and len(top_f.prefix) >= 6:
                        fin_rb = run_best_frontier_finisher(
                            model, fwd_fn, card_meta, d1, d2, deal_seed,
                            top_f.prefix[:-2], sol_t1, rng, n_branches=32, num_threads=args.num_threads,
                            oracle_scale=args.oracle_scale,
                        )
                        if fin_rb is not None and (fin_res is None or fin_rb["best_score"] > fin_res["best_score"]):
                            fin_res = fin_rb
            if fin_res is not None and fin_res["won"] > 0.75 and (
                fin_res["t1_ed"] > int(res["t1_ed"][bi]) or (res["won"][bi] < 0.75) or fin_res["reached"]
            ):
                buf.add_records(fin_res["traj"], fin_res["v_t2"], 1.0, is_search=1, tag="t1")
                st["t1_wins"] += 1
                st["best_ed"] += float(fin_res["t1_ed"] - int(res["t1_ed"][bi]))
                st["best_wr"] += float(fin_res["won"] - float(res["won"][bi]))
                if res["anchors_p1"]:
                    n_anc = min(len(res["anchors_p1"]), max(2, len(fin_res["traj"]) // 4))
                    buf.add_records(res["anchors_p1"][:n_anc], -float(res["v_t2"][0]), 1.0 - float(res["won"][0]), is_search=0, tag="anchor")
                t1_exported = True
            # Export verified winning Turn-1 combo trajectory
            elif res["won"][bi] > 0.75 and res["traj_t1"][bi]:
                ed_ok = (int(res["t1_ed"][bi]) >= 2) or (int(res["t1_ed"][bi]) > int(res["t1_ed"][0]))
                beats_base = (bi != 0) and ed_ok and (float(res["scores"][bi]) > float(res["scores"][0]) + 0.03)
                strong_self = (bi == 0) and (int(res["t1_ed"][0]) >= 2)
                if beats_base or strong_self:
                    buf.add_records(res["traj_t1"][bi], float(res["v_t2"][bi]), 1.0, is_search=1, tag="t1")
                    st["t1_wins"] += 1
                    t1_exported = True
                    if res["anchors_p1"]:
                        n_anc = min(len(res["anchors_p1"]), max(2, len(res["traj_t1"][bi]) // 4))
                        buf.add_records(res["anchors_p1"][:n_anc], -float(res["v_t2"][0]), 1.0 - float(res["won"][0]), is_search=0, tag="anchor")

            # Stage 2: Mistake-Book T2 Breakthrough & T2/T3+ OTK Re-analyze!
            if args.reanalyze_failures:
                # 2A: Re-analyze P1 T2 Breakthrough (vs strong T1 board) OR P1 T2 Missed-OTK (when P0 won Line 0)!
                re_calls = 0
                t2_src = bi if (res["won"][bi] > 0.75 and int(res["t1_ed"][bi]) >= 2 and res["prefix_to_t2"][bi]) else (
                    0 if (res["won"][0] > 0.75 and res["prefix_to_t2"][0]) else -1
                )
                if t2_src >= 0:
                    st["re_try"] += 1
                    re_calls += 1
                    r2 = run_stage2_reanalyze_turn(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        res["prefix_to_t2"][t2_src], hero_seat=1, target_turn=2,
                        n_lines=args.n_lines, num_threads=args.num_threads, line_cfgs=line_cfgs, rng=rng,
                        oracle_scale=args.oracle_scale,
                    )
                    if r2 is not None:
                        st["re_flip"] += 1
                        if r2["is_otk"]:
                            st["re_otk"] += 1
                        buf.add_records(r2["traj"], r2["v_after"], 1.0, is_search=1, tag=("otk" if r2["is_otk"] else "t2_break"))
                # 2B: If P0 baseline lost after reaching Turn 3 -> Re-analyze P0 Turn-3 Missed-Lethal / Comeback!
                if re_calls < 2 and res["won"][0] < 0.25 and int(res["done_turn"][0]) >= 3 and res["prefix_to_t3"][0]:
                    st["re_try"] += 1
                    re_calls += 1
                    r3 = run_stage2_reanalyze_turn(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        res["prefix_to_t3"][0], hero_seat=0, target_turn=3,
                        n_lines=args.n_lines, num_threads=args.num_threads, line_cfgs=line_cfgs, rng=rng,
                        oracle_scale=args.oracle_scale,
                    )
                    if r3 is not None:
                        st["re_flip"] += 1
                        if r3["is_otk"]:
                            st["re_otk"] += 1
                        buf.add_records(r3["traj"], r3["v_after"], 1.0, is_search=1, tag=("otk" if r3["is_otk"] else "t2_break"))
                # 2C-P0: Missed-Lethal Fast-OTK: P0 won slowly (turn >= 4) -> search P0 Turn-3 immediate OTK!
                if re_calls < 2 and res["won"][0] > 0.75 and int(res["done_turn"][0]) >= 4 and res["prefix_to_t3"][0]:
                    st["re_try"] += 1
                    re_calls += 1
                    r3_otk = run_stage2_reanalyze_turn(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        res["prefix_to_t3"][0], hero_seat=0, target_turn=3,
                        n_lines=args.n_lines, num_threads=args.num_threads, line_cfgs=line_cfgs, rng=rng,
                        oracle_scale=args.oracle_scale, otk_only=True,
                    )
                    if r3_otk is not None:
                        st["re_flip"] += 1
                        st["re_otk"] += 1
                        buf.add_records(r3_otk["traj"], r3_otk["v_after"], 1.0, is_search=1, tag="otk")
                # 2C-P1: Missed-Lethal Fast-OTK: P1 won slowly (turn >= 4) -> search P1 Turn-2 immediate OTK!
                if re_calls < 2 and res["won"][0] < 0.25 and int(res["done_turn"][0]) >= 4 and res["prefix_to_t2"][0]:
                    st["re_try"] += 1
                    re_calls += 1
                    r2_otk = run_stage2_reanalyze_turn(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        res["prefix_to_t2"][0], hero_seat=1, target_turn=2,
                        n_lines=args.n_lines, num_threads=args.num_threads, line_cfgs=line_cfgs, rng=rng,
                        oracle_scale=args.oracle_scale, otk_only=True,
                    )
                    if r2_otk is not None:
                        st["re_flip"] += 1
                        st["re_otk"] += 1
                        buf.add_records(r2_otk["traj"], r2_otk["v_after"], 1.0, is_search=1, tag="otk")
                # 2D: Turn 4+ Endgame Re-analyze: P1 survived to Turn 4 but lost -> search P1 Turn-4 Breakthrough/OTK!
                if re_calls < 2 and res["won"][0] > 0.75 and int(res["done_turn"][0]) >= 4 and res["prefix_to_t4"][0]:
                    st["re_try"] += 1
                    re_calls += 1
                    r4 = run_stage2_reanalyze_turn(
                        model, fwd_fn, card_meta, d1, d2, deal_seed,
                        res["prefix_to_t4"][0], hero_seat=1, target_turn=4,
                        n_lines=args.n_lines, num_threads=args.num_threads, line_cfgs=line_cfgs, rng=rng,
                        oracle_scale=args.oracle_scale,
                    )
                    if r4 is not None:
                        st["re_flip"] += 1
                        if r4["is_otk"]:
                            st["re_otk"] += 1
                        buf.add_records(r4["traj"], r4["v_after"], 1.0, is_search=1, tag=("otk" if r4["is_otk"] else "t2_break"))

            if (deal_i + 1) <= 5 or ((deal_i + 1) % 5 == 0):
                dt = time.perf_counter() - t0
                tot_d = sum(v["deals"] for v in stats.values())
                m_bed = sum(v["base_ed"] for v in stats.values()) / max(1, tot_d)
                m_ned = sum(v["best_ed"] for v in stats.values()) / max(1, tot_d)
                m_bwr = sum(v["base_wr"] for v in stats.values()) / max(1, tot_d)
                m_nwr = sum(v["best_wr"] for v in stats.values()) / max(1, tot_d)
                r_tr = sum(v["re_try"] for v in stats.values())
                r_fl = sum(v["re_flip"] for v in stats.values())
                r_ok = sum(v["re_otk"] for v in stats.values())
                print(
                    f"  [deal {deal_i+1:4d}] {d1[:14]:14s} vs {d2[:12]:12s} | ED:{m_bed:.2f}->{m_ned:.2f} WR:{m_bwr:.2f}->{m_nwr:.2f} "
                    f"| Re:{r_fl}/{r_tr}(OTK={r_ok}) | S={buf.n_search}/{args.target_samples} (T1={buf.n_t1},T2={buf.n_t2_break},OTK={buf.n_otk}) {dt:.1f}s",
                    flush=True,
                )
            if (deal_i + 1) % args.flush_every == 0:
                buf.flush(tag=f"d{deal_i+1}")
    except KeyboardInterrupt:
        print("[TurnHorizon] Interrupted — flushing shard...", flush=True)

    buf.flush(tag="final")
    summary = {
        "ckpt": str(ckpt_p), "deals": sum(v["deals"] for v in stats.values()),
        "n_search": buf.n_search, "n_t1": buf.n_t1, "n_t2_break": buf.n_t2_break,
        "n_otk": buf.n_otk, "n_anchor": buf.n_anchor,
        "per_deck": {
            k: {
                "deals": v["deals"],
                "base_ed": round(v["base_ed"] / max(1, v["deals"]), 2),
                "best_ed": round(v["best_ed"] / max(1, v["deals"]), 2),
                "base_wr": round(v["base_wr"] / max(1, v["deals"]), 3),
                "best_wr": round(v["best_wr"] / max(1, v["deals"]), 3),
                "t1_wins": v["t1_wins"], "re_try": v["re_try"], "re_flip": v["re_flip"], "re_otk": v["re_otk"],
            }
            for k, v in sorted(stats.items())
        },
    }
    if summary_p is not None:
        summary_p.parent.mkdir(parents=True, exist_ok=True)
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["per_deck"], indent=2), flush=True)


if __name__ == "__main__":
    main()
