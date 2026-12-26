"""Multivariate hypergeometric opening-hand analyzer & archetype core/flex specs for MD decks."""
import math
from collections import Counter
from typing import Dict, List, Set

import numpy as np

# Curated competitive BO1 generic handtraps / boardbreakers / consistency staples (validated dynamically against lflist & code_list)
STAPLE_CANDIDATE_CODES: Dict[int, Dict] = {
    14558127: {"name": "Ash Blossom & Joyous Spring", "role": "handtrap", "tags": ("ht", "ash")},
    23434538: {"name": 'Maxx "C"', "role": "handtrap", "tags": ("ht", "maxxc")},
    10045474: {"name": "Infinite Impermanence", "role": "handtrap", "tags": ("ht", "imperm", "trap")},
    97268402: {"name": "Effect Veiler", "role": "handtrap", "tags": ("ht", "veiler", "light", "spellcaster")},
    27204311: {"name": "Nibiru, the Primal Being", "role": "handtrap", "tags": ("ht", "nibiru")},
    94145021: {"name": "Droll & Lock Bird", "role": "handtrap", "tags": ("ht", "droll")},
    73642296: {"name": "Ghost Belle & Haunted Mansion", "role": "handtrap", "tags": ("ht", "belle")},
    59438930: {"name": "Ghost Ogre & Snow Rabbit", "role": "handtrap", "tags": ("ht", "ogre")},
    52038441: {"name": "Ghost Mourner & Moonlit Chill", "role": "handtrap", "tags": ("ht", "mourner")},
    62015408: {"name": "Ghost Reaper & Winter Cherries", "role": "handtrap", "tags": ("ht", "reaper")},
    24224830: {"name": "Called by the Grave", "role": "anti_ht", "tags": ("anti_ht", "spell")},
    65681983: {"name": "Crossout Designator", "role": "anti_ht", "tags": ("anti_ht", "spell")},
    25311006: {"name": "Triple Tactics Talent", "role": "breaker", "tags": ("breaker", "consistency", "spell")},
    24299458: {"name": "Forbidden Droplet", "role": "breaker", "tags": ("breaker", "spell")},
    54693926: {"name": "Dark Ruler No More", "role": "breaker", "tags": ("breaker", "spell")},
    14532163: {"name": "Lightning Storm", "role": "breaker", "tags": ("breaker", "spell")},
    18144506: {"name": "Harpie's Feather Duster", "role": "breaker", "tags": ("breaker", "spell")},
    8267140:  {"name": "Cosmic Cyclone", "role": "breaker", "tags": ("breaker", "spell")},
    15693423: {"name": "Evenly Matched", "role": "breaker", "tags": ("breaker", "trap")},
    35261759: {"name": "Pot of Desires", "role": "consistency", "tags": ("consistency", "spell")},
    49238328: {"name": "Pot of Extravagance", "role": "consistency", "tags": ("consistency", "spell")},
    84211599: {"name": "Pot of Prosperity", "role": "consistency", "tags": ("consistency", "spell")},
    70368879: {"name": "Upstart Goblin", "role": "consistency", "tags": ("consistency", "spell")},
    6637331:  {"name": "Bystial Druiswurm", "role": "handtrap", "tags": ("ht", "bystial")},
    33854624: {"name": "Bystial Magnamhut", "role": "handtrap", "tags": ("ht", "bystial")},
    29280589: {"name": "D.D. Crow", "role": "handtrap", "tags": ("ht", "crow")},
    43898403: {"name": "Twin Twisters", "role": "breaker", "tags": ("breaker", "spell")},
    # 2026 competitive meta staples (Fuwalos/Purulia/Meowls/Dominus/Lancea/Thrust/SuperPoly)
    42141493: {"name": "Mulcharmy Fuwalos", "role": "handtrap", "tags": ("ht", "mulcharmy")},
    84192580: {"name": "Mulcharmy Purulia", "role": "handtrap", "tags": ("ht", "mulcharmy")},
    87126721: {"name": "Mulcharmy Meowls", "role": "handtrap", "tags": ("ht", "mulcharmy")},
    40366667: {"name": "Dominus Impulse", "role": "handtrap", "tags": ("ht", "dominus", "trap")},
    97045737: {"name": "Dominus Purge", "role": "handtrap", "tags": ("ht", "dominus", "trap")},
    34267821: {"name": "Artifact Lancea", "role": "handtrap", "tags": ("ht", "lancea")},
    97940434: {"name": "Chaos Hunter", "role": "handtrap", "tags": ("ht", "anti_banish")},
    35269904: {"name": "Triple Tactics Thrust", "role": "breaker", "tags": ("breaker", "consistency", "spell")},
    35480699: {"name": "Book of Eclipse", "role": "breaker", "tags": ("breaker", "spell")},
    23002292: {"name": "Red Reboot", "role": "breaker", "tags": ("breaker", "trap")},
    48130397: {"name": "Super Polymerization", "role": "breaker", "tags": ("breaker", "spell")},
    55063751: {"name": "Gameciel, the Sea Turtle Kaiju", "role": "breaker", "tags": ("breaker", "kaiju")},
    102380:   {"name": "Lava Golem", "role": "breaker", "tags": ("breaker", "kaiju")},
    41420027: {"name": "Solemn Judgment", "role": "breaker", "tags": ("heavy_trap", "trap")},
    30748475: {"name": "Destructive Daruma Karma Cannon", "role": "breaker", "tags": ("heavy_trap", "trap")},
    83326048: {"name": "Dimensional Barrier", "role": "breaker", "tags": ("heavy_trap", "trap")},
}

ARCHETYPE_SPECS: Dict[str, Dict] = {
    "CenturIon": {
        "core_codes": {
            15005145: 3,  # Primera
            42493140: 3,  # Trudea
            77765207: 3,  # Emblema Oath
            41371602: 3,  # Stand Up Centur-Ion!
            78888899: 1,  # Emeth VI
            97698279: 1,  # Gargoyle II
            4160316:  1,  # Centur-Ion Bonds
            40155014: 1,  # Phalanx
            77543769: 1,  # True Awakening
            32731036: 1,  # Bystial Lubellion
            34090915: 1,  # Branded Regained
            77202120: 1,  # Assault Synchron
        },  # 20 core
        "archetype_extra_pool": {
            32731036: (0, 1),  # Lubellion
            6637331:  (0, 2),
            33854624: (0, 2),
        },
        "starters": {15005145, 42493140, 77765207, 41371602},
        "extenders": {32731036, 6637331, 33854624, 77202120, 4160316, 34090915},
        "garnets": {78888899, 97698279, 40155014, 77543769},
        "target_main_range": (40, 43),
        "preferred_staples": [
            14558127, 23434538, 10045474, 97268402, 73642296, 94145021, 27204311,
            24224830, 65681983, 25311006, 59438930, 52038441, 6637331, 33854624,
            24299458, 8267140,
        ],
    },
    "Labrynth": {
        "core_codes": {
            2347656:  1,  # Lovely Labrynth
            81497285: 2,  # Lady Labrynth
            1225009:  3,  # Arianna
            37629703: 2,  # Chandraglier
            74018812: 2,  # Stovie Torbie
            2511:     2,  # Cooclock
            33407125: 1,  # Labrynth Labyrinth
            5380979:  2,  # Welcome Labrynth
            92714517: 3,  # Big Welcome Labrynth
            30748475: 2,  # Karma Cannon (at least 2 core)
            6351147:  1,  # Transaction Rollback
        },  # 21 core
        "archetype_extra_pool": {
            75730490: (0, 2),  # Ariane
            30748475: (2, 3),  # 3rd Karma Cannon
            83326048: (0, 2),  # Dimensional Barrier
            4931121:  (0, 1),  # Full Force Virus
            82732705: (0, 1),  # Skill Drain
        },
        "starters": {1225009, 5380979, 92714517, 37629703, 74018812, 81497285},
        "extenders": {2511, 75730490, 33407125, 6351147},
        "garnets": {2347656},
        "target_main_range": (40, 42),
        "preferred_staples": [
            14558127, 23434538, 10045474, 73642296, 62015408, 97268402, 27204311,
            94145021, 59438930, 25311006, 49238328, 84211599, 15693423,
            30748475, 83326048,
        ],
    },
    "SkyStrikerAce": {
        "core_codes": {
            26077387: 3,  # Raye
            37351133: 1,  # Roze
            63166095: 3,  # Engage
            98338152: 3,  # Widow Anchor
            9726840:  2,  # Linkage
            24010609: 2,  # Multirole
            52340444: 1,  # Hornet Drones
            51227866: 1,  # Shark Cannon
            99550630: 1,  # Afterburners
            50005218: 1,  # Area Zero
            32807846: 1,  # ROTA
            20357457: 2,  # Cyanos
        },  # 21 core
        "archetype_extra_pool": {
            73594093: (0, 1),  # Metalfoes Fusion
            35726888: (0, 1),  # Foolish Burial Goods
        },
        "starters": {26077387, 37351133, 63166095, 52340444, 32807846, 20357457},
        "extenders": {9726840, 50005218, 24010609, 70368879, 35261759},
        "garnets": {73594093},
        "target_main_range": (40, 42),
        "preferred_staples": [
            14558127, 23434538, 27204311, 94145021, 24299458, 25311006, 14532163,
            8267140, 70368879, 35261759, 54693926, 18144506, 97268402, 10045474,
            59438930, 73642296, 24224830,
        ],
    },
    "TenyiSword": {
        "core_codes": {
            20001443: 3,  # Mo Ye
            56495147: 3,  # Taia
            93490856: 3,  # Longyuan
            55273560: 3,  # Incredible Ecclesia
            56465981: 3,  # Emergence
            87052196: 2,  # Ashuna
            23431858: 1,  # Vishuda
            98159737: 1,  # Adhara
            14821890: 2,  # Blackout
            93850690: 1,  # Sacred Summit
            6728559:  1,  # Protos
        },  # 23 core
        "archetype_extra_pool": {
            87052196: (2, 3),  # 3rd Ashuna
            23431858: (1, 2),  # 2nd Vishuda
        },
        "starters": {20001443, 55273560, 56465981, 56495147, 87052196},
        "extenders": {93490856, 23431858, 98159737, 93850690, 6728559},
        "garnets": set(),
        "target_main_range": (40, 42),
        "preferred_staples": [
            14558127, 23434538, 10045474, 97268402, 27204311, 52038441, 94145021,
            73642296, 65681983, 24224830, 35261759, 25311006, 24299458, 59438930,
        ],
    },
    "Voiceless": {
        "core_codes": {
            25801745: 3,  # Lo
            51296484: 3,  # Saffira Dragon Queen
            92919429: 3,  # Diviner of the Herald
            13048472: 3,  # Pre-Preparation of Rites
            10774240: 2,  # Skull Guardian
            98477480: 3,  # Barrier of the Voiceless Voice
            52472775: 2,  # Prayers of the Voiceless Voice
            10804018: 1,  # Saffira Divine Dragon
            4810828:  1,  # Sauravis Ancient
            88284599: 1,  # Sauravis Dragon Sage
            39114494: 1,  # Blessing
            86310763: 1,  # Radiance
            26866984: 1,  # Trias Hierarchia
        },  # 25 core
        "archetype_extra_pool": {},
        "starters": {25801745, 51296484, 92919429, 13048472, 98477480},
        "extenders": {10774240, 52472775, 10804018, 4810828, 88284599},
        "garnets": {26866984, 39114494, 86310763},
        "target_main_range": (40, 43),
        "preferred_staples": [
            14558127, 23434538, 10045474, 27204311, 73642296, 97268402, 94145021,
            25311006, 65681983, 24224830, 49238328, 84211599, 59438930, 24299458,
            8267140,
        ],
    },
}


def auto_archetype_spec(main_deck: List[int], archetype: str) -> Dict:
    """Derive core/flex/starter spec automatically for any 2026 deck not in ARCHETYPE_SPECS."""
    if archetype in ARCHETYPE_SPECS:
        return ARCHETYPE_SPECS[archetype]
    counts = Counter(main_deck)
    staple_set = set(STAPLE_CANDIDATE_CODES.keys())
    core_codes = {c: cnt for c, cnt in counts.items() if c not in staple_set}
    starters = {c for c, cnt in core_codes.items() if cnt >= 2}
    extenders = {c for c, cnt in core_codes.items() if cnt == 1}
    base_len = len(main_deck)
    lo_sz = max(40, base_len - 2)
    hi_sz = min(60, max(base_len + 2, 42))
    return {
        "core_codes": core_codes,
        "archetype_extra_pool": {},
        "starters": starters,
        "extenders": extenders,
        "garnets": set(),
        "target_main_range": (lo_sz, hi_sz),
        "preferred_staples": list(STAPLE_CANDIDATE_CODES.keys()),
    }


def build_arch_tags(archetype: str, main_deck: List[int] = None) -> Dict[str, Set[int]]:
    spec = ARCHETYPE_SPECS[archetype] if archetype in ARCHETYPE_SPECS else auto_archetype_spec(main_deck or [], archetype)
    ht_codes = {c for c, v in STAPLE_CANDIDATE_CODES.items() if v["role"] == "handtrap"}
    cons_codes = {c for c, v in STAPLE_CANDIDATE_CODES.items() if v["role"] in ("consistency", "anti_ht")}
    brk_codes = {c for c, v in STAPLE_CANDIDATE_CODES.items() if v["role"] == "breaker"}
    return {
        "starters": set(spec["starters"]),
        "extenders": set(spec["extenders"]),
        "handtraps": ht_codes,
        "consistency": cons_codes,
        "breakers": brk_codes,
        "garnets": set(spec["garnets"]),
    }


def _prob_at_least_one(N: int, K: int, n: int = 5) -> float:
    if K <= 0:
        return 0.0
    if N - K < n:
        return 1.0
    return 1.0 - math.comb(N - K, n) / math.comb(N, n)


def _prob_zero(N: int, K: int, n: int = 5) -> float:
    if N - K < n:
        return 0.0
    if K <= 0:
        return 1.0
    return math.comb(N - K, n) / math.comb(N, n)


def analyze_opening_hand(main_deck: List[int], archetype: str, hand_size: int = 5, n_mc: int = 20000, seed: int = 42) -> Dict[str, float]:
    """Exact univariate + fast vectorized multivariate hypergeometric opening-hand metrics."""
    N = len(main_deck)
    tags = build_arch_tags(archetype, main_deck=main_deck)
    counts = Counter(main_deck)

    n_starters = sum(cnt for c, cnt in counts.items() if c in tags["starters"])
    n_ext = sum(cnt for c, cnt in counts.items() if c in tags["extenders"])
    n_ht = sum(cnt for c, cnt in counts.items() if c in tags["handtraps"])
    n_cons = sum(cnt for c, cnt in counts.items() if c in tags["consistency"])
    n_brk = sum(cnt for c, cnt in counts.items() if c in tags["breakers"])
    n_garnet = sum(cnt for c, cnt in counts.items() if c in tags["garnets"])

    # Exact analytical P(>=1 starter in 5) & P(>=1 handtrap in 5)
    p_starter_exact = _prob_at_least_one(N, n_starters, hand_size)
    p_playable_exact = _prob_at_least_one(N, n_starters + n_cons, hand_size)
    p_brick_exact = _prob_zero(N, n_starters + n_cons, hand_size)
    p_ht_exact = _prob_at_least_one(N, n_ht, hand_size)

    # Vectorized joint multivariate sampling via Gumbel / random permutation
    # Classify each card into mutually exclusive bitmask (starter=1, ext=2, ht=4, cons=8, brk=16, garnet=32)
    arr = np.zeros(N, dtype=np.int32)
    for i, c in enumerate(main_deck):
        m = 0
        if c in tags["starters"]:
            m |= 1
        if c in tags["extenders"]:
            m |= 2
        if c in tags["handtraps"]:
            m |= 4
        if c in tags["consistency"]:
            m |= 8
        if c in tags["breakers"]:
            m |= 16
        if c in tags["garnets"]:
            m |= 32
        arr[i] = m

    rng = np.random.default_rng(seed)
    # Sample hands of size hand_size uniformly without replacement
    scores = rng.random((n_mc, N))
    idx = np.argpartition(scores, hand_size, axis=1)[:, :hand_size]
    hands = arr[idx]

    has_starter = ((hands & 1) > 0).sum(axis=1)
    has_ext = ((hands & 2) > 0).sum(axis=1)
    has_ht = ((hands & 4) > 0).sum(axis=1)
    has_cons = ((hands & 8) > 0).sum(axis=1)
    has_brk = ((hands & 16) > 0).sum(axis=1)
    has_garnet = ((hands & 32) > 0).sum(axis=1)

    p_1plus_starter_and_ht = float(np.mean((has_starter >= 1) & (has_ht >= 1)))
    p_2plus_disruption_going2nd = float(np.mean((has_ht + has_brk) >= 2))
    p_playable_and_ext = float(np.mean(((has_starter + has_cons) >= 1) & ((has_starter + has_ext) >= 2)))
    p_brick_mc = float(np.mean((has_starter + has_cons) == 0))

    return {
        "deck_size": N,
        "n_starters": n_starters,
        "n_extenders": n_ext,
        "n_handtraps": n_ht,
        "n_consistency": n_cons,
        "n_breakers": n_brk,
        "n_garnets": n_garnet,
        "p_starter_exact": round(p_starter_exact, 4),
        "p_playable_exact": round(p_playable_exact, 4),
        "p_brick_exact": round(p_brick_exact, 4),
        "p_brick_mc": round(p_brick_mc, 4),
        "p_ht_exact": round(p_ht_exact, 4),
        "p_starter_and_ht": round(p_1plus_starter_and_ht, 4),
        "p_2plus_disrupt_2nd": round(p_2plus_disruption_going2nd, 4),
        "p_playable_and_ext": round(p_playable_and_ext, 4),
        "p_garnet_drawn": round(_prob_at_least_one(N, n_garnet, hand_size), 4),
        "starter_ratio": round(n_starters / max(1, N), 4),
        "ht_ratio": round(n_ht / max(1, N), 4),
    }

