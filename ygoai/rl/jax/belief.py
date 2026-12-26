"""Opponent belief supervision targets and loss for PTIE training."""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import jax
import jax.numpy as jnp

# 10 key MD staples/handtraps tracked in opponent private zones (hand + set S/T)
TRACKED_STAPLE_CODES: List[Tuple[int, str]] = [
    (14558127, "Ash Blossom"),
    (23434538, 'Maxx "C"'),
    (10045474, "Infinite Impermanence"),
    (27204311, "Nibiru"),
    (97268402, "Effect Veiler"),
    (73642296, "Ghost Belle"),
    (94145021, "Droll & Lock Bird"),
    (52038441, "Ghost Mourner"),
    (65681983, "Crossout Designator"),
    (98338152, "Widow Anchor"),
]

OPEN_THREAT_BANK_V2: List[Tuple[int, str, bool]] = [
    (14558127, "Ash Blossom", True),
    (23434538, 'Maxx "C"', True),
    (42141493, "Mulcharmy Fuwaross", True),
    (84192580, "Mulcharmy Purulia", True),
    (10045474, "Infinite Impermanence", True),
    (27204311, "Nibiru", True),
    (97268402, "Effect Veiler", True),
    (73642296, "Ghost Belle", True),
    (94145021, "Droll & Lock Bird", True),
    (52038441, "Ghost Mourner", True),
    (59438930, "Ghost Ogre", True),
    (40366667, "Dominus Impulse", True),
    (97045737, "Dominus Purge", True),
    (24299458, "Forbidden Droplet", False),
    (25311006, "Triple Tactics Talent", False),
    (65681983, "Crossout Designator", False),
    (24224830, "Called by the Grave", False),
    (34267821, "Artifact Lancea", True),
    (8267140, "Cosmic Cyclone", False),
    (98338152, "Widow Anchor", False),
]

# Wave 4A Open-World Threat Bank v3 (28 staples + Any Handtrap + Facedown S/T = 30 classes).
# Preserves exact V2 indices 0..19 so warmstart partial-slice copies V2 weights 100% losslessly!
OPEN_THREAT_BANK_V3: List[Tuple[int, str, bool]] = OPEN_THREAT_BANK_V2 + [
    (48130397, "Super Polymerization", False),
    (15693423, "Evenly Matched", True),
    (23002292, "Red Reboot", True),
    (55063751, "Gameciel, the Sea Turtle Kaiju", False),
    (102380, "Lava Golem", False),
    (41420027, "Solemn Judgment", False),
    (30748475, "Destructive Daruma Karma Cannon", False),
    (83326048, "Dimensional Barrier", False),
]

NUM_THREAT_CLASSES = len(TRACKED_STAPLE_CODES) + 2  # + any_handtrap_in_hand, + has_facedown_st
NUM_DECK_CLASSES = 5

# ygopro location2id / position2id constants
LOC_HAND = 2
LOC_SZONE = 4
FACEDOWN_POS_IDS = (2, 6, 7)


def _read_code_to_id(code_list_file: str) -> Dict[int, int]:
    code_to_id: Dict[int, int] = {}
    with open(code_list_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            s = line.strip()
            if s:
                code_to_id[int(s.split()[0])] = idx
    return code_to_id


def load_tracked_staple_ids(code_list_file: str) -> Tuple[np.ndarray, List[str]]:
    code_to_id = _read_code_to_id(code_list_file)
    ids = np.array([code_to_id[c] for c, _ in TRACKED_STAPLE_CODES], dtype=np.int32)
    names = [name for _, name in TRACKED_STAPLE_CODES] + ["Any Handtrap (Hand)", "Facedown S/T"]
    return ids, names


def load_threat_bank(
    code_list_file: str,
    version: str = "v1",
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Load staple code IDs, threat class names, and boolean handtrap-in-hand mask."""
    code_to_id = _read_code_to_id(code_list_file)
    if version == "v1":
        ids = np.array([code_to_id.get(c, 0) for c, _ in TRACKED_STAPLE_CODES], dtype=np.int32)
        names = [name for _, name in TRACKED_STAPLE_CODES] + ["Any Handtrap (Hand)", "Facedown S/T"]
        ht_mask = np.array([i < 8 for i in range(len(TRACKED_STAPLE_CODES))], dtype=bool)
        return ids, names, ht_mask
    bank = OPEN_THREAT_BANK_V3 if version == "v3" else OPEN_THREAT_BANK_V2
    ids_list, names_list, ht_list = [], [], []
    for code, name, is_ht in bank:
        cid = code_to_id.get(code)
        if cid is not None:
            ids_list.append(cid)
            names_list.append(name)
            ht_list.append(bool(is_ht))
    return (
        np.array(ids_list, dtype=np.int32),
        names_list + ["Any Handtrap (Hand)", "Facedown S/T"],
        np.array(ht_list, dtype=bool),
    )


def extract_belief_targets(
    obs_cards: jnp.ndarray,
    info_deck: jnp.ndarray,
    info_to_play: jnp.ndarray,
    staple_ids: jnp.ndarray,
    handtrap_mask: jnp.ndarray = None,
    num_deck_classes: int = NUM_DECK_CLASSES,
    obs_mask: jnp.ndarray = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Build training-only opponent belief targets from unmasked global `obs_cards` and `info_deck`.
    obs_cards: (B, N_cards, 41)
    info_deck: (B, 2)
    info_to_play: (B,)
    obs_mask: optional (B, N_cards, 14) where `obs_mask[..., 0] == 0` indicates card ID is hidden to Actor.
    Returns:
      y_threat: (B, K+2) float32 in {0, 1}
      y_deck: (B,) int32 in 0..num_deck_classes-1
    """
    c = obs_cards.astype(jnp.int32)
    card_id = c[..., 0] * 256 + c[..., 1]
    loc = c[..., 2]
    owner = c[..., 4]
    pos = c[..., 5]

    is_oppo_hand = (owner == 1) & (loc == LOC_HAND)
    is_oppo_facedown_st = (owner == 1) & (loc == LOC_SZONE) & (
        (pos == FACEDOWN_POS_IDS[0]) | (pos == FACEDOWN_POS_IDS[1]) | (pos == FACEDOWN_POS_IDS[2])
    )
    # Only genuinely hidden opponent hand & facedown S/T cards (exclude face-up S/T & revealed hand cards)
    is_oppo_private = is_oppo_hand | is_oppo_facedown_st
    is_oppo_hand_hidden = is_oppo_hand
    if obs_mask is not None:
        m0 = jnp.asarray(obs_mask, dtype=jnp.int32)[..., 0]
        is_hidden_actor = (m0 == 0) & (loc != 0)
        is_oppo_private = is_oppo_private & is_hidden_actor
        is_oppo_hand_hidden = is_oppo_hand_hidden & is_hidden_actor

    valid_staple = (staple_ids > 0)[None, None, :]
    # Compare card_id (B, N) vs staple_ids (K,) -> (B, N, K)
    matches = (card_id[..., None] == staple_ids[None, None, :]) & is_oppo_private[..., None] & valid_staple
    y_staples = jnp.any(matches, axis=1).astype(jnp.float32)  # (B, K)

    if handtrap_mask is None:
        n_s = int(staple_ids.shape[0])
        ht_idx = min(8, n_s)
        ht_mask = jnp.arange(n_s) < ht_idx
    else:
        ht_mask = jnp.asarray(handtrap_mask, dtype=bool)
    hand_ht_matches = (
        (card_id[..., None] == staple_ids[None, None, :])
        & is_oppo_hand_hidden[..., None]
        & valid_staple
        & ht_mask[None, None, :]
    )
    y_any_ht = jnp.any(hand_ht_matches, axis=(1, 2)).astype(jnp.float32)[..., None]
    y_fd_st = jnp.any(is_oppo_facedown_st, axis=1).astype(jnp.float32)[..., None]

    y_threat = jnp.concatenate([y_staples, y_any_ht, y_fd_st], axis=-1)
    y_deck = jnp.where(info_to_play == 0, info_deck[:, 1], info_deck[:, 0]).astype(jnp.int32)
    y_deck = jnp.clip(y_deck, 0, max(1, int(num_deck_classes)) - 1)
    return jax.lax.stop_gradient(y_threat), jax.lax.stop_gradient(y_deck)


def belief_loss_fn(
    threat_logits: jnp.ndarray,
    deck_logits: jnp.ndarray,
    y_threat: jnp.ndarray,
    y_deck: jnp.ndarray,
    mask: jnp.ndarray,
    exclude_public_fd_st: bool = True,
    step_weights: jnp.ndarray = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute masked FP32 BCE threat loss + CE deck archetype loss and metrics.

    Optional `step_weights` up-weights high-information steps (early turns with opponent hidden cards,
    toggle-flash windows, 5th-summon Nibiru windows) without distorting probability calibration.
    """
    threat_logits = jnp.asarray(threat_logits, dtype=jnp.float32)
    deck_logits = jnp.asarray(deck_logits, dtype=jnp.float32)
    y_threat = jnp.asarray(y_threat, dtype=jnp.float32)
    mask = jnp.asarray(mask, dtype=jnp.float32)
    m_bool = mask > 0.5
    n_valid = jnp.maximum(jnp.sum(mask), 1.0)
    if step_weights is not None:
        w = jnp.where(m_bool, jnp.maximum(jnp.asarray(step_weights, dtype=jnp.float32), 0.0), 0.0)
        w_denom = jnp.maximum(jnp.sum(w), 1.0)
    else:
        w = mask
        w_denom = n_valid

    # Binary cross entropy with logits (optionally drop public Facedown S/T summary col -1)
    if exclude_public_fd_st and threat_logits.shape[-1] > 1:
        tl = threat_logits[..., :-1]
        yt = y_threat[..., :-1]
    else:
        tl = threat_logits
        yt = y_threat
    bce = (
        jnp.maximum(tl, 0.0)
        - tl * yt
        + jnp.log1p(jnp.exp(-jnp.abs(tl)))
    )
    threat_loss = jnp.sum(w * jnp.mean(bce, axis=-1)) / w_denom

    # Softmax CE for deck archetype
    log_probs = jax.nn.log_softmax(deck_logits, axis=-1)
    one_hot = jax.nn.one_hot(y_deck, deck_logits.shape[-1], dtype=jnp.float32)
    deck_ce = -jnp.sum(one_hot * log_probs, axis=-1)
    deck_loss = jnp.sum(w * deck_ce) / w_denom

    deck_acc = jnp.sum(jnp.where(m_bool, (jnp.argmax(deck_logits, axis=-1) == y_deck).astype(jnp.float32), 0.0)) / n_valid
    total_belief_loss = threat_loss + 0.5 * deck_loss
    return total_belief_loss, threat_loss, deck_loss, deck_acc
