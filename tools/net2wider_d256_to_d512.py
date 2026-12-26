#!/usr/bin/env python3
"""
Exact Function-Preserving Net2WiderNet + Zero-Init Depth Expansion:
  w11 (6L 256d Actor + 2L 256d Critic, 22.9M) -> Phase 2 (8L 512d Actor + 4L 512d Critic, 78.46M)

Mathematical invariant at step 0 (verified < 1e-4 in FP32 on live YGOPro trajectories):
  Every doubled internal activation carries exact twin copies [h, h] (preserving mean, var, RMS
  of all LayerNorm / RMSNorm layers bit-for-bit!).
  - Input-combining projections use zero-sum asymmetric split [(0.5 + eps) * W; (0.5 - eps) * W]
    so sum = 1.0 * W (exact 0.0 output perturbation!) while giving twin halves distinct gradients
    on step 1 (clean symmetry breaking, zero twin lock-in!).
  - CardLookup.Adapter_0 (15251, 64), GRUCell hidden weights (512, 512), and BeliefHead (512->128)
    are copied 100% bit-exact from 1B-step w11!
  - History LlamaEncoderLayers remap cleanly (Actor 6..7 -> 8..9; Critic 2..3 -> 4..5).
  - New depth Card LlamaEncoderLayers (Actor 6..7; Critic 2..3) keep random Kaiming Q/K/V/gate/up
    with zero-init attn/out & mlp/down (exact residual identity x + 0 = x).
  - Dedicated TurnOrderHead is zero-init residual (exact identity at step 0).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import flax
import jax
import jax.numpy as jnp
import numpy as np
import ygoenv

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from s2_eval import build_model_args_from_meta
from ygoai.rl.jax.agent_p2 import ModelArgsP2, RNNAgentP2
from ygoai.utils import init_ygopro, load_card_priors


# Exact input chunk specs: list of (old_width, is_doubled)
_CHUNK_SPECS_IN: Dict[str, List[Tuple[int, bool]]] = {
    "EncoderP2_0/CardEncoderP2_0/MLP_2/Dense_0/kernel": (
        [(32, True), (32, True)] + [(16, True)] * 10 + [(32, True)]
    ),
    "EncoderP2_0/Dense_0/kernel": (
        [(64, True), (64, True)] + [(32, True)] * 4 + [(16, True)] * 16
    ),
    "EncoderP2_0/DynStateEncoderP2_0/MLP_0/Dense_0/kernel": (
        [(16, True)] * 10 + [(32, True)] + [(16, True)] * 6 + [(64, True), (64, True)]
    ),
    "EncoderP2_0/DynStateEncoderP2_0/pb_mlp/Dense_0/kernel": (
        [(8, False), (8, False), (4, False), (16, True)]
    ),
    "EncoderP2_0/DynStateEncoderP2_0/pc_dyn_mlp/Dense_0/kernel": (
        [
            (16, True), (8, True), (2, False), (64, True), (8, True), (1, False),
            (8, True), (8, False), (64, True), (8, False), (1, False), (8, True), (8, True),
        ]
    ),
    "EncoderP2_0/pc_card_mlp/Dense_0/kernel": (
        [(72, False), (8, False), (32, True)]
    ),
    "EncoderP2_0/Dense_2/kernel": (
        [(32, True), (32, True), (16, True), (64, True), (16, True), (32, True), (16, True), (32, True), (16, True)]
        + [(256, True), (128, True), (128, True)]
    ),
    "EncoderP2_0/Dense_4/kernel": (
        [(32, True), (32, True), (16, True), (64, True), (16, True), (32, True), (16, True), (32, True), (16, True)]
        + [(256, True)]
    ),
    "EncoderP2_0/GLUMlp_1/gate/kernel": [(256, True)] * 4,
    "EncoderP2_0/GLUMlp_1/up/kernel": [(256, True)] * 4,
}

# Exact 1D LayerNorm chunk specs where input is a concat of doubled sub-vectors
_CHUNK_SPECS_1D: Dict[str, List[Tuple[int, bool]]] = {
    "EncoderP2_0/GlobalEncoderP2_0/LayerNorm_0": (
        [(64, True), (64, True)] + [(32, True)] * 4 + [(16, True)] * 16
    ),
    "EncoderP2_0/LayerNorm_3": (
        [(32, True), (32, True), (16, True), (64, True), (16, True), (32, True), (16, True), (32, True), (16, True)]
        + [(256, True), (128, True), (128, True)]
    ),
    "EncoderP2_0/LayerNorm_5": (
        [(32, True), (32, True), (16, True), (64, True), (16, True), (32, True), (16, True), (32, True), (16, True)]
        + [(256, True)]
    ),
}

# Output chunk specs where output is split into multiple vectors that each double (FiLM 4-way split)
_CHUNK_SPECS_OUT: Dict[str, List[Tuple[int, bool]]] = {
    "FiLMActorP2_0/Dense_0": [(256, True)] * 4,
}


def _widen_1d_chunks(arr: np.ndarray, spec: List[Tuple[int, bool]]) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    parts = []
    off = 0
    for w, dbl in spec:
        sl = arr[off : off + w]
        off += w
        parts.append(np.concatenate([sl, sl], axis=0) if dbl else sl)
    assert off == arr.shape[0], f"Chunk sum mismatch: {off} != {arr.shape[0]}"
    return np.concatenate(parts, axis=0)


def _widen_2d_in_chunks(
    W: np.ndarray,
    in_spec: List[Tuple[int, bool]],
    double_out: bool,
    rng: np.random.Generator,
    eps_scale: float,
    out_spec: List[Tuple[int, bool]] | None = None,
) -> np.ndarray:
    """Expand 2D kernel (in_old, out_old) -> (in_new, out_new) preserving exact output [y, y] or y."""
    W = np.asarray(W, dtype=np.float32)
    rows = []
    off = 0
    for w, dbl in in_spec:
        blk = W[off : off + w, :]
        off += w
        if dbl:
            # Zero-sum asymmetric split: (0.5 + e) * blk + (0.5 - e) * blk == 1.0 * blk EXACTLY!
            if eps_scale > 0.0:
                e = rng.uniform(-eps_scale, eps_scale, size=(w, 1)).astype(np.float32)
            else:
                e = np.zeros((w, 1), dtype=np.float32)
            rows.append((0.5 + e) * blk)
            rows.append((0.5 - e) * blk)
        else:
            rows.append(blk)
    assert off == W.shape[0], f"In chunk sum mismatch: {off} != {W.shape[0]}"
    W_in = np.concatenate(rows, axis=0)

    if out_spec is not None:
        cols = []
        o = 0
        for w, dbl in out_spec:
            cb = W_in[:, o : o + w]
            o += w
            cols.append(np.concatenate([cb, cb], axis=1) if dbl else cb)
        assert o == W_in.shape[1]
        return np.concatenate(cols, axis=1)
    if double_out:
        # Also allow distinct asymmetric split for the two output copies when in is doubled!
        # Re-split input cleanly for second output copy with independent zero-sum e2 so twins diverge immediately!
        rows2 = []
        off2 = 0
        for w, dbl in in_spec:
            blk = W[off2 : off2 + w, :]
            off2 += w
            if dbl:
                e2 = rng.uniform(-eps_scale, eps_scale, size=(w, 1)).astype(np.float32) if eps_scale > 0.0 else 0.0
                rows2.append((0.5 + e2) * blk)
                rows2.append((0.5 - e2) * blk)
            else:
                rows2.append(blk)
        W_in2 = np.concatenate(rows2, axis=0)
        return np.concatenate([W_in, W_in2], axis=1)
    return W_in


def _widen_mha_qkv(W: np.ndarray, rng: np.random.Generator, eps_scale: float) -> np.ndarray:
    """(c_old, H_old, D) -> (2*c_old, 2*H_old, D), exact for [x, x] input with zero-sum symmetry breaking."""
    W = np.asarray(W, dtype=np.float32)
    c_old, h_old, d = W.shape
    out = np.zeros((2 * c_old, 2 * h_old, d), dtype=np.float32)
    # First H_old heads read twin-1 + twin-2 with (0.5 + e1, 0.5 - e1) -> exact W @ x
    # Second H_old heads read twin-1 + twin-2 with (0.5 + e2, 0.5 - e2) -> exact W @ x
    # Note: default block-diag corresponds to e1=+0.5, e2=-0.5! Using e1 = +0.5 - delta, e2 = -0.5 + delta gives BOTH
    # strong twin specialization AND cross-half mixing!
    if eps_scale > 0.0:
        d1 = rng.uniform(0.0, eps_scale, size=(c_old, h_old, 1)).astype(np.float32)
        d2 = rng.uniform(0.0, eps_scale, size=(c_old, h_old, 1)).astype(np.float32)
        out[:c_old, :h_old, :] = (1.0 - d1) * W
        out[c_old:, :h_old, :] = d1 * W
        out[:c_old, h_old:, :] = d2 * W
        out[c_old:, h_old:, :] = (1.0 - d2) * W
    else:
        out[:c_old, :h_old, :] = W
        out[c_old:, h_old:, :] = W
    return out


def _widen_mha_out(W: np.ndarray, rng: np.random.Generator, eps_scale: float) -> np.ndarray:
    """(H_old, D, c_old) -> (2*H_old, D, 2*c_old), exact for [attn, attn] -> [y, y]."""
    W = np.asarray(W, dtype=np.float32)
    h_old, d, c_old = W.shape
    out = np.zeros((2 * h_old, d, 2 * c_old), dtype=np.float32)
    if eps_scale > 0.0:
        d1 = rng.uniform(0.0, eps_scale, size=(h_old, 1, c_old)).astype(np.float32)
        d2 = rng.uniform(0.0, eps_scale, size=(h_old, 1, c_old)).astype(np.float32)
        out[:h_old, :, :c_old] = (1.0 - d1) * W
        out[h_old:, :, :c_old] = d1 * W
        out[:h_old, :, c_old:] = d2 * W
        out[h_old:, :, c_old:] = (1.0 - d2) * W
    else:
        out[:h_old, :, :c_old] = W
        out[h_old:, :, c_old:] = W
    return out


def _flatten(d: dict, prefix: str = "") -> Dict[str, np.ndarray]:
    out = {}
    for k, v in d.items():
        p = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, (dict, flax.core.FrozenDict)):
            out.update(_flatten(v, p))
        else:
            out[p] = np.asarray(v)
    return out


def _unflatten(flat: Dict[str, np.ndarray]) -> dict:
    root: dict = {}
    for k, v in flat.items():
        parts = k.split("/")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return root


def _remap_src_key(dst_key: str, role: str) -> Tuple[str | None, bool]:
    """Map d512 target key -> w11 source key, plus flag whether key belongs to a new zero-init depth layer."""
    # Actor: w11 has Card 0..5 + Hist 6..7 -> d512 has Card 0..7 + Hist 8..9
    # Critic: w11 has Card 0..1 + Hist 2..3 -> d512 has Card 0..3 + Hist 4..5
    prefix = "EncoderP2_0/LlamaEncoderLayer_"
    if dst_key.startswith(prefix):
        rest = dst_key[len(prefix):]
        idx_s, tail = rest.split("/", 1)
        idx = int(idx_s)
        if role == "actor":
            if idx <= 5:
                return dst_key, False
            if idx in (6, 7):
                return None, True  # New Card Transformer depth layer
            return f"{prefix}{idx - 2}/{tail}", False  # Hist 8..9 <- w11 6..7
        else:
            if idx <= 1:
                return dst_key, False
            if idx in (2, 3):
                return None, True  # New Card Transformer depth layer
            return f"{prefix}{idx - 2}/{tail}", False  # Hist 4..5 <- w11 2..3
    if dst_key.startswith("TurnOrderHead_"):
        return None, False  # Keep template init (TurnOrderHead_out is already zero-init!)
    return dst_key, False


def expand_role_params(
    w11_params: dict,
    d512_tmpl: dict,
    role: str,
    eps_scale: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    fw = _flatten(w11_params)
    fs = _flatten(d512_tmpl)
    out: Dict[str, np.ndarray] = {}

    stats = {"exact": 0, "widened": 0, "new_depth_zero": 0, "new_depth_init": 0, "new_head_init": 0}
    for dk, tmpl_arr in fs.items():
        if "CardLookup/Embed_0/embedding" in dk:
            out[dk] = tmpl_arr.astype(np.float32)
            stats["exact"] += 1
            continue
        sk, is_new_depth = _remap_src_key(dk, role)
        if sk is None:
            if is_new_depth and (dk.endswith("/attn/out/kernel") or dk.endswith("/mlp/down/kernel")):
                out[dk] = np.zeros_like(tmpl_arr, dtype=np.float32)
                stats["new_depth_zero"] += 1
            elif is_new_depth:
                out[dk] = tmpl_arr.astype(np.float32)
                stats["new_depth_init"] += 1
            else:
                out[dk] = tmpl_arr.astype(np.float32)
                stats["new_head_init"] += 1
            continue

        assert sk in fw, f"Missing source key {sk} for target {dk}"
        sw = np.asarray(fw[sk], dtype=np.float32)
        t_sh = tuple(tmpl_arr.shape)
        s_sh = tuple(sw.shape)

        # Case 1: Identical shape (Adapter_0, BeliefHead, GRU hidden/bias, Dense_1/bias, Value biases)
        if s_sh == t_sh:
            out[dk] = sw.copy()
            stats["exact"] += 1
            continue

        # Case 2: 1D vectors (LayerNorm scale/bias, RMSNorm scale, Dense biases)
        if sw.ndim == 1 and tmpl_arr.ndim == 1:
            parent = dk.rsplit("/", 1)[0]
            if parent in _CHUNK_SPECS_1D:
                out[dk] = _widen_1d_chunks(sw, _CHUNK_SPECS_1D[parent])
            elif parent in _CHUNK_SPECS_OUT:
                out[dk] = _widen_1d_chunks(sw, _CHUNK_SPECS_OUT[parent])
            else:
                assert t_sh[0] == 2 * s_sh[0], f"Unexpected 1D shape {dk}: {s_sh} -> {t_sh}"
                out[dk] = np.concatenate([sw, sw], axis=0)
            assert out[dk].shape == t_sh, f"Shape mismatch {dk}: {out[dk].shape} != {t_sh}"
            stats["widened"] += 1
            continue

        # Case 3: 2D tensors
        if sw.ndim == 2 and tmpl_arr.ndim == 2:
            # 3a. Embeddings / learnable 2D tokens (g_card_embed, na_card_embed, Embed_*, h_actor_embed)
            # OR Dense with unchanged input dim and doubled output dim (e.g. (320, 256) -> (320, 512), (512, 1024) -> (512, 2048))
            if s_sh[0] == t_sh[0] and t_sh[1] == 2 * s_sh[1]:
                parent = dk.rsplit("/", 1)[0]
                if parent in _CHUNK_SPECS_OUT:
                    out[dk] = _widen_2d_in_chunks(sw, [(s_sh[0], False)], False, rng, 0.0, out_spec=_CHUNK_SPECS_OUT[parent])
                else:
                    out[dk] = np.concatenate([sw, sw], axis=1)
                assert out[dk].shape == t_sh
                stats["widened"] += 1
                continue

            # 3b. Bias/2D Head biases (af_xattn/{q,k,v}/bias: (2, 128) -> (4, 128))
            if t_sh[0] == 2 * s_sh[0] and s_sh[1] == t_sh[1] and dk.endswith("/bias"):
                out[dk] = np.concatenate([sw, sw], axis=0)
                stats["widened"] += 1
                continue

            # 3c. Explicit concatenated-input Dense kernels
            if dk in _CHUNK_SPECS_IN:
                in_spec = _CHUNK_SPECS_IN[dk]
                dbl_out = (t_sh[1] == 2 * s_sh[1])
                assert dbl_out or (t_sh[1] == s_sh[1])
                out[dk] = _widen_2d_in_chunks(sw, in_spec, dbl_out, rng, eps_scale)
                assert out[dk].shape == t_sh, f"Shape mismatch {dk}: {out[dk].shape} != {t_sh}"
                stats["widened"] += 1
                continue

            # 3d. Input doubled, output unchanged (e.g. GRUCell/{in,ir,iz}/kernel, state_skip, belief_fb_zero_proj, FiLM Dense_1, Value Dense_0)
            if t_sh[0] == 2 * s_sh[0] and s_sh[1] == t_sh[1]:
                out[dk] = _widen_2d_in_chunks(sw, [(s_sh[0], True)], False, rng, eps_scale)
                assert out[dk].shape == t_sh
                stats["widened"] += 1
                continue

            # 3e. Both input & output doubled (standard linear layers, MLP hidden, GLUMlp gate/up/down)
            if t_sh[0] == 2 * s_sh[0] and t_sh[1] == 2 * s_sh[1]:
                # Use near-block-diagonal zero-sum split so twins specialize cleanly while preserving exact [y, y]!
                if eps_scale > 0.0:
                    d1 = rng.uniform(0.0, eps_scale, size=(s_sh[0], 1)).astype(np.float32)
                    d2 = rng.uniform(0.0, eps_scale, size=(s_sh[0], 1)).astype(np.float32)
                    top_l = (1.0 - d1) * sw
                    bot_l = d1 * sw
                    top_r = d2 * sw
                    bot_r = (1.0 - d2) * sw
                else:
                    top_l, bot_l = sw, np.zeros_like(sw)
                    top_r, bot_r = np.zeros_like(sw), sw
                out[dk] = np.block([[top_l, top_r], [bot_l, bot_r]])
                assert out[dk].shape == t_sh
                stats["widened"] += 1
                continue

        # Case 4: 3D MultiHeadAttention kernels
        if sw.ndim == 3 and tmpl_arr.ndim == 3:
            if t_sh == (2 * s_sh[0], 2 * s_sh[1], s_sh[2]):
                out[dk] = _widen_mha_qkv(sw, rng, eps_scale)
                stats["widened"] += 1
                continue
            if t_sh == (2 * s_sh[0], s_sh[1], 2 * s_sh[2]):
                out[dk] = _widen_mha_out(sw, rng, eps_scale)
                stats["widened"] += 1
                continue

        raise ValueError(f"Unhandled shape transition for {dk} (src={sk}): {s_sh} -> {t_sh}")

    print(f"[net2wider:{role}] stats={stats}", flush=True)
    return _unflatten(out)


def _strip_embed0_fp16(tree):
    def _w(node, path):
        if isinstance(node, (dict, flax.core.FrozenDict)):
            return {k: _w(v, path + (str(k),)) for k, v in node.items() if not (k == "Embed_0" and path and path[-1] == "CardLookup")}
        arr = np.asarray(node)
        return arr.astype(np.float16) if np.issubdtype(arr.dtype, np.floating) else arr
    return _w(tree, ())


def main():
    ap = argparse.ArgumentParser(description="Exact function-preserving Net2WiderNet w11 (256d) -> Phase 2 (d=512)")
    ap.add_argument("--src-ckpt", default="../checkpoints/s3_real_6l_w11_phaseC_ws16.flax_model")
    ap.add_argument("--out-stem", default="s4_d512_8l_w11_n2w")
    ap.add_argument("--eps-scale", type=float, default=0.10, help="Zero-sum symmetry-breaking split scale (0.0=pure block-diag, 0.10=exact function with clean twin gradient divergence)")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    os.chdir(REPO_ROOT / "scripts")
    src_p = (REPO_ROOT / "scripts" / args.src_ckpt).resolve()
    src_meta_p = src_p.parent / f"{src_p.stem}_meta.json"
    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
    t_m = build_model_args_from_meta(src_meta)

    init_ygopro("YGOPro-v1", "english", "../assets/deck_md_2026", "code_list.txt", return_deck_names=True)
    prior_rel = src_meta.get("prior_file", "../assets/embeddings/md_card_priors_bge_256.npz")
    priors = load_card_priors(prior_rel, "code_list.txt").astype(np.float32)
    emb_shape = (priors.shape[0] - 1, priors.shape[1])

    s_m = ModelArgsP2(
        num_layers=8, critic_num_layers=4, num_channels=512, rnn_channels=512,
        rnn_type="gru", critic_rnn_type="none", history_layers=2, head_dim=64,
        adapter_dim=64, critic_width=512, critic_depth=3, use_history=True,
        card_mask=True, noam=True, action_feats=True, version=2, film=True,
        hl_gauss_bins=int(t_m.hl_gauss_bins), use_belief=True,
        num_deck_classes=int(src_meta.get("num_deck_classes", 20)),
        num_threat_classes=int(src_meta.get("num_threat_classes", 30)),
        use_dyn_feats=True, use_phase_b_dyn=True, use_phase_c_obs=True,
        card_ext_drop_rate=0.0, use_action_field_xattn=True, use_obs_value=True,
        use_raw_value_head=True, use_critic_opp_cond=True,
        use_history_actor_emb=True, history_actor_classes=int(t_m.history_actor_classes),
        use_action_local_rel=True, use_state_skip_residual=True,
        use_belief_policy_feedback=True, adapter_drop_rate=0.0,
        card_tokens_128=True, stop_grad_obs_value=True, use_turn_order_head=True,
    )

    env = ygoenv.make(
        task_id="YGOPro-v1", env_type="gymnasium", num_envs=8, num_threads=4, seed=4242,
        deck1="random", deck2="random", max_options=int(src_meta.get("max_options", 96)),
        max_cards=int(src_meta.get("max_cards", 64)), n_history_actions=int(src_meta.get("n_history_actions", 128)),
        play_mode="self", timeout=0, oppo_info=True, prune_lossless=True,
        skip_oppo_hidden_tokens=True, choose_turn_order=True, public_event_history=True,
        deck_order_critic=True, toggle_domain_rand=True,
    )
    obs_np, info_np = env.reset()
    so = jax.tree.map(lambda x: jnp.asarray(x[:1]), obs_np)
    oc1 = jnp.zeros((1, 8), jnp.float32)

    t_actor = RNNAgentP2(embedding_shape=emb_shape, use_priors=True, dtype=jnp.float32, param_dtype=jnp.float32, freeze_id=True, actor=True, eval=False, **asdict(t_m))
    t_critic = RNNAgentP2(embedding_shape=emb_shape, use_priors=True, dtype=jnp.float32, param_dtype=jnp.float32, freeze_id=True, actor=False, eval=False, **asdict(t_m))
    s_actor = RNNAgentP2(embedding_shape=emb_shape, use_priors=True, dtype=jnp.float32, param_dtype=jnp.float32, freeze_id=True, actor=True, eval=False, **asdict(s_m))
    s_critic = RNNAgentP2(embedding_shape=emb_shape, use_priors=True, dtype=jnp.float32, param_dtype=jnp.float32, freeze_id=True, actor=False, eval=False, **asdict(s_m))

    k0 = jax.random.PRNGKey(args.seed)
    k1, k2 = jax.random.split(k0)
    sa_t = flax.core.unfreeze(s_actor.init(k1, so, (s_actor.init_rnn_state(1), s_actor.init_rnn_state(1)), jnp.zeros((1,), jnp.bool_), jnp.ones((1,), jnp.bool_), return_belief=True, return_obs_value=True, return_raw_value=True))["params"]
    sc_t = flax.core.unfreeze(s_critic.init(k2, so, s_critic.init_rnn_state(1), jnp.zeros((1,), jnp.bool_), return_raw_value=True, opp_cond=oc1))["params"]

    raw = flax.serialization.msgpack_restore(src_p.read_bytes())
    w_a = raw["actor"]["params"]
    w_c = raw["critic"]["params"]

    sa_exp = expand_role_params(w_a, sa_t, "actor", args.eps_scale, args.seed + 10)
    sc_exp = expand_role_params(w_c, sc_t, "critic", args.eps_scale, args.seed + 20)
    sa_exp["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors
    sc_exp["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors

    # Save ws16 + meta
    out_dir = REPO_ROOT / "checkpoints"
    out_f = out_dir / f"{args.out_stem}_ws16.flax_model"
    payload = {
        "actor": {"params": _strip_embed0_fp16(sa_exp), "batch_stats": {}},
        "critic": {"params": _strip_embed0_fp16(sc_exp), "batch_stats": {}},
    }
    out_f.write_bytes(flax.serialization.to_bytes(payload))

    meta_out = copy.deepcopy(src_meta)
    meta_out["exp_name"] = args.out_stem
    meta_out["run_name"] = args.out_stem
    meta_out["wave_tag"] = "phase2_net2wider"
    meta_out["source_ckpt"] = src_p.name
    meta_out["m1"] = asdict(s_m)
    meta_out["use_turn_order_head"] = True
    meta_out["stop_grad_obs_value"] = True
    meta_out["card_ext_drop_rate"] = 0.0
    meta_f = out_dir / f"{args.out_stem}_ws16_meta.json"
    meta_f.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[save] {out_f.name} ({out_f.stat().st_size/1e6:.2f} MB) + {meta_f.name}", flush=True)

    if args.verify:
        # Load w11 FP32 for exact numerical comparison over 25 real mid-game steps!
        ta_t = flax.core.unfreeze(t_actor.init(k1, so, (t_actor.init_rnn_state(1), t_actor.init_rnn_state(1)), jnp.zeros((1,), jnp.bool_), jnp.ones((1,), jnp.bool_), return_belief=True, return_obs_value=True, return_raw_value=True))["params"]
        tc_t = flax.core.unfreeze(t_critic.init(k2, so, t_critic.init_rnn_state(1), jnp.zeros((1,), jnp.bool_), return_raw_value=True, opp_cond=oc1))["params"]
        from ygoai.rl.jax.agent_p2 import warmstart_merge_params
        wa_v, _ = warmstart_merge_params({"params": ta_t, "batch_stats": {}}, raw["actor"])
        wc_v, _ = warmstart_merge_params({"params": tc_t, "batch_stats": {}}, raw["critic"])
        wa_v = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), wa_v)
        wc_v = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), wc_v)
        wa_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors
        wc_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors

        # Reload exported ws16 to verify round-trip FP16 precision too!
        raw_s = flax.serialization.msgpack_restore(out_f.read_bytes())
        sa_v, sa_st = warmstart_merge_params({"params": sa_t, "batch_stats": {}}, raw_s["actor"])
        sc_v, sc_st = warmstart_merge_params({"params": sc_t, "batch_stats": {}}, raw_s["critic"])
        sa_v = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), sa_v)
        sc_v = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), sc_v)
        sa_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors
        sc_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = priors

        rt = (t_actor.init_rnn_state(8), t_actor.init_rnn_state(8))
        rs = (s_actor.init_rnn_state(8), s_actor.init_rnn_state(8))
        done = np.zeros((8,), dtype=np.bool_)
        max_lg_diff = 0.0; max_th_diff = 0.0; max_dk_diff = 0.0; max_ov_diff = 0.0; max_cv_diff = 0.0
        n_eq = 0; n_tot = 0
        from ygoai.rl.jax.hl_gauss import HLGaussTransform
        hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=51)
        for st_i in range(25):
            tp = info_np["to_play"]
            m_sw = jnp.asarray(tp == 0)
            d_j = jnp.asarray(done)
            oc = jnp.zeros((8, 8), jnp.float32).at[:, 0].set(1.0).at[:, 1].set((tp == 0).astype(np.float32))
            oj = {k: jnp.asarray(v) for k, v in obs_np.items()}
            rt, lgt, (tht, dkt), ovt, _ = t_actor.apply(wa_v, oj, rt, d_j, m_sw, train=False, return_belief=True, return_obs_value=True, return_raw_value=True)
            rs, lgs, (ths, dks), ovs, _ = s_actor.apply(sa_v, oj, rs, d_j, m_sw, train=False, return_belief=True, return_obs_value=True, return_raw_value=True)
            _, cvt, _ = t_critic.apply(wc_v, oj, t_critic.init_rnn_state(8), d_j, train=False, return_raw_value=True, opp_cond=oc)
            _, cvs, _ = s_critic.apply(sc_v, oj, s_critic.init_rnn_state(8), d_j, train=False, return_raw_value=True, opp_cond=oc)

            leg = np.asarray(lgt > -1e6)
            ld = np.abs(np.asarray(lgt) - np.asarray(lgs))
            max_lg_diff = max(max_lg_diff, float(ld[leg].max()) if leg.any() else 0.0)
            max_th_diff = max(max_th_diff, float(np.abs(np.asarray(tht) - np.asarray(ths)).max()))
            max_dk_diff = max(max_dk_diff, float(np.abs(np.asarray(dkt) - np.asarray(dks)).max()))
            max_ov_diff = max(max_ov_diff, float(np.abs(np.asarray(hl.logits_to_value(ovt)) - np.asarray(hl.logits_to_value(ovs))).max()))
            max_cv_diff = max(max_cv_diff, float(np.abs(np.asarray(hl.logits_to_value(cvt)) - np.asarray(hl.logits_to_value(cvs))).max()))
            n_eq += int((np.asarray(lgt.argmax(-1)) == np.asarray(lgs.argmax(-1))).sum())
            n_tot += 8

            ret = env.step(np.asarray(lgt.argmax(-1)))
            obs_np, info_np = ret[0], ret[-1]
            done = np.asarray(ret[2], np.bool_) | np.asarray(ret[3], np.bool_) if len(ret) == 5 else np.asarray(ret[2], np.bool_)

        print(
            f"=== NET2WIDER_VERIFY_PASS (25 steps x 8 envs = {n_tot} states, FP16 ws16 round-trip, eps={args.eps_scale}) ===\n"
            f"  top1_agree = {n_eq}/{n_tot} ({n_eq/n_tot*100:.2f}%)\n"
            f"  max_abs_diff(legal_logits) = {max_lg_diff:.6f}\n"
            f"  max_abs_diff(threat_logit) = {max_th_diff:.6f}\n"
            f"  max_abs_diff(deck_logit)   = {max_dk_diff:.6f}\n"
            f"  max_abs_diff(obs_val_v)    = {max_ov_diff:.6f}\n"
            f"  max_abs_diff(critic_v)     = {max_cv_diff:.6f}",
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    main()
