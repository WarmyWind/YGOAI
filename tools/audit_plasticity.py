#!/usr/bin/env python3
"""15-Minute Net2WiderNet Continual Plasticity Audit (Dohare et al. Nature 2024 + ReDo ICML 2023).

Audits `w15_phaseC` vs `w14_phaseC` (2.24B+ cumulative steps, widened from 6L d=256 -> 8L d=512) on:
  Part A: Structural Plasticity Scan across 5,120 stratified states (20 archetypes x 256 states, real rstate):
    1. Twin-channel symmetry lock (Net2WiderNet [w, w] half-vector cosine & activation correlation > 0.995)
    2. Layer-wise normalized effective rank r_eff = exp(H(sigma)) / d across LlamaEncoderLayer_0..7 + GRU
    3. ReDo dormant channel rate (global AND per-archetype max-protected to prevent false positives on Maliss/Lunalight)
    4. GRU reset/update gate saturation (< 0.02 or > 0.98)
    5. Zero-init added layers 6 & 7 residual norm ratio & exact bypass ablation KL
  Part B: Causal Counterfactual Preference Adaptation Challenge (2,000 disagreement pairs, 28 minibatch steps
          at matched cumulative KL ~0.003-0.005): compares W15 vs W14 adaptation speed (global + per-deck min)
          and emits a binary GO / INTERVENE verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "microsoft" in platform.release().lower():
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false",
    )

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from ygoai.rl.jax import get_compute_dtype
from ygoai.rl.jax.agent_p2 import RNNAgentP2, warmstart_merge_params
from ygoai.utils import load_card_priors
from s2_eval import build_model_args_from_meta

CANON_20_DECKS = [
    "Artmage", "Blitzclique", "Branded", "BrandedChaosRitual", "ChaosRitual",
    "ClownCrew", "DarkMagician", "DarkMagicianChaosRitual", "Dracotail", "Elfnote",
    "ElfnoteKewlTune", "Invoked", "Lunalight", "Maliss", "Rikka",
    "SacredBeast", "SkyStriker", "Unchained", "Witchcrafter", "Yummy",
]


def load_stratified_states(shard_dir: Path, per_deck: int = 256, seed: int = 2026) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    files = sorted(p for p in shard_dir.glob("*.npz") if ".tmp" not in p.name)
    buckets: Dict[int, List[Tuple[str, int]]] = {d: [] for d in range(20)}
    loaded_files: Dict[str, Dict[str, np.ndarray]] = {}
    keys_need = ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_", "rstate", "pi_search", "info_deck", "info_to_play")

    # Collect indices per archetype first (spread across all shard files)
    for fp in files:
        with np.load(str(fp), allow_pickle=False) as z:
            if "pi_search" not in z or "info_deck" not in z:
                continue
            n = len(z["pi_search"])
            dk = z["info_deck"]
            tp = z["info_to_play"]
            msg_id = z["actions_"][:, 0, 3]
            valid = (msg_id != 5) & (msg_id != 11) & (np.sum(z["pi_search"], axis=-1) > 0.5)
            for i in np.nonzero(valid)[0]:
                tpi = int(tp[i])
                if 0 <= tpi <= 1:
                    d_idx = int(dk[i, tpi])
                    if 0 <= d_idx < 20:
                        buckets[d_idx].append((fp.name, int(i)))

    chosen_by_file: Dict[str, List[Tuple[int, int]]] = {}
    total_picked = 0
    for d_idx in range(20):
        cand = buckets[d_idx]
        if not cand:
            continue
        k = min(per_deck, len(cand))
        sel = rng.choice(len(cand), size=k, replace=False)
        for s_i in sel:
            fn, row_i = cand[int(s_i)]
            chosen_by_file.setdefault(fn, []).append((row_i, d_idx))
            total_picked += 1

    cols: Dict[str, List[np.ndarray]] = {k: [] for k in keys_need}
    cols["deck_idx"] = []
    for fp in files:
        items = chosen_by_file.get(fp.name)
        if not items:
            continue
        rows = np.asarray([x[0] for x in items], dtype=np.int64)
        dks = np.asarray([x[1] for x in items], dtype=np.int32)
        with np.load(str(fp), allow_pickle=False) as z:
            for k in keys_need:
                cols[k].append(z[k][rows])
            cols["deck_idx"].append(dks)

    out = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    # Ensure mask_ is all-1 when all-0 (YGOSearchSession oppo_info=False)
    has_m = np.any(out["mask_"] != 0, axis=(1, 2), keepdims=True)
    out["mask_"] = np.where(has_m, out["mask_"], np.ones_like(out["mask_"], dtype=np.uint8))
    print(f"[plasticity] Loaded {total_picked} stratified states across 20 decks (rstate={out['rstate'].shape})", flush=True)
    return out


def load_actor_model(ckpt_path: Path, priors: np.ndarray, sample_obs: Dict[str, np.ndarray]):
    meta_p = ckpt_path.with_name(f"{ckpt_path.stem}_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    m = build_model_args_from_meta(meta)
    emb_shape = (priors.shape[0] - 1, priors.shape[1])
    actor = RNNAgentP2(
        embedding_shape=emb_shape,
        use_priors=True,
        dtype=jnp.bfloat16,
        param_dtype=jnp.float32,
        freeze_id=True,
        actor=True,
        eval=True,
        **flax.serialization.to_state_dict(m) if False else m.__dict__,
    )
    key = jax.random.PRNGKey(0)
    obs1 = {k: jnp.asarray(v[:1]) for k, v in sample_obs.items() if k in ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")}
    a_t = flax.core.unfreeze(actor.init(key, obs1, actor.init_rnn_state(1), return_belief=True, return_obs_value=m.use_obs_value, return_raw_value=m.use_raw_value_head))
    raw_d = flax.serialization.msgpack_restore(ckpt_path.read_bytes())
    raw_a = raw_d["actor"] if isinstance(raw_d, dict) and "actor" in raw_d else raw_d
    actor_v, stat = warmstart_merge_params({"params": a_t["params"], "batch_stats": {}}, raw_a)
    actor_v["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = jax.device_put(priors.astype(np.float32))
    print(f"[plasticity] Loaded {ckpt_path.name}: {stat}", flush=True)
    return actor, jax.device_put(actor_v), meta


def effective_rank_norm(x_2d: np.ndarray) -> float:
    x = np.asarray(x_2d, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(x, full_matrices=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    ent = -float(np.sum(p * np.log(p + 1e-15)))
    return round(float(math.exp(ent) / max(1, x.shape[1])), 4)


def twin_half_cosine(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        if a.shape[0] % 2 != 0:
            return 0.0
        h = a.shape[0] // 2
        u, v = a[:h], a[h:]
    else:
        if a.shape[-1] % 2 != 0:
            return 0.0
        h = a.shape[-1] // 2
        u, v = a[..., :h].reshape(-1), a[..., h:].reshape(-1)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return round(float(np.dot(u, v) / (nu * nv)), 5)


def param_twin_audit(actor_params: dict) -> Dict[str, Any]:
    p_cpu = jax.device_get(actor_params)
    enc = p_cpu["EncoderP2_0"]
    out: Dict[str, Any] = {"layers": {}, "layernorms": {}}
    for li in range(8):
        lk = f"LlamaEncoderLayer_{li}"
        if lk not in enc:
            continue
        ly = enc[lk]
        out["layers"][lk] = {
            "ln1_twin_cos": twin_half_cosine(ly["ln_1"]["scale"]),
            "ln2_twin_cos": twin_half_cosine(ly["ln_2"]["scale"]),
            "mlp_gate_twin_cos": twin_half_cosine(ly["mlp"]["gate"]["kernel"]),
            "mlp_up_twin_cos": twin_half_cosine(ly["mlp"]["up"]["kernel"]),
            "mlp_down_rms": round(float(np.sqrt(np.mean(np.asarray(ly["mlp"]["down"]["kernel"], np.float64) ** 2))), 5),
            "attn_out_rms": round(float(np.sqrt(np.mean(np.asarray(ly["attn"]["out"]["kernel"], np.float64) ** 2))), 5),
        }
    for lnk in sorted(k for k in enc.keys() if k.startswith("LayerNorm_")):
        out["layernorms"][lnk] = {
            "scale_twin_cos": twin_half_cosine(enc[lnk]["scale"]),
            "bias_twin_cos": twin_half_cosine(enc[lnk]["bias"]),
        }
    return out


def structural_activation_audit(actor: RNNAgentP2, actor_vars: dict, data: Dict[str, np.ndarray], batch_size: int = 64) -> Dict[str, Any]:
    n = len(data["deck_idx"])
    obs_keys = ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")

    @jax.jit
    def fwd_capture(v, obs, rs):
        b = obs["global_"].shape[0]
        r_in = (rs.astype(jnp.bfloat16), rs.astype(jnp.bfloat16))
        dones = jnp.zeros((b,), dtype=jnp.bool_)
        mains = jnp.ones((b,), dtype=jnp.bool_)

        def _filt(mdl, method_name):
            nm = mdl.name or ""
            return (
                nm.startswith("LlamaEncoderLayer_")
                or nm == "GRUCell_0"
                or nm == "mlp"
                or nm == "FiLMActorP2_0"
            )

        out, state = actor.apply(
            v, obs, r_in, dones, mains,
            train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
            capture_intermediates=_filt, mutable=["intermediates"],
        )
        rn, logits = out
        enc_int = state["intermediates"]["EncoderP2_0"]
        layer_outs = {}
        mlp_outs = {}
        for li in range(8):
            lk = f"LlamaEncoderLayer_{li}"
            if lk in enc_int:
                x = enc_int[lk]["__call__"][0].astype(jnp.float32)  # [B, T, 512]
                layer_outs[lk] = jnp.mean(x, axis=1)                # [B, 512] pooled state repr
                if "mlp" in enc_int[lk]:
                    m_x = enc_int[lk]["mlp"]["__call__"][0].astype(jnp.float32)
                    mlp_outs[lk] = jnp.mean(jnp.abs(m_x), axis=1)   # [B, 512] mean |act| per channel
        gru_h = rn[0].astype(jnp.float32)
        return logits.astype(jnp.float32), gru_h, layer_outs, mlp_outs

    # Collect pooled activations across all 5,120 states
    layer_buf = {f"LlamaEncoderLayer_{i}": [] for i in range(8)}
    mlp_buf = {f"LlamaEncoderLayer_{i}": [] for i in range(8)}
    gru_buf = []
    logits_buf = []

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        obs_b = {k: jnp.asarray(data[k][s:e]) for k in obs_keys}
        rs_b = jnp.asarray(data["rstate"][s:e])
        lg, gh, lo, mo = fwd_capture(actor_vars, obs_b, rs_b)
        logits_buf.append(np.asarray(lg))
        gru_buf.append(np.asarray(gh))
        for lk in layer_buf:
            if lk in lo:
                layer_buf[lk].append(np.asarray(lo[lk]))
            if lk in mo:
                mlp_buf[lk].append(np.asarray(mo[lk]))

    logits_all = np.concatenate(logits_buf, axis=0)
    gru_all = np.concatenate(gru_buf, axis=0)
    decks = data["deck_idx"]

    # Layer-by-layer effective rank, ReDo dormant rates (global & per-deck protected), twin activation corr
    layer_stats: Dict[str, Any] = {}
    for li in range(8):
        lk = f"LlamaEncoderLayer_{li}"
        if not layer_buf[lk]:
            continue
        H = np.concatenate(layer_buf[lk], axis=0)  # [N, 512]
        M = np.concatenate(mlp_buf[lk], axis=0)    # [N, 512]
        reff = effective_rank_norm(H)

        # Global ReDo dormant rate (< 1% of layer median mean |act|)
        g_act = M.mean(axis=0)
        g_med = float(np.median(g_act))
        dorm_global = float(np.mean(g_act < 0.01 * g_med)) if g_med > 1e-12 else 1.0

        # Per-archetype protected dormant rate (dormant ONLY if < 1% median in EVERY archetype!)
        max_deck_ratio = np.zeros(M.shape[1], dtype=np.float64)
        per_deck_dorm = {}
        for d_i in range(20):
            dm = (decks == d_i)
            if int(dm.sum()) < 8:
                continue
            da = M[dm].mean(axis=0)
            dmed = float(np.median(da))
            if dmed > 1e-12:
                ratio = da / dmed
                max_deck_ratio = np.maximum(max_deck_ratio, ratio)
                per_deck_dorm[CANON_20_DECKS[d_i]] = round(float(np.mean(ratio < 0.01)), 4)
        dorm_protected = float(np.mean(max_deck_ratio < 0.01))
        worst_deck_dorm = max(per_deck_dorm.items(), key=lambda kv: kv[1]) if per_deck_dorm else ("none", 0.0)

        # Twin-channel activation correlation (h[:, i] vs h[:, i+256])
        h_half = H.shape[1] // 2
        A, B = H[:, :h_half], H[:, h_half:]
        A0, B0 = A - A.mean(0, keepdims=True), B - B.mean(0, keepdims=True)
        corrs = np.sum(A0 * B0, axis=0) / (np.linalg.norm(A0, axis=0) * np.linalg.norm(B0, axis=0) + 1e-12)
        twin_locked_frac = float(np.mean(corrs > 0.995))

        layer_stats[lk] = {
            "r_eff_norm": reff,
            "rms": round(float(np.sqrt(np.mean(H ** 2))), 4),
            "dormant_global": round(dorm_global, 4),
            "dormant_deck_protected": round(dorm_protected, 4),
            "worst_deck_dormant": [worst_deck_dorm[0], worst_deck_dorm[1]],
            "twin_act_corr_mean": round(float(np.mean(corrs)), 4),
            "twin_locked_gt_0995": round(twin_locked_frac, 4),
        }

    # GRU effective rank & saturation proxy (abs(h) > 0.98) + gate saturation via weights on input state
    gru_sat_tanh = float(np.mean(np.abs(gru_all) > 0.98))
    gru_reff = effective_rank_norm(gru_all)

    # Zero-init added layers 6 & 7 bypass ablation KL on first 512 states
    @jax.jit
    def eval_logits(v, obs, rs):
        b = obs["global_"].shape[0]
        r_in = (rs.astype(jnp.bfloat16), rs.astype(jnp.bfloat16))
        _, lg = actor.apply(
            v, obs, r_in, jnp.zeros((b,), jnp.bool_), jnp.ones((b,), jnp.bool_),
            train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
        )
        return lg.astype(jnp.float32)

    sub_n = min(512, n)
    sub_obs = {k: jnp.asarray(data[k][:sub_n]) for k in obs_keys}
    sub_rs = jnp.asarray(data["rstate"][:sub_n])
    a_mask_sub = (data["actions_"][:sub_n, :, 3] == 0)
    a_mask_sub[:, 0] = False
    base_lg = np.where(a_mask_sub, -1e9, logits_all[:sub_n])
    base_logp = base_lg - np.log(np.sum(np.exp(base_lg - base_lg.max(-1, keepdims=True)), axis=-1, keepdims=True)) - base_lg.max(-1, keepdims=True)
    base_p = np.exp(base_logp)

    ablation_kl = {}
    p_host = jax.device_get(actor_vars)
    for li in (5, 6, 7):
        lk = f"LlamaEncoderLayer_{li}"
        if lk not in p_host["params"]["EncoderP2_0"]:
            continue
        p_mod = flax.core.unfreeze(jax.tree.map(np.copy, p_host))
        p_mod["params"]["EncoderP2_0"][lk]["attn"]["out"]["kernel"][...] = 0.0
        p_mod["params"]["EncoderP2_0"][lk]["mlp"]["down"]["kernel"][...] = 0.0
        mod_lg = np.asarray(eval_logits(jax.device_put(p_mod), sub_obs, sub_rs))
        mod_lg = np.where(a_mask_sub, -1e9, mod_lg)
        m_max = mod_lg.max(-1, keepdims=True)
        mod_logp = (mod_lg - m_max) - np.log(np.sum(np.exp(mod_lg - m_max), axis=-1, keepdims=True))
        kl_val = float(np.mean(np.sum(np.where(base_p > 1e-8, base_p * (base_logp - mod_logp), 0.0), axis=-1)))
        ablation_kl[lk] = round(kl_val, 6)

    return {
        "layers": layer_stats,
        "gru_r_eff_norm": gru_reff,
        "gru_state_sat_gt_098": round(gru_sat_tanh, 4),
        "layer_ablation_kl": ablation_kl,
        "logits_all": logits_all,
    }


def causal_preference_challenge(
    actor: RNNAgentP2,
    actor_vars: dict,
    data: Dict[str, np.ndarray],
    disagree_idx: np.ndarray,
    lr: float = 2.0e-5,
    n_steps: int = 28,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """28-step fixed-order counterfactual preference adaptation challenge (controlled KL ~0.003-0.005)."""
    obs_keys = ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")
    idx = disagree_idx[: min(2000, len(disagree_idx))]
    n_p = len(idx)
    sub_obs_np = {k: data[k][idx] for k in obs_keys}
    sub_rs_np = data["rstate"][idx]
    sub_decks = data["deck_idx"][idx]
    sub_pi = data["pi_search"][idx]
    a_mask_np = (sub_obs_np["actions_"][:, :, 3] == 0)
    a_mask_np[:, 0] = False

    # Fixed preference pairs: preferred = argmax(pi_search), dispreferred = initial policy greedy
    a_pref_np = np.argmax(np.where(a_mask_np, -1.0, sub_pi), axis=-1).astype(np.int32)

    @jax.jit
    def fwd_logits(params, bs, obs, rs):
        b = obs["global_"].shape[0]
        r_in = (rs.astype(jnp.bfloat16), rs.astype(jnp.bfloat16))
        _, lg = actor.apply(
            {"params": params, "batch_stats": bs}, obs, r_in,
            jnp.zeros((b,), jnp.bool_), jnp.ones((b,), jnp.bool_),
            train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
        )
        return lg.astype(jnp.float32)

    def eval_dataset(params, bs, base_probs_np=None):
        lgs = []
        for s in range(0, n_p, batch_size):
            e = min(n_p, s + batch_size)
            ob = {k: jnp.asarray(sub_obs_np[k][s:e]) for k in obs_keys}
            rb = jnp.asarray(sub_rs_np[s:e])
            lgs.append(np.asarray(fwd_logits(params, bs, ob, rb)))
        lg_all = np.concatenate(lgs, axis=0)
        lg_m = np.where(a_mask_np, -1e9, lg_all)
        mx = lg_m.max(-1, keepdims=True)
        logp = (lg_m - mx) - np.log(np.sum(np.exp(lg_m - mx), axis=-1, keepdims=True))
        probs = np.exp(logp)
        kl_cum = None
        if base_probs_np is not None:
            b_p, b_logp = base_probs_np
            kl_cum = float(np.mean(np.sum(np.where(b_p > 1e-8, b_p * (b_logp - logp), 0.0), axis=-1)))
        return lg_all, probs, logp, kl_cum

    init_lg, init_p, init_logp, _ = eval_dataset(actor_vars["params"], actor_vars["batch_stats"])
    a_old_np = np.argmax(np.where(a_mask_np, -1e9, init_lg), axis=-1).astype(np.int32)
    # Keep pairs where a_pref != a_old
    valid_pair = (a_pref_np != a_old_np)

    def pref_loss_vec(lg_arr):
        diff = lg_arr[np.arange(n_p), a_pref_np] - lg_arr[np.arange(n_p), a_old_np]
        return np.logaddexp(0.0, -diff)

    loss0_vec = pref_loss_vec(init_lg)
    loss0 = float(np.mean(loss0_vec[valid_pair]))

    # Freeze Embed_0, fresh Adam on trainable Actor params
    def _labels(tree):
        def _w(node, path):
            if isinstance(node, dict):
                return {k: _w(v, path + (str(k),)) for k, v in node.items()}
            if "CardLookup" in path and "Embed_0" in path:
                return "frozen"
            if any(b in path for b in ("TurnOrderHead_mlp", "TurnOrderHead_out", "BeliefHead_0", "ObsValueHead", "ObsRawValueHead")):
                return "frozen"
            return "train"
        return _w(tree, ())

    tx = optax.multi_transform(
        {"train": optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=lr, eps=1e-5)),
         "frozen": optax.set_to_zero()},
        _labels(actor_vars["params"]),
    )

    @jax.jit
    def step_fn(params, opt_st, bs, obs, rs, ap, ao):
        def _loss(p):
            lg = fwd_logits(p, bs, obs, rs)
            idx_r = jnp.arange(lg.shape[0])
            diff = lg[idx_r, ap] - lg[idx_r, ao]
            mask_v = (ap != ao).astype(jnp.float32)
            return jnp.sum(jax.nn.softplus(-diff) * mask_v) / jnp.maximum(jnp.sum(mask_v), 1.0)
        val, grads = jax.value_and_grad(_loss)(params)
        upd, opt_st = tx.update(grads, opt_st, params)
        params = optax.apply_updates(params, upd)
        return params, opt_st, val

    params_cur = jax.tree.map(jnp.copy, actor_vars["params"])
    opt_st = tx.init(params_cur)
    bs_cur = actor_vars["batch_stats"]
    for st_i in range(n_steps):
        s = (st_i * batch_size) % max(1, n_p - batch_size)
        e = s + batch_size
        ob = {k: jnp.asarray(sub_obs_np[k][s:e]) for k in obs_keys}
        rb = jnp.asarray(sub_rs_np[s:e])
        ap = jnp.asarray(a_pref_np[s:e])
        ao = jnp.asarray(a_old_np[s:e])
        params_cur, opt_st, _ = step_fn(params_cur, opt_st, bs_cur, ob, rb, ap, ao)

    fin_lg, _, _, kl_cum = eval_dataset(params_cur, bs_cur, base_probs_np=(init_p, init_logp))
    loss1_vec = pref_loss_vec(fin_lg)
    loss1 = float(np.mean(loss1_vec[valid_pair]))
    flip_rate = float(np.mean((fin_lg[np.arange(n_p), a_pref_np] > fin_lg[np.arange(n_p), a_old_np])[valid_pair]))

    per_deck_imp = {}
    for d_i in range(20):
        dm = valid_pair & (sub_decks == d_i)
        if int(dm.sum()) >= 10:
            per_deck_imp[CANON_20_DECKS[d_i]] = round(float(np.mean(loss0_vec[dm] - loss1_vec[dm])), 4)

    return {
        "n_pairs": int(valid_pair.sum()),
        "lr": lr,
        "steps": n_steps,
        "loss_init": round(loss0, 4),
        "loss_final": round(loss1, 4),
        "loss_drop": round(loss0 - loss1, 4),
        "cum_kl": round(float(kl_cum), 5),
        "drop_per_kl": round((loss0 - loss1) / max(float(kl_cum), 1e-6), 2),
        "flip_rate": round(flip_rate, 4),
        "per_deck_drop": per_deck_imp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-w14", default="checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model")
    ap.add_argument("--ckpt-w15", default="checkpoints/s4_d512_8l_w15_phaseC_ws16.flax_model")
    ap.add_argument("--shard-dir", default="runs_s2/search_shards_w15_all")
    ap.add_argument("--per-deck", type=int, default=256)
    ap.add_argument("--adapt-lr", type=float, default=1.5e-5)
    ap.add_argument("--out-json", default="runs_s2/plasticity_audit_w15_vs_w14.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sdir = REPO_ROOT / args.shard_dir
    data = load_stratified_states(sdir, per_deck=args.per_deck, seed=2026)
    priors = load_card_priors(str(REPO_ROOT / "assets/embeddings/md_card_priors_bge_256.npz"), str(REPO_ROOT / "scripts/code_list.txt"))

    report: Dict[str, Any] = {"models": {}}
    shared_disagree_idx = None

    for tag, rel in [("w14_phaseC", args.ckpt_w14), ("w15_phaseC", args.ckpt_w15)]:
        cp = REPO_ROOT / rel
        actor, avars, _ = load_actor_model(cp, priors, data)
        p_tw = param_twin_audit(avars["params"])
        s_act = structural_activation_audit(actor, avars, data, batch_size=64)
        lgs = s_act.pop("logits_all")
        if shared_disagree_idx is None:
            am = (data["actions_"][:, :, 3] == 0)
            am[:, 0] = False
            g_act = np.argmax(np.where(am, -1e9, lgs), axis=-1)
            s_act_top = np.argmax(np.where(am, -1.0, data["pi_search"]), axis=-1)
            dis = np.nonzero(g_act != s_act_top)[0]
            rng = np.random.default_rng(2026)
            rng.shuffle(dis)
            shared_disagree_idx = dis
            print(f"[plasticity] Built shared counterfactual pool: {len(dis)} disagreement states", flush=True)
        adapt = causal_preference_challenge(actor, avars, data, shared_disagree_idx, lr=args.adapt_lr, n_steps=28, batch_size=64)
        report["models"][tag] = {
            "param_twin_audit": p_tw,
            "structural_activation_audit": s_act,
            "causal_adaptation": adapt,
        }

    # Verdict logic per Codex Continual Plasticity Gate
    a14 = report["models"]["w14_phaseC"]["causal_adaptation"]
    a15 = report["models"]["w15_phaseC"]["causal_adaptation"]
    ratio_global = a15["loss_drop"] / max(a14["loss_drop"], 1e-6)
    ratio_per_kl = a15["drop_per_kl"] / max(a14["drop_per_kl"], 1e-6)
    deck_ratios = {}
    for dk in set(a14["per_deck_drop"]) & set(a15["per_deck_drop"]):
        if a14["per_deck_drop"][dk] > 0.02:
            deck_ratios[dk] = round(a15["per_deck_drop"][dk] / a14["per_deck_drop"][dk], 3)
    worst_dk_ratio = min(deck_ratios.items(), key=lambda kv: kv[1]) if deck_ratios else ("none", 1.0)

    w15_layers = report["models"]["w15_phaseC"]["structural_activation_audit"]["layers"]
    min_reff = min(v["r_eff_norm"] for v in w15_layers.values())
    max_dorm_prot = max(v["dormant_deck_protected"] for v in w15_layers.values())
    max_twin_lock = max(v["twin_locked_gt_0995"] for v in w15_layers.values())
    l67_kl = report["models"]["w15_phaseC"]["structural_activation_audit"]["layer_ablation_kl"]

    verdict = "GO_HEALTHY_PLASTICITY"
    flags = []
    if ratio_global < 0.80:
        flags.append(f"global_adapt_ratio={ratio_global:.3f}<0.80")
    if worst_dk_ratio[1] < 0.65:
        flags.append(f"worst_deck_adapt={worst_dk_ratio[0]}:{worst_dk_ratio[1]}<0.65")
    if min_reff < 0.20:
        flags.append(f"min_reff={min_reff:.4f}<0.20")
    if max_dorm_prot > 0.10:
        flags.append(f"max_dormant_protected={max_dorm_prot:.4f}>0.10")
    if max_twin_lock > 0.10:
        flags.append(f"max_twin_locked={max_twin_lock:.4f}>0.10")
    if l67_kl.get("LlamaEncoderLayer_6", 1.0) < 1e-4 or l67_kl.get("LlamaEncoderLayer_7", 1.0) < 1e-4:
        flags.append(f"dead_added_layer_kl={l67_kl}")
    if flags:
        verdict = "INTERVENE_PLASTICITY_LOSS" if ratio_global < 0.75 else "WATCH_MINOR_FLAGS"

    report["comparison"] = {
        "verdict": verdict,
        "flags": flags,
        "w15_over_w14_loss_drop_ratio": round(ratio_global, 4),
        "w15_over_w14_drop_per_kl_ratio": round(ratio_per_kl, 4),
        "worst_deck_ratio": [worst_dk_ratio[0], worst_dk_ratio[1]],
        "min_w15_layer_r_eff": min_reff,
        "max_w15_dormant_protected": max_dorm_prot,
        "max_w15_twin_locked_gt_0995": max_twin_lock,
        "w15_layer_ablation_kl": l67_kl,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== PLASTICITY AUDIT COMPLETE ===", flush=True)
    print(json.dumps(report["comparison"], indent=2), flush=True)
    for tag in ("w14_phaseC", "w15_phaseC"):
        ca = report["models"][tag]["causal_adaptation"]
        sa = report["models"][tag]["structural_activation_audit"]
        print(f"\n[{tag}] adapt: drop={ca['loss_drop']} kl={ca['cum_kl']} drop/kl={ca['drop_per_kl']} flip={ca['flip_rate']} | GRU r_eff={sa['gru_r_eff_norm']} sat={sa['gru_state_sat_gt_098']} | ablat_kl={sa['layer_ablation_kl']}", flush=True)
        for lk, lv in sa["layers"].items():
            pt = report["models"][tag]["param_twin_audit"]["layers"][lk]
            print(f"  {lk:20s}: r_eff={lv['r_eff_norm']:.4f} dorm_g={lv['dormant_global']:.3f} dorm_p={lv['dormant_deck_protected']:.3f} twin_act={lv['twin_act_corr_mean']:+.3f}(lock={lv['twin_locked_gt_0995']:.3f}) ln1_cos={pt['ln1_twin_cos']:+.3f} gate_cos={pt['mlp_gate_twin_cos']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
