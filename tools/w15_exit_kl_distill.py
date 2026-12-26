#!/usr/bin/env python3
"""
Wave 15 Zero-Blindfold KL-Anchored ExIt Strong Distiller (tools/w15_exit_kl_distill.py).

Directly remediates Red-Team P0-1 (all-zero mask_ blindfolded ExIt), P0-2 (1:431 budget dilution),
P0-5 (no 2.5x amplification of unaligned under-MC shards), and P1 (ObsRawValueHead + treev3hyb v_search).

Key features:
  1. Epoch-0 Empirical P0-1 Proof: compares `blind (eval=False, mask_=0)` vs `unblinded (eval=True)`
     agreement & KL on the exact same base checkpoint and search shards before update 1.
  2. Trust-Region KL Anchor: `L_pol = E_w[KL(pi_search || pi_theta)] + kl_anchor * E[KL(pi_base || pi_theta)]`
     prevents forgetting on agree/unvisited states while strongly transferring search improvements.
  3. Stratified Importance Reweighting: balances T2+ snowball (0.5x) vs scarce T1_OppTurn_HT (3.0x)
     & T2p_OppTurn (1.8x) + Battle (2.5x) + disagree boost (1.5x).
  4. Safe Value Distillation behind stop_grad_obs_value=True: trains BOTH ObsValueHead and ObsRawValueHead
     on `(1 - z_blend) * v_search + z_blend * z_outcome` for BOTH tree_v2 AND tree_v3_hybrid shards.
  5. Strictly freezes Critic, BeliefHead_0, TurnOrderHead_mlp, TurnOrderHead_out, and CardLookup/Embed_0.
  6. Exports lightweight `ws16` checkpoints (~157 MB) + verifies 0 NaN/Inf & TurnOrderHead_out == 0.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
    if "microsoft" in platform.release().lower()
    else "",
)

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ygoai.rl.jax import get_compute_dtype
from ygoai.rl.jax.agent_p2 import ModelArgsP2, RNNAgentP2, warmstart_merge_params
from ygoai.rl.jax.hl_gauss import HLGaussTransform
from ygoai.utils import load_card_priors
from s2_eval import build_model_args_from_meta


def strip_embed0_fp16(node, path=()):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            sp = path + (str(k),)
            if sp == ("EncoderP2_0", "CardLookup", "Embed_0"):
                continue
            out[k] = strip_embed0_fp16(v, sp)
        return out
    arr = np.asarray(node)
    return arr.astype(np.float16) if np.issubdtype(arr.dtype, np.floating) else arr


def load_dedup_shards(
    shard_dir: Path,
    prefixes: List[str],
    target_nc: int,
    target_mo: int,
    target_rc: int,
    val_z_blend: float,
    val_frac: float = 0.10,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    files = sorted(
        p for p in shard_dir.glob("*.npz")
        if p.is_file() and p.stat().st_size > 0 and ".tmp" not in p.name
        and (not prefixes or any(p.name.startswith(pr) for pr in prefixes))
    )
    if not files:
        raise FileNotFoundError(f"No matching .npz shards in {shard_dir} (prefixes={prefixes})")

    tr_chunks, va_chunks = [], []
    tot_raw = 0
    vf = float(np.clip(val_frac, 0.02, 0.30))
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            n = len(z["pi_search"])
            if n == 0:
                continue
            tot_raw += n
            cards = z["cards_"].astype(np.uint8)
            ce = z["card_ext_"].astype(np.uint8) if "card_ext_" in z else np.zeros((n, cards.shape[1], 16), dtype=np.uint8)
            if ce.shape[-1] < 16:
                ce = np.pad(ce, ((0, 0), (0, 0), (0, 16 - ce.shape[-1])), mode="constant")
            mask = z["mask_"].astype(np.uint8)
            acts = z["actions_"].astype(np.uint8)
            pi = z["pi_search"].astype(np.float32)
            ha = z["h_actions_"].astype(np.uint8)
            dyn = z["dyn_"].astype(np.uint8) if "dyn_" in z else np.zeros((n, 48), dtype=np.uint8)
            if dyn.shape[-1] < 48:
                dyn = np.pad(dyn, ((0, 0), (0, 48 - dyn.shape[-1])), mode="constant")
            if cards.shape[1] < target_nc:
                pad_c = target_nc - cards.shape[1]
                cards = np.pad(cards, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
                ce = np.pad(ce, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
                mask = np.pad(mask, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
            if acts.shape[1] < target_mo:
                pad_m = target_mo - acts.shape[1]
                acts = np.pad(acts, ((0, 0), (0, pad_m), (0, 0)), mode="constant")
                pi = np.pad(pi, ((0, 0), (0, pad_m)), mode="constant")
            if "rstate" in z and z["rstate"].ndim == 2 and z["rstate"].shape[-1] == target_rc:
                rs = z["rstate"].astype(np.float32)
            else:
                rs = np.zeros((n, target_rc), dtype=np.float32)
            if "v_search" in z:
                vs = z["v_search"].astype(np.float32)
            else:
                vs = np.full((n,), np.nan, dtype=np.float32)
            zo = z["z_outcome"].astype(np.float32) if "z_outcome" in z else np.full((n,), np.nan, dtype=np.float32)
            zb = float(np.clip(val_z_blend, 0.0, 1.0))
            ok_z = np.isfinite(zo) & (np.abs(zo) > 1e-6)
            v_tgt = np.where(ok_z & np.isfinite(vs), (1.0 - zb) * vs + zb * zo, vs)
            full_c = {
                "cards_": cards,
                "card_ext_": ce,
                "global_": z["global_"].astype(np.uint8),
                "dyn_": dyn,
                "actions_": acts,
                "h_actions_": ha,
                "mask_": mask,
                "rstate": rs,
                "pi_search": pi,
                "v_tgt": v_tgt,
                "z_outcome": zo,
            }
            # Per-shard contiguous tail split: zero episode leakage AND balanced tree_v2 + tree_v3_hybrid coverage in val!
            cut = max(1, int(round(n * (1.0 - vf))))
            if cut >= n:
                tr_chunks.append(full_c)
            else:
                tr_chunks.append({k: v[:cut] for k, v in full_c.items()})
                va_chunks.append({k: v[cut:] for k, v in full_c.items()})
            print(
                f"  [shard] {p.name}: N={n} (tr={min(cut, n)}, va={max(0, n - cut)}) mask_nz={int(np.count_nonzero(mask))} "
                f"rstate_dim={rs.shape[-1]} v_finite={int(np.isfinite(v_tgt).sum())}",
                flush=True,
            )

    ds_tr = {k: np.concatenate([c[k] for c in tr_chunks], axis=0) for k in tr_chunks[0].keys()}
    ds_va = {k: np.concatenate([c[k] for c in va_chunks], axis=0) for k in va_chunks[0].keys()}
    print(
        f"[shards] Loaded {len(tr_chunks)} files -> raw={tot_raw} | train={len(ds_tr['pi_search'])} | val={len(ds_va['pi_search'])}",
        flush=True,
    )
    return ds_tr, ds_va


def main():
    ap = argparse.ArgumentParser(description="Wave 15 Zero-Blindfold KL-Anchored ExIt Strong Distiller")
    ap.add_argument("--base-ckpt", required=True, help="Base Champion .flax_model (e.g. w14_ws16)")
    ap.add_argument("--meta", default="", help="Optional meta.json path")
    ap.add_argument("--shard-dir", default="../runs_s2/search_shards_w14_r4")
    ap.add_argument("--prefixes", default="treev2_unbiased_w14_,treev3hyb_unbiased_w14_")
    ap.add_argument("--prior-file", default="../assets/embeddings/md_card_priors_bge_256.npz")
    ap.add_argument("--code-list", default="code_list.txt")
    ap.add_argument("--out-stem", default="s4_d512_8l_w14_exit_strong")
    ap.add_argument("--ckpt-dir", default="../checkpoints")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--save-epochs", default="2,4,6", help="Comma-separated epochs to save ws16 checkpoints")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--kl-anchor-coef", type=float, default=0.15, help="Trust-region KL(pi_base || pi_theta) weight")
    ap.add_argument("--disagree-only", action="store_true", default=False, help="Apply search KL ONLY on disagree states (pure base-KL anchor on agree states to prevent entropy-flattening regression)")
    ap.add_argument("--conf-floor", type=float, default=0.0, help="Confidence gate floor on raw pi_search top-1 prob for disagree states (e.g. 0.45)")
    ap.add_argument("--conf-span", type=float, default=0.30, help="Confidence ramp span above conf-floor to reach weight 1.0")
    ap.add_argument("--disagree-weight", type=float, default=1.5)
    ap.add_argument("--search-temp", type=float, default=1.0)
    ap.add_argument("--label-smooth", type=float, default=0.03)
    ap.add_argument("--val-coef", type=float, default=0.35, help="ObsValueHead + ObsRawValueHead HL-Gauss weight (behind stop_grad)")
    ap.add_argument("--val-z-blend", type=float, default=0.50, help="Blend weight for z_outcome in (1-b)*v_search + b*z_outcome")
    ap.add_argument("--stratified-reweight", action="store_true", default=True)
    ap.add_argument("--no-stratified-reweight", dest="stratified_reweight", action="store_false")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--summary-json", default="../runs_s2/w14_exit_strong_summary.json")
    args = ap.parse_args()

    base_ckpt = Path(args.base_ckpt).resolve()
    meta_p = Path(args.meta).resolve() if args.meta else base_ckpt.with_name(f"{base_ckpt.stem}_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    m = build_model_args_from_meta(meta)
    m.stop_grad_obs_value = True  # Enforce zero gradient from ObsValue heads to Actor trunk!

    priors = load_card_priors(args.prior_file, args.code_list)
    emb_shape = (priors.shape[0] - 1, priors.shape[1])
    cdtype = get_compute_dtype()
    hl = HLGaussTransform(v_min=-1.2, v_max=1.2, num_bins=int(m.hl_gauss_bins), sigma_ratio=0.75)

    target_nc = int(meta.get("max_cards", 64)) * 2
    target_mo = int(meta.get("max_options", 96))
    target_rc = int(m.rnn_channels)
    prefixes = [x.strip() for x in args.prefixes.split(",") if x.strip()]
    ds_tr, ds_va = load_dedup_shards(
        Path(args.shard_dir).resolve(), prefixes, target_nc, target_mo, target_rc, args.val_z_blend, args.val_frac
    )

    n_train = len(ds_tr["pi_search"])
    n_val = len(ds_va["pi_search"])
    N = n_train + n_val
    assert n_train >= args.batch_size and n_val >= args.batch_size, f"Too few samples: tr={n_train}, va={n_val}"
    print(f"[split] N={N} | train={n_train} | val={n_val} | backend={jax.default_backend()} | devs={len(jax.local_devices())}", flush=True)

    # Build BOTH eval=True (unblinded, correct for oppo_info=False shards!) AND eval=False (for Epoch-0 P0-1 proof!)
    actor_eval = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=True, eval=True, **asdict(m),
    )
    actor_blind = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=True, eval=False, **asdict(m),
    )
    critic = RNNAgentP2(
        embedding_shape=emb_shape, use_priors=True, dtype=cdtype, param_dtype=jnp.float32,
        freeze_id=True, actor=False, eval=False, **asdict(m),
    )

    s_obs = {k: jnp.asarray(ds_tr[k][:1]) for k in ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")}
    k0 = jax.random.PRNGKey(args.seed)
    a_t = flax.core.unfreeze(actor_eval.init(
        k0, s_obs, actor_eval.init_rnn_state(1),
        return_belief=True, return_obs_value=bool(m.use_obs_value), return_raw_value=bool(m.use_raw_value_head),
    ))
    oc0 = jnp.zeros((1, 8), dtype=jnp.float32) if m.use_critic_opp_cond else None
    c_t = flax.core.unfreeze(critic.init(
        k0, s_obs, critic.init_rnn_state(1), return_raw_value=bool(m.use_raw_value_head), opp_cond=oc0,
    ))
    tmpl = {"actor": {"params": a_t["params"], "batch_stats": {}}, "critic": {"params": c_t["params"], "batch_stats": {}}}
    raw_d = flax.serialization.msgpack_restore(base_ckpt.read_bytes())
    actor_vars, st_a = warmstart_merge_params(tmpl["actor"], raw_d["actor"])
    critic_vars_frozen, st_c = warmstart_merge_params(tmpl["critic"], raw_d["critic"])
    shared_emb = jax.device_put(priors.astype(np.float32))
    actor_vars["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
    critic_vars_frozen["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_emb
    print(f"[ckpt] Loaded {base_ckpt.name} | actor={st_a} | critic={st_c}", flush=True)

    ref_actor_vars = jax.device_put({
        "params": jax.tree.map(jnp.copy, actor_vars["params"]),
        "batch_stats": actor_vars.get("batch_stats", {}),
    })
    params_actor = jax.device_put(actor_vars["params"])

    # Freeze Embed_0, BeliefHead_0, TurnOrderHead_mlp, TurnOrderHead_out!
    def _make_labels(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            if any(b in path for b in ("BeliefHead_0", "TurnOrderHead_mlp", "TurnOrderHead_out")):
                return "frozen"
            if "CardLookup" in path and "Embed_0" in path:
                return "frozen"
            if args.val_coef <= 0.0 and any(b in path for b in ("ObsValueHead", "ObsRawValueHead")):
                return "frozen"
            return "train"
        return _walk(tree, ())

    steps_per_ep = n_train // args.batch_size
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup_steps = max(10, min(100, total_steps // 15))
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=args.lr * float(args.min_lr_ratio),
    )
    train_tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_sched, weight_decay=float(args.weight_decay), eps=1e-5),
    )
    tx = optax.apply_if_finite(
        optax.multi_transform({"train": train_tx, "frozen": optax.set_to_zero()}, _make_labels(params_actor)),
        max_consecutive_errors=20,
    )
    opt_state = tx.init(params_actor)

    s_temp = float(max(0.05, args.search_temp))
    s_ls = float(np.clip(args.label_smooth, 0.0, 0.25))
    s_dw = float(max(1.0, args.disagree_weight))
    s_anc = float(max(0.0, args.kl_anchor_coef))
    s_dis_only = bool(args.disagree_only)
    s_cfloor = float(np.clip(args.conf_floor, 0.0, 0.90))
    s_cspan = float(max(0.05, args.conf_span))
    s_vc = float(max(0.0, args.val_coef)) if m.use_obs_value else 0.0
    s_strat = bool(args.stratified_reweight)
    use_raw_v = bool(m.use_raw_value_head)

    def _compute_batch_metrics(p_a, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo, use_blind: bool = False):
        av = {"params": p_a, "batch_stats": {}}
        bsz = batch_obs["global_"].shape[0]
        done_z = jnp.zeros((bsz,), dtype=jnp.bool_)
        main_o = jnp.ones((bsz,), dtype=jnp.bool_)
        r_in = (batch_rs.astype(cdtype), batch_rs.astype(cdtype))
        mod = actor_blind if use_blind else actor_eval
        if s_vc > 0.0 and not use_blind:
            if use_raw_v:
                _, logits, _, ov_raw, orv_raw = mod.apply(
                    av, batch_obs, r_in, done_z, main_o,
                    train=False, return_belief=False, return_obs_value=True, return_raw_value=True,
                )
            else:
                _, logits, _, ov_raw = mod.apply(
                    av, batch_obs, r_in, done_z, main_o,
                    train=False, return_belief=False, return_obs_value=True, return_raw_value=False,
                )
                orv_raw = None
        else:
            _, logits = mod.apply(
                av, batch_obs, r_in, done_z, main_o,
                train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
            )
            ov_raw, orv_raw = None, None

        _, ref_logits = actor_eval.apply(
            ref_actor_vars, batch_obs, r_in, done_z, main_o,
            train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
        )
        ref_logits = jax.lax.stop_gradient(ref_logits)

        a_mask = (batch_obs["actions_"][:, :, 3] == 0).at[:, 0].set(False)
        valid = (~a_mask).astype(jnp.float32)
        p_raw = jnp.where(a_mask, 0.0, jnp.maximum(batch_pi.astype(jnp.float32), 0.0))
        p_pow = jnp.where(p_raw > 1e-8, jnp.power(jnp.maximum(p_raw, 1e-8), 1.0 / s_temp), 0.0)
        p_tgt = p_pow / jnp.maximum(jnp.sum(p_pow, axis=-1, keepdims=True), 1e-8)
        if s_ls > 0.0:
            n_v = jnp.maximum(jnp.sum(valid, axis=-1, keepdims=True), 1.0)
            p_tgt = (1.0 - s_ls) * p_tgt + s_ls * (valid / n_v)

        safe_l = jnp.where(a_mask, -1e9, logits.astype(jnp.float32))
        safe_ref = jnp.where(a_mask, -1e9, ref_logits.astype(jnp.float32))
        log_p = jax.nn.log_softmax(safe_l, axis=-1)
        log_ref = jax.nn.log_softmax(safe_ref, axis=-1)
        p_theta = jnp.where(a_mask, 0.0, jnp.exp(log_p))
        p_ref = jnp.where(a_mask, 0.0, jnp.exp(log_ref))
        ent_theta = -jnp.sum(jnp.where(p_theta > 1e-8, p_theta * log_p, 0.0), axis=-1)
        ent_ref = -jnp.sum(jnp.where(p_ref > 1e-8, p_ref * log_ref, 0.0), axis=-1)
        log_tgt = jnp.where(p_tgt > 1e-8, jnp.log(jnp.maximum(p_tgt, 1e-8)), 0.0)

        kl_search = jnp.sum(jnp.where(p_tgt > 1e-8, p_tgt * (log_tgt - log_p), 0.0), axis=-1)
        kl_base = jnp.sum(jnp.where(p_ref > 1e-8, p_ref * (log_ref - log_p), 0.0), axis=-1)

        msg_id = batch_obs["actions_"][:, 0, 3].astype(jnp.int32)
        turn_s = batch_obs["global_"][:, 4].astype(jnp.int32)
        phase_s = batch_obs["global_"][:, 5].astype(jnp.int32)
        is_my_t = (batch_obs["global_"][:, 7].astype(jnp.int32) == 1)
        opp_b = batch_obs["global_"][:, 17].astype(jnp.int32) + batch_obs["global_"][:, 18].astype(jnp.int32)
        cl_s = batch_obs["dyn_"][:, 0].astype(jnp.int32)
        is_umc = (jnp.bitwise_and(batch_obs["dyn_"][:, 30].astype(jnp.int32), 0x0A) != 0)

        tgt_top = jnp.argmax(p_tgt, axis=-1)
        base_top = jnp.argmax(safe_ref, axis=-1)
        cur_top = jnp.argmax(safe_l, axis=-1)
        tgt_verb = jnp.take_along_axis(batch_obs["actions_"][:, :, 4].astype(jnp.int32), tgt_top[:, None], axis=1)[:, 0]

        is_strat = (msg_id != 11) & (msg_id != 5)
        is_bat = (msg_id == 8) | ((phase_s >= 3) & (phase_s <= 7))
        is_triv_c = (msg_id == 2) & (cl_s == 0) & (opp_b == 0) & (tgt_verb == 9) & (~is_bat)
        bal = jnp.where(is_bat, 2.5, jnp.where(is_triv_c, 0.25, 1.0))
        if s_strat:
            is_t2p_my_nomc = (turn_s >= 2) & is_my_t & (~is_umc) & (~is_bat)
            is_t1_opp = (turn_s <= 1) & (~is_my_t)
            is_t2p_opp = (turn_s >= 2) & (~is_my_t) & (~is_triv_c)
            bal = jnp.where(is_t1_opp, bal * 3.0, jnp.where(is_t2p_opp, bal * 1.8, jnp.where(is_t2p_my_nomc, bal * 0.5, bal)))

        valid_row = (jnp.sum(p_raw, axis=-1) > 0.5) & (jnp.sum(valid, axis=-1) > 1.5) & is_strat
        agree_cur = (tgt_top == cur_top)
        agree_base = (tgt_top == base_top)
        stay_on_agree = agree_base & (cur_top == base_top)
        flip_on_disagree = (~agree_base) & (cur_top == tgt_top)

        p_raw_norm = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), 1e-8)
        raw_top1 = jnp.max(p_raw_norm, axis=-1)
        conf_w = jnp.clip((raw_top1 - s_cfloor) / s_cspan, 0.0, 1.0) if s_cfloor > 0.0 else jnp.ones_like(raw_top1)

        if s_dis_only:
            # Stage 1B Cure: ZERO search-KL de-sharpening on agree states; confident sharp KL ONLY on disagree states!
            w_row = jnp.where(valid_row & (~agree_base), conf_w * bal, 0.0)
            w_den = jnp.maximum(jnp.sum(valid_row.astype(jnp.float32) * bal), 1.0)
            kl_s_mean = jnp.sum(w_row * kl_search) / w_den
        else:
            w_row = jnp.where(valid_row, jnp.where(agree_base, 1.0, s_dw * conf_w) * bal, 0.0)
            w_den = jnp.maximum(jnp.sum(w_row), 1.0)
            kl_s_mean = jnp.sum(w_row * kl_search) / w_den

        n_vrow = jnp.maximum(jnp.sum(valid_row.astype(jnp.float32)), 1.0)
        kl_b_mean = jnp.sum(jnp.where(valid_row, kl_base, 0.0)) / n_vrow
        kl_b_agree = jnp.sum(jnp.where(valid_row & agree_base, kl_base, 0.0)) / jnp.maximum(jnp.sum((valid_row & agree_base).astype(jnp.float32)), 1.0)
        ent_t_mean = jnp.sum(jnp.where(valid_row, ent_theta, 0.0)) / n_vrow
        ent_r_mean = jnp.sum(jnp.where(valid_row, ent_ref, 0.0)) / n_vrow

        loss = kl_s_mean + s_anc * (0.25 * kl_b_mean + 0.75 * kl_b_agree)
        val_loss = jnp.float32(0.0)
        v_pred_out = jnp.zeros((bsz,), dtype=jnp.float32)
        if s_vc > 0.0 and (ov_raw is not None or orv_raw is not None):
            v_ok = jnp.isfinite(batch_vt) & valid_row
            v_safe = jnp.where(v_ok, jnp.clip(batch_vt.astype(jnp.float32), -1.15, 1.15), 0.0)
            v_den = jnp.maximum(jnp.sum(v_ok.astype(jnp.float32)), 1.0)
            n_vh = 0
            if ov_raw is not None:
                val_loss = val_loss + jnp.sum(jnp.where(v_ok, hl.loss(ov_raw, v_safe), 0.0)) / v_den
                n_vh += 1
            if orv_raw is not None:
                val_loss = val_loss + jnp.sum(jnp.where(v_ok, hl.loss(orv_raw, v_safe), 0.0)) / v_den
                v_pred_out = hl.logits_to_value(orv_raw)
                n_vh += 1
            elif ov_raw is not None:
                v_pred_out = hl.logits_to_value(ov_raw)
            if n_vh > 0:
                val_loss = val_loss / float(n_vh)
                loss = loss + s_vc * val_loss

        agree_r = jnp.sum(jnp.where(valid_row, agree_cur.astype(jnp.float32), 0.0)) / n_vrow
        keep_ag_r = jnp.sum(jnp.where(valid_row & agree_base, stay_on_agree.astype(jnp.float32), 0.0)) / jnp.maximum(jnp.sum((valid_row & agree_base).astype(jnp.float32)), 1.0)
        flip_dis_r = jnp.sum(jnp.where(valid_row & (~agree_base), flip_on_disagree.astype(jnp.float32), 0.0)) / jnp.maximum(jnp.sum((valid_row & (~agree_base)).astype(jnp.float32)), 1.0)
        return loss, (kl_s_mean, kl_b_mean, agree_r, keep_ag_r, flip_dis_r, val_loss, v_pred_out, ent_t_mean, ent_r_mean)

    @jax.jit
    def eval_batch_fn(p_a, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo):
        return _compute_batch_metrics(p_a, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo, use_blind=False)

    @jax.jit
    def eval_batch_blind_fn(p_a, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo):
        return _compute_batch_metrics(p_a, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo, use_blind=True)

    @jax.jit
    def train_step_fn(p_a, o_st, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo):
        (loss, aux), grads = jax.value_and_grad(
            lambda p: _compute_batch_metrics(p, batch_obs, batch_rs, batch_pi, batch_vt, batch_zo, use_blind=False),
            has_aux=True,
        )(p_a)
        gn = optax.global_norm(grads)
        updates, o_st = tx.update(grads, o_st, p_a)
        p_a = optax.apply_updates(p_a, updates)
        return p_a, o_st, loss, gn, aux

    def _slice(ds_obj, idxs):
        bo = {k: ds_obj[k][idxs] for k in ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")}
        return bo, ds_obj["rstate"][idxs], ds_obj["pi_search"][idxs], ds_obj["v_tgt"][idxs], ds_obj["z_outcome"][idxs]

    def _run_val(p_a, blind: bool = False):
        fn = eval_batch_blind_fn if blind else eval_batch_fn
        vals = []
        vpreds, ztrues = [], []
        for s in range(0, n_val - args.batch_size + 1, args.batch_size):
            idxs = np.arange(s, s + args.batch_size)
            bo, br, bp, bv, bz = _slice(ds_va, idxs)
            _, aux = fn(p_a, bo, br, bp, bv, bz)
            kl_s, kl_b, ag, kag, fdis, vl, vp, et, er = aux
            vals.append([float(kl_s), float(kl_b), float(ag), float(kag), float(fdis), float(vl), float(et), float(er)])
            vp_np = np.asarray(vp, dtype=np.float32)
            ok = np.isfinite(bz) & (np.abs(bz) > 1e-6)
            if np.any(ok):
                vpreds.append(vp_np[ok])
                ztrues.append(bz[ok])
        arr = np.mean(vals, axis=0)
        brier, bss = None, None
        if vpreds and s_vc > 0.0 and not blind:
            vp_all = np.clip((np.concatenate(vpreds) + 1.0) * 0.5, 0.0, 1.0)
            y_all = (np.concatenate(ztrues) > 0.0).astype(np.float32)
            brier = float(np.mean((vp_all - y_all) ** 2))
            pbar = float(np.mean(y_all))
            bss = float(1.0 - brier / max(pbar * (1.0 - pbar), 1e-6))
        return {
            "kl_search": round(float(arr[0]), 5),
            "kl_base": round(float(arr[1]), 5),
            "agree": round(float(arr[2]), 4),
            "keep_on_agree": round(float(arr[3]), 4),
            "flip_on_disagree": round(float(arr[4]), 4),
            "val_loss": round(float(arr[5]), 5),
            "ent_theta": round(float(arr[6]), 4),
            "ent_base": round(float(arr[7]), 4),
            "obs_raw_v_brier": round(brier, 5) if brier is not None else None,
            "obs_raw_v_bss": round(bss, 4) if bss is not None else None,
        }

    # === EPOCH-0 EMPIRICAL P0-1 PROOF ===
    t0 = time.perf_counter()
    v0_blind = _run_val(params_actor, blind=True)
    v0_clean = _run_val(params_actor, blind=False)
    print(
        f"\n=== [EPOCH-0 P0-1 PROOF] ===\n"
        f"  OLD BLINDFOLD (eval=False, mask_=0): agree={v0_blind['agree']:.4f} | kl_search={v0_blind['kl_search']:.5f}\n"
        f"  NEW UNBLINDED (eval=True,  FIXED  ): agree={v0_clean['agree']:.4f} | kl_search={v0_clean['kl_search']:.5f} | obs_raw_v_bss={v0_clean['obs_raw_v_bss']}\n",
        flush=True,
    )

    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_epochs = {int(x.strip()) for x in args.save_epochs.split(",") if x.strip()}
    critic_stripped = strip_embed0_fp16(jax.device_get(critic_vars_frozen["params"]))

    def _save_ws16(ep: int, val_res: dict):
        stem = f"{args.out_stem}_e{ep}_ws16"
        p_host = jax.device_get(params_actor)
        a_strip = strip_embed0_fp16(p_host)
        for role_n, tr in (("actor", a_strip), ("critic", critic_stripped)):
            ls = jax.tree.leaves(tr)
            assert sum(int(np.isnan(np.asarray(x)).sum()) for x in ls) == 0, f"NaN in {role_n}"
            assert sum(int(np.isinf(np.asarray(x)).sum()) for x in ls) == 0, f"Inf in {role_n}"
        to_out = a_strip.get("TurnOrderHead_out", {})
        to_max = max((float(np.abs(np.asarray(v)).max()) for v in to_out.values()), default=0.0)
        assert to_max == 0.0, f"TurnOrderHead_out drifted: {to_max}"
        payload = {
            "actor": {"params": a_strip, "batch_stats": {}},
            "critic": {"params": critic_stripped, "batch_stats": {}},
        }
        out_f = ckpt_dir / f"{stem}.flax_model"
        tmp_f = out_f.with_name(f".{out_f.name}.tmp")
        tmp_f.write_bytes(flax.serialization.msgpack_serialize(payload))
        os.replace(tmp_f, out_f)
        out_meta = dict(meta)
        out_meta["run_name"] = stem
        out_meta["exit_distill_source"] = base_ckpt.name
        out_meta["exit_distill_epoch"] = ep
        out_meta["exit_val_metrics"] = val_res
        out_meta["stop_grad_obs_value"] = True
        (ckpt_dir / f"{stem}_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
        print(f"  [SAVE] {out_f.name} ({out_f.stat().st_size/1e6:.2f} MB, 0 NaN/Inf, TurnOrderHead_out=0.0)", flush=True)

    rng = np.random.default_rng(args.seed)
    history = [{"epoch": 0, "val_blind": v0_blind, "val": v0_clean}]

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        perm = rng.permutation(n_train)
        tr_stats = []
        for b_i in range(steps_per_ep):
            idxs = perm[b_i * args.batch_size : (b_i + 1) * args.batch_size]
            bo, br, bp, bv, bz = _slice(ds_tr, idxs)
            params_actor, opt_state, loss_j, gn_j, aux = train_step_fn(params_actor, opt_state, bo, br, bp, bv, bz)
            kl_s, kl_b, ag, kag, fdis, vl, _, et, er = aux
            tr_stats.append([float(loss_j), float(gn_j), float(kl_s), float(kl_b), float(ag), float(kag), float(fdis), float(vl), float(et), float(er)])
        tr_m = np.mean(tr_stats, axis=0)
        val_res = _run_val(params_actor, blind=False)
        dt = time.perf_counter() - t_ep
        print(
            f"[ep {ep}/{args.epochs} ({dt:.1f}s)] "
            f"TR: kl_s={tr_m[2]:.4f} kl_b={tr_m[3]:.4f} ag={tr_m[4]:.4f} keepAg={tr_m[5]:.4f} flipDis={tr_m[6]:.4f} ent={tr_m[8]:.3f}/{tr_m[9]:.3f} gn={tr_m[1]:.3f} | "
            f"VAL: kl_s={val_res['kl_search']:.4f} kl_b={val_res['kl_base']:.4f} ag={val_res['agree']:.4f} "
            f"keepAg={val_res['keep_on_agree']:.4f} flipDis={val_res['flip_on_disagree']:.4f} ent={val_res['ent_theta']:.3f}/{val_res['ent_base']:.3f} bss={val_res['obs_raw_v_bss']}",
            flush=True,
        )
        history.append({"epoch": ep, "train": {
            "loss": round(float(tr_m[0]), 5), "gn": round(float(tr_m[1]), 4),
            "kl_search": round(float(tr_m[2]), 5), "kl_base": round(float(tr_m[3]), 5),
            "agree": round(float(tr_m[4]), 4), "keep_on_agree": round(float(tr_m[5]), 4),
            "flip_on_disagree": round(float(tr_m[6]), 4), "val_loss": round(float(tr_m[7]), 5),
        }, "val": val_res})
        if ep in save_epochs:
            _save_ws16(ep, val_res)

    out_sum = Path(args.summary_json).resolve()
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps({
        "base_ckpt": base_ckpt.name,
        "shard_dir": str(Path(args.shard_dir)),
        "n_total": N, "n_train": n_train, "n_val": n_val,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "args": vars(args),
        "history": history,
    }, indent=2), encoding="utf-8")
    print(f"[DONE] Summary saved -> {out_sum}", flush=True)


if __name__ == "__main__":
    main()
