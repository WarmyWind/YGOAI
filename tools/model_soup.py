#!/usr/bin/env python3
"""Linear-Mode-Connectivity Basin Model Soup for same-basin ws16 checkpoints.

Computes exact pairwise relative L2 distances (full actor, GRU, FiLM, critic) to verify
shared convex basin, then computes weighted fp32 parameter average -> verified fp16 ws16
checkpoint with strict 0 NaN/Inf, exact leaf counts, and TurnOrderHead_out == 0.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import flax
import jax
import numpy as np


def _to_f32(tree):
    if isinstance(tree, dict):
        return {k: _to_f32(v) for k, v in tree.items()}
    arr = np.asarray(tree)
    return arr.astype(np.float32) if np.issubdtype(arr.dtype, np.floating) else arr


def _to_ws16(tree, path=()):
    if isinstance(tree, dict):
        out = {}
        for k, v in tree.items():
            sp = path + (str(k),)
            if sp == ("EncoderP2_0", "CardLookup", "Embed_0"):
                continue
            out[k] = _to_ws16(v, sp)
        return out
    arr = np.asarray(tree)
    return arr.astype(np.float16) if np.issubdtype(arr.dtype, np.floating) else arr


def _rel_l2(a, b, filter_substr: str = "") -> float:
    num, den = 0.0, 0.0

    def _walk(x, y, path):
        nonlocal num, den
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if k in y:
                    _walk(x[k], y[k], path + (str(k),))
            return
        if filter_substr and not any(filter_substr in seg for seg in path):
            return
        xa, ya = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if xa.shape != ya.shape:
            return
        num += float(np.sum((xa - ya) ** 2))
        den += float(np.sum(ya ** 2))

    _walk(a, b, ())
    return math.sqrt(num / max(den, 1e-12))


def _weighted_avg(trees: List[dict], weights: List[float]):
    def _rec(nodes):
        if isinstance(nodes[0], dict):
            common_keys = [k for k in nodes[0] if all(k in n for n in nodes[1:])]
            return {k: _rec([n[k] for n in nodes]) for k in common_keys}
        acc = np.zeros_like(np.asarray(nodes[0], dtype=np.float64))
        for n, w in zip(nodes, weights):
            acc += float(w) * np.asarray(n, dtype=np.float64)
        return acc.astype(np.float32)

    return _rec(trees)


def main():
    ap = argparse.ArgumentParser(description="Convex Basin Model Soup for ws16 Flax checkpoints")
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of ws16 .flax_model paths")
    ap.add_argument("--weights", nargs="+", type=float, required=True, help="Actor blending weights (normalized automatically)")
    ap.add_argument("--critic-weights", nargs="*", type=float, default=None, help="Optional separate critic blending weights")
    ap.add_argument("--out-stem", required=True, help="Output stem (writes <ckpt-dir>/<out-stem>_ws16.flax_model + _meta.json)")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--base-meta", default="", help="Optional meta.json to copy (defaults to first ckpt's _meta.json)")
    args = ap.parse_args()

    assert len(args.ckpts) == len(args.weights) and len(args.ckpts) >= 2
    w_a = np.asarray(args.weights, dtype=np.float64)
    w_a = (w_a / w_a.sum()).tolist()
    if args.critic_weights:
        assert len(args.critic_weights) == len(args.ckpts)
        w_c = np.asarray(args.critic_weights, dtype=np.float64)
        w_c = (w_c / w_c.sum()).tolist()
    else:
        w_c = list(w_a)

    paths = [Path(p) for p in args.ckpts]
    loaded = []
    for p in paths:
        raw = flax.serialization.msgpack_restore(p.read_bytes())
        loaded.append({
            "name": p.name,
            "actor": _to_f32(raw["actor"]["params"]),
            "critic": _to_f32(raw["critic"]["params"]),
            "actor_bs": raw["actor"].get("batch_stats", {}),
            "critic_bs": raw["critic"].get("batch_stats", {}),
        })

    print("=== PAIRWISE BASIN RELATIVE L2 DISTANCES ===", flush=True)
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            da = _rel_l2(loaded[i]["actor"], loaded[j]["actor"])
            dg = _rel_l2(loaded[i]["actor"], loaded[j]["actor"], "GRUCell")
            df = _rel_l2(loaded[i]["actor"], loaded[j]["actor"], "FiLMActor")
            dc = _rel_l2(loaded[i]["critic"], loaded[j]["critic"])
            print(
                f"  {loaded[i]['name']} <-> {loaded[j]['name']}: "
                f"actor={da:.5f} gru={dg:.5f} film={df:.5f} critic={dc:.5f}",
                flush=True,
            )

    soup_a = _to_ws16(_weighted_avg([x["actor"] for x in loaded], w_a))
    soup_c = _to_ws16(_weighted_avg([x["critic"] for x in loaded], w_c))

    for role, tr, exp_n in (("actor", soup_a, 267), ("critic", soup_c, 199)):
        ls = jax.tree.leaves(tr)
        assert len(ls) == exp_n, f"{role} leaves {len(ls)} != {exp_n}"
        assert sum(int(np.isnan(np.asarray(x)).sum()) for x in ls) == 0, f"NaN in {role}"
        assert sum(int(np.isinf(np.asarray(x)).sum()) for x in ls) == 0, f"Inf in {role}"

    to_out = soup_a.get("TurnOrderHead_out", {})
    to_max = max((float(np.abs(np.asarray(v)).max()) for v in to_out.values()), default=0.0)
    assert to_max == 0.0, f"TurnOrderHead_out max_abs={to_max} != 0"

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_m = ckpt_dir / f"{args.out_stem}_ws16.flax_model"
    out_meta = ckpt_dir / f"{args.out_stem}_ws16_meta.json"
    tmp_m = out_m.with_name(f".{out_m.name}.tmp")
    payload = {
        "actor": {"params": soup_a, "batch_stats": loaded[0]["actor_bs"]},
        "critic": {"params": soup_c, "batch_stats": loaded[0]["critic_bs"]},
    }
    tmp_m.write_bytes(flax.serialization.msgpack_serialize(payload))
    os.replace(tmp_m, out_m)

    src_meta_p = Path(args.base_meta) if args.base_meta else paths[0].with_name(f"{paths[0].stem}_meta.json")
    meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
    meta["run_name"] = f"{args.out_stem}_ws16"
    meta["soup_sources"] = [
        {"ckpt": p.name, "actor_weight": round(wa, 4), "critic_weight": round(wc, 4)}
        for p, wa, wc in zip(paths, w_a, w_c)
    ]
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SOUP] Saved verified {out_m.name} ({out_m.stat().st_size/1e6:.2f} MB, to_max=0.0, 0 NaN/Inf)", flush=True)


if __name__ == "__main__":
    main()
