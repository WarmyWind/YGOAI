#!/usr/bin/env python3
"""Unbiased all-game tree_v2 ExIt shard generator (zero survivor bias, zero ED oracle).

Plays complete games (both sides running MultiDepthTreeSearchAgent, strictly oppo_info=False)
across canonical and/or Open-World decks. Records every triggered tactical search state
(wins, losses, and draws alike) in the exact 14-key .npz schema consumed by
cleanba_p3_league.py::sync_search_shards(), with:
  - pi_search: tree_v2 ExIt soft improvement target (unmodified by ED/recipe heuristics)
  - v_search:  on-pi expected Q value sum(pi[c] * Q[c]) (avoids optimistic max bias)
  - z_outcome: exact game outcome from acting player's POV in {-1.0, 0.0, +1.0}
"""
import argparse
import concurrent.futures
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "microsoft" in platform.release().lower():
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false",
    )

import numpy as np
from ygoenv.ygopro.ygopro_ygoenv import YGOSearchSession
from ygoai.utils import init_ygopro, load_card_priors

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from p3_search_eval import build_p3_search_agent
from p4_turn_horizon_combo import ShardBuffer


def _extract_rstate_1d(rs) -> np.ndarray:
    arr = np.asarray(rs[0] if isinstance(rs, (tuple, list)) else rs, dtype=np.float32)
    return arr[0].copy() if arr.ndim == 2 else arr.reshape(-1).copy()


def _load_deck_pool(deck_dir: Path, deck_names: List[str], canon_names: List[str]):
    canon_set = set(canon_names)
    name_to_idx = {n: i for i, n in enumerate(canon_names)}
    pool = []
    for dn in deck_names:
        if dn in name_to_idx:
            arch_idx = name_to_idx[dn]
        else:
            base = dn.split("_r")[0]
            arch_idx = name_to_idx.get(base, -1)
        if arch_idx >= 0:
            pool.append((dn, arch_idx))
    return pool if pool else [(dn, i) for i, dn in enumerate(deck_names)]


def _compute_on_pi_v(pi_search: np.ndarray, meta: dict, v_fallback: float) -> float:
    qs = meta.get("q_scores")
    cs = meta.get("cand_acts")
    if qs and cs and len(qs) == len(cs):
        p_c = np.asarray([pi_search[int(a)] for a in cs], dtype=np.float64)
        s = float(p_c.sum())
        if s > 1e-8:
            return float(np.sum((p_c / s) * np.asarray(qs, dtype=np.float64)))
    return float(v_fallback)


def play_selfplay_tree_game(
    sess: YGOSearchSession,
    agent,
    d0: str,
    d1: str,
    i0: int,
    i1: int,
    seed: int,
    rng: np.random.Generator,
    max_opts: int,
    gumbel_temp: float,
    gumbel_max_turn: int,
):
    obs, info = sess.reset(d0, d1, fixed_seed=seed)
    rs = [agent.init_rnn_state(1), agent.init_rnn_state(1)]
    done = False
    pending = []  # (rec_tuple, v_s, tp)
    n_steps = 0
    n_trig = 0
    n_dis = 0
    n_align_ok = 0
    n_align_tot = 0
    sms_list: List[float] = []
    stages: Dict[str, int] = {}
    deck_pair = np.asarray([i0, i1], dtype=np.int32)

    while not done:
        tp = int(info["to_play"])
        n_opts = int(info["num_options"])
        rs_pre = rs[tp]
        turn_now = int(info.get("turn", int(obs["global_"][4]))) if "global_" in obs else 0
        gt = gumbel_temp if (gumbel_temp > 0.0 and turn_now <= gumbel_max_turn) else 0.0
        rs_next, act, pi_s, v_s, meta = agent.select_action(
            sess, obs, rs_pre, done, tp, n_opts, rng, gumbel_temp=gt
        )
        rs[tp] = rs_next
        n_steps += 1
        st_k = str(meta.get("stage", "none"))
        stages[st_k] = stages.get(st_k, 0) + 1
        if meta.get("triggered", False):
            n_trig += 1
            sms_list.append(float(meta.get("search_ms", 0.0)))
            chosen_a = int(meta.get("chosen_act", -1))
            greedy_a = int(meta.get("greedy_act", -1))
            if chosen_a != greedy_a:
                n_dis += 1
            msg_id = int(obs["actions_"][0, 3])
            if msg_id not in (5, 11) and n_opts >= 2:
                pi_pad = np.zeros((max_opts,), dtype=np.float32)
                k_copy = min(len(pi_s), max_opts)
                pi_pad[:k_copy] = np.asarray(pi_s[:k_copy], dtype=np.float32)
                if float(pi_pad.sum()) > 0.5 and bool(np.all(np.isfinite(pi_pad))):
                    pi_pad /= float(pi_pad.sum())
                    if chosen_a >= 0 and chosen_a < max_opts:
                        n_align_tot += 1
                        if int(np.argmax(pi_pad)) == chosen_a:
                            n_align_ok += 1
                    pi_leg_raw = meta.get("pi_search_legacy")
                    pi_leg_pad = np.zeros((max_opts,), dtype=np.float16)
                    if pi_leg_raw is not None:
                        kl_c = min(len(pi_leg_raw), max_opts)
                        pl_tmp = np.asarray(pi_leg_raw[:kl_c], dtype=np.float32)
                        if float(pl_tmp.sum()) > 0.5 and bool(np.all(np.isfinite(pl_tmp))):
                            pl_tmp = pl_tmp / float(pl_tmp.sum())
                            pi_leg_pad[:kl_c] = pl_tmp.astype(np.float16)
                    else:
                        pi_leg_pad[:] = pi_pad.astype(np.float16)
                    qs_meta = meta.get("q_scores") or []
                    qs_sorted = sorted((float(q) for q in qs_meta), reverse=True)
                    q_best = np.float32(qs_sorted[0]) if qs_sorted else np.float32(v_s)
                    q_second = np.float32(qs_sorted[1]) if len(qs_sorted) >= 2 else q_best
                    p_sorted = np.sort(pi_pad)[::-1]
                    t2_margin = np.float32(meta.get("top2_margin", float(p_sorted[0] - p_sorted[1]) if len(p_sorted) >= 2 else float(p_sorted[0])))
                    dyn = obs["dyn_"].copy() if "dyn_" in obs else np.zeros((48,), dtype=np.uint8)
                    ce = obs["card_ext_"].copy() if "card_ext_" in obs else np.zeros((obs["cards_"].shape[0], 16), dtype=np.uint8)
                    rs_1d = _extract_rstate_1d(rs_pre)
                    v_pi = _compute_on_pi_v(pi_pad, meta, v_s)
                    if np.isfinite(v_pi) and bool(np.all(np.isfinite(rs_1d))):
                        rec = (
                            obs["cards_"].copy(), obs["global_"].copy(), dyn,
                            obs["actions_"].copy(), obs["h_actions_"].copy(), obs["mask_"].copy(),
                            rs_1d, pi_pad, deck_pair, np.int32(tp), ce,
                        )
                        extra_meta = {
                            "pi_search_legacy": pi_leg_pad,
                            "chosen_act": np.int32(chosen_a),
                            "greedy_act": np.int32(greedy_a),
                            "top2_margin": t2_margin,
                            "q_best": q_best,
                            "q_second": q_second,
                        }
                        pending.append((rec, float(np.clip(v_pi, -1.0, 1.0)), tp, extra_meta))
        obs, _rew, done, info = sess.step(act)

    winner = int(info.get("winner", -1))
    is_draw = winner not in (0, 1)
    return pending, winner, is_draw, n_steps, n_trig, n_dis, sms_list, stages, n_align_ok, n_align_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", default="")
    ap.add_argument("--deck-dir", default="../assets/deck_md_2026_rand_train_v2")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--target-samples", type=int, default=20000)
    ap.add_argument("--max-games", type=int, default=5000)
    ap.add_argument("--max-minutes", type=float, default=240.0)
    ap.add_argument("--seed-offset", type=int, default=300000)
    ap.add_argument("--flush-every", type=int, default=20)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1, help="Concurrent game threads overlapping C++ branch ops (GIL-released) with TPU/GPU forward passes")
    ap.add_argument("--search-mode", type=str, default="tree_v2", choices=["tree_v2", "puct_v1", "tree_v3_sh", "tree_v3_hybrid"])
    ap.add_argument("--m-cand", type=int, default=4)
    ap.add_argument("--k-worlds", type=int, default=4)
    ap.add_argument("--k-t1", type=int, default=0, help="Optional Turn-1 Going-1st world count override (0=same as --k-worlds)")
    ap.add_argument("--tree-forks", type=int, default=4)
    ap.add_argument("--tree-plies", type=int, default=6)
    ap.add_argument("--fork-tau", type=float, default=0.88)
    ap.add_argument("--m-keep", type=int, default=3)
    ap.add_argument("--k-screen", type=int, default=4)
    ap.add_argument("--screen-forks", type=int, default=2)
    ap.add_argument("--screen-plies", type=int, default=6)
    ap.add_argument("--c-prior-s1", type=float, default=0.055)
    ap.add_argument("--cvar-tail-k", type=int, default=2)
    ap.add_argument("--enable-3way-fork", action="store_true", default=False)
    ap.add_argument("--three-way-scope", type=str, default="", choices=["", "none", "non_t1", "all"])
    ap.add_argument("--t1-strict-cvar", action="store_true", default=False)
    ap.add_argument("--fork3-p12-thresh", type=float, default=0.85)
    ap.add_argument("--fork3-p3-min", type=float, default=0.08)
    ap.add_argument("--puct-waves", type=int, default=8)
    ap.add_argument("--c-puct", type=float, default=1.15)
    ap.add_argument("--fpu-reduction", type=float, default=0.15)
    ap.add_argument("--max-children", type=int, default=4)
    ap.add_argument("--forced-tau", type=float, default=0.94)
    ap.add_argument("--max-forced-chain", type=int, default=6)
    ap.add_argument("--max-total-plies", type=int, default=24)
    ap.add_argument("--max-total-branches", type=int, default=224)
    ap.add_argument("--tau-p", type=float, default=0.80)
    ap.add_argument("--tau-m", type=float, default=0.45)
    ap.add_argument("--tau-h", type=float, default=0.40)
    ap.add_argument("--c-prior", type=float, default=0.04)
    ap.add_argument("--exit-temp", type=float, default=0.035, help="Selection-aligned ExIt softmax temp over final_scores")
    ap.add_argument("--opp-pessimism", type=float, default=0.50)
    ap.add_argument("--dynamic-risk", action="store_true", default=False)
    ap.add_argument("--gumbel-temp", type=float, default=0.15)
    ap.add_argument("--gumbel-max-turn", type=int, default=4)
    ap.add_argument("--mirror-frac", type=float, default=0.15)
    ap.add_argument("--max-root-abs-v", type=float, default=0.92)
    ap.add_argument("--max-replay-ms", type=float, default=450.0)
    ap.add_argument("--no-skip-place-pos", action="store_true", default=False)
    ap.add_argument("--boost-decks", type=str, default="ClownCrew,Lunalight,Yummy,SkyStriker,Maliss,Dracotail")
    ap.add_argument("--boost-mult", type=float, default=1.30)
    ap.add_argument("--canon-frac", type=float, default=0.35)
    ap.add_argument("--canon-deck-dir", default="../assets/deck_md_2026")
    ap.add_argument("--no-choose-turn-order", action="store_true")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo / "scripts")
    ckpt_p = (repo / "scripts" / args.ckpt).resolve() if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    meta_p = Path(args.meta) if args.meta else (ckpt_p.parent / f"{ckpt_p.stem}_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    deck_dir = (repo / "scripts" / args.deck_dir).resolve() if not Path(args.deck_dir).is_absolute() else Path(args.deck_dir)
    _, deck_names = init_ygopro("YGOPro-v1", "english", str(deck_dir), str(repo / "scripts/code_list.txt"), return_deck_names=True)
    deck_names = sorted(deck_names)
    canon_names = list(meta.get("deck_names") or deck_names)
    pool = _load_deck_pool(deck_dir, deck_names, canon_names)
    canon_set = set(canon_names)
    canon_pool = [x for x in pool if x[0] in canon_set] or pool
    var_pool = [x for x in pool if x[0] not in canon_set] or pool

    canon_dir = (repo / "scripts" / args.canon_deck_dir).resolve()
    sampler_dir = canon_dir if canon_dir.exists() else deck_dir
    prior_p = (repo / "scripts" / meta.get("prior_file", "../assets/embeddings/md_card_priors_bge_256.npz")).resolve()
    priors = load_card_priors(str(prior_p), str(repo / "scripts/code_list.txt"))
    skip_ids = () if args.no_skip_place_pos else (5, 11)
    agent = build_p3_search_agent(
        repo, ckpt_p, priors, args.tau_p, args.tau_m, args.tau_h, 2.0,
        deck_dir=sampler_dir, meta=meta, search_mode=args.search_mode,
        m_cand=args.m_cand, k_worlds=args.k_worlds, k_t1=args.k_t1,
        tree_forks=args.tree_forks, tree_plies=args.tree_plies,
        fork_tau=args.fork_tau, c_prior=args.c_prior, opp_pessimism=args.opp_pessimism,
        exit_temp=args.exit_temp,
        max_root_abs_v=args.max_root_abs_v, max_replay_ms=args.max_replay_ms,
        skip_msg_ids=skip_ids, dynamic_risk=args.dynamic_risk,
        m_keep=args.m_keep, k_screen=args.k_screen, screen_plies=args.screen_plies,
        puct_waves=args.puct_waves, c_puct=args.c_puct, fpu_reduction=args.fpu_reduction,
        max_children=args.max_children, forced_tau=args.forced_tau,
        max_forced_chain=args.max_forced_chain, max_total_plies=args.max_total_plies,
        max_total_branches=args.max_total_branches,
        screen_forks=args.screen_forks, c_prior_s1=args.c_prior_s1,
        cvar_tail_k=args.cvar_tail_k, enable_3way_fork=args.enable_3way_fork,
        three_way_scope=args.three_way_scope, t1_strict_cvar=args.t1_strict_cvar,
        fork3_p12_thresh=args.fork3_p12_thresh, fork3_p3_min=args.fork3_p3_min,
    )
    n_opts = int(meta.get("max_options", 96))
    n_cards = int(meta.get("max_cards", 64))
    n_hist = int(meta.get("n_history_actions", 64))
    n_workers = max(1, int(args.num_workers))
    n_thr = args.num_threads if args.num_threads > 0 else max(2, min(12, (os.cpu_count() or 4) // n_workers))

    def _make_sess():
        return YGOSearchSession(
            pool[0][0], pool[0][0], max_options=n_opts, max_cards=n_cards, n_history_actions=n_hist,
            prune_lossless=True, skip_oppo_hidden_tokens=True, num_threads=n_thr, max_steps=1000,
            choose_turn_order=not args.no_choose_turn_order, public_event_history=True,
            deck_order_critic=bool(meta.get("deck_order_critic", False)), deck_order_top_k=8,
        )

    out_npz = (repo / "scripts" / args.out_npz).resolve() if not Path(args.out_npz).is_absolute() else Path(args.out_npz)
    sum_p = (repo / "scripts" / args.summary_json).resolve() if not Path(args.summary_json).is_absolute() else Path(args.summary_json)
    buf = ShardBuffer(out_npz)
    t0 = time.perf_counter()
    tot_steps = tot_trig = tot_dis = n_draws = n_games = tot_align_ok = tot_align_tot = 0
    all_sms: List[float] = []
    stage_tot: Dict[str, int] = {}
    lock = threading.Lock()
    next_g = [0]
    boost_set = {x.strip() for x in args.boost_decks.split(",") if x.strip()}
    boost_m = max(1.0, float(args.boost_mult))
    def _pool_probs(sub_pool):
        w = np.asarray(
            [boost_m if (dn.split("_r")[0] in boost_set) else 1.0 for dn, _ in sub_pool],
            dtype=np.float64,
        )
        return w / float(w.sum())
    canon_probs = _pool_probs(canon_pool)
    var_probs = _pool_probs(var_pool)
    print(f"[TreeV2Shards] ckpt={ckpt_p.name} pool={len(pool)} m={args.m_cand} k={args.k_worlds} F={args.tree_forks} plies={args.tree_plies} c_prior={args.c_prior} exit_t={args.exit_temp} max_replay_ms={args.max_replay_ms} skip_msg_ids={skip_ids} boost={sorted(boost_set)}x{boost_m:.2f} workers={n_workers} thr/w={n_thr} target={args.target_samples} max_min={args.max_minutes}", flush=True)

    def _run_worker(w_idx: int):
        nonlocal tot_steps, tot_trig, tot_dis, n_draws, n_games, tot_align_ok, tot_align_tot
        sess_w = _make_sess()
        rng_w = np.random.default_rng(args.seed_offset + w_idx * 1000003)
        while True:
            with lock:
                elapsed = time.perf_counter() - t0
                if buf.n_search >= args.target_samples or elapsed >= args.max_minutes * 60.0 or next_g[0] >= args.max_games:
                    break
                g_idx = next_g[0]
                next_g[0] += 1
            if rng_w.random() < args.canon_frac:
                d0, i0 = canon_pool[int(rng_w.choice(len(canon_pool), p=canon_probs))]
            else:
                d0, i0 = var_pool[int(rng_w.choice(len(var_pool), p=var_probs))]
            if rng_w.random() < args.mirror_frac:
                d1, i1 = d0, i0
            else:
                if rng_w.random() < args.canon_frac:
                    d1, i1 = canon_pool[int(rng_w.choice(len(canon_pool), p=canon_probs))]
                else:
                    d1, i1 = var_pool[int(rng_w.choice(len(var_pool), p=var_probs))]
            seed = args.seed_offset + g_idx * 997 + 17
            pending, winner, is_draw, ns, nt, nd, sms, stages, a_ok, a_tot = play_selfplay_tree_game(
                sess_w, agent, d0, d1, i0, i1, seed, rng_w, n_opts, args.gumbel_temp, args.gumbel_max_turn
            )
            with lock:
                for rec, v_s, tp, ex_meta in pending:
                    z_out = 0.0 if is_draw else (1.0 if winner == tp else -1.0)
                    buf.add_records([rec], v_s, z_out, is_search=1, tag="t1", extra=ex_meta)
                n_games += 1
                n_draws += int(is_draw)
                tot_steps += ns; tot_trig += nt; tot_dis += nd
                tot_align_ok += a_ok; tot_align_tot += a_tot
                all_sms.extend(sms)
                for sk, sv in stages.items():
                    stage_tot[sk] = stage_tot.get(sk, 0) + sv
                if n_games <= 3 or n_games % 5 == 0:
                    el = time.perf_counter() - t0
                    rate = buf.n_search / max(el, 1e-3)
                    ms = float(np.mean(all_sms[-200:])) if all_sms else 0.0
                    print(f"  [g={n_games:4d}] {d0[:14]:14s} vs {d1[:14]:14s} | S={buf.n_search}/{args.target_samples} (+{len(pending):2d}) trig={tot_trig}/{tot_steps} dis={tot_dis} ms={ms:.0f} {rate:.2f}S/s {el:.1f}s", flush=True)
                if n_games % max(1, args.flush_every) == 0:
                    buf.flush(tag=f"g{n_games}")

    if n_workers == 1:
        _run_worker(0)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_worker, w) for w in range(n_workers)]
            for f in futs:
                f.result()

    buf.flush(tag="final")
    vs = np.asarray(buf.cols["v_search"], dtype=np.float64)
    zs = np.asarray(buf.cols["z_outcome"], dtype=np.float64)
    corr = float(np.corrcoef(vs, zs)[0, 1]) if (len(vs) > 2 and np.std(vs) > 1e-8 and np.std(zs) > 1e-8) else 0.0
    summary = {
        "source": f"{args.search_mode}_unbiased", "ckpt": ckpt_p.name, "deck_dir": str(deck_dir),
        "n_games": n_games, "n_draws": n_draws, "n_search": buf.n_search,
        "tot_steps": tot_steps, "tot_triggers": tot_trig, "tot_disagree": tot_dis,
        "disagree_rate": round(tot_dis / max(tot_trig, 1), 4),
        "selection_align_rate": round(tot_align_ok / max(tot_align_tot, 1), 6),
        "exit_temp": float(args.exit_temp),
        "c_prior": float(args.c_prior),
        "avg_search_ms": round(float(np.mean(all_sms)), 2) if all_sms else 0.0,
        "z_mean": round(float(zs.mean()), 4) if len(zs) else 0.0,
        "z_pos_frac": round(float((zs > 0.5).mean()), 4) if len(zs) else 0.0,
        "z_neg_frac": round(float((zs < -0.5).mean()), 4) if len(zs) else 0.0,
        "v_search_mean": round(float(vs.mean()), 4) if len(vs) else 0.0,
        "v_search_std": round(float(vs.std()), 4) if len(vs) else 0.0,
        "v_search_z_corr": round(corr, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stage_counts": stage_tot,
    }
    sum_p.parent.mkdir(parents=True, exist_ok=True)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[TreeV2Shards] SUMMARY:", json.dumps(summary), flush=True)
    print("=== TREE_V2_SHARDS_DONE ===", flush=True)


if __name__ == "__main__":
    main()
