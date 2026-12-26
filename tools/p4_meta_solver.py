#!/usr/bin/env python3
"""
M4.1 / S3-Real Out-of-Game Meta-Game Analyzer:
  - Banlist Validation & Multivariate Hypergeometric Opening-Hand Analysis (any K-deck competitive pool)
  - K x K Vectorized Paired CRN Payoff Matrix (strictly oppo_info=False, choose_turn_order, proper draw=0.5)
  - Exact Zero-Sum Nash Equilibrium, Replicator Dynamics, Alpha-Rank, and PSRO Best-Response Solver
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List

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

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(REPO_ROOT / "ygoenv"), str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from md_deck_validator import (
    canonical_code,
    load_cdb,
    load_code_list,
    load_lflist,
    parse_ydk,
    validate_deck,
)
from s2_eval import LoadedS2Model
from ygoai.deck import (
    STAPLE_CANDIDATE_CODES,
    analyze_opening_hand,
    psro_best_response,
    replicator_dynamics,
    solve_alpha_rank,
    solve_nash_zero_sum,
)
from ygoai.utils import init_ygopro, load_card_priors


def validate_staple_pool(repo: Path, limits, cdb, code_list) -> dict:
    script_dir = repo / "assets/script"
    if not script_dir.exists():
        script_dir = repo / "scripts/script"
    legal_pool = {}
    rejected = {}
    for code, meta in STAPLE_CANDIDATE_CODES.items():
        canon = canonical_code(code, cdb)
        lim = limits.get(canon, limits.get(code, 3))
        in_cdb = code in cdb
        in_cl = code in code_list
        has_lua = (not in_cl) or (code_list[code] == 0) or (script_dir / f"c{code}.lua").exists()
        if lim > 0 and in_cdb and in_cl and has_lua:
            legal_pool[str(code)] = {
                "code": code,
                "name": meta["name"],
                "role": meta["role"],
                "max_copies": int(lim),
            }
        else:
            rejected[str(code)] = {
                "code": code,
                "name": meta["name"],
                "limit": int(lim),
                "in_cdb": in_cdb,
                "in_code_list": in_cl,
                "has_lua": has_lua,
            }
    return {"legal": legal_pool, "rejected": rejected}


def eval_matchup_matrix_s2(
    model: LoadedS2Model,
    deck_names: List[str],
    seeds_per_pair: int = 8,
    seed_base: int = 94000,
    choose_turn_order: bool = True,
    stochastic: bool = False,
    max_ep_steps: int = 2000,
) -> Dict:
    """Fast vectorized K x K paired CRN matchup matrix (only computes upper triangle i <= j, mirrors symmetrically)."""
    step_fn = model.build_step_fn(stochastic=stochastic)
    K = len(deck_names)
    M = np.full((K, K), 0.5, dtype=np.float64)
    M_first = np.full((K, K), 0.5, dtype=np.float64)
    first_scores_all, second_scores_all = [], []
    total_episodes = 0
    total_draws = 0

    def _run_dir(d1: str, d2: str, pair_seed: int):
        n_envs = int(seeds_per_pair)
        env = ygoenv.make(
            task_id="YGOPro-v1",
            env_type="gymnasium",
            num_envs=n_envs,
            num_threads=min(12, n_envs),
            seed=pair_seed,
            deck1=d1,
            deck2=d2,
            max_options=model.max_options,
            max_cards=model.max_cards,
            n_history_actions=model.n_history_actions,
            play_mode="self",
            timeout=0,
            oppo_info=False,
            prune_lossless=True,
            skip_oppo_hidden_tokens=True,
            greedy_reward=False,
            deck_order_critic=False,
            choose_turn_order=choose_turn_order,
            public_event_history=model.public_event_history,
        )
        obs, info = env.reset()
        cur_first = np.asarray(info.get("first_seat", np.zeros(n_envs, dtype=np.int32)), dtype=np.int32).copy()
        tp = info["to_play"]
        r0 = jax.device_put(model.agent.init_rnn_state(n_envs))
        r1 = jax.device_put(model.agent.init_rnn_state(n_envs))
        k0 = jax.random.PRNGKey(pair_seed + 13)
        k1 = jax.random.PRNGKey(pair_seed + 37)
        dones = np.zeros(n_envs, dtype=np.bool_)
        collected = np.zeros(n_envs, dtype=np.bool_)
        s0_scores = np.full(n_envs, 0.5, dtype=np.float32)
        s0_went_first = np.zeros(n_envs, dtype=np.bool_)
        ticks = 0
        while not np.all(collected) and ticks < max_ep_steps:
            ticks += 1
            is_s0 = (tp == 0)
            r0_n, a0, k0 = step_fn(obs, r0, jnp.asarray(dones), k0)
            r1_n, a1, k1 = step_fn(obs, r1, jnp.asarray(dones), k1)
            m = jnp.asarray(is_s0)[:, None]
            r0 = jax.tree.map(lambda n, o: jnp.where(m, n, o), r0_n, r0)
            r1 = jax.tree.map(lambda n, o: jnp.where(m, o, n), r1_n, r1)
            act = np.where(is_s0, np.asarray(a0), np.asarray(a1))
            obs, rew, term, trunc, info = env.step(act)
            tp_n = info["to_play"]
            dones_n = np.logical_or(term, trunc)
            fs_now = np.asarray(info.get("first_seat", cur_first), dtype=np.int32)
            for i in range(n_envs):
                if dones_n[i] and not collected[i]:
                    collected[i] = True
                    r_val = float(rew[i])
                    if abs(r_val) < 1e-6:
                        s0_scores[i] = 0.5
                    else:
                        w_side = int(tp[i]) if r_val > 0.0 else (1 - int(tp[i]))
                        s0_scores[i] = 1.0 if w_side == 0 else 0.0
                    s0_went_first[i] = (int(cur_first[i]) == 0)
                    cur_first[i] = int(fs_now[i])
                elif not dones_n[i]:
                    cur_first[i] = int(fs_now[i])
            tp = tp_n
            dones = dones_n
        env.close()
        return s0_scores, s0_went_first

    pair_idx = 0
    for i in range(K):
        for j in range(i + 1, K):
            pseed = seed_base + pair_idx * 97
            pair_idx += 1
            sc_a, wf_a = _run_dir(deck_names[i], deck_names[j], pseed)
            sc_b, wf_b = _run_dir(deck_names[j], deck_names[i], pseed)
            # Deck i scores: sc_a (when seat 0) and (1 - sc_b) (when seat 1)
            di_scores = np.concatenate([sc_a, 1.0 - sc_b])
            di_went_first = np.concatenate([wf_a, ~wf_b])
            wr_ij = float(np.mean(di_scores))
            M[i, j] = wr_ij
            M[j, i] = 1.0 - wr_ij
            if np.any(di_went_first):
                M_first[i, j] = float(np.mean(di_scores[di_went_first]))
                first_scores_all.extend(di_scores[di_went_first].tolist())
                second_scores_all.extend((1.0 - di_scores[di_went_first]).tolist())
            if np.any(~di_went_first):
                M_first[j, i] = float(np.mean(1.0 - di_scores[~di_went_first]))
                first_scores_all.extend((1.0 - di_scores[~di_went_first]).tolist())
                second_scores_all.extend(di_scores[~di_went_first].tolist())
            total_episodes += len(di_scores)
            total_draws += int(np.sum(np.abs(di_scores - 0.5) < 1e-5))
        if (i + 1) % 4 == 0 or i == K - 1:
            print(f"  [Matrix progress] row {i + 1}/{K} | episodes={total_episodes}", flush=True)

    per_deck = {
        deck_names[i]: round(float(np.mean([M[i, j] for j in range(K) if j != i])) if K > 1 else 0.5, 4)
        for i in range(K)
    }
    return {
        "episodes": total_episodes,
        "draws": total_draws,
        "draw_rate": round(total_draws / max(1, total_episodes), 4),
        "first_win_rate": round(float(np.mean(first_scores_all)) if first_scores_all else 0.5, 4),
        "second_win_rate": round(float(np.mean(second_scores_all)) if second_scores_all else 0.5, 4),
        "payoff_matrix": {deck_names[i]: {deck_names[j]: round(float(M[i, j]), 4) for j in range(K)} for i in range(K)},
        "matchup_first": {deck_names[i]: {deck_names[j]: round(float(M_first[i, j]), 4) for j in range(K)} for i in range(K)},
        "per_deck": per_deck,
        "M_raw": M,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck-dir", type=str, default="assets/deck_md_2026")
    ap.add_argument("--prior-file", type=str, default="assets/embeddings/md_card_priors_bge_256.npz")
    ap.add_argument("--seeds-per-pair", type=int, default=8, help="Seeds per ordered direction (2*seeds per unordered pair)")
    ap.add_argument("--checkpoint", type=str, default="checkpoints/s3_real_main_33m.flax_model")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--no-choose-turn-order", action="store_true")
    ap.add_argument("--lflist", type=str, default="assets/lflist/banlist.lflist.conf")
    ap.add_argument("--out", type=str, default="runs_p4/s3_meta_analysis.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    lflist_path = repo / args.lflist
    cdb_path = repo / "assets/locale/en/cards.cdb"
    cl_path = repo / "scripts/code_list.txt"
    script_dir = repo / "assets/script" if (repo / "assets/script").exists() else (repo / "scripts/script")
    deck_dir = repo / args.deck_dir

    limits = load_lflist(lflist_path)
    cdb = load_cdb(cdb_path)
    code_list = load_code_list(cl_path)

    _, deck_names = init_ygopro(
        "YGOPro-v1", "english", str(deck_dir), str(cl_path), return_deck_names=True
    )
    deck_names = sorted(deck_names)

    # 1. Banlist + opening-hand hypergeometric profiles across all K decks
    deck_validation = {}
    hypergeom_profiles = {}
    for d in deck_names:
        ydk = deck_dir / f"{d}.ydk"
        v = validate_deck(ydk, limits, cdb, code_list, script_dir)
        deck_validation[d] = v
        main_cards, _, _ = parse_ydk(ydk)
        hypergeom_profiles[d] = analyze_opening_hand(main_cards, d, hand_size=5, n_mc=10000, seed=42)
        print(
            f"[Meta Hypergeom] {d:22s}: N={hypergeom_profiles[d]['deck_size']:2d}, "
            f"P(starter)={hypergeom_profiles[d]['p_starter_exact']:.3f}, "
            f"P(HT)={hypergeom_profiles[d]['p_ht_exact']:.3f}, valid={v['ok']}",
            flush=True,
        )

    staple_audit = validate_staple_pool(repo, limits, cdb, code_list)
    print(f"[Meta Staples] Legal 2026 pool={len(staple_audit['legal'])}, rejected={len(staple_audit['rejected'])}", flush=True)

    # 2. K x K Paired CRN Payoff Matrix (strictly oppo_info=False)
    priors = load_card_priors(str(repo / args.prior_file), str(cl_path))
    ckpt_p = repo / args.checkpoint
    meta_p = ckpt_p.parent / f"{ckpt_p.stem}_meta.json"
    meta_d = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    m_agent = LoadedS2Model("s2", ckpt_p, priors=priors, meta=meta_d, deck_hint=deck_names[0])

    t0 = time.perf_counter()
    paired_res = eval_matchup_matrix_s2(
        m_agent,
        deck_names,
        seeds_per_pair=args.seeds_per_pair,
        seed_base=94000,
        choose_turn_order=not args.no_choose_turn_order,
        stochastic=args.stochastic,
    )
    elapsed_s = time.perf_counter() - t0
    print(
        f"[Meta Matrix] {paired_res['episodes']} paired CRN games finished in {elapsed_s:.2f}s "
        f"(1st WR={paired_res['first_win_rate']:.4f}, 2nd WR={paired_res['second_win_rate']:.4f}, draws={paired_res['draws']})",
        flush=True,
    )

    K = len(deck_names)
    M = paired_res["M_raw"]
    M = 0.5 * (M + (1.0 - M.T))
    np.fill_diagonal(M, 0.5)

    # 3. Equilibrium solvers
    p_nash, nash_val, nash_exploit = solve_nash_zero_sum(M)
    p_rep, rep_exploit = replicator_dynamics(M, steps=8000, lr=0.1)
    alpha_ranks = {
        str(alpha): {deck_names[i]: round(float(pi[i]), 5) for i in range(K)}
        for alpha in (1, 5, 20, 50)
        for pi in [solve_alpha_rank(M, alpha=float(alpha), pop_size=50)]
    }
    uniform_dist = np.ones(K, dtype=np.float64) / K
    alpha20_dist = np.array([alpha_ranks["20"][d] for d in deck_names], dtype=np.float64)

    out_payload = {
        "decks": deck_names,
        "deck_dir": args.deck_dir,
        "checkpoint": args.checkpoint,
        "episodes_total": paired_res["episodes"],
        "draws": paired_res["draws"],
        "draw_rate": paired_res["draw_rate"],
        "elapsed_s": round(elapsed_s, 2),
        "overall_first_win_rate": paired_res["first_win_rate"],
        "overall_second_win_rate": paired_res["second_win_rate"],
        "deck_validation": deck_validation,
        "staple_audit": staple_audit,
        "hypergeom_profiles": hypergeom_profiles,
        "per_deck_overall": paired_res["per_deck"],
        "payoff_matrix_sym": {
            deck_names[i]: {deck_names[j]: round(float(M[i, j]), 4) for j in range(K)}
            for i in range(K)
        },
        "payoff_matrix_going_first": paired_res["matchup_first"],
        "nash_equilibrium": {
            "weights": {deck_names[i]: round(float(p_nash[i]), 5) for i in range(K)},
            "value_vs_05": round(float(nash_val), 6),
            "exploitability": round(float(nash_exploit), 6),
        },
        "replicator_dynamics": {
            "weights": {deck_names[i]: round(float(p_rep[i]), 5) for i in range(K)},
            "exploitability": round(float(rep_exploit), 6),
        },
        "alpha_rank": alpha_ranks,
        "psro_best_response": {
            "vs_nash": psro_best_response(M, p_nash, deck_names),
            "vs_uniform": psro_best_response(M, uniform_dist, deck_names),
            "vs_alpha20": psro_best_response(M, alpha20_dist, deck_names),
        },
    }

    out_p = repo / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved meta analysis to {out_p}", flush=True)
    top_nash = sorted(out_payload["nash_equilibrium"]["weights"].items(), key=lambda x: -x[1])[:8]
    print("Top Nash weights:", top_nash, flush=True)
    top_ar = sorted(out_payload["alpha_rank"]["20"].items(), key=lambda x: -x[1])[:8]
    print("Top AlphaRank(20):", top_ar, flush=True)


if __name__ == "__main__":
    main()
