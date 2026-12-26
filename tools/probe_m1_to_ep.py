#!/usr/bin/env python3
"""Measure exact M1->EP (skipping legal Battle Phase) rate on a checkpoint."""
import argparse, json, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
    if "microsoft" in platform.release().lower() else "",
)
import jax, jax.numpy as jnp, numpy as np, ygoenv

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO / "ygoenv"), str(REPO), str(REPO / "tools"), str(Path(__file__).parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(REPO / "scripts")
from probe_t1_split_xray import load_m, all_decks


def run_probe(model, n_games=40, decode="argmax", seed=88100, max_steps=1200):
    agent, avars, n_hist = model.agent, model.actor_vars, int(model.n_history_actions)
    @jax.jit
    def fwd(obs, rs, done):
        oc = dict(obs)
        if "h_actions_" in oc and oc["h_actions_"].shape[1] > n_hist:
            oc["h_actions_"] = oc["h_actions_"][:, :n_hist]
        nr, logits = agent.apply(avars, oc, rs, done, None, train=False)[:2]
        return nr, logits.astype(jnp.float32)

    rng = np.random.default_rng(seed)
    n_opp = n_ep = n_bp = n_other = draws = truncs = tot_steps = 0
    for gi in range(n_games):
        d1 = all_decks[gi % len(all_decks)]
        d2 = all_decks[(gi * 7 + 3) % len(all_decks)]
        env = ygoenv.make(
            task_id="YGOPro-v1", env_type="gymnasium", num_envs=1, num_threads=1,
            seed=seed + gi * 31, deck1=d1, deck2=d2,
            max_options=model.max_options, max_cards=model.max_cards,
            n_history_actions=model.n_history_actions, play_mode="self",
            timeout=max_steps, oppo_info=False, prune_lossless=True,
            skip_oppo_hidden_tokens=True, deck_order_critic=False,
            choose_turn_order=False, public_event_history=True,
        )
        obs, _ = env.reset()
        rs = jax.device_put(agent.init_rnn_state(1))
        done = jnp.zeros(1, dtype=jnp.bool_)
        for _ in range(max_steps):
            rs, logits = fwd(obs, rs, done)
            nopt = int((obs["actions_"][0, :, 3] != 0).sum())
            if nopt <= 0:
                break
            l_np = np.asarray(logits[0, :nopt], dtype=np.float64)
            if decode == "argmax":
                act = int(np.argmax(l_np))
            else:
                z = l_np - np.max(l_np)
                p = np.exp(z) / np.sum(np.exp(z))
                act = int(rng.choice(nopt, p=p))
            acts = obs["actions_"][0, :nopt]
            if int(acts[0, 3]) == 1:
                phases = set(int(x) for x in acts[:, 7])
                if 1 in phases and 3 in phases:
                    n_opp += 1
                    ph = int(acts[act, 7])
                    if ph == 3:
                        n_ep += 1
                    elif ph == 1:
                        n_bp += 1
                    else:
                        n_other += 1
            obs, rew, term, trunc, _ = env.step(np.array([act], dtype=np.int32))
            tot_steps += 1
            done = jnp.array([bool(term[0] or trunc[0])], dtype=jnp.bool_)
            if bool(term[0] or trunc[0]):
                if bool(trunc[0]):
                    truncs += 1
                elif float(rew[0]) == 0.0:
                    draws += 1
                break
        env.close()
    return {
        "decode": decode, "n_games": n_games, "tot_steps": tot_steps,
        "mean_steps": round(tot_steps / max(1, n_games), 1),
        "draws": draws, "truncs": truncs,
        "m1_bp_ep_both_legal": n_opp, "chose_ep": n_ep, "chose_bp": n_bp,
        "chose_other": n_other,
        "m1_to_ep_rate": round(n_ep / max(1, n_opp), 5),
        "m1_to_bp_rate": round(n_bp / max(1, n_opp), 5),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True)
    ap.add_argument("--n-games", type=int, default=40)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    m = load_m(args.stem)
    res = {
        "stem": args.stem,
        "argmax": run_probe(m, n_games=args.n_games, decode="argmax", seed=88100),
        "sample": run_probe(m, n_games=args.n_games, decode="sample", seed=89100),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")

