import json, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false" if "microsoft" in platform.release().lower() else "")
import jax, jax.numpy as jnp, numpy as np, ygoenv

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO / "ygoenv"), str(REPO), str(REPO / "tools")):
    if p not in sys.path: sys.path.insert(0, p)
os.chdir(REPO / "scripts")
from s2_eval import LoadedS2Model
from ygoai.utils import init_ygopro, load_card_priors
from p4_turn_horizon_combo import PRIORITY_COMBO_DECKS, CardMetaIndex, _cancel_action_idx

_, all_decks = init_ygopro("YGOPro-v1", "english", str(REPO / "assets/deck_md_2026"), str(REPO / "scripts/code_list.txt"), return_deck_names=True)
all_decks = sorted(all_decks)
priors = load_card_priors(str(REPO / "assets/embeddings/md_card_priors_bge_256.npz"), str(REPO / "scripts/code_list.txt"))
cmeta = CardMetaIndex(REPO)
DRAW_HT_CIDS = {cmeta.code_to_cid[c] for c in (23434538, 42141493) if c in cmeta.code_to_cid}  # Maxx C, Fuwalos

def load_m(stem):
    cp = REPO / "checkpoints" / f"{stem}.flax_model"
    mp = REPO / "checkpoints" / f"{stem}_meta.json"
    return LoadedS2Model("s2", cp, priors=priors, meta=json.loads(mp.read_text(encoding="utf-8")), deck_hint=all_decks[0])

def probe_split(model, decks_list, solitaire=False, n_deals=6, seed_base=88000):
    sfn = model.build_step_fn(stochastic=False)
    res = {}
    all_ed_clean, all_ed_ht, all_wr_clean, all_wr_ht = [], [], [], []
    for di, d1 in enumerate(decks_list):
        d2 = all_decks[(di * 3 + 5) % len(all_decks)]
        env = ygoenv.make(task_id="YGOPro-v1", env_type="gymnasium", num_envs=n_deals, num_threads=6,
                          seed=seed_base + di * 29, deck1=d1, deck2=d2,
                          max_options=model.max_options, max_cards=model.max_cards, n_history_actions=model.n_history_actions,
                          play_mode="self", timeout=2500, oppo_info=False, prune_lossless=True, skip_oppo_hidden_tokens=True,
                          deck_order_critic=False, choose_turn_order=True, public_event_history=True)
        obs, info = env.reset()
        tp = np.asarray(info["to_play"], dtype=np.int32)
        r0 = jax.device_put(model.agent.init_rnn_state(n_deals))
        r1 = jax.device_put(model.agent.init_rnn_state(n_deals))
        k0, k1 = jax.random.PRNGKey(seed_base + di), jax.random.PRNGKey(seed_base + di + 1)
        dones = np.zeros(n_deals, dtype=np.bool_)
        coll = np.zeros(n_deals, dtype=np.bool_)
        init_ed = np.full(n_deals, -1, dtype=np.int32)
        t1_ed = np.zeros(n_deals, dtype=np.int32)
        t1_sn = np.zeros(n_deals, dtype=np.bool_)
        hit_draw_ht = np.zeros(n_deals, dtype=np.bool_)
        wins = np.full(n_deals, 0.5, dtype=np.float32)
        for _ in range(1200):
            if np.all(coll): break
            g = np.asarray(obs["global_"], dtype=np.int32)
            a_arr = np.asarray(obs["actions_"], dtype=np.int32)
            no_arr = np.asarray(info["num_options"], dtype=np.int32)
            is_0 = (tp == 0)
            r0n, a0, k0 = sfn(obs, r0, jnp.asarray(dones), k0)
            r1n, a1, k1 = sfn(obs, r1, jnp.asarray(dones), k1)
            m0 = jnp.asarray(is_0)[:, None]
            r0 = jax.tree.map(lambda n, o: jnp.where(m0, n, o), r0n, r0)
            r1 = jax.tree.map(lambda n, o: jnp.where(m0, o, n), r1n, r1)
            acts = np.zeros(n_deals, dtype=np.int32)
            for i in range(n_deals):
                if coll[i]: continue
                turn_i = int(g[i, 4])
                if init_ed[i] < 0 and turn_i >= 1:
                    init_ed[i] = int(g[i, 14]) if is_0[i] else int(g[i, 21])
                if not t1_sn[i] and turn_i >= 2:
                    t1_sn[i] = True
                    p0_ed = int(g[i, 14]) if is_0[i] else int(g[i, 21])
                    t1_ed[i] = max(0, (int(init_ed[i]) if init_ed[i] >= 0 else 15) - p0_ed)
                if turn_i == 0 and int(no_arr[i]) == 2:
                    acts[i] = 0 if is_0[i] else 1
                elif is_0[i]:
                    acts[i] = int(a0[i])
                else:
                    if turn_i == 1 and solitaire:
                        acts[i] = _cancel_action_idx(a_arr[i], int(no_arr[i]))
                    else:
                        acts[i] = int(a1[i])
                        if turn_i == 1 and int(a_arr[i, acts[i], 4]) == 8:
                            cid = int(a_arr[i, acts[i], 1]) * 256 + int(a_arr[i, acts[i], 2])
                            if cid in DRAW_HT_CIDS:
                                hit_draw_ht[i] = True
            obs, rew, term, trunc, info = env.step(acts)
            tp_n = np.asarray(info["to_play"], dtype=np.int32)
            dones = np.logical_or(term, trunc)
            for i in range(n_deals):
                if dones[i] and not coll[i]:
                    coll[i] = True
                    rv = float(rew[i])
                    if abs(rv) > 1e-6:
                        wins[i] = 1.0 if ((int(tp[i]) if rv > 0 else (1 - int(tp[i]))) == 0) else 0.0
            tp = tp_n
        env.close()
        res[d1] = (float(t1_ed.mean()), float(wins.mean()), int(hit_draw_ht.sum()))
        for i in range(n_deals):
            if hit_draw_ht[i]:
                all_ed_ht.append(int(t1_ed[i])); all_wr_ht.append(float(wins[i]))
            else:
                all_ed_clean.append(int(t1_ed[i])); all_wr_clean.append(float(wins[i]))
    return res, all_ed_clean, all_wr_clean, all_ed_ht, all_wr_ht

if __name__ == "__main__":
    for stem in ("s3_real_6l_750m", "s3_real_6l_750m_exit_s1", "s3_real_6l_750m_exit_s2"):
        m = load_m(stem)
        r_sol, ec_s, wc_s, _, _ = probe_split(m, PRIORITY_COMBO_DECKS, solitaire=True, n_deals=6)
        r_liv, ec_l, wc_l, eh_l, wh_l = probe_split(m, PRIORITY_COMBO_DECKS, solitaire=False, n_deals=6)
        print(f"\n=== {stem} (10 Priority Combo Decks x 6 deals) ===")
        print(f"  SOLITAIRE T1 : MEAN ED={np.mean(ec_s):.2f} | G1_WR={np.mean(wc_s):.3f}")
        print(f"  LIVE NO-MAXXC: N={len(ec_l)} MEAN ED={np.mean(ec_l) if ec_l else 0:.2f} | G1_WR={np.mean(wc_l) if wc_l else 0:.3f}")
        print(f"  LIVE UNDER-MC: N={len(eh_l)} MEAN ED={np.mean(eh_l) if eh_l else 0:.2f} | G1_WR={np.mean(wh_l) if wh_l else 0:.3f}")
        for d in PRIORITY_COMBO_DECKS:
            print(f"    {d:16s}: Sol_ED={r_sol[d][0]:4.2f} (WR={r_sol[d][1]:.2f}) | Live_ED={r_liv[d][0]:4.2f} (WR={r_liv[d][1]:.2f}, MC_hits={r_liv[d][2]}/6)")
