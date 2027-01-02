#!/usr/bin/env bash
set -euo pipefail

# Local $0 RTX 3090 Second-Generation Convex-Basin Model Soup Tournament (Soup-2A vs Soup-2B):
#   Soup-A <-> R9-SoupA actor rel_L2 = 0.02207 (exact same golden basin radius as B_p01 <-> R7v2_BR = 0.02112!)
#   - Soup-2A (50/50): 0.50*Soup-A + 0.50*R9-SoupA actor | 0.35*Soup-A + 0.35*R9-SoupA + 0.30*R7-v2 critic
#   - Soup-2B (3-Way Equal Centroid = 1/3 B_p01 + 1/3 R7v2_BR + 1/3 R9-SoupA):
#                     0.6667*Soup-A + 0.3333*R9-SoupA actor | 0.35*Soup-A + 0.35*R9-SoupA + 0.30*R7-v2 critic
# Evaluates BOTH on Closed-20 640g argmax + 400g CTO-ON argmax + 240g OW_v3 dual-mode vs W14,
# picks the stronger all-around winner, and chains the complete 5-part local Iron Gate!

REPO="${YGO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${YGO_PY:-python3}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"

cd "$REPO"
SOUPA="checkpoints/s4_d512_soupA_bp01_r7v2br_ws16.flax_model"
R9="checkpoints/s4_d512_r9_soupa_190k_12m_3090_ws16.flax_model"
R7V2="checkpoints/s4_d512_r7v2_bp01_qregret_16m_ws16.flax_model"
W14="../checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model"

echo "=== [BUILD SOUP-2A: 50/50 Soup-A + R9-SoupA (actor), 35/35/30 R7v2-cal (critic)] ==="
JAX_PLATFORMS=cpu "$PY" -u tools/model_soup.py \
  --ckpts "$SOUPA" "$R9" "$R7V2" \
  --weights 0.50 0.50 0.00 \
  --critic-weights 0.35 0.35 0.30 \
  --out-stem s4_d512_soup2A_soupa_r9_50_50

echo "=== [BUILD SOUP-2B: 3-Way Equal Centroid 2/3 Soup-A + 1/3 R9-SoupA (actor), 35/35/30 R7v2-cal (critic)] ==="
JAX_PLATFORMS=cpu "$PY" -u tools/model_soup.py \
  --ckpts "$SOUPA" "$R9" "$R7V2" \
  --weights 0.6667 0.3333 0.00 \
  --critic-weights 0.35 0.35 0.30 \
  --out-stem s4_d512_soup2B_3way_eq

cd "$REPO/scripts"
for BASE in s4_d512_soup2A_soupa_r9_50_50 s4_d512_soup2B_3way_eq; do
  STEM="${BASE}_ws16"
  echo "=== [TOURNAMENT 640g ARGMAX vs W14 + 400ep DIAG: ${STEM}] ==="
  "$PY" -u ../tools/s2_eval.py \
    --main-ckpt "../checkpoints/${STEM}.flax_model" \
    --meta "../checkpoints/${STEM}_meta.json" \
    --wave2-ckpt "${W14}" \
    --wave1-ckpt "" --exp3-ckpt "" \
    --skip-bots --decode-mode argmax --diag-mode self \
    --pairs-main 10 --mirror-pairs 6 --pairs-sec 0 \
    --diag-episodes 400 --toggle-domain-rand --no-choose-turn-order \
    --seed-base-offset 180000 \
    --out-json "../runs_s2/eval_${BASE}_tourney_canon_argmax.json"

  echo "=== [TOURNAMENT CTO-ON 400g ARGMAX vs W14: ${STEM}] ==="
  "$PY" -u ../tools/s2_eval.py \
    --main-ckpt "../checkpoints/${STEM}.flax_model" \
    --meta "../checkpoints/${STEM}_meta.json" \
    --wave2-ckpt "${W14}" \
    --wave1-ckpt "" --exp3-ckpt "" \
    --skip-bots --skip-diag --decode-mode argmax \
    --pairs-main 10 --mirror-pairs 0 --pairs-sec 0 \
    --toggle-domain-rand --seed-base-offset 185000 \
    --out-json "../runs_s2/eval_${BASE}_cto_on_argmax.json"

  echo "=== [TOURNAMENT OW_v3 240g DUAL-MODE vs W14 + 400ep OW DIAG: ${STEM}] ==="
  "$PY" -u ../tools/eval_openworld_heldout.py \
    --ckpt-a "checkpoints/${STEM}.flax_model" \
    --ckpt-b "checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model" \
    --manifest assets/deck_md_2026_rand_manifest_v3.json \
    --deck-dir assets/deck_md_2026 \
    --num-pairs 120 --diag-episodes 400 --toggle-domain-rand --no-choose-turn-order \
    --seed-base 89000 \
    --out "runs_s2/eval_${BASE}_ow_v3_both.json"
done

WINNER_STEM=$(REPO="$REPO" JAX_PLATFORMS=cpu "$PY" - <<'PYWIN'
import json, os
from pathlib import Path
root = Path(os.environ["REPO"]) / "runs_s2"
best_s, best_sc = "", -1.0
for base in ("s4_d512_soup2A_soupa_r9_50_50", "s4_d512_soup2B_3way_eq"):
    d1 = json.loads((root / f"eval_{base}_tourney_canon_argmax.json").read_text())
    d2 = json.loads((root / f"eval_{base}_cto_on_argmax.json").read_text())
    d3 = json.loads((root / f"eval_{base}_ow_v3_both.json").read_text())
    w = n = 0.0
    for d in (d1, d2):
        for mv in d.get("matchups", {}).values():
            w += mv["wins"] + 0.5 * mv.get("draws", 0)
            n += mv["wins"] + mv["losses"] + mv.get("draws", 0)
    wr_c = w / max(1.0, n)
    ow_a = float(d3["h2h_argmax"]["wr_20d"])
    ow_s = float(d3["h2h_sample"]["wr_20d"])
    # Combined 1,280g argmax + OW sample balance score
    sc = 0.65 * wr_c + 0.20 * ow_a + 0.15 * ow_s
    print(f"[SOUP2-RANK] {base}: 1,040g_canon={wr_c*100:.2f}% ({w}/{n}) | OW_arg={ow_a*100:.2f}% | OW_smp={ow_s*100:.2f}% | score={sc:.5f}", flush=True)
    if sc > best_sc:
        best_sc, best_s = sc, base
print(best_s)
PYWIN
)
WIN_BASE=$(echo "$WINNER_STEM" | tail -n 1)
echo "$WINNER_STEM"
echo "=== [WINNER REMAINING IRON GATE (M1->EP + T1 X-Ray + Dual-Mode Canon/bt2/W13): ${WIN_BASE}] ==="

"$PY" -u ../tools/probe_m1_to_ep.py \
  --stem "${WIN_BASE}_ws16" --n-games 40 \
  --out-json "../runs_s2/m1ep_${WIN_BASE}.json"

PYTHONPATH="${REPO}/ygoenv:${REPO}:${REPO}/tools:${PYTHONPATH:-}" "$PY" -u - "${WIN_BASE}" <<'PYXRAY'
import json, sys
from pathlib import Path
import numpy as np
from probe_t1_split_xray import load_m, probe_split, PRIORITY_COMBO_DECKS, all_decks

stem = sys.argv[1]
m = load_m(f"{stem}_ws16")
other10 = [d for d in all_decks if d not in PRIORITY_COMBO_DECKS]
r_sol, ec_s, wc_s, _, _ = probe_split(m, PRIORITY_COMBO_DECKS, solitaire=True, n_deals=8, seed_base=88000)
r_liv, ec_l, wc_l, eh_l, wh_l = probe_split(m, PRIORITY_COMBO_DECKS, solitaire=False, n_deals=8, seed_base=88000)
_, ec_o, wc_o, eh_o, wh_o = probe_split(m, other10, solitaire=False, n_deals=8, seed_base=89000)
all_ht_ed = list(eh_l) + list(eh_o)
all_ht_wr = list(wh_l) + list(wh_o)
out = {
    "stem": f"{stem}_ws16",
    "solitaire_prio10": {"n": len(ec_s), "mean_ed": float(np.mean(ec_s)) if ec_s else 0.0, "wr": float(np.mean(wc_s)) if wc_s else 0.0},
    "live_nomc_prio10": {"n": len(ec_l), "mean_ed": float(np.mean(ec_l)) if ec_l else 0.0, "wr": float(np.mean(wc_l)) if wc_l else 0.0},
    "live_undermc_prio10": {"n": len(eh_l), "mean_ed": float(np.mean(eh_l)) if eh_l else 0.0, "wr": float(np.mean(wh_l)) if wh_l else 0.0},
    "live_nomc_other10": {"n": len(ec_o), "mean_ed": float(np.mean(ec_o)) if ec_o else 0.0, "wr": float(np.mean(wc_o)) if wc_o else 0.0},
    "live_undermc_all20": {"n": len(all_ht_ed), "mean_ed": float(np.mean(all_ht_ed)) if all_ht_ed else 0.0, "wr": float(np.mean(all_ht_wr)) if all_ht_wr else 0.0},
    "per_deck_prio10": {d: {"sol_ed": r_sol[d][0], "sol_wr": r_sol[d][1], "live_ed": r_liv[d][0], "live_wr": r_liv[d][1], "mc_hits": r_liv[d][2]} for d in PRIORITY_COMBO_DECKS},
}
Path(f"../runs_s2/t1_xray_{stem}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"[T1-XRAY:{stem}] Sol={out['solitaire_prio10']['mean_ed']:.3f} (WR={out['solitaire_prio10']['wr']:.3f}) | UnderMC_All20={out['live_undermc_all20']['mean_ed']:.3f} (WR={out['live_undermc_all20']['wr']:.3f}, n={out['live_undermc_all20']['n']})", flush=True)
PYXRAY

"$PY" -u ../tools/s2_eval.py \
  --main-ckpt "../checkpoints/${WIN_BASE}_ws16.flax_model" \
  --meta "../checkpoints/${WIN_BASE}_ws16_meta.json" \
  --wave2-ckpt "${W14}" \
  --wave1-ckpt "../checkpoints/s4_d512_w15_5_bt2_ws16.flax_model" \
  --exp3-ckpt "../checkpoints/s4_d512_8l_w13_phaseC_ws16.flax_model" \
  --skip-bots --decode-mode both --diag-mode self \
  --pairs-main 10 --mirror-pairs 6 --pairs-sec 10 \
  --diag-episodes 400 --toggle-domain-rand --no-choose-turn-order \
  --seed-base-offset 180000 \
  --out-json "../runs_s2/eval_${WIN_BASE}_canon_both.json"

echo "=== SOUP2_TOURNAMENT_ALL_DONE: winner=${WIN_BASE} ==="
