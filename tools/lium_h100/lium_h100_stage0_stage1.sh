#!/usr/bin/env bash
set -euo pipefail

# Lium 1x H100 80GB Stage 0 (Native CUDA/JAX Speed Calibration) + Stage 1 (Targeted R6 PIMC Shards)
# Hard wall-clock cap guarantees total pod runtime stays strictly <= 7.5h (leaving safe margin under $25 grant).
# Every finished Stage 0 log and Stage 1 .npz shard writes an atomic .ready marker for immediate off-pod streaming!

REPO="${LIUM_REPO:-${HOME}/ygo-agent}"
OUT_DIR="${LIUM_OUT_DIR:-${REPO}/runs_s2/lium_h100_out}"
TEACHER_STEM="${LIUM_TEACHER_STEM:-s4_d512_w15_5_bt2_ws16}"
ANCHOR_STEM="${LIUM_ANCHOR_STEM:-s4_d512_8l_w14_phaseC_ws16}"
MAX_TOTAL_MINUTES="${LIUM_MAX_TOTAL_MIN:-435}"      # 7.25h hard stop -> <= 8.0h incl. bootstrap & final pull (< $21 @ $2.60/hr)
STAGE1_TARGET_TOTAL="${LIUM_TARGET_SAMPLES:-100000}" # Target 100k unbiased R6 search samples
CHUNK_SAMPLES="${LIUM_CHUNK_SAMPLES:-9000}"          # Stream off pod every ~9k samples (~25-35 min)
CHUNK_MAX_MIN="${LIUM_CHUNK_MAX_MIN:-36}"
SHARD_WORKERS="${LIUM_SHARD_WORKERS:-2}"             # Concurrent C++/GPU search game threads (GIL-released C++ branch ops)
SKIP_STAGE0="${LIUM_SKIP_STAGE0:-0}"
DRY_RUN="${LIUM_DRY_RUN:-0}"

T0_EPOCH=$(date +%s)
mkdir -p "$OUT_DIR/shards" "$OUT_DIR/stage0" /tmp/lium_bench_ckpts
cd "$REPO/scripts"

NCPU=$(nproc)
ENV_THREADS_64=$(( NCPU > 16 ? 16 : (NCPU > 4 ? NCPU - 2 : 2) ))
ENV_THREADS_128=$(( NCPU > 24 ? 24 : (NCPU > 4 ? NCPU - 2 : 2) ))
SHARD_THR=$(( NCPU / SHARD_WORKERS ))
[ "$SHARD_THR" -lt 2 ] && SHARD_THR=2
[ "$SHARD_THR" -gt 8 ] && SHARD_THR=8

TEACHER_CKPT="../checkpoints/${TEACHER_STEM}.flax_model"
ANCHOR_CKPT="../checkpoints/${ANCHOR_STEM}.flax_model"
[ -f "$TEACHER_CKPT" ] || { echo "FATAL: missing teacher $TEACHER_CKPT" >&2; exit 1; }
[ -f "$ANCHOR_CKPT" ] || { echo "FATAL: missing anchor $ANCHOR_CKPT" >&2; exit 1; }

TEACHER_SHA=$(sha256sum "$TEACHER_CKPT" | awk '{print $1}')
YH=$(sha256sum ../ygoenv/ygoenv/ygopro/ygopro.h | awk '{print substr($1,1,12)}')
SH=$(cd ../ygoenv/ygoenv/ygopro && sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h | sha256sum | awk '{print substr($1,1,10)}')

echo "=== [LIUM H100 STAGE 0 + STAGE 1] ==="
echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) | NCPU=$NCPU | MAX_TOTAL_MIN=$MAX_TOTAL_MINUTES"
echo "TEACHER=${TEACHER_STEM} (sha256=${TEACHER_SHA:0:16}...) | ygopro.h=${YH} SRC_HASH=${SH}"
echo "OUT_DIR=${OUT_DIR} | SHARD_WORKERS=${SHARD_WORKERS} SHARD_THR=${SHARD_THR}"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY-RUN] Verified paths, hashes, and parameters cleanly. Exiting 0."
  exit 0
fi

# Native Linux H100: explicitly ensure WSL2 workaround flags are NOT set so Triton GEMM & CUDA Graphs stay enabled
unset XLA_FLAGS || true
export XLA_PYTHON_CLIENT_PREALLOCATE=false

run_stage0_bench() {
  local run_name="$1"
  local num_envs="$2"
  local num_steps="$3"
  local env_thr="$4"
  local num_mb="$5"
  local grad_acc="$6"
  local total_steps="$7"
  local seed="$8"
  local smi_csv="$OUT_DIR/stage0/${run_name}_smi.csv"

  echo "=== [Stage 0 Bench: ${run_name} | envs=${num_envs} steps=${num_steps} mb=${num_mb} ga=${grad_acc} total=${total_steps}] ==="
  rm -f "$smi_csv" "$OUT_DIR/stage0/${run_name}.jsonl"
  (
    while true; do
      nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits >> "$smi_csv" 2>/dev/null || true
      sleep 1
    done
  ) &
  local smi_pid=$!

  python3 -u cleanba_p3_league.py \
    --exp-name "${run_name}" --run-name "${run_name}" --wave-tag h100bench \
    --deck ../assets/deck_md_2026 \
    --deck-rand-manifest ../assets/deck_md_2026_rand_manifest_v3.json \
    --deck-rand-canon-frac 0.75 \
    --deck-weight-mode learning_progress \
    --max-options 96 --max-cards 64 \
    --use-dyn-feats --use-phase-b-dyn --use-phase-c-obs --card-ext-drop-rate 0.0 --use-action-field-xattn \
    --toggle-domain-rand \
    --choose-turn-order --turn-order-explore-eps 0.0 --turn-order-prior-kl-coef 0.0 \
    --use-turn-order-head --reset-turn-order-out --turn-order-lr-mult 0.0 --stop-grad-obs-value --card-tokens-128 \
    --use-obs-value --use-raw-value-head \
    --use-critic-opp-cond --use-history-actor-emb --public-event-history \
    --history-actor-classes 6 --n-history-actions 128 \
    --use-action-local-rel --use-state-skip-residual --use-belief-policy-feedback \
    --adapter-drop-rate 0.0 --belief-info-weight \
    --deck-order-critic --deck-order-top-k 8 \
    --threat-bank v3 --prior-file ../assets/embeddings/md_card_priors_bge_256.npz \
    --checkpoint "${TEACHER_CKPT}" --warmstart \
    --anchor-ckpts "${ANCHOR_CKPT}" \
    --opp-greedy \
    --m1.num-layers 8 --m1.num-channels 512 --m1.rnn-channels 512 --m1.critic-width 512 \
    --m1.head-dim 64 --m1.history-layers 2 --m1.adapter-dim 64 \
    --critic-num-layers 4 --critic-rnn-type none \
    --bfloat16 --all-local-devices --double-buffer-envpool --split-league-forward \
    --local-num-envs "${num_envs}" --local-env-threads "${env_thr}" --num-actor-threads 1 \
    --num-steps "${num_steps}" --num-minibatches "${num_mb}" --grad-accum-steps "${grad_acc}" --update-epochs 1 \
    --actor-freeze-updates 0 \
    --total-timesteps "${total_steps}" --total-schedule-steps 50000000 \
    --seed "${seed}" --learning-rate 4.5e-5 --lr-schedule constant \
    --lr-max 4.5e-5 --critic-lr-max 4.5e-5 --obs-value-lr-mult 1.0 \
    --target-kl 0.0012 --lr-min-ratio 0.20 \
    --lr-cooldown-frac 0.30 --lr-cooldown-min 8.0e-6 \
    --logit-z-coef 1e-5 --logit-excess-coef 2e-5 --logit-excess-margin 12.0 \
    --sp-ratio 0.40 --pfsp-p 2.0 --ent-coef 0.00050 --ent-coef-end 0.00020 \
    --reg-mode hybrid --rnad-eta 0.010 --mmd-kl-coef 0.003 --ema-tau 0.008 --rnad-replace-interval 200 \
    --pbrs-coef 0.0 --pbrs-min 0.0 --upgo-coef 0.35 \
    --crn-group-size 2 --crn-baseline-coef 0.0 --plr-prob 0.15 \
    --search-aux-dir ../runs_s2/stage0_seed_shards \
    --search-aux-prefix "treev2_,treev3hyb_" \
    --search-aux-coef 0.70 --search-aux-val-coef 0.25 --search-aux-val-z-blend 0.50 \
    --search-aux-stratified-reweight \
    --search-aux-batch-size 128 --search-aux-interval 1 --search-aux-steps 1 \
    --search-aux-min-buffer 5000 --search-aux-max-buffer 30000 \
    --search-aux-disagree-weight 2.0 --search-aux-under-mc-weight 1.0 \
    --search-aux-temp 0.25 --search-aux-label-smooth 0.0 \
    --search-aux-lr-max 3.5e-5 --search-aux-agree-cap 0.88 --search-aux-mmd-cap 0.045 \
    --search-aux-stop-frac 0.85 --search-aux-min-mult 0.30 \
    --exploiter-reset-wr 0.0 --exploiter-reset-updates 0 \
    --snapshot-interval 99999 --max-pool-snapshots 2 --save-interval 99999 --pool-sync-interval 0 --log-frequency 2 \
    --log-dir "$OUT_DIR/stage0" --ckpt-dir /tmp/lium_bench_ckpts

  kill "$smi_pid" 2>/dev/null || true
  wait "$smi_pid" 2>/dev/null || true
  touch "$OUT_DIR/stage0/${run_name}.jsonl.ready"
}

if [ "$SKIP_STAGE0" != "1" ]; then
  # Bench A: Apples-to-apples 64 envs x 128 steps = 8,192 batch (mb=16, ga=4, 20 updates = 163,840 steps)
  run_stage0_bench "bench_h100_gpu_d512_e64_mb16" 64 128 "$ENV_THREADS_64" 16 4 163840 10001
  # Bench B: Codex H100 sweet spot 128 envs x 64 steps = 8,192 batch (mb=8, ga=2 -> microbatch=1024, 20 updates = 163,840 steps)
  run_stage0_bench "bench_h100_gpu_d512_e128_s64_mb8" 128 64 "$ENV_THREADS_128" 8 2 163840 10003
  # Bench C: Large-batch 80 GiB HBM3 128 envs x 128 steps = 16,384 batch (mb=16, ga=4, 20 updates = 327,680 steps)
  run_stage0_bench "bench_h100_gpu_d512" 128 128 "$ENV_THREADS_128" 16 4 327680 10002

  python3 - "$OUT_DIR/stage0" "$TEACHER_STEM" "$TEACHER_SHA" "$YH" "$SH" <<'PYEOF'
import json, statistics, subprocess, sys
from pathlib import Path

s0 = Path(sys.argv[1])
gpu_line = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
).strip()

summary = {
    "gpu": gpu_line,
    "teacher_stem": sys.argv[2],
    "teacher_sha256": sys.argv[3],
    "ygopro_h_sha12": sys.argv[4],
    "src_hash_10": sys.argv[5],
    "benchmarks": {},
}

for name, batch_sz in [
    ("bench_h100_gpu_d512_e64_mb16", 8192),
    ("bench_h100_gpu_d512_e128_s64_mb8", 8192),
    ("bench_h100_gpu_d512", 16384),
]:
    jp = s0 / f"{name}.jsonl"
    sp = s0 / f"{name}_smi.csv"
    recs = [json.loads(l) for l in jp.read_text(encoding="utf-8").splitlines() if l.strip()]
    steady = [r for r in recs if r["update"] >= 6] or recs
    inst_sps = [batch_sz / max(1e-6, r["train_time"] + r["data_time"]) for r in steady]
    mems, utils, pwrs = [], [], []
    if sp.exists():
        for l in sp.read_text(encoding="utf-8").splitlines():
            ps = [x.strip() for x in l.split(",")]
            if len(ps) >= 4:
                try:
                    mems.append(float(ps[1])); utils.append(float(ps[2])); pwrs.append(float(ps[3]))
                except ValueError:
                    pass
    mean_sps = round(statistics.mean(inst_sps), 1)
    summary["benchmarks"][name] = {
        "batch_size": batch_sz,
        "updates": recs[-1]["update"],
        "final_step": recs[-1]["global_step"],
        "mean_steady_sps": mean_sps,
        "median_steady_sps": round(statistics.median(inst_sps), 1),
        "final_rolling_sps": recs[-1]["sps"],
        "mean_train_time_s": round(statistics.mean(r["train_time"] for r in steady), 3),
        "mean_data_time_s": round(statistics.mean(r["data_time"] for r in steady), 3),
        "mean_inf_time_s": round(statistics.mean(r.get("inf_time", 0.0) for r in steady), 3),
        "mean_env_time_s": round(statistics.mean(r.get("env_time", 0.0) for r in steady), 3),
        "total_notfinite": sum(int(r.get("notfinite_cnt", 0)) for r in recs),
        "total_lua_err": sum(int(r.get("lua_errors", r.get("lua_err", 0))) for r in recs),
        "peak_vram_MiB": round(max(mems), 1) if mems else None,
        "max_gpu_util_pct": round(max(utils), 1) if utils else None,
        "peak_power_W": round(max(pwrs), 1) if pwrs else None,
        "est_hours_50M_steps": round(50_000_000 / (mean_sps * 3600.0), 2) if mean_sps > 0 else None,
        "est_hours_100M_ab_steps": round(100_000_000 / (mean_sps * 3600.0), 2) if mean_sps > 0 else None,
    }

out_p = s0 / "stage0_h100_summary.json"
out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("=== [STAGE 0 CALIBRATION SUMMARY] ===")
print(json.dumps(summary, indent=2))
PYEOF
  touch "$OUT_DIR/stage0/stage0_h100_summary.json.ready"
fi

echo "=== [Stage 1: Targeted Wave 15 R6 PIMC Search Shard Collection (Stream-as-You-Go, Selection-Aligned P0-1)] ==="
# Nash mathematical priority: Maliss & Dracotail are the top 2 Nash-breaking complex challengers,
# alongside the 7 remaining lowest-Nash complex archetypes.
BOOST_DECKS="Maliss,Dracotail,Lunalight,ClownCrew,ElfnoteKewlTune,SkyStriker,Branded,Elfnote,Yummy"
TOTAL_COLLECTED=0
CHUNK_IDX=0

while true; do
  NOW_EPOCH=$(date +%s)
  ELAPSED_MIN=$(( (NOW_EPOCH - T0_EPOCH) / 60 ))
  REM_MIN=$(( MAX_TOTAL_MINUTES - ELAPSED_MIN ))
  if [ "$REM_MIN" -lt 12 ]; then
    echo "[Stage 1] Reached hard time budget (${ELAPSED_MIN}m / ${MAX_TOTAL_MINUTES}m); stopping cleanly for audit & pull."
    break
  fi
  if [ "$TOTAL_COLLECTED" -ge "$STAGE1_TARGET_TOTAL" ]; then
    echo "[Stage 1] Reached sample target (${TOTAL_COLLECTED} >= ${STAGE1_TARGET_TOTAL}); stopping cleanly."
    break
  fi

  THIS_MIN="$CHUNK_MAX_MIN"
  if [ $(( REM_MIN - 8 )) -lt "$THIS_MIN" ]; then
    THIS_MIN=$(( REM_MIN - 8 ))
  fi
  [ "$THIS_MIN" -lt 6 ] && break

  # Alternate 60% tree_v2 (chunks 0,1,2 mod 5) and 40% tree_v3_hybrid (chunks 3,4 mod 5)
  MOD5=$(( CHUNK_IDX % 5 ))
  SEED_OFF=$(( 610000 + CHUNK_IDX * 25000 ))
  TAG=$(printf "w15_r6h%02d" "$CHUNK_IDX")

  if [ "$MOD5" -lt 3 ]; then
    MODE="tree_v2"
    OUT_NPZ="$OUT_DIR/shards/treev2_unbiased_${TAG}_m6k6f5p10_v3c75_h100.npz"
    OUT_SUM="$OUT_DIR/shards/treev2_unbiased_${TAG}_m6k6f5p10_v3c75_h100_summary.json"
    EXTRA_ARGS=(
      --search-mode tree_v2
      --m-cand 6 --k-worlds 6 --tree-forks 5 --tree-plies 10
      --fork-tau 0.90 --c-prior 0.02 --opp-pessimism 0.50
    )
  else
    MODE="tree_v3_hybrid"
    OUT_NPZ="$OUT_DIR/shards/treev3hyb_unbiased_${TAG}_k68f6p10_v3c75_h100.npz"
    OUT_SUM="$OUT_DIR/shards/treev3hyb_unbiased_${TAG}_k68f6p10_v3c75_h100_summary.json"
    EXTRA_ARGS=(
      --search-mode tree_v3_hybrid
      --m-cand 6 --k-t1 6 --k-worlds 8 --tree-forks 6 --tree-plies 10
      --enable-3way-fork --three-way-scope non_t1
      --fork-tau 0.92 --c-prior 0.02 --opp-pessimism 0.50
    )
  fi

  echo "[Stage 1] Chunk #${CHUNK_IDX} (${MODE}) seed=${SEED_OFF} max_min=${THIS_MIN} elapsed=${ELAPSED_MIN}m/${MAX_TOTAL_MINUTES}m total_so_far=${TOTAL_COLLECTED}"
  python3 -u ../tools/p4_tree_v2_shards.py \
    --ckpt "${TEACHER_CKPT}" \
    --deck-dir ../assets/deck_md_2026_rand_train_v3 \
    --canon-deck-dir ../assets/deck_md_2026 \
    --canon-frac 0.75 \
    --mirror-frac 0.15 \
    --boost-decks "${BOOST_DECKS}" \
    --boost-mult 2.20 \
    --exit-temp 0.035 \
    "${EXTRA_ARGS[@]}" \
    --max-root-abs-v 0.94 --max-replay-ms 450.0 \
    --gumbel-temp 0.12 --gumbel-max-turn 4 \
    --num-workers "${SHARD_WORKERS}" --num-threads "${SHARD_THR}" \
    --target-samples "${CHUNK_SAMPLES}" --max-minutes "${THIS_MIN}" --flush-every 15 \
    --seed-offset "${SEED_OFF}" \
    --out-npz "${OUT_NPZ}" \
    --summary-json "${OUT_SUM}"

  if [ -f "${OUT_NPZ}" ] && [ -f "${OUT_SUM}" ]; then
    sha256sum "${OUT_NPZ}" > "${OUT_NPZ}.sha256"
    touch "${OUT_NPZ}.ready"
    N_NEW=$(python3 -c "import json; print(int(json.load(open('${OUT_SUM}'))['n_search']))" 2>/dev/null || echo 0)
    TOTAL_COLLECTED=$(( TOTAL_COLLECTED + N_NEW ))
    echo "[Stage 1] Chunk #${CHUNK_IDX} READY (+${N_NEW} samples -> total=${TOTAL_COLLECTED}): $(basename "${OUT_NPZ}")"
  fi
  CHUNK_IDX=$(( CHUNK_IDX + 1 ))
done

echo "=== [Stage 1 Deep Read-Only Shard Audit] ==="
python3 -u ../tools/audit_search_shards_deep.py \
  --shard-dir "$OUT_DIR/shards" \
  --out-json "$OUT_DIR/r6_h100_shard_audit.json" | tee "$OUT_DIR/r6_h100_shard_audit.txt"
touch "$OUT_DIR/r6_h100_shard_audit.json.ready"
touch "$OUT_DIR/LIUM_STAGE0_STAGE1_COMPLETE"
rm -rf /tmp/lium_bench_ckpts
echo "=== LIUM_H100_STAGE0_STAGE1_DONE (elapsed=$(( ($(date +%s) - T0_EPOCH) / 60 ))m, total_r6=${TOTAL_COLLECTED}) ==="
