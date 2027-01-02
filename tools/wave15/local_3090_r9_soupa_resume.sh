#!/usr/bin/env bash
set -euo pipefail

# Local WSL2 1x RTX 3090 ($0 cloud cost) R9-SoupA Seamless Resume (upd=1000 -> 1500, 4.096M remaining steps, ~2.5h @ 400 SPS)
# Resumes from verified upd=1000 .flax_state (step=8000, global_step=8192000, cur_lr=3.8e-5) with exact original
# total_schedule_steps=12288000 so LR cooldown (upd=1050..1500) and pure-PPO polish tail (upd=1350..1500) match bit-for-bit.

REPO="${YGO_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${YGO_PY:-python3}"
cd "$REPO"
mkdir -p runs_s2 checkpoints

YH=$(sha256sum ygoenv/ygoenv/ygopro/ygopro.h | awk '{print $1}')
SH=$(cd ygoenv/ygoenv/ygopro && sha256sum patch_ocgcore.py phase_c_obs.h search_session.h ygopro.cpp ygopro.h | sha256sum | awk '{print substr($1,1,10)}')
echo "[local-3090-r9soupa-resume] ygopro.h=${YH:0:12} | SRC_HASH=${SH}"
echo "$YH" | grep -q '^dd12ff6321c2' || { echo "FATAL: BAD ygopro.h=$YH" >&2; exit 1; }
[ "$SH" = "f5b40d35b7" ] || { echo "FATAL: BAD SRC_HASH=$SH" >&2; exit 1; }

RUN_NAME="${R9_RUN_NAME:-s4_d512_r9_soupa_190k_12m_3090}"
REMAIN_STEPS="${R9_REMAIN_STEPS:-4096000}"      # 500 updates x 8,192 (upd=1000 -> 1500)
SCHED_STEPS="${R9_SCHED_STEPS:-12288000}"       # Full 1,500-update schedule
SEED_VAL="${R9_SEED:-19201}"
SHARD_DIR="${REPO}/runs_s2/search_shards_w16_r6_all"
INIT_CKPT="../checkpoints/s4_d512_soupA_bp01_r7v2br_ws16.flax_model"
RESUME_STATE="../checkpoints/${RUN_NAME}.flax_state"
ANCHORS="../checkpoints/s4_d512_soupA_bp01_r7v2br_ws16.flax_model,../checkpoints/s4_d512_r7v2_br_bp01_12m_ws16.flax_model,../checkpoints/s4_d512_r6ab_B_p01_ws16.flax_model,../checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model"

[ -f "${REPO}/checkpoints/${RUN_NAME}.flax_state" ] || { echo "FATAL: missing resume state ${RESUME_STATE}" >&2; exit 1; }

# Archive pre-resume telemetry before appending
if [ -f "${REPO}/runs_s2/${RUN_NAME}.jsonl" ] && [ ! -f "${REPO}/runs_s2/${RUN_NAME}_pre_resume_u1380.jsonl" ]; then
  cp -f "${REPO}/runs_s2/${RUN_NAME}.jsonl" "${REPO}/runs_s2/${RUN_NAME}_pre_resume_u1380.jsonl"
fi
if [ -f "${REPO}/runs_s2/${RUN_NAME}_league_state.json" ] && [ ! -f "${REPO}/runs_s2/${RUN_NAME}_league_state_pre_resume.json" ]; then
  cp -f "${REPO}/runs_s2/${RUN_NAME}_league_state.json" "${REPO}/runs_s2/${RUN_NAME}_league_state_pre_resume.json"
fi

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
export MALLOC_TRIM_THRESHOLD_=65536
export PYTHONPATH="${REPO}/ygoenv:${REPO}:${PYTHONPATH:-}"

cd "${REPO}/scripts"
echo "=== [LOCAL RTX 3090 R9-SoupA RESUME: ${RUN_NAME} | upd=1000->1500 (${REMAIN_STEPS} steps) | actor_freeze=0] ==="
"$PY" -u cleanba_p3_league.py \
  --exp-name "${RUN_NAME}" --run-name "${RUN_NAME}" --wave-tag r9_soupa_3090 \
  --deck ../assets/deck_md_2026 \
  --deck-rand-manifest ../assets/deck_md_2026_rand_manifest_v3.json \
  --deck-rand-canon-frac 0.75 \
  --deck-weight-mode uniform \
  --max-options 96 --max-cards 64 \
  --use-dyn-feats --use-phase-b-dyn --use-phase-c-obs --card-ext-drop-rate 0.0 --use-action-field-xattn \
  --toggle-domain-rand \
  --choose-turn-order --turn-order-explore-eps 0.0 --turn-order-prior-kl-coef 0.0 \
  --use-turn-order-head --reset-turn-order-out --turn-order-lr-mult 0.0 --stop-grad-obs-value --card-tokens-128 \
  --added-layers-lr-mult 1.0 --added-layers-start-idx 6 \
  --use-obs-value --use-raw-value-head \
  --use-critic-opp-cond --use-history-actor-emb --public-event-history \
  --history-actor-classes 6 --n-history-actions 128 \
  --use-action-local-rel --use-state-skip-residual --use-belief-policy-feedback \
  --adapter-drop-rate 0.0 --belief-info-weight \
  --deck-order-critic --deck-order-top-k 8 \
  --threat-bank v3 --prior-file ../assets/embeddings/md_card_priors_bge_256.npz \
  --checkpoint "${INIT_CKPT}" --warmstart \
  --resume-state "${RESUME_STATE}" \
  --anchor-ckpts "${ANCHORS}" \
  --opp-greedy \
  --m1.num-layers 8 --m1.num-channels 512 --m1.rnn-channels 512 --m1.critic-width 512 \
  --m1.head-dim 64 --m1.history-layers 2 --m1.adapter-dim 64 \
  --critic-num-layers 4 --critic-rnn-type none \
  --bfloat16 --actor-device-ids 0 --learner-device-ids 0 --no-concurrency --split-league-forward \
  --local-num-envs 128 --local-env-threads 10 --num-actor-threads 1 \
  --num-steps 64 --num-minibatches 32 --grad-accum-steps 4 --update-epochs 1 \
  --actor-freeze-updates 0 \
  --total-timesteps "${REMAIN_STEPS}" --total-schedule-steps "${SCHED_STEPS}" \
  --seed "${SEED_VAL}" --learning-rate 3.8e-5 --lr-schedule constant \
  --lr-max 3.8e-5 --critic-lr-max 4.5e-5 --obs-value-lr-mult 1.0 \
  --target-kl 0.0012 --lr-min-ratio 0.20 \
  --lr-cooldown-frac 0.30 --lr-cooldown-min 8.0e-6 \
  --logit-z-coef 1e-5 --logit-excess-coef 2e-5 --logit-excess-margin 12.0 \
  --sp-ratio 0.35 --pfsp-p 2.0 --ent-coef 0.00030 --ent-coef-end 0.00008 \
  --reg-mode hybrid --rnad-eta 0.010 --mmd-kl-coef 0.0025 --ema-tau 0.0025 --rnad-replace-interval 200 \
  --pbrs-coef 0.0 --pbrs-min 0.0 --upgo-coef 0.35 \
  --crn-group-size 2 --crn-baseline-coef 0.0 --plr-prob 0.15 \
  --search-aux-dir "${SHARD_DIR}" \
  --search-aux-prefix "treev2_unbiased_w15_r6,treev3hyb_unbiased_w15_r6" \
  --search-aux-target-key pi_search \
  --search-aux-margin-weight --search-aux-disagree-only \
  --search-aux-dq-floor 0.05 --search-aux-dq-scale 0.12 --search-aux-dq-cap 4.0 \
  --search-aux-coef 0.70 --search-aux-val-coef 0.25 --search-aux-val-z-blend 0.50 \
  --search-aux-stratified-reweight \
  --search-aux-batch-size 128 --search-aux-interval 1 --search-aux-steps 2 \
  --search-aux-min-buffer 50000 --search-aux-max-buffer 240000 \
  --search-aux-disagree-weight 1.0 --search-aux-under-mc-weight 2.0 \
  --search-aux-temp 0.80 --search-aux-label-smooth 0.0 \
  --search-aux-lr-max 3.5e-5 --search-aux-agree-cap 0.88 --search-aux-mmd-cap 0.045 \
  --search-aux-stop-frac 0.90 --search-aux-min-mult 0.30 \
  --exploiter-reset-wr 0.0 --exploiter-reset-updates 0 \
  --snapshot-interval 400 --max-pool-snapshots 5 \
  --save-interval 250 --pool-sync-interval 0 --log-frequency 20 \
  --log-dir ../runs_s2 --ckpt-dir ../checkpoints

echo "=== [Export Verified ws16: ${RUN_NAME}] ==="
JAX_PLATFORMS=cpu "$PY" - "${RUN_NAME}" <<'PYEOF'
import hashlib, shutil, sys
from pathlib import Path
import numpy as np, flax, jax

run_name = sys.argv[1]
src = Path(f"../checkpoints/{run_name}.flax_model")
src_m = Path(f"../checkpoints/{run_name}_meta.json")
dst = Path(f"../checkpoints/{run_name}_ws16.flax_model")
dst_m = Path(f"../checkpoints/{run_name}_ws16_meta.json")

def strip_embed0(node, path=()):
    if isinstance(node, dict):
        return {k: strip_embed0(v, path + (str(k),)) for k, v in node.items() if path + (str(k),) != ("EncoderP2_0", "CardLookup", "Embed_0")}
    arr = np.asarray(node)
    return arr.astype(np.float16) if np.issubdtype(arr.dtype, np.floating) else arr

raw = flax.serialization.msgpack_restore(src.read_bytes())
out = {}
for role, exp_n in (("actor", 267), ("critic", 199)):
    st = strip_embed0(raw[role]["params"])
    ls = jax.tree.leaves(st)
    assert len(ls) == exp_n, f"{role} leaves {len(ls)} != {exp_n}"
    assert sum(int(np.isnan(np.asarray(x)).sum()) for x in ls) == 0
    assert sum(int(np.isinf(np.asarray(x)).sum()) for x in ls) == 0
    out[role] = {"params": st, "batch_stats": raw[role].get("batch_stats", {})}
to_out = out["actor"]["params"].get("TurnOrderHead_out", {})
assert max((float(np.abs(np.asarray(v)).max()) for v in to_out.values()), default=0.0) == 0.0
data = flax.serialization.msgpack_serialize(out)
dst.write_bytes(data)
shutil.copyfile(src_m, dst_m)
sha = hashlib.sha256(data).hexdigest()
print(f"[local-3090-r9soupa-resume] Exported {dst.name} ({len(data)/1e6:.2f} MB, sha256={sha[:16]}, to_max=0.0)", flush=True)
PYEOF

echo "=== [Chaining Full Local 3090 Iron Gate Eval: ${RUN_NAME}] ==="
bash "${REPO}/tools/wave15/eval_local_3090_iron_gate.sh" "${RUN_NAME}"
echo "=== LOCAL_3090_R9_SOUPA_RESUME_ALL_DONE: ${RUN_NAME} ==="
