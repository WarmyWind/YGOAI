# Single-GPU CUDA/JAX Benchmark (RTX 3090) & Focused `1x H100 80GB` Pilot Plan

This document provides (1) a measured end-to-end single-GPU **CUDA / JAX** training benchmark of the full `d=512 8L/4L` (`~78.46M` trainable parameters) YGOAI league + ExIt stack, (2) a conservative, bandwidth- and compute-grounded throughput projection for **`1x NVIDIA H100 80GB SXM5`**, and (3) a focused **`24–36 hour` single-GPU pilot study** with explicit Pass/Fail gates prior to any multi-GPU scaling.

Raw per-update telemetry from the single-GPU benchmark is committed unmodified in [`results/bench_rtx3090_gpu_d512.jsonl`](bench_rtx3090_gpu_d512.jsonl).

---

## 1. Measured Single-GPU CUDA/JAX Benchmark (`1x RTX 3090 24GB`)

### Hardware, Software & Full Training Workload
- **Hardware**: Single `NVIDIA GeForce RTX 3090` (`24 GiB` GDDR6X, `936 GB/s` memory bandwidth, driver `610.88`), running inside WSL2 Ubuntu 22.04 (`12` vCPU, `local_env_threads=10`).
- **Software Stack**: `JAX 0.4.28` (`cuda(id=0)`), `Flax 0.8.5`, `Optax 0.2.5`, `bfloat16` compute with `fp32` master weights and optimizer state; WSL2 compatibility flags `--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false`.
- **Full Unfrozen Workload** (identical production model & loss graph as Cloud TPU runs):
  - Full `d=512 8L/4L` Asymmetric Transformer + GRU Actor-Critic (`~78.46M` trainable params, Phase-C structured tokens, `max_options=96`, `n_history_actions=128`, `stop_grad_obs_value=True`).
  - **`--actor-freeze-updates 0`**: Full unfrozen backprop across **Actor + Critic + Belief + ObsValue + SearchAux (`bs=128`)** on every update, paired with split-league `--opp-greedy` anchor inference (`s4_d512_8l_w14_phaseC_ws16.flax_model`).
  - Batch geometry: `num_actor_threads=1`, `local_num_envs=64`, `num_steps=128`, `num_minibatches=32`, `grad_accum_steps=8`, `update_epochs=1` (`8,192` env steps/update, `minibatch_size=256`, `4` optimizer macro-steps/update — mathematically equivalent to `mb=16, ga=4` while avoiding activation rematerialization inside `24 GiB` VRAM; note `--num-actor-threads 1` must be passed explicitly because `cleanba_p3_league.py` defaults to `2`).

### Exact Per-Update Telemetry (`results/bench_rtx3090_gpu_d512.jsonl`)

*Note: XLA HLO GPU cost analysis reports `update_tflops = 4.538` (`0.5540 GFLOP/env_step`), `bytes_gb = 4474.06`, `scan_mb = 32`. Updates `2..4` include initial CUDA XLA JIT compilation; steady-state measurements are computed over `upd = 6..16`.*

| Update | Global Step | Rolling `sps` | `train_time` (s) | `data_time` (s) | Per-Upd `SPS` (`8192 / (t+d)`) | `inf_time` (s) | `env_time` (s) | `search_aux_agree` | `notfinite` | `lua_err` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` *(JIT)* | `16,384` | `85` | `17.965` | `0.000` | — | `18.838` | `0.919` | `0.6484` | `0` | `0` |
| `4` *(warmup)* | `32,768` | `140` | `18.563` | `2.084` | `396.8` | `19.822` | `0.065` | `0.6719` | `0` | `0` |
| **`6`** | `49,152` | `208` | `18.721` | `1.788` | **`399.4`** | `20.111` | `0.098` | `0.6328` | `0` | `0` |
| **`8`** | `65,536` | `300` | `19.472` | `1.796` | **`385.2`** | `20.722` | `0.080` | `0.6328` | `0` | `0` |
| **`10`** | `81,920` | `329` | `19.671` | `1.695` | **`383.4`** | `20.721` | `0.132` | `0.7188` | `0` | `0` |
| **`12`** | `98,304` | `342` | `19.774` | `1.989` | **`376.4`** | `21.052` | `0.184` | `0.7188` | `0` | `0` |
| **`14`** | `114,688` | `351` | `19.550` | `1.518` | **`388.8`** | `20.736` | `0.058` | `0.7266` | `0` | `0` |
| **`16`** | `131,072` | `358` | `19.129` | `1.582` | **`395.5`** | `20.654` | `0.078` | `0.6641` | `0` | `0` |
| **Steady Mean (`6..16`)** | — | *(ramping)* | **`19.386 s`** | **`1.728 s`** | **`388.1 SPS`** *(med `387.0`)* | **`20.666 s`** | **`0.105 s`** | `0.6823` | **`0`** | **`0`** |

### Key Bottleneck, Memory & Stability Findings
1. **`>99%` GPU Compute/Bandwidth Bound (`env_time < 0.5%`)**: Across steady-state updates (`21.11 s` wall time per update), C++ `ygoenv` V5 CPU environment stepping took **`0.105 s`** (`0.49%` of wall time). Double-buffered actor/learner overlap hid nearly all inference latency (`inf_time = 20.666 s`, residual wait `data_time = 1.728 s`), confirming that **the C++ simulator does not bottleneck modern GPU accelerators**.
2. **VRAM Sizing & Rematerialization Boundary**:
   - At `mb=32, ga=8` (`minibatch_size=256`), process VRAM delta was **`16.84 GiB`** (`17,247 MiB`; total host peak `21,572 MiB` including `4,325 MiB` desktop display baseline), compiling cleanly with zero rematerialization, peak GPU utilization **`100%`**, and peak board power **`323.2 W`**.
   - At `mb=16, ga=4` (`minibatch_size=512`), XLA emitted a rematerialization warning (`26.13 GiB -> 20.69 GiB`) on `24 GiB` VRAM — directly demonstrating why an **`80 GiB` H100** eliminates microbatch fragmentation and enables larger native `local_num_envs=128–256` and `mb=8–16` batches.
3. **Zero Numerical or Engine Faults**: **`notfinite_cnt = 0`**, **`lua_errors = 0`**, **`avg_draw_rate = 0.0`**, **`avg_trunc_rate = 0.0`** across all `16` updates (`131,072` steps).

### Reproduction Command (Single CUDA GPU)
```bash
cd scripts
XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false" \
python3 -u cleanba_p3_league.py \
  --exp-name bench_rtx3090_gpu_d512 \
  --actor-device-ids 0 --learner-device-ids 0 \
  --deck ../assets/deck_md_2026 --prior-file ../assets/embeddings/md_card_priors_bge_256.npz \
  --checkpoint ../checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
  --anchor-ckpts ../checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
  --opp-greedy --split-league-forward --double-buffer-envpool \
  --m1.num-layers 8 --m1.num-channels 512 --m1.rnn-channels 512 --m1.critic-width 512 \
  --m1.critic-num-layers 4 --m1.head-dim 64 --m1.use-phase-b-dyn --m1.use-phase-c-obs \
  --m1.use-action-field-xattn --m1.use-action-local-rel --m1.use-state-skip-residual \
  --m1.use-belief-policy-feedback --m1.stop-grad-obs-value \
  --max-options 96 --max-cards 64 --n-history-actions 128 --card-tokens-128 \
  --local-num-envs 64 --local-env-threads 10 --num-actor-threads 1 --num-steps 128 \
  --num-minibatches 32 --grad-accum-steps 8 --update-epochs 1 \
  --search-aux-dir ../runs_s2/search_shards --search-aux-coef 0.55 \
  --search-aux-batch-size 128 --search-aux-interval 1 --search-aux-steps 1 \
  --actor-freeze-updates 0 --learning-rate 4.5e-5 --lr-max 4.5e-5 \
  --total-timesteps 131072 --log-frequency 2
```
*(Explicitly pass `--num-actor-threads 1` to keep batch size at `64x128 = 8,192` rather than `cleanba_p3_league.py`'s default `2` threads. On native Linux H100, drop the WSL2 `--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false` flags to enable native Triton GEMM and CUDA Graphs.)*

---

## 2. Cross-Hardware Throughput Comparison & Conservative `1x H100 80GB` Projection

| Hardware Configuration | Status | Batch / Microbatch | Steady-State Throughput | Steps / Hour | Memory Footprint | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **`1x RTX 3090 24GB`** (WSL2) | **Measured** (`bench_rtx3090_gpu_d512.jsonl`) | `64x128`, `mb=32, ga=8` | **`388.1 SPS`** | `~1.40M / hr` | `16.84 GiB` process delta | `env_time = 0.105s` (`<0.5%`), Triton & CUDA Graphs disabled for WSL2 |
| **`1x TPU v5e 16GB`** (single chip) | **Measured** (Stage 2C–2E runs) | `64x128`, `mb=16, ga=4` | **`969 SPS`** | `~3.49M / hr` | `~9.1 GiB` HBM | `bfloat16`, zero NaNs |
| **`4x TPU v5e`** (`v5litepod-4`) | **Measured** (`w14/w15` `.jsonl`) | `512x64`, `mb=32, ga=2` | **`3,746 – 3,933 SPS`** | `~13.5M – 14.2M / hr` | `5.33 GiB` / chip | Full `150M`-step waves (`0` notfinite) |
| **`1x H100 80GB SXM5`** (native Linux) | **Conservative Projection** | `128x64`, `mb=8, ga=2` (`microbatch=1024`, `1` actor thread) | **`1,200 – 1,750 SPS`** *(planning anchor: **`1,400 SPS`**)* | **`~4.3M – 6.3M / hr`** *(anchor **`~5.0M / hr`**)* | `< 28 GiB / 80 GiB` HBM3 | Verified in Stage 0 (`0.5h`) calibration grid before launching full pilot |

**Grounding for the `1,200 – 1,750 SPS` (`1,400 SPS` anchor) `1x H100 80GB` projection**:
- **Memory Bandwidth (`3.58x` RTX 3090)**: H100 SXM5 delivers `3,350 GB/s` HBM3 vs RTX 3090's `936 GB/s` GDDR6X. Since our XLA HLO cost analysis shows `4,474 GB` memory traffic per `4.54 TFLOP` update (memory-bandwidth heavy recurrent + attention layers), a `3.1x – 4.5x` speedup over the WSL2 RTX 3090 (`388 SPS -> 1,200–1,750 SPS`) is squarely bandwidth-anchored rather than assuming peak FLOPs.
- **Native Linux Compiler Gains**: Enabling native Triton GEMM + CUDA Graphs (both disabled on WSL2) and eliminating microbatch fragmentation (`80 GiB` HBM3 supports `minibatch_size=512–1024` with zero rematerialization) provides upside toward the upper end of the range while keeping the conservative `1,400 SPS` (`1.44x` single TPU v5e) planning anchor.

---

## 3. Focused Single-GPU Short Pilot Study (`1x H100 80GB`, `24–36 GPU-Hours`)

### Single Research Question Answered by the Pilot
Wave 15 achieved all-time records in value calibration (`Critic ECE = 0.0071`, unseen `OW_v3 Critic ECE = 0.0110`), opponent belief (`T3+ = 99.51%`, handtrap `0.8671`), Turn-1 under-Maxx-C discipline (`ED = 1.333`), and absorbed W14-generation PIMC search (`+53 Elo -> +17 Elo`). However, its Closed-20 `640g argmax` H2H plateaued at `51.25%` (`OW_v3 argmax 48.75%`) because `ga=2 + lr_max=4.5e-5` held `approx_kl ≈ 0.0003`, terminal entropy stayed elevated (`0.266`), and `150M` steps reused a static Wave 14 shard bank at a `29:1` PPO-to-`search_aux` ratio against stochastic (`sample`) anchors.

> **Pilot Hypothesis**: Warmstarting from the Wave 15 calibrated foundation, can a **tight-loop `50M`-step online ExIt cycle** on `1x H100 80GB`—combining (1) fresh Wave 15-generated R6 PIMC shards targeted at complex combo archetypes, (2) unlocked `kl_adaptive` step size (`approx_kl ~ 0.0008–0.0012`), (3) annealed terminal entropy (`0.266 -> ~0.20`), and (4) deterministic (`--opp-greedy`) league anchors at a higher `SA:PPO` ratio (`~6:1–8:1`)—break the Wave 15 H2H plateau **without** sacrificing calibration or tactical discipline?

### Quantitative Pass / Fail Gates (Pre-Registered)

| Gate Metric | Pass Criterion | Failure Action |
| --- | --- | --- |
| **Closed-20 `640g argmax` H2H** | **`>= 54.0%`** vs W14 **and** **`>= 53.0%`** vs W15 | Diagnose per-lever ablation before any multi-GPU spend |
| **Held-Out `OW_v3` `240g argmax`** | **`>= 53.0%`** vs W14 (reversing W15's `48.75%`) | Tighten `mmd_kl` / `deck_rand_canon_frac` |
| **`20x20` Meta-Game Nash Support** | **`>= 2` complex combo archetypes** earn positive exact Nash weight | Increase targeted complex-archetype R6 search coverage |
| **Calibration & Discipline Guardrails** | `Critic / ObsVal ECE <= 0.015`, `M1->EP < 0.25%`, Under-MC `ED <= 1.35`, `0 NaN` | Reject checkpoint under Anti-Goodhart rule |

### Exact GPU-Hour Budget (`24 – 32 GPU-Hours` Total on `1x H100 80GB`)

| Stage | Budget | Exact Workload & Deliverable |
| --- | ---: | --- |
| **Stage 0: Native Build & Calibration** | **`0.5 h`** | Compile native Linux `ygoenv` V5 (`-O3 -march=native -flto`), run 20-update `cleanba_p3_league.py` calibration grid on `1x H100` (including the **`128x64, mb=8, ga=2`, `microbatch=1024`, `--num-actor-threads 1`** H100 sweet-spot configuration), verify measured SPS against the `1,400 SPS` anchor, and log `bench_h100_gpu_d512.jsonl`. |
| **Stage 1: Fresh Wave 15 R6 Search Shards** | **`6 – 8 h`** | Collect `~80k – 100k` unbiased `512d` PIMC (`tree_v2 / tree_v3_hybrid`, selection-aligned `--exit-temp 0.035`) shards from Wave 15 targeting the lowest-Nash complex archetypes with **priority weighting toward `Maliss` and `Dracotail`** alongside `Lunalight`, `ClownCrew`, `ElfnoteKewlTune`, `SkyStriker`, `Branded`, `Elfnote`, and `Yummy`; pass `tools/audit_search_shards_deep.py` (`0` duplicates, `0` NaN). |
| **Stage 2: Tight-Loop `50M`-Step Pilot Run(s)** | **`14 – 20 h`** | Run `50M`-step tight-loop ExIt + PPO + R-NaD + `--opp-greedy` pilot from Wave 15 (`~10–12h` at conservative `1,200–1,400 SPS` for 1 run, or `~20h` for a locked-seed paired A/B comparing fresh R6 shards vs static W14 shards). |
| **Stage 3: Full Locked-Seed Iron Gate** | **`2 – 3 h`** | Run complete open-source `ygoenv` Iron Gate (`640g` Closed-20 H2H + `400g CTO-ON` + `480g OW_v3` + `400ep` Calibration/Belief + `120g CRN tree_v2` + `20x20` Nash) and publish unmodified raw JSON/JSONL artifacts to `results/`. |
| **Total Single-GPU Pilot** | **`~24 – 32 h`** | **Strict Scale-Up Gate**: Only request/scale to multi-GPU (`4x–8x H100`) `150M`-step main waves and 60–80 archetype open-world expansion *after* this single-GPU pilot clears all Pass criteria above. |
