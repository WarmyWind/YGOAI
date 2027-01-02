# Single-GPU CUDA/JAX Benchmarks (`1x H100 80GB` & `RTX 3090`) & Focused Pilot Status

This document reports (1) **completed Phase-1 (`$25.00` Lium grant, `99.80%` utilized) results across Stage 0, Stage 1 + Step-B (`129,260` audited R6 shards), and Stage 2 Part-1 (`27.84M / 50.0M` steps)** on native Linux CUDA 12 / `JAX 0.4.30`, (2) our preserved pre-grant **`1x RTX 3090 24GB`** WSL2 CUDA/JAX baseline, (3) a cross-hardware throughput comparison spanning **RTX 3090**, **Cloud TPU v5e (`1x` and `4x`)**, and **H100 80GB HBM3**, and (4) the **Phase-2 (`$75` / 90-day grant, booked `2027-01-11`) completion plan** (`--resume-state` Stage 2 Part-2 + locked-seed static-W14 `50M` control + Stage 3 full open-source `ygoenv` Iron Gate) and pre-registered Pass/Fail gates.

All raw per-update training telemetry and deep shard audit files are committed in [`results/`](REPRODUCE.md):
- **H100 Stage 0 Calibration**: [`stage0_h100_summary.json`](stage0_h100_summary.json), [`bench_h100_gpu_d512.jsonl`](bench_h100_gpu_d512.jsonl) (Bench C), [`bench_h100_gpu_d512_e128_s64_mb8.jsonl`](bench_h100_gpu_d512_e128_s64_mb8.jsonl) (Bench B), [`bench_h100_gpu_d512_e64_mb16.jsonl`](bench_h100_gpu_d512_e64_mb16.jsonl) (Bench A)
- **Audited R6 `P0-1` Deep Shard Library (`199,649` samples, `58` files)**: [`audit_search_shards_w16_r6_200k.json`](audit_search_shards_w16_r6_200k.json) *(expanded from [`audit_search_shards_w16_r6_173k.json`](audit_search_shards_w16_r6_173k.json) `173,263` / Phase-1 [`audit_search_shards_w16_r6_all_final.json`](audit_search_shards_w16_r6_all_final.json) `129,260` / H100-only [`r6_h100_shard_audit.json`](r6_h100_shard_audit.json) `61,871`)*
- **H100 Stage 2 Part-1 Raw Training Log (`27.84M` steps, `339` rows)**: [`s4_d512_h100_s2_r6.jsonl`](s4_d512_h100_s2_r6.jsonl) (`392,478` bytes, SHA256 `9dfe751474e1918c4a895259f723e2f41a069c4282c7c34dd49a3f667395d171`)
- **All-Time Search Record, `Soup-A`, `R9-SoupA`, `Exp Y` & `A-24` (`Soup-2A/2B`) JSONs**: [`eval_soupa_treev2_vs_raw_w14_120g.json`](eval_soupa_treev2_vs_raw_w14_120g.json), [`eval_r9_soupa_treev2_vs_raw_w14_120g.json`](eval_r9_soupa_treev2_vs_raw_w14_120g.json), [`eval_s4_d512_soupA_bp01_r7v2br_canon_both.json`](eval_s4_d512_soupA_bp01_r7v2br_canon_both.json), [`eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json`](eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json), [`eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json`](eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json), [`eval_s4_d512_r9_soupa_190k_12m_3090_ow_v3_both.json`](eval_s4_d512_r9_soupa_190k_12m_3090_ow_v3_both.json), [`m1ep_s4_d512_r9_soupa_190k_12m_3090.json`](m1ep_s4_d512_r9_soupa_190k_12m_3090.json), [`t1_xray_s4_d512_r9_soupa_190k_12m_3090.json`](t1_xray_s4_d512_r9_soupa_190k_12m_3090.json), [`eval_s4_d512_soup2A_soupa_r9_50_50_tourney_canon_argmax.json`](eval_s4_d512_soup2A_soupa_r9_50_50_tourney_canon_argmax.json), [`eval_s4_d512_soup2B_3way_eq_tourney_canon_argmax.json`](eval_s4_d512_soup2B_3way_eq_tourney_canon_argmax.json), [`m1ep_s4_d512_soup2B_3way_eq.json`](m1ep_s4_d512_soup2B_3way_eq.json)
- **Linux Reproduction Scripts**: [`tools/lium_h100/lium_h100_bootstrap.sh`](../tools/lium_h100/lium_h100_bootstrap.sh), [`tools/lium_h100/lium_h100_stage0_stage1.sh`](../tools/lium_h100/lium_h100_stage0_stage1.sh), [`tools/wave15/`](../tools/wave15/)
- **RTX 3090 Baseline Telemetry**: [`bench_rtx3090_gpu_d512.jsonl`](bench_rtx3090_gpu_d512.jsonl)

---

## 1. Phase-1 (`$25` Grant) Completion & Verified `1x NVIDIA H100 80GB HBM3` Results

### Phase-1 (`$25.00` Lium Grant) Execution Summary
Our initial **`$25.00` Lium grant** closed at **`99.80%` utilization** (**`$24.95` spent**, **`$0.05` remaining**, **`0` active pods**, zero idle billing), delivering three verified open-source `ygoenv` milestones:

- **Stage 0 (`1x H100 80GB`) — Completed**: Native Linux `d=512 8L/4L` full unfrozen throughput calibration reached **`1,763.7 SPS`** (Bench C) and **`1,640.0 SPS`** (Bench B), with **`0` NaN** and **`0` `lua_err`** across all three configurations.
- **Stage 1 (`1x H100 80GB`) + Step-B (`1x RTX 3090`) + Local RTX 3090 — Completed**: Combining `61,871` H100 Stage 1 shards, **`+30,481` Step-B shards** collected on Lium `1x RTX 3090` (`$0.16/hr`, `$0.56` spent = **`54.2k` shards/`$`**), and `36,908` local RTX 3090 shards expanded our clean audited R6 `P0-1` library to **`129,260` native `512d` samples** across **`48` files** (`53.6% tree_v2 / 46.4% tree_v3_hybrid`, **`98.87%` unique states**, **`0` cross-file duplicates**, **`0` NaN/Inf**, **`0` `msg5/11`**, global **`r(v_search, z) = 0.737`**; full audit in [`audit_search_shards_w16_r6_all_final.json`](audit_search_shards_w16_r6_all_final.json)).
- **Stage 2 Part-1 (`1x H100 80GB` Spot `$1.80/hr`, Bench B `128x64, ep=1`, `B_p01` recipe) — `55.7%` Completed & Gracefully Checkpointed**: Cleanly completed **`27,836,416 / 50,000,000` steps (`55.7%`)** at steady **`~1,596 SPS`** (`1,593–1,608 SPS`, final rolling `1,597 SPS`, `pool_size=7`, **`notfinite_cnt=0`**, **`env_exceptions=0`**, `lua_guard_trips=3` safely caught by Core Guard V4 across `27.84M` steps). Unmodified raw per-10-update telemetry (`--log-frequency 10`, `339` rows covering `update 10 -> 3390`, `global_step 81,920 -> 27,770,880`) is committed in **[`s4_d512_h100_s2_r6.jsonl`](s4_d512_h100_s2_r6.jsonl)** (`SHA256: 9dfe751474e1918c4a895259f723e2f41a069c4282c7c34dd49a3f667395d171`), with the final graceful SIGTERM resumable optimizer/league state saved and SHA256-verified at `update 3398` (`global_step=27,836,416`, `turn_order_max_abs=0.0`). This state is queued for seamless `--resume-state` Stage 2 Part-2 (`27.84M -> 50.0M` LR cooldown + sharpening tail), followed by the locked-seed static-W14 `50M` control run and Stage 3 full open-source `ygoenv` Iron Gate under the confirmed **Phase-2 `$75` (90-day) grant booked for `2027-01-11`**.

### Hardware, Engine & Teacher Lineage
- **Hardware**: Single **`NVIDIA H100 80GB HBM3`** (`700W SXM5`, `81,559 MiB` / `79.65 GiB` HBM3, native Linux, NVIDIA Driver `580.196.07`).
- **Software & Engine**: `JAX 0.4.30` (`cuda12`), `Flax 0.8.5`, `Optax 0.2.5`, `bfloat16` compute with `fp32` master weights and optimizer states, native Triton GEMM and CUDA Graphs enabled; native `-O3 -march=native -flto=auto` build of open-source **`ygoenv` V5** (`SRC_HASH=f5b40d35b7`, `ygopro.h=dd12ff6321c2`).
- **Teacher & Warmstart Model**: `s4_d512_w15_5_bt2_ws16` (`SHA256: 890803dea06a8848096fa33e019830a531d663092df433afa0f252e8c8b330d6`, `d=512 8L/4L`, `~78.46M` trainable params); frozen league anchor `s4_d512_8l_w14_phaseC_ws16` (`--opp-greedy`).

### Stage 0: Full Unfrozen `d=512 8L/4L` Training Calibration (3-Config Grid)

All three configurations ran the full production unfrozen graph (`--actor-freeze-updates 0`, Actor + Critic + Belief + ObsValue + SearchAux `bs=128` + split-league `--opp-greedy` anchor inference + double-buffered EnvPool) for `20` updates (`steady-state mean/median` computed over `upd=6..20` after initial XLA JIT compilation):

| Config | Raw Telemetry (`results/`) | Batch Geometry (`envs x steps`, `mb / ga`, `microbatch`) | Steady Mean `SPS` (`Median`) | `train` / `data` / `inf` / `env` (s) | Peak VRAM (`nvidia-smi`) | GPU Util / Peak Power | `notfinite` / `lua_err` | Est. `50M` (`100M` A/B) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Bench A** *(apples-to-apples)* | [`bench_h100_gpu_d512_e64_mb16.jsonl`](bench_h100_gpu_d512_e64_mb16.jsonl) | `64 x 128 = 8,192`, `mb=16, ga=4` (`mb_sz=512`) | **`1,320.1`** (`1,300.9`) | `2.770` / `3.450` / `4.760` / `1.027` | `38,151 MiB` (`37.26 GiB`) | `100%` / `558.7 W` | **`0` / `0`** | `10.52 h` (`21.04 h`) |
| **Bench B** *(H100 sweet spot)* | [`bench_h100_gpu_d512_e128_s64_mb8.jsonl`](bench_h100_gpu_d512_e128_s64_mb8.jsonl) | `128 x 64 = 8,192`, `mb=8, ga=2` (`mb_sz=1024`) | **`1,640.0`** (`1,712.4`) | `2.431` / `2.632` / `3.699` / `1.122` | `62,077 MiB` (`60.62 GiB`) | `100%` / `583.5 W` | **`0` / `0`** | `8.47 h` (`16.94 h`) |
| **Bench C** *(large-batch `80GB`)* | [`bench_h100_gpu_d512.jsonl`](bench_h100_gpu_d512.jsonl) | `128 x 128 = 16,384`, `mb=16, ga=4` (`mb_sz=1024`) | **`1,763.7`** (`1,743.5`) | `4.861` / `4.466` / `7.082` / `1.755` | `62,077 MiB` (`60.62 GiB`) | `100%` / `612.9 W` | **`0` / `0`** | **`7.87 h`** (**`15.75 h`**) |

**Key Stage 0 Takeaways**:
- **Beats Conservative Planning Anchor by `+26.0%`**: Bench C sustained **`1,763.7 SPS`** mean (`1,743.5` median; final updates `18–20` reached `1,934 SPS`, `~6.35M steps/hr`) — a **`4.54x` speedup over our RTX 3090 baseline (`388.1 SPS`)**, **`1.82x` a single Cloud TPU v5e chip (`969 SPS`)**, and **`+26.0%` above our pre-grant `1,400 SPS` planning anchor** (`Bench B` also cleared the anchor by `+17.1%` at `1,640.0 SPS`, median `1,712.4 SPS`).
- **Full `80 GiB` HBM3 Headroom & Zero Faults**: At `microbatch=1024` (Bench B & C), peak VRAM stayed cleanly at `62,077 MiB` (`60.62 GiB` / `79.65 GiB`) with `100%` peak GPU utilization, `583.5–612.9 W` board power, **`0` NaN/Inf (`notfinite_cnt=0`)**, **`0` Lua errors**, and **`0` draws/truncations** across all `655,360` calibration steps.

### Stage 1 + Step-B + Pre-Phase-2 Expansion: Audited R6 `P0-1` Shard Library (`199,649` Samples)

Using 3-lane concurrent collection on `1x H100 80GB` (Stage 1), supplemented by high-efficiency Step-B collection on Lium `1x RTX 3090` (`$0.16/hr`, `$0.56` spent -> `+30,481` shards = `54.2k shards/$`) and strictly seed-disjoint zero-cost GPU collection — all with teacher `s4_d512_w15_5_bt2_ws16`, selection-aligned P0-1 `--exit-temp 0.035`, `2.20x` sampling boost on the 9 lowest-Nash complex combo archetypes led by **`Maliss`** and **`Dracotail`**, `canon_frac=0.75`, `mirror_frac=0.15`, `0` outcome filtering:

| Audit Dimension | H100 Stage 1 Subset (`r6_h100_shard_audit.json`) | Phase-1 Complete Bank (`audit_search_shards_w16_r6_all_final.json`) | Expanded `200k` Bank (`audit_search_shards_w16_r6_200k.json`) |
| --- | --- | --- | --- |
| **Total Audited `512d` Samples** | **`61,871`** across **`31` files** | **`129,260`** across **`48` files** | **`199,649`** across **`58` files** |
| **Search Mode Mix** | `35,666 (57.6%) tree_v2` / `26,205 (42.4%) tree_v3_hyb` | `69,311 (53.6%) tree_v2` / `59,949 (46.4%) tree_v3_hyb` | **`108,457 (54.32%) tree_v2` / `91,192 (45.68%) tree_v3_hyb`** (`rstate_dim=512`) |
| **State Uniqueness & Deduplication** | `61,163 (98.86%)` unique, `0` dup files, `0` cross-dups | `127,793 (98.87%)` unique, `0` dup files, `0` cross-dups | **`197,488 (98.92%)` unique**, **`0` exact dup files** (`3` minor state collisions, `0.0015%`) |
| **Numerical & Protocol Hygiene** | `0` NaN/Inf, `0` `msg5/11`, `0` `bad_pi_sum` | `0` NaN/Inf, `0` `msg5/11`, `0` `bad_pi_sum` | **`0` NaN/Inf**, **`0` `msg5/11`**, **`0` `bad_pi_sum`** |
| **Value–Outcome Correlation `r(v_search, z)`** | **`0.7405`** | **`0.7371`** | **`0.7316` (`0.732`)** *(up from `0.717` in Wave 15 shards)* |

### Interim Breakthroughs Before Phase-2 (`Soup-A`, All-Time Search Record, `R9-SoupA` & Falsified Hypotheses)

All evaluations below run strictly inside the open-source **`ygoenv` V5** simulator (`SRC_HASH=f5b40d35b7`) with locked seeds and Common Random Numbers (CRN):

1. **Convex-Basin Model Soup (`Soup-A`, `0` Extra Training Steps — [`tools/model_soup.py`](../tools/model_soup.py))**:
   - Merging our Stage 2 Part-1 `B_p01` checkpoint and same-basin `R7-v2_BR` actor (`0.50 / 0.50`, pairwise relative L2 distance `0.0211`) with an `R7-v2`-weighted critic (`0.25 / 0.25 / 0.50`) sets new Closed-20 and calibration records against `W14` with zero additional gradient steps:
     - **Closed-20 `640g CTO-OFF argmax`**: **`52.34%`** (`Cross 51.00%` `400g`, **`Mirror 54.58%`** `240g`, `18-7` sweeps, **`p = 0.0433`**; [`eval_s4_d512_soupA_bp01_r7v2br_canon_both.json`](eval_s4_d512_soupA_bp01_r7v2br_canon_both.json)).
     - **Closed-20 `CTO-ON 400g argmax`**: **`53.62%`** (`214-185-1`, `30-16` sweeps, `p = 0.0541`, going-2nd / seat-1 **`55.75%`**; [`eval_s4_d512_soupA_bp01_r7v2br_cto_on_argmax.json`](eval_s4_d512_soupA_bp01_r7v2br_cto_on_argmax.json)).
     - **Combined `1,040g` Closed-20 `argmax`**: **`52.84%`** (**`70-41` sweeps, `p = 0.0075`**).
     - **Held-Out `OW_v3` `240g`**: `50.83%` (`19d 51.43%`) `argmax` / **`54.17%`** (`19d 54.29%`) `sample` ([`eval_s4_d512_soupA_bp01_r7v2br_ow_v3_both.json`](eval_s4_d512_soupA_bp01_r7v2br_ow_v3_both.json)) -> **Combined `1,280g` All-Domain `argmax`**: **`52.46%` (`p = 0.0108`)**.
     - **Calibration & Blunder Guardrails**: Canonical `ObsVal ECE = 0.0142` (`Critic AUROC = 0.9346`, `T3+ = 99.52%`), unseen-deck `OW_v3 ObsVal ECE = 0.0112` (**`4.3x` better than `W14`**; `T3+ = 97.67%`, Handtrap `0.8118`), `M1->EP = 0.146% (1 / 686)` ([`m1ep_s4_d512_soupA_bp01_r7v2br.json`](m1ep_s4_d512_soupA_bp01_r7v2br.json)).
     - **Transparent Remaining Trade-Off**: Gate-1 `T1 Under-MC All20 = 1.528` (`Prio10 = 1.700`, target `<= 1.25`; [`t1_xray_s4_d512_soupA_bp01_r7v2br.json`](t1_xray_s4_d512_soupA_bp01_r7v2br.json)).
2. **Inference-Time Cross-Model Search (New All-Time Record — [`tools/p3_search_eval.py`](../tools/p3_search_eval.py) `--opp-ckpt`)**:
   - **`tree_v2(Soup-A)` vs `raw W14` (`120g CRN`) — NEW ALL-TIME RECORD**: **`59.17%`** `20d` (**`71 / 120`**, `0` draws, **`12-1` sweeps, `p = 0.00342`**), **`58.77%`** `19d` (**`11-1`, `p = 0.00635`**), Going 1st **`60.0%`** / Going 2nd **`58.33%`**, **`580.1 ms`** avg search ([`eval_soupa_treev2_vs_raw_w14_120g.json`](eval_soupa_treev2_vs_raw_w14_120g.json)).
   - `tree_v2(R7-v2)` vs `raw W14` (`120g CRN`): **`57.08%`** (`10-2` sweeps, **`p = 0.0386`**) / **`19d 57.89%`** (`10-1`, **`p = 0.0117`**) at `651.6 ms/search` ([`expY1_treev2_r7v2_vs_raw_w14_120g.json`](expY1_treev2_r7v2_vs_raw_w14_120g.json)).
   - `tree_v2(R9-SoupA)` vs `raw W14` (`120g CRN`): **`54.17%`** `20d` (`65 / 120`, `8-3`, `p = 0.2266`) / **`55.26%`** `19d` (`8-2`, `p = 0.1094`) at `616.4 ms/search` ([`eval_r9_soupa_treev2_vs_raw_w14_120g.json`](eval_r9_soupa_treev2_vs_raw_w14_120g.json)).
   - `tree_v2(R7-v2)` vs `tree_v2(W14)` (`80g CRN`, search-vs-search): **`48.75%`** (`3-4` sweeps, `33` tied, `p = 1.0`, `535.5 ms/search`) — recovering **`+2.1 pp`** over the raw Mirror deficit via `8.4x` better OW value calibration ([`expY2_treev2_r7v2_vs_treev2_w14_80g.json`](expY2_treev2_r7v2_vs_treev2_w14_80g.json)).
3. **Model-Soup-Bootstrap RL (`R9-SoupA`, `12.288M` Steps on Local `1x RTX 3090` — [`tools/wave15/local_3090_r9_soupa.sh`](../tools/wave15/local_3090_r9_soupa.sh))**:
   - Closed-20 `640g sample` vs `W14`: **`53.59%`** (**`Cross 53.75%`, `31-16, p = 0.0400`** / `Mirror 53.33%`, `21-13`); Closed-20 `640g argmax`: `51.80%` (`Cross 52.00%`, `Mirror 51.46%`); vs `bt2`: `52.50%` argmax; vs `W13`: **`54.75%` (`32-13, p = 0.0066`)** ([`eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json`](eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json)).
   - **`CTO-ON 400g argmax`**: **`54.12%`** (`0.5413`, `32-16` sweeps, **`p = 0.0293`**, seat-1 **`57.50%`**; [`eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json`](eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json)).
   - Canonical Value & Discipline: `Critic AUROC = 0.9395` (`BSS = 0.5974`), `ObsVal AUROC = 0.8765`, `M1->EP = 0 / 713 (0.000%)` argmax / `1 / 711 (0.141%)` sample ([`m1ep`](m1ep_s4_d512_r9_soupa_190k_12m_3090.json)), **`T1 Under-MC All20` improved `1.528 -> 1.417` (`WR 66.7%`)** ([`t1_xray`](t1_xray_s4_d512_r9_soupa_190k_12m_3090.json)).
   - **Honest Remaining Gaps**: Canonical ECE drifted to `0.0272` Critic / `0.0186` ObsVal, and held-out `OW_v3` dipped to **`47.50%` argmax / `49.17%` sample** ([`ow_v3`](eval_s4_d512_r9_soupa_190k_12m_3090_ow_v3_both.json)) due to `canon=0.75`. These three exact gaps are targeted by `R10` ([`tools/wave15/local_3090_r10_owbal.sh`](../tools/wave15/local_3090_r10_owbal.sh): `canon=0.58`, `under_mc_weight=2.8`, `lr=3.0e-5 -> 5.0e-6`, `val_z_blend=0.65`) and Lium Phase-2 `$75` (`2027-01-11`).
4. **Falsified Hypotheses Reported Transparently (`A-23`, `D-03`, `A-24`)**:
   - **`A-23` (Offline 1-Step `Layer_6/7`-Only Adapter — [`tools/w15_exit_kl_distill.py`](../tools/w15_exit_kl_distill.py) `--only-added-layers`)**: Reduced validation KL by **`-34.6%`** on held-out search shards, yet suffered a **`-3.0 pp` closed-loop H2H loss** vs its frozen base (**`47.00%`, `p = 0.029`**) due to open-loop compounding exposure bias.
   - **`D-03` (Online TD `CriticQ` VRPO — [`scripts/cleanba_p3_league.py`](../scripts/cleanba_p3_league.py) `--use-q-head`)**: At converged low entropy (`ent = 0.265`), `qStd = 0.001–0.002` delivered only **`0.0%–0.4%` empirical variance reduction** (`~1:35` SNR); large-batch multi-chip rollouts remain strictly superior.
   - **`A-24` (Recursive Parent-Child Model Soup — `Soup-2A` & `Soup-2B`, [`tools/wave15/local_3090_soup2_eval.sh`](../tools/wave15/local_3090_soup2_eval.sh))**: Recursively averaging `Soup-A` with its own single RL child `R9-SoupA` dropped Closed-20 `640g argmax` to **`50.47%`** (`Soup-2A` 50/50) and **`50.78%`** (`Soup-2B` 3-way centroid), left `OW_v3 argmax` at `48.75% / 47.50%`, and regressed `Soup-2B M1->EP` sample blunder rate to **`0.431%` (`3 / 696`)** ([`soup2A canon`](eval_s4_d512_soup2A_soupa_r9_50_50_tourney_canon_argmax.json), [`soup2A cto`](eval_s4_d512_soup2A_soupa_r9_50_50_cto_on_argmax.json), [`soup2A ow`](eval_s4_d512_soup2A_soupa_r9_50_50_ow_v3_both.json), [`soup2B canon`](eval_s4_d512_soup2B_3way_eq_tourney_canon_argmax.json), [`soup2B cto`](eval_s4_d512_soup2B_3way_eq_cto_on_argmax.json), [`soup2B ow`](eval_s4_d512_soup2B_3way_eq_ow_v3_both.json), [`soup2B m1ep`](m1ep_s4_d512_soup2B_3way_eq.json)). This proves convex-basin Model Soup applies to **independent sibling branches**, not recursively to a parent soup and its single RL child.
   - **Multi-Device `JAX 0.8..0.11+` Compatibility**: `scripts/cleanba_p3_league.py` replaces removed `jax.device_put_sharded`, `jax.device_put_replicated`, and `flax.jax_utils` helpers with explicit `NamedSharding` wrappers (`_device_put_sharded_compat`, `_replicate_compat`, `_unreplicate_compat`, `_first_scalar`), locked by `check_jax011_multidevice_invariants()` in `tests/test_w15_redteam_invariants.py`.

---

## 2. Pre-Grant Local CUDA/JAX Baseline (`1x RTX 3090 24GB`, WSL2)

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

### Key Bottleneck, Memory & Stability Findings (RTX 3090)
1. **`>99%` GPU Compute/Bandwidth Bound (`env_time < 0.5%`)**: Across steady-state updates (`21.11 s` wall time per update), C++ `ygoenv` V5 CPU environment stepping took **`0.105 s`** (`0.49%` of wall time). Double-buffered actor/learner overlap hid nearly all inference latency (`inf_time = 20.666 s`, residual wait `data_time = 1.728 s`), confirming that **the C++ simulator does not bottleneck modern GPU accelerators**.
2. **VRAM Sizing & Rematerialization Boundary**:
   - At `mb=32, ga=8` (`minibatch_size=256`), process VRAM delta was **`16.84 GiB`** (`17,247 MiB`; total host peak `21,572 MiB` including `4,325 MiB` desktop display baseline), compiling cleanly with zero rematerialization, peak GPU utilization **`100%`**, and peak board power **`323.2 W`**.
   - At `mb=16, ga=4` (`minibatch_size=512`), XLA emitted a rematerialization warning (`26.13 GiB -> 20.69 GiB`) on `24 GiB` VRAM — directly explaining why the **`80 GiB` H100** eliminated microbatch fragmentation and unlocked `4.54x` throughput at `microbatch=1024`.
3. **Zero Numerical or Engine Faults**: **`notfinite_cnt = 0`**, **`lua_errors = 0`**, **`avg_draw_rate = 0.0`**, **`avg_trunc_rate = 0.0`** across all `16` updates (`131,072` steps).

### Reproduction Commands (Single CUDA GPU)
- **Native Linux `1x H100 80GB` Stage 0 + Stage 1**: Run [`tools/lium_h100/lium_h100_bootstrap.sh`](../tools/lium_h100/lium_h100_bootstrap.sh) followed by [`tools/lium_h100/lium_h100_stage0_stage1.sh`](../tools/lium_h100/lium_h100_stage0_stage1.sh) (native Triton GEMM and CUDA Graphs enabled; no WSL2 `XLA_FLAGS` workarounds).
- **Local WSL2 `1x RTX 3090 24GB` Smoke Test**:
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
*(Explicitly pass `--num-actor-threads 1` to keep batch size at `64x128 = 8,192` rather than `cleanba_p3_league.py`'s default `2` threads.)*

---

## 3. Cross-Hardware Throughput Comparison (All Measured)

| Hardware Configuration | Status & Raw Artifact | Batch / Microbatch | Steady-State Throughput | Steps / Hour | Memory Footprint | Notes |
| --- | --- | --- | ---: | ---: | --- | --- |
| **`1x RTX 3090 24GB`** (WSL2) | **Measured** (`bench_rtx3090_gpu_d512.jsonl`) | `64x128`, `mb=32, ga=8` (`mb_sz=256`) | **`388.1 SPS`** | `~1.40M / hr` | `16.84 GiB` process delta | `env_time = 0.105s` (`<0.5%`), Triton & CUDA Graphs disabled for WSL2 |
| **`1x TPU v5e 16GB`** (single chip) | **Measured** (Stage 2C–2E runs) | `64x128`, `mb=16, ga=4` (`mb_sz=512`) | **`969 SPS`** | `~3.49M / hr` | `~9.1 GiB` HBM | `bfloat16`, zero NaNs |
| **`1x H100 80GB HBM3`** (Bench B, Linux) | **Measured** (`bench_h100_gpu_d512_e128_s64_mb8.jsonl`) | `128x64`, `mb=8, ga=2` (`mb_sz=1024`) | **`1,640.0 SPS`** *(med `1,712.4`)* | `~5.90M / hr` | `62,077 MiB` (`60.62 GiB`) | `4.23x` RTX 3090, `100%` util, `583.5 W`, `0` NaN / `0` Lua err |
| **`1x H100 80GB HBM3`** (Bench C, Linux) | **Measured** (`bench_h100_gpu_d512.jsonl`) | `128x128`, `mb=16, ga=4` (`mb_sz=1024`) | **`1,763.7 SPS`** *(med `1,743.5`)* | **`~6.35M / hr`** | `62,077 MiB` (`60.62 GiB`) | **`4.54x` RTX 3090**, **`+26.0%`** above `1,400 SPS` anchor, `612.9 W`, `0` NaN |
| **`4x TPU v5e`** (`v5litepod-4`) | **Measured** (`w14/w15` `.jsonl`) | `512x64`, `mb=32, ga=2` | **`3,746 – 3,933 SPS`** | `~13.5M – 14.2M / hr` | `5.33 GiB` / chip | Full `150M`-step waves (`0` notfinite) |

The measured **`1,763.7 SPS`** (`4.54x` RTX 3090) landed right at the top of our bandwidth-anchored pre-grant projection (`1,200 – 1,750 SPS`, planning anchor `1,400 SPS`), confirming that native Linux Triton GEMM + CUDA Graphs and `80 GiB` HBM3 (`3,350 GB/s`, `microbatch=1024`) fully realize the expected scaling.

---

## 4. Focused Single-GPU Pilot Plan: Remaining Stage 2–3 Budget & Pre-Registered Gates

### Single Research Question Answered by the Pilot
Wave 15 achieved all-time records in value calibration (`Critic ECE = 0.0071`, unseen `OW_v3 Critic ECE = 0.0110`), opponent belief (`T3+ = 99.51%`, handtrap `0.8671`), Turn-1 under-Maxx-C discipline (`ED = 1.333`), and absorbed W14-generation PIMC search (`+53 Elo -> +17 Elo`). However, its Closed-20 `640g argmax` H2H plateaued at `51.25%` (`OW_v3 argmax 48.75%`) because `ga=2 + lr_max=4.5e-5` held `approx_kl ≈ 0.0003`, terminal entropy stayed elevated (`0.266`), and `150M` steps reused a static Wave 14 shard bank at a `29:1` PPO-to-`search_aux` ratio against stochastic (`sample`) anchors.

> **Pilot Hypothesis**: Warmstarting from our calibrated Wave 15 / Wave 15.5 (`bt2`) / **`Soup-A`** / **`R9-SoupA`** foundation, can a **tight-loop `50M`-step online ExIt cycle** on `1x H100 80GB`—combining (1) the expanded **`199,649`-sample R6 `P0-1` PIMC shard library** targeted at complex combo archetypes (`r(v,z)=0.732`), (2) unlocked `kl_adaptive` step size (`approx_kl ~ 0.0008–0.0012`), (3) annealed terminal entropy (`0.266 -> ~0.20`), (4) deterministic (`--opp-greedy`) league anchors at a higher `SA:PPO` ratio (`~6:1–8:1`), and (5) OW-balanced deck sampling (`canon=0.58`) with `under_mc_weight=2.8` (`R10` recipe)—clear all Closed-20, `OW_v3`, calibration ECE, and `T1 Under-MC All20 <= 1.25` gates simultaneously?

### Quantitative Pass / Fail Gates (Pre-Registered)

| Gate Metric | Pass Criterion | Failure Action |
| --- | --- | --- |
| **Closed-20 `640g argmax` H2H** | **`>= 54.0%`** vs W14 **and** **`>= 53.0%`** vs W15 | Diagnose per-lever ablation before any multi-GPU spend |
| **Held-Out `OW_v3` `240g argmax`** | **`>= 53.0%`** vs W14 (sustaining `bt2`'s `53.33%` breakthrough) | Tighten `mmd_kl` / `deck_rand_canon_frac` |
| **`20x20` Meta-Game Nash Support** | **`>= 2` complex combo archetypes** earn positive exact Nash weight | Increase targeted complex-archetype R6 search coverage |
| **Calibration & Discipline Guardrails** | `Critic / ObsVal ECE <= 0.015`, `M1->EP < 0.25%`, Under-MC `ED <= 1.35`, `0 NaN` | Reject checkpoint under Anti-Goodhart rule |

### Pilot Execution Status & Phase-2 (`$75` / 90-Day Grant, Booked `2027-01-11`) Remaining Budget (`1x H100 80GB`)

| Stage | Status | Measured / Remaining Budget | Exact Workload & Deliverable |
| --- | --- | ---: | --- |
| **Stage 0: Native Build & 3-Config Calibration** | **COMPLETED** *(Phase 1)* | `~0.5 h` *(done)* | Built native Linux `ygoenv` V5 (`SRC_HASH=f5b40d35b7`), verified **`1,763.7 SPS`** (Bench C) / **`1,640.0 SPS`** (Bench B), `0` NaN, `0` Lua errors (`stage0_h100_summary.json`). |
| **Stage 1 + Step-B: Audited R6 `P0-1` Shard Library** | **COMPLETED** *(Phase 1)* | `~6.8 h` H100 + `$0.56` RTX 3090 *(done)* | Expanded clean R6 `P0-1` library to **`129,260` native `512d` samples** across **`48` files** (`61,871` H100 + `30,481` Lium `1x RTX 3090` at `54.2k shards/$` + `36,908` local RTX 3090; `98.87%` unique, `0` dupes, `0` NaN, `r(v,z)=0.737`; `audit_search_shards_w16_r6_all_final.json`). |
| **Stage 2 Part-1: `B_p01` Tight-Loop Run (`0 -> 27.84M`)** | **COMPLETED (`55.7%`)** *(Phase 1)* | `~4.9 h` H100 Spot `$1.80/hr` *(done)* | Cleanly completed **`27,836,416 / 50,000,000` steps (`55.7%`)** on Bench B (`128x64, ep=1`) at steady **`~1,596 SPS`** (`notfinite_cnt=0`, `env_exceptions=0`, `lua_guard_trips=3`, `pool_size=7`; raw 339-row log [`s4_d512_h100_s2_r6.jsonl`](s4_d512_h100_s2_r6.jsonl), SHA256 `9dfe7514...`, final graceful SIGTERM state saved at `update 3398`, `global_step=27,836,416`, `turn_order_max_abs=0.0`). |
| **Stage 2 Part-2 (`--resume-state`) + Static-W14 Control** | **BOOKED `2027-01-11`** *(Phase 2)* | **`~3.9 h`** *(Part-2 `27.84M -> 50.0M`)*<br>**`~8.5 h`** *(static-W14 `50M` control)* | Seamless `--resume-state` LR cooldown + sharpening tail (`27.84M -> 50.0M`) paired with locked-seed static-W14 `50M` control under the confirmed Phase-2 `$75` (90-day) grant booked for `2027-01-11`. |
| **Stage 3: Full Locked-Seed Open-Source Iron Gate** | **BOOKED `2027-01-11`** *(Phase 2)* | **`~2.0 – 2.5 h`** | Complete open-source `ygoenv` Iron Gate (`640g` Closed-20 H2H + `400g CTO-ON` + `480g OW_v3` + `400ep` Calibration/Belief + `120g CRN tree_v2` + `20x20` Nash) with raw JSON/JSONL publication to `results/`. |
| **Total Remaining Phase-2 Pilot** | **NEXT MILESTONE** | **`~6.0 – 6.5 GPU-h`** *(Part-2 + Gate)*<br>**`~14.4 – 15.0 GPU-h`** *(full paired A/B + Gate)* | **Strict Scale-Up Gate**: Only scale to multi-GPU (`4x–8x H100`) `150M`-step main waves and 60–80 archetype open-world expansion *after* this single-GPU pilot clears all Pass criteria above. |

---

## 5. Compute Acknowledgment

We gratefully acknowledge **[Lium](https://lium.io)** for providing the initial **`$25.00` compute grant** (**`99.80%` utilized**: `$24.95` spent, `$0.05` remaining, `0` active pods, zero idle billing), which enabled complete execution of **Stage 0** (3-config `1x H100 80GB` calibration), **Stage 1 + Step-B** (expanding the audited R6 `P0-1` shard library to `129,260` samples, including `$0.56` on `1x RTX 3090` at `54.2k shards/$`), and **Stage 2 Part-1** (`27,836,416 / 50,000,000` steps at steady `~1,596 SPS` with graceful resumable checkpointing; [`s4_d512_h100_s2_r6.jsonl`](s4_d512_h100_s2_r6.jsonl)), as well as the confirmed **Phase-2 `$75` (90-day) grant booked for `2027-01-11`** supporting seamless `--resume-state` Stage 2 Part-2 completion, locked-seed paired A/B control, and full open-source `ygoenv` Iron Gate evaluation.
