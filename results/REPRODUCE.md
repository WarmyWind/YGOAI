# Reproducing YGOAI Benchmarks & Verifying Raw Evaluation Artifacts

This guide provides step-by-step instructions for independently verifying the frozen **Wave 14 (`s4_d512_8l_w14_phaseC`)** baseline checkpoint, reproducing our open-source `ygoenv` evaluation suites, and auditing every headline metric in `README.md` and `docs/EXPERIMENT_LOG.md` directly against the unmodified raw JSON and JSONL artifacts committed in `results/`.

All evaluations run strictly inside the open-source `ygoenv` / OCGCore simulator (`YGOPro-v1`, V5 engine). No copyrighted card text, artwork, `.cdb`, or `.lua` scripts are distributed in this repository or its GitHub Releases.

---

## 1. Download & Verify Release `v0.1-w14-baseline`

The Wave 14 `fp16` stripped checkpoint and numeric verification assets are published on GitHub Releases:
**[`https://github.com/WarmyWind/YGOAI/releases/tag/v0.1-w14-baseline`](https://github.com/WarmyWind/YGOAI/releases/tag/v0.1-w14-baseline)**

```bash
RELEASE_URL="https://github.com/WarmyWind/YGOAI/releases/download/v0.1-w14-baseline"
mkdir -p /tmp/ygoai_v01 && cd /tmp/ygoai_v01

for f in \
  s4_d512_8l_w14_phaseC_ws16.flax_model \
  s4_d512_8l_w14_phaseC_ws16_meta.json \
  md_card_priors_bge_256.npz \
  code_list.txt \
  benchmark_decks_20.tar.gz \
  SHA256SUMS.txt; do
  curl -fSLO "${RELEASE_URL}/${f}"
done

# Verify exact SHA256 checksums across all 5 payload files
sha256sum -c SHA256SUMS.txt
```

Expected checksums (`SHA256SUMS.txt`):

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `s4_d512_8l_w14_phaseC_ws16.flax_model` | `156,934,209` | `8cb65ae55ba5a2ed1cc56443d0c8b20fb5b55e15ed667f3d830e5c325e31dddb` |
| `s4_d512_8l_w14_phaseC_ws16_meta.json` | `4,162` | `6102340d970919b102371f6594b30f8c8b21aba9b48bddef8948f53faf9ece8a` |
| `md_card_priors_bge_256.npz` | `17,384,048` | `be0bcbb4b28ca8db6285e636c0abd211a979a36897722e48898c4b010181d1e8` |
| `code_list.txt` | `166,018` | `ad6792a1d39dbdf925eb4c6d25bf5f881bc09aa0f80ec3431106a8abc19257f3` |
| `benchmark_decks_20.tar.gz` | `3,675` | `4fe7394fe1eddb5b0f412cf6311e5f31bb4564b07d2dd3b76bbcbae89008ea03` |

Stage the verified assets into your local `YGOAI` checkout (after completing `make assets script`, `pip install -e ygoenv && pip install -e .`, and `bash tools/build_ygopro_so.sh` from `README.md`):

```bash
cd /path/to/YGOAI
mkdir -p checkpoints assets/embeddings assets/deck_md_2026
mv /tmp/ygoai_v01/s4_d512_8l_w14_phaseC_ws16.flax_model checkpoints/
mv /tmp/ygoai_v01/s4_d512_8l_w14_phaseC_ws16_meta.json checkpoints/
mv /tmp/ygoai_v01/md_card_priors_bge_256.npz assets/embeddings/
mv /tmp/ygoai_v01/code_list.txt scripts/
tar -xzf /tmp/ygoai_v01/benchmark_decks_20.tar.gz -C assets/deck_md_2026/
```

---

## 2. Single-Checkpoint External Verification Commands (Wave 14 Baseline)

With only the single `v0.1-w14-baseline` checkpoint staged above, any reviewer can immediately run the following end-to-end checks on CPU, GPU (CUDA), or Cloud TPU:

### A. Pure-Python Static Engine & Training Invariant Tests (No GPU/TPU Needed)
```bash
python3 tests/test_engine_audit_fixes.py --static-only
python3 tests/test_w15_redteam_invariants.py
```

### B. Runtime PTIE Zero-Leak & `clone_branches()` Engine Smoke Test
```bash
python3 tests/test_engine_audit_fixes.py --n-duels 20
```

### C. Tactical Blunder Probe (`M1->EP` Premature End-Phase Check, `40g argmax + 40g sample`)
```bash
python3 tools/probe_m1_to_ep.py \
  --stem s4_d512_8l_w14_phaseC_ws16 \
  --n-games 40 \
  --out-json runs_verify/m1ep_w14.json
```
*Reference artifact*: `results/eval_w14_final_m1_to_ep.json` (`argmax: 0/787 = 0.000%`, `sample: 1/714 = 0.140%`, `0 draws`, `0 truncs`).

### D. Self-Play Belief & Calibration Diagnostics (`400ep` Locked Seed `90000`) + Bot Sanity Check
```bash
python3 tools/s2_eval.py \
  --main-ckpt checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
  --meta checkpoints/s4_d512_8l_w14_phaseC_ws16_meta.json \
  --decode-mode argmax \
  --episodes-bot 40 \
  --diag-episodes 400 \
  --toggle-domain-rand \
  --out-json runs_verify/s2_diag_w14.json
```

### E. Live PIMC Determinized Tree Search Surplus (`tree_v2: m=6, K=6, F=5, p=10`, `120g CRN`)
```bash
python3 tools/p3_search_eval.py \
  --checkpoint checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
  --meta checkpoints/s4_d512_8l_w14_phaseC_ws16_meta.json \
  --deck-dir assets/deck_md_2026 \
  --calibrate --run-crn-only \
  --search-mode tree_v2 \
  --m-cand 6 --k-worlds 6 --tree-forks 5 --tree-plies 10 \
  --opp-pessimism 0.50 \
  --n-seeds-per-deck 3 --seed-base 210000 \
  --no-choose-turn-order \
  --out runs_verify/w14_treev2_120g.json
```
*Reference artifact*: `results/eval_w14_treev2_m6k6f5p10_120g.json` (`win_rate = 0.575`, `13-4` sweeps, `p = 0.0490`, `avg_search_ms = 488.35`, `disagree = 0.2082`, `+53 Elo`).

### F. `20x20` Meta-Game Payoff Matrix & Nash Equilibrium (`4,560g argmax` CRN)
```bash
python3 tools/p4_meta_solver.py \
  --checkpoint checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
  --deck-dir assets/deck_md_2026 \
  --prior-file assets/embeddings/md_card_priors_bge_256.npz \
  --seeds-per-pair 6 \
  --no-choose-turn-order \
  --out runs_verify/w14_meta_nash.json
```
*Reference artifact*: `results/s4_d512_8l_w14_meta_nash_argmax.json` (`episodes_total = 4560`, Nash support: `ChaosRitual 66.7%`, `DarkMagicianChaosRitual 16.7%`, `Blitzclique 16.7%`).

---

## 3. Complete Wave 15 9-Step Iron Gate Exact CLI Parameters & Locked Seeds

All Wave 15 Iron Gate evaluations ran on the identical V5 `ygoenv` engine (`SRC_HASH=f5b40d35b7`) with locked seeds:

1. **Canonical Closed-20 H2H (`640g argmax + 640g sample` vs W14, `400g` transitive vs W13) + `400ep` Canonical Diagnostics (`seed_base=90000`)**:
   ```bash
   python3 tools/s2_eval.py \
     --main-ckpt checkpoints/s4_d512_8l_w15_phaseC_ws16.flax_model \
     --meta checkpoints/s4_d512_8l_w15_phaseC_ws16_meta.json \
     --wave2-ckpt checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
     --wave1-ckpt checkpoints/s4_d512_8l_w13_phaseC_ws16.flax_model \
     --decode-mode both --pairs-main 10 --mirror-pairs 6 --pairs-sec 10 \
     --diag-episodes 400 --toggle-domain-rand --skip-bots \
     --no-choose-turn-order --seed-base-offset 180000 \
     --out-json results/eval_w15_iron_gate_canon_both.json
   ```
2. **Choose-Turn-Order (`CTO-ON`) `400g argmax` H2H (`seed-base-offset 185000`)**:
   ```bash
   python3 tools/s2_eval.py \
     --main-ckpt checkpoints/s4_d512_8l_w15_phaseC_ws16.flax_model \
     --meta checkpoints/s4_d512_8l_w15_phaseC_ws16_meta.json \
     --wave2-ckpt checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
     --decode-mode argmax --pairs-main 10 --mirror-pairs 0 --pairs-sec 0 \
     --skip-bots --skip-diag --seed-base-offset 185000 \
     --out-json results/eval_w15_iron_gate_cto_on_argmax.json
   ```
3. **Held-Out Open-World `OW_v3` (`240g argmax + 240g sample` H2H + `400ep` Unseen-Deck Diag, `seed-base 89000`)**:
   ```bash
   python3 tools/eval_openworld_heldout.py \
     --ckpt-a checkpoints/s4_d512_8l_w15_phaseC_ws16.flax_model \
     --ckpt-b checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
     --manifest assets/deck_md_2026_rand_manifest_v3.json \
     --num-pairs 120 --diag-episodes 400 --seed-base 89000 \
     --toggle-domain-rand --no-choose-turn-order \
     --out results/eval_w15_iron_gate_ow_v3_both.json
   ```
4. **Gate-1 Stratified Turn-1 X-Ray (Locked Seeds `88000` / `89000`)**:
   ```bash
   python3 tools/probe_t1_split_xray.py
   ```
5. **Live Search Surplus (`tree_v2 m=6, K=6, F=5, p=10`, `120g CRN`, `seed-base 210000`)**: same CLI as Section 2.E substituting `s4_d512_8l_w15_phaseC_ws16.flax_model` -> `results/eval_w15_treev2_m6k6f5p10_120g.json`.
6. **`M1->EP` Blunder Probe & `20x20` Meta-Game Nash (`4,560g argmax` CRN)**: same CLIs as Sections 2.C and 2.F -> `results/m1ep_w15_phaseC.json` and `results/s4_d512_8l_w15_meta_nash_argmax.json`.

---

## 4. Exact Metric-to-Artifact Traceability Table

Every number in `README.md` and `docs/EXPERIMENT_LOG.md` maps 1-to-1 to an unmodified file in `results/`:

| Headline Metric | Raw File (`results/`) | Exact JSON / JSONL Field Path | Verified Exact Value |
| --- | --- | --- | --- |
| **Expanded R6 `P0-1` Shard Library Audit (`199,649` Samples)** | `audit_search_shards_w16_r6_200k.json` | `files_audited`, `total_samples`, `unique_state_fingerprints`, `unique_state_ratio`, `exact_duplicate_files`, `source_totals`, `source_shares`, `global_strata.ALL.v_z_corr`, `files[*].{nan_inf,bad_msg_5_11}` | **`199,649`** `512d` samples across **`58` files** (`108,457 [54.32%] tree_v2` + `91,192 [45.68%] tree_v3_hybrid`), **`197,488 (98.92%)`** unique states, **`0`** exact dup files (`3` minor state collisions, `0.0015%`), **`0`** NaN/Inf, **`0`** `msg5/11`, **`r(v_search, z) = 0.7316`** (`0.732`; line-2 `shard_dir` sanitized to relative path) |
| **All-Time Inference Search Record (`tree_v2(Soup-A)` & `tree_v2(R9-SoupA)` vs `raw W14`)** | `eval_soupa_treev2_vs_raw_w14_120g.json`, `eval_r9_soupa_treev2_vs_raw_w14_120g.json` | `result.{total_games,total_wins,win_rate,win_rate_19d,paired_swept_by_search,paired_swept_by_policy,p_value_independent_mcnemar,paired_swept_19d,p_value_mcnemar_19d,going_first_win_rate,going_second_win_rate,avg_search_ms}` | **`tree_v2(Soup-A)`** (`120g CRN`): **`59.17%` (`71/120`, `12-1`, `p=0.00342`)**, **`19d 58.77%` (`11-1`, `p=0.00635`)**, Go 1st `60.0%` / Go 2nd `58.33%`, `580.09 ms`; `tree_v2(R9-SoupA)` (`120g CRN`): **`54.17%` (`65/120`, `8-3`)**, `19d 55.26%` (`8-2`), `616.35 ms` |
| **Model-Soup-Bootstrap RL (`R9-SoupA`, `12.3M` Steps) Iron Gate** | `eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json`, `eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json`, `eval_s4_d512_r9_soupa_190k_12m_3090_ow_v3_both.json`, `m1ep_s4_d512_r9_soupa_190k_12m_3090.json`, `t1_xray_s4_d512_r9_soupa_190k_12m_3090.json` | `matchups.*`, `diagnostics.*`, `h2h_argmax`, `h2h_sample`, `argmax.m1_to_ep_rate`, `live_undermc_all20.{mean_ed,wr}` | `vs W14` `640g`: **`53.59%` sample** (`Cross 53.75% p=0.040`, `Mirror 53.33%`) / `51.80%` argmax, **`CTO-ON 54.12% (p=0.0293)`**, vs `bt2 52.50%`, vs `W13 54.75% (p=0.0066)`; Canon `Critic 0.9395 (BSS 0.5974, ECE 0.0272)` / `ObsVal 0.8765 (ECE 0.0186)`; `M1->EP 0/713 (0.000%)` argmax / `1/711 (0.141%)` sample; `Under-MC All20 = 1.417 (WR 66.7%)`; honest `OW_v3 47.50% / 49.17%` |
| **Falsified Recursive Soup (`A-24`: `Soup-2A` & `Soup-2B`)** | `eval_s4_d512_soup2A_soupa_r9_50_50_{tourney_canon_argmax,cto_on_argmax,ow_v3_both}.json`, `eval_s4_d512_soup2B_3way_eq_{tourney_canon_argmax,cto_on_argmax,ow_v3_both}.json`, `m1ep_s4_d512_soup2B_3way_eq.json` | `matchups.*`, `h2h_argmax.wr_20d`, `h2h_sample.wr_20d`, `sample.m1_to_ep_rate` | `Soup-2A`: `640g argmax 50.47%`, `CTO-ON 54.25% (p=0.0137)`, `OW_v3 48.75% / 49.17%`; `Soup-2B`: `640g argmax 50.78%`, `CTO-ON 54.00% (p=0.0226)`, `OW_v3 47.50% / 51.67%`, `M1->EP sample 3/696 (0.431%)` (falsifies recursive parent-child soup) |
| **Expanded R6 `P0-1` Shard Library Audit (`173,263` Samples)** | `audit_search_shards_w16_r6_173k.json` | `files_audited`, `total_samples`, `unique_state_fingerprints`, `unique_state_ratio`, `exact_duplicate_files`, `source_totals`, `source_shares`, `global_strata.ALL.v_z_corr`, `files[*].{nan_inf,bad_msg_5_11}` | **`173,263`** `512d` samples across **`54` files** (`94,142 [54.33%] tree_v2` + `79,121 [45.67%] tree_v3_hybrid`), **`171,378 (98.91%)`** unique states, **`0`** exact dup files (`2` minor state collisions, `0.001%`), **`0`** NaN/Inf, **`0`** `msg5/11`, **`r(v_search, z) = 0.7344`** (line-2 `shard_dir` sanitized to relative path) |
| **Convex-Basin Model Soup (`Soup-A`, 0 Extra Steps) Iron Gate** | `eval_s4_d512_soupA_bp01_r7v2br_canon_both.json`, `eval_s4_d512_soupA_bp01_r7v2br_cto_on_argmax.json`, `eval_s4_d512_soupA_bp01_r7v2br_ow_v3_both.json`, `m1ep_s4_d512_soupA_bp01_r7v2br.json`, `t1_xray_s4_d512_soupA_bp01_r7v2br.json` | `matchups.*`, `diagnostics.*`, `h2h_argmax`, `h2h_sample`, `selfplay_diag.*`, `argmax.m1_to_ep_rate`, `live_undermc_all20.mean_ed` | `vs W14`: `640g CTO-OFF argmax 52.34%` (`Cross 51.00%`, `Mirror 54.58% p=0.0433`), `CTO-ON 400g 53.62%` (`p=0.0541`, 2nd `55.75%`), **`1,040g Closed-20 52.84% (70-41, p=0.0075)`**; `OW_v3 240g 50.83% (19d 51.43%)` argmax / `54.17% (19d 54.29%)` sample; **`1,280g All-Domain 52.46% (p=0.0108)`**; `Canon ObsVal ECE 0.0142`, `OW ObsVal ECE 0.0112`, `M1->EP 0.146% (1/686)`, `T1 Under-MC All20 = 1.528` |
| **Inference-Time Cross-Model Search (`Exp Y`, `tree_v2`)** | `expY1_treev2_r7v2_vs_raw_w14_120g.json`, `expY2_treev2_r7v2_vs_treev2_w14_80g.json` | `result.{total_games,win_rate,win_rate_19d,paired_swept_by_search,paired_swept_by_policy,p_value_independent_mcnemar,p_value_mcnemar_19d,avg_search_ms}` | `Exp Y1` (`120g` vs raw W14): **`57.08% (10-2, p=0.0386)`** / **`19d 57.89% (10-1, p=0.0117)`** (`651.63 ms/search`); `Exp Y2` (`80g` vs `tree_v2(W14)`): **`48.75% (3-4, p=1.0)`** (`535.46 ms/search`) |
| **Stage 2 Part-1 `1x H100 80GB` Training Telemetry (`27.84M` Steps, `B_p01`)** | `s4_d512_h100_s2_r6.jsonl` *(SHA256 `9dfe751474e1918c4a895259f723e2f41a069c4282c7c34dd49a3f667395d171`)* | `339` rows (`--log-frequency 10`, `update 10..3390`), `global_step`, `sps`, `train_time`, `data_time`, `notfinite_cnt`, `env_exceptions`, `lua_guard_trips`, `pool_size` | `update 10 -> 3390` (`global_step 81,920 -> 27,770,880`; final graceful SIGTERM resumable checkpoint saved at `update 3398`, `global_step 27,836,416`), steady `~1,596 SPS` (final rolling `1,597 SPS`), `pool_size = 7`, **`notfinite_cnt = 0`**, **`env_exceptions = 0`**, `lua_guard_trips = 3` safely caught by Core Guard V4; Phase-2 `$75` (90-day) grant resume booked `2027-01-11` (see [`GPU_PILOT_PLAN.md`](GPU_PILOT_PLAN.md)) |
| **Single-GPU CUDA/JAX Stage 0 (`1x H100 80GB`, 3-Config Calibration)** | `stage0_h100_summary.json`, `bench_h100_gpu_d512.jsonl`, `bench_h100_gpu_d512_e128_s64_mb8.jsonl`, `bench_h100_gpu_d512_e64_mb16.jsonl` | `gpu`, `teacher_sha256`, `src_hash_10`, `benchmarks.*.{mean_steady_sps,median_steady_sps,mean_train_time_s,mean_data_time_s,peak_vram_MiB,max_gpu_util_pct,peak_power_W,total_notfinite,total_lua_err,est_hours_50M_steps}` | `NVIDIA H100 80GB HBM3` (`580.196.07`, `SRC_HASH=f5b40d35b7`): **Bench C (`128x128`, `mb=16, ga=4`) `1,763.7 SPS`** (`1,743.5` med, `62,077 MiB`, `612.9W`, `50M=7.87h`, `4.54x` RTX 3090); **Bench B (`128x64`, `mb=8, ga=2`) `1,640.0 SPS`** (`1,712.4` med, `50M=8.47h`); **Bench A (`64x128`, `mb=16, ga=4`) `1,320.1 SPS`** (`38,151 MiB`); **`0` `notfinite`**, **`0` `lua_err`** across all 3 configs (see [`GPU_PILOT_PLAN.md`](GPU_PILOT_PLAN.md)) |
| **Stage 1 + Step-B Final Combined R6 `P0-1` Shard Audit** | `audit_search_shards_w16_r6_all_final.json` | `files_audited`, `total_samples`, `unique_state_fingerprints`, `unique_state_ratio`, `exact_duplicate_files`, `source_totals`, `source_shares`, `global_strata.ALL.{v_z_corr,v_search_mean,z_mean,pi_entropy}`, `files[*].{nan_inf,bad_msg_5_11,cross_state_dups,rstate_dim}` | **`129,260`** native `512d` samples across **`48` files** (`61,871` H100 + `30,481` Lium RTX 3090 Step-B + `36,908` local RTX 3090; `69,311 [53.62%] tree_v2` + `59,949 [46.38%] tree_v3_hybrid`), **`127,793 (98.87%)`** unique states, **`0`** exact dup files, **`0`** cross-file duplicates, **`0`** NaN/Inf, **`0`** `msg5/11`, **`r(v_search, z) = 0.7371`** (`0.737`; metadata `shard_dir` prefix sanitized to relative path) |
| **Stage 1 H100 Targeted R6 PIMC Shard Audit** | `r6_h100_shard_audit.json`, `r6_h100_shard_audit.txt` | `files_audited`, `total_samples`, `unique_state_fingerprints`, `unique_state_ratio`, `exact_duplicate_files`, `source_totals`, `global_strata.ALL.{v_z_corr,v_search_mean,z_mean,pi_entropy}`, `files[*].{nan_inf,bad_msg_5_11,cross_state_dups,rstate_dim}`, `per_deck.*` | **`61,871`** `512d` samples across **`31` files** (`35,666 [57.65%] tree_v2` + `26,205 [42.35%] tree_v3_hybrid`), **`61,163 (98.86%)`** unique states, **`0`** exact dup files, **`0`** cross-file duplicates, **`0`** NaN/Inf, **`0`** `msg5/11`, **`r(v_search, z) = 0.7405`** (`0.741`; `Maliss 4,100`, `Dracotail 3,941`) |
| **Single-GPU CUDA/JAX Bench (`RTX 3090`)** | `bench_rtx3090_gpu_d512.jsonl` | `8` rows (`update` `2..16`), `train_time`, `data_time`, `inf_time`, `env_time`, `hlo_upd_tflops`, `notfinite_cnt`, `lua_errors` | `131,072` steps, steady-state (`upd 6..16`) `388.1 SPS` (`train=19.386s`, `data=1.728s`, `env=0.105s < 0.5%`), `hlo_upd_tflops = 4.538`, `notfinite_cnt = 0`, `lua_errors = 0` (see [`GPU_PILOT_PLAN.md`](GPU_PILOT_PLAN.md)) |
| **W14 TPU Throughput & Stability** | `s4_d512_8l_w14_phaseC_w14_a1.jsonl` | `229` rows (`update` `20..4577`), `global_step`, `sps`, `notfinite_cnt` | `149,979,136` steps, `mean_sps = 3,933.3`, `last_sps = 3,936`, `notfinite_cnt = 0` |
| **W15 TPU Throughput & Stability** | `s4_d512_8l_w15_phaseC_w15_a1.jsonl` | `229` rows (`update` `20..4577`), `global_step`, `sps`, `approx_kl`, `ent_loss`, `notfinite_cnt` | `149,979,136` steps, `mean_sps = 3,746.3`, `last_sps = 3,796`, `mean_kl = 0.00029`, `notfinite_cnt = 0` |
| **W14 vs W13 H2H (`argmax`)** | `eval_w14_final_vs_w13_argmax.json` | `matchups.*_cross_CRN.win_rate`, `matchups.*_mirror_CRN.win_rate` | Cross `0.5175` (`207/400`), Mirror `0.5167` (`124/240`) |
| **W14 vs W13 H2H (`sample`)** | `eval_w14_final_vs_w13_sample_diag.json` | `matchups.*_cross_CRN_sample.win_rate`, `matchups.*_mirror_CRN_sample.win_rate` | Cross `0.5375` (`215/400`), Mirror `0.4958` (`119/240`) |
| **W14 vs W13 `CTO-ON` (`argmax`)** | `eval_w14_final_vs_w13_argmax_cto.json` | `matchups.*_cross_CRN.win_rate` | `0.4825` (`193/400`) |
| **W14 vs W12 Transitivity (`argmax` / `sample`)** | `eval_w14_final_vs_w12_argmax.json` & `_sample.json` | `matchups.*_cross_CRN.win_rate`, `matchups.*_mirror_CRN.win_rate` | `argmax`: Cross `0.5400`, Mirror `0.5396`; `sample`: Cross `0.5500`, Mirror `0.5417` (`1,280g` combined `54.34%`) |
| **W14 Held-Out OW Diag** | `eval_w14_final_vs_w13_ow_bal.json` | `selfplay_diag.{critic_auroc,critic_ece,obs_val_auroc,obs_val_ece}` | Critic `0.8832` (`ECE 0.0514`), `ObsVal 0.8186` (`ECE 0.0485`) |
| **W14 `M1->EP` Blunder Probe** | `eval_w14_final_m1_to_ep.json` | `argmax.{chose_ep,m1_bp_ep_both_legal}`, `sample.{chose_ep,m1_bp_ep_both_legal}` | `argmax 0/787` (`0.000%`), `sample 1/714` (`0.140%`) |
| **W12 Live `tree_v2` Surplus** | `eval_w12_treev2_m6k6f5p10_120g.json` | `result.{win_rate,paired_swept_by_search,paired_swept_by_policy,p_value_independent_mcnemar,avg_search_ms}` | `0.6000` (`14-2`, `p = 0.00418`, `366.79 ms`, `+70 Elo`) |
| **W13 Live `tree_v2` Surplus** | `eval_w13_treev2_m6k6f5p10_120g.json` | `result.{win_rate,paired_swept_by_search,paired_swept_by_policy,p_value_independent_mcnemar,avg_search_ms}` | `0.5833` (`12-1`, `p = 0.00342`, `392.96 ms`, `+58 Elo`) |
| **W14 Live `tree_v2` Surplus** | `eval_w14_treev2_m6k6f5p10_120g.json` | `result.{win_rate,paired_swept_by_search,paired_swept_by_policy,p_value_independent_mcnemar,avg_search_ms,disagree_rate_when_triggered}` | `0.5750` (`13-4`, `p = 0.04904`, `488.35 ms`, `disagree 0.2082`, `+53 Elo`) |
| **W15 Live `tree_v2` Surplus** | `eval_w15_treev2_m6k6f5p10_120g.json` | `result.{win_rate,paired_swept_by_search,paired_swept_by_policy,paired_tied_seeds,p_value_independent_mcnemar,avg_search_ms,disagree_rate_when_triggered}` | `0.5250` (`4-1`, `55` tied, `p = 0.3750`, `689.64 ms`, `disagree 0.1701`, `+17 Elo`) |
| **W15 Closed-20 H2H & Canonical `400ep` Diag** | `eval_w15_iron_gate_canon_both.json` | `matchups.*`, `diagnostics.{belief_deck_acc,belief_threat_within_deck_macro_auroc,critic_hlgauss_ptie,actor_obs_value_head,actor_obs_raw_value_head}` | Cross/Mirror `argmax 0.5100/0.5167` (`51.25%`), `sample 0.4975/0.4854` (`49.30%`), `vs w13 0.5275/0.5312`; `T3+ 0.9951`, `T2 0.9651`, Handtrap `0.8671`; Critic `0.9313 / ECE 0.0071`; `ObsVal 0.8759 / ECE 0.0120`; `ObsRawVal 0.8760 / ECE 0.0126` |
| **W15 `CTO-ON` `400g argmax`** | `eval_w15_iron_gate_cto_on_argmax.json` | `matchups.*_cross_CRN.win_rate` | `0.5262` (`+4.37 pp` vs W14 `0.4825`) |
| **W15 Held-Out `OW_v3` H2H & `400ep` Diag** | `eval_w15_iron_gate_ow_v3_both.json` | `h2h_argmax.wr_20d`, `h2h_sample.wr_20d`, `selfplay_diag.{critic_auroc,critic_ece,critic_bss,obs_val_auroc,obs_val_ece,obs_val_bss,deck_acc_t2,deck_acc_t3p,belief_within_deck_macro_auroc}` | H2H `argmax 0.4875` (`9-12`), `sample 0.5083` (`15-13`); Diag Critic `0.9289 / ECE 0.0110 / BSS 0.5497`, `ObsVal 0.8617 / ECE 0.0161 / BSS 0.3799`, `T2 0.9133`, `T3+ 0.9727`, Threat `0.8021` |
| **W15 `M1->EP` Blunder Probe** | `m1ep_w15_phaseC.json` | `argmax.{chose_ep,m1_bp_ep_both_legal}`, `sample.{chose_ep,m1_bp_ep_both_legal}` | `argmax 0/712` (`0.000%`), `sample 1/743` (`0.135%`) |
| **W15 vs W14 Turn-1 X-Ray** | `t1_xray_w15_vs_w14.json` | `s4_d512_8l_w15_phaseC_ws16.*` vs `s4_d512_8l_w14_phaseC_ws16.*` | Solitaire ED `2.938` vs `2.850` (`WR 0.700` vs `0.675`); No-MC `1.949` vs `1.862`; Under-MC Prio-10 `1.333` vs `1.500`, All-20 `1.243` vs `1.395` |
| **W14 & W15 `20x20` Nash (`4,560g`)** | `s4_d512_8l_w14_meta_nash_argmax.json` & `_w15_` | `episodes_total`, `nash_equilibrium.weights` | W14: `ChaosRitual 0.6667`, `DMCR 0.1667`, `Blitzclique 0.1667`; W15: `ChaosRitual 0.5000`, `DMCR 0.3750`, `Blitzclique 0.1250` |
| **W15 vs W14 Net2WiderNet Plasticity Audit** | `plasticity_audit_w15_vs_w14.json` | `comparison.{w15_over_w14_loss_drop_ratio,min_w15_layer_r_eff,max_w15_dormant_protected,w15_layer_ablation_kl}`, `models.w15_phaseC.structural_activation_audit.gru_state_sat_gt_098` | Loss-drop ratio `1.1704x`, `dormant = 0.0`, `r_eff = 0.2076–0.2694`, `gru_sat = 0.0602`, Layer 5/6/7 ablation KL `0.007755 / 0.000107 / 0.000095` |
| **W15 600-Hand P5 v2 Full-T1 Ceiling Probe** | `p5_v2_ceiling_probe_w15.json` | `global_confirm_unbiased`, `global_select_in_sample`, `v2_ceiling_gate_pass`, `timing_breakdown.total.{pct,counts}`, `per_deck.*` | Unbiased `+3.17 pp` (`43.41% -> 46.58%`, CI `[+2.09, +4.21]`), `dJ +0.0311` vs in-sample `+8.29 pp` (`+5.12 pp` winner's curse), `v2_ceiling_gate_pass = false`; `27.68M` steps, `26.28M` GPU states, `0` Lua errors; GPU `48.64%`, C++ step `22.41%`, `replay+clone 22.82%`, Python `6.13%` |
| **Wave 15.5 (`bt2`) `1x TPU v5e` Training Log** | `s4_d512_w15_5_bt2.jsonl` | `100` rows (`update` `20..2000`), `global_step`, `sps`, `notfinite_cnt`, `approx_kl` | `16,384,000` steps, `mean_sps = 579.3`, `notfinite_cnt = 0`, `mean_kl = 0.00034` |
| **Wave 15.5 (`bt2`) Closed-20 H2H & Canonical `400ep` Diag** | `eval_s4_d512_w15_5_bt2_canon_both.json`, `eval_s4_d512_w15_5_bt2_cto_on_argmax.json`, `eval_bt2_vs_w15_canon_both.json` | `matchups.*`, `diagnostics.{belief_deck_acc,critic_hlgauss_ptie,actor_obs_value_head,actor_obs_raw_value_head}` | `vs W14`: `50.31%` argmax / `51.95%` sample / `52.38%` CTO-ON; `vs W15`: `50.47%` argmax / `51.33%` sample; **Records**: `Critic 0.9411`, `ObsRawVal 0.8782`, `Belief T3+ 0.9959` |
| **Wave 15.5 (`bt2`) Held-Out `OW_v3` & `M1->EP` & `tree_v2`** | `eval_s4_d512_w15_5_bt2_ow_v3_both.json`, `m1ep_s4_d512_w15_5_bt2.json`, `tree_v2_bt2_120g.json` | `h2h_argmax.wr_20d`, `h2h_sample.wr_20d`, `selfplay_diag.*`, `argmax.chose_ep`, `result.{win_rate,win_rate_19d,paired_swept_19d,p_value_mcnemar_19d}` | `OW_v3`: **`53.33%` argmax (`15-7`)** / **`54.58%` sample (`16-5, p=0.0266`)**, `Critic 0.9442`, `ObsVal 0.8806`; `M1->EP 0/732` argmax / `1/679` sample; `tree_v2 120g`: **`55.83%` (`9-2`) / 19d `57.02%` (`9-1, p=0.0215`)** |
