# YGOAI: TPU-Scale Imperfect-Information RL, Belief Modeling & PIMC Search for Modern TCGs

[![JAX / Flax / Optax](https://img.shields.io/badge/Framework-JAX%20%7C%20Flax%20%7C%20Optax-blue.svg)](https://github.com/google/jax)
[![Cloud TPU v5e](https://img.shields.io/badge/Hardware-Cloud%20TPU%20v5e%20%28v5litepod--4%29-4285F4.svg)](https://cloud.google.com/tpu)
[![Simulator](https://img.shields.io/badge/Simulator-Open--Source%20ygoenv%20%2F%20OCGCore-green.svg)](#repository-structure--open-source-reproduction)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **TL;DR** — **YGOAI** is an open-source academic reinforcement learning system written in pure **JAX / Flax / Optax** for mastering **modern competitive trading card games (Yu-Gi-Oh!)** inside the open-source C++ `ygoenv` / OCGCore simulator. In the research tradition of OpenSpiel, Hanabi, Poker (Pluribus), and Stratego (DeepNash), we combine an **asymmetric Transformer + GRU Actor-Critic (`8L/4L, d=512, ~78.5M` trainable parameters)**, **R-NaD + MMD-KL self-play league training**, **calibrated hidden-information belief modeling**, and **Perfect-Information Monte Carlo (PIMC) determinized tree search + Expert Iteration (ExIt)** verified across both **Cloud TPU v5e (`~3,796 SPS`, `5.33 GiB` HBM)** and **single-GPU NVIDIA CUDA/JAX (`1,763.7 SPS` on `1x H100 80GB HBM3` — `4.54x` RTX 3090's `388.1 SPS`, `0 NaN`, `0` Lua errors)** over **`2.24B+` cumulative environment steps**.

### Verification & Reproducibility Quick Links

- **Public Wave 14 Baseline Checkpoint (`d=512 8L/4L, 450M` steps) & SHA256 Assets**: **[GitHub Release `v0.1-w14-baseline`](https://github.com/WarmyWind/YGOAI/releases/tag/v0.1-w14-baseline)**
- **All-Time Search Record (`tree_v2(Soup-A)` vs `raw W14`: `59.17%`, `12-1`, `p=0.00342`), `Soup-A` (`1,040g 52.84%, p=0.0075`) & `R9-SoupA` (`CTO-ON 54.12%, p=0.0293`)**: **[`results/eval_soupa_treev2_vs_raw_w14_120g.json`](results/eval_soupa_treev2_vs_raw_w14_120g.json)** · **[`tools/model_soup.py`](tools/model_soup.py)** · **[`results/eval_s4_d512_soupA_bp01_r7v2br_canon_both.json`](results/eval_s4_d512_soupA_bp01_r7v2br_canon_both.json)** · **[`results/eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json`](results/eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json)**
- **Verified `1x NVIDIA H100 80GB HBM3` Pilot (`1,763.7 SPS`, `199,649` Audited P0-1 Shards, `27.84M` Stage 2 Log)**: **[`results/GPU_PILOT_PLAN.md`](results/GPU_PILOT_PLAN.md)** · **[`results/stage0_h100_summary.json`](results/stage0_h100_summary.json)** · **[`results/s4_d512_h100_s2_r6.jsonl`](results/s4_d512_h100_s2_r6.jsonl)** · **[`results/audit_search_shards_w16_r6_200k.json`](results/audit_search_shards_w16_r6_200k.json)**
- **Raw Unmodified Evaluation JSONs, `150M`-Step Training Logs & Reproduction Guide**: **[`results/REPRODUCE.md`](results/REPRODUCE.md)** · **[`results/bench_rtx3090_gpu_d512.jsonl`](results/bench_rtx3090_gpu_d512.jsonl)** · **[`results/`](results/)**

---

## At-a-Glance Verified Metrics

*All metrics below are measured strictly inside the open-source `ygoenv` simulator (`YGOPro-v1`) using locked seeds, Common Random Numbers (CRN), and zero-leak partial-observability evaluation.*

| Dimension | Verified Result | Details / Evaluation Protocol |
| --- | --- | --- |
| **Neural Architecture** | **`~78.5M` trainable params** | Pure JAX/Flax/Optax Asymmetric Actor-Critic (`Actor 8L` + `Critic 4L`, `d_model=512`, `head_dim=64`, `GRU 512`, `max_options=96`, `n_history=128`, `stop_grad_obs_value=True`, Phase-C structured tokens) |
| **Training Scale** | **`2.24B+` env steps** | `1.79B` steps (`6L d=256`) + **`616M` steps (`8L/4L d=512`)** through Wave 15.5 (`bt2`) via function-preserving `Net2WiderNet + Zero-Init Depth Stacking` |
| **Cloud TPU Efficiency** | **`~3,796 SPS` / `~44%` Learner MFU** | Single `v5litepod-4` (`4x TPU v5e`, `bfloat16` `pmap`, `512` parallel envs); **`5.33 / 15.75 GiB` peak HBM**, **`~35%` end-to-end MFU**, `0` NaNs, `0` Lua engine errors (`results/s4_d512_8l_w{14,15}_*.jsonl`) |
| **Single-GPU CUDA/JAX (`1x H100 80GB`)** | **`1,763.7 SPS`** (**`4.54x`** RTX 3090)<br>*(`50M = 7.87h`, `0` NaN, `0` Lua err)* | Full unfrozen `d=512 8L/4L` + SearchAux + `--opp-greedy` on `1x NVIDIA H100 80GB HBM3` (native Linux, `JAX 0.4.30` CUDA 12, `SRC_HASH=f5b40d35b7`): Bench C `1,763.7 SPS` (`128x128`, `mb=16, ga=4`, `62,077 MiB`, `612.9W`, `+26.0%` vs `1,400 SPS` anchor); Bench B `1,640.0 SPS` (`128x64`, `mb=8, ga=2`); RTX 3090 baseline `388.1 SPS` (`env_time < 0.5%`) ([`stage0_h100_summary.json`](results/stage0_h100_summary.json), [`bench_h100_gpu_d512.jsonl`](results/bench_h100_gpu_d512.jsonl), [`GPU_PILOT_PLAN.md`](results/GPU_PILOT_PLAN.md)) |
| **Audited P0-1 Search Shard Library** | **`199,649`** audited `512d` samples<br>**`r(v_search, z) = 0.732`** (`58` files) | `58` files (`108,457 [54.32%] tree_v2` + `91,192 [45.68%] tree_v3_hybrid`, `bt2` teacher, `exit_temp=0.035`, `2.20x` complex-combo boost): **`197,488 (98.92%)`** unique states, **`0`** exact duplicate files (`3` minor state collisions, `0.0015%`), **`0`** NaN/Inf, **`0`** `msg5/11`, `r(v,z)=0.7316` ([`audit_search_shards_w16_r6_200k.json`](results/audit_search_shards_w16_r6_200k.json)) |
| **Convex-Basin Model Soup (`Soup-A`, 0 Extra Steps)** | **Closed-20 `1,040g`: `52.84%` (`70-41, p=0.0075`)**<br>**All-Domain `1,280g`: `52.46%` (`p=0.0108`)**<br>**`OW ObsVal ECE 0.0112`** (`4.3x` vs W14) | [`tools/model_soup.py`](tools/model_soup.py) merging independent siblings `B_p01` + `R7-v2_BR` actor (`0.50/0.50`, rel L2 `0.0211`) & `R7-v2`-weighted critic (`0.25/0.25/0.50`, `ygoenv` V5 `SRC_HASH=f5b40d35b7`) vs `W14`: `640g CTO-OFF argmax 52.34%` (Cross `51.00%`, Mirror `54.58% p=0.0433`); `CTO-ON 400g 53.62%` (`p=0.0541`); `OW_v3 240g 50.83% (19d 51.43%)` argmax / `54.17% (19d 54.29%)` sample; `Canon ObsVal ECE 0.0142`; `M1->EP 0.146% (1/686)`. *Trade-off*: `T1 Under-MC All20 = 1.528` ([`canon`](results/eval_s4_d512_soupA_bp01_r7v2br_canon_both.json), [`cto`](results/eval_s4_d512_soupA_bp01_r7v2br_cto_on_argmax.json), [`ow_v3`](results/eval_s4_d512_soupA_bp01_r7v2br_ow_v3_both.json), [`m1ep`](results/m1ep_s4_d512_soupA_bp01_r7v2br.json), [`t1_xray`](results/t1_xray_s4_d512_soupA_bp01_r7v2br.json)) |
| **Inference-Time Search (All-Time Record)** | **`tree_v2(Soup-A)` vs `raw W14`: `59.17%` (`71/120, 12-1, p=0.00342`)**<br>**`19d 58.77%` (`11-1, p=0.00635`)**<br>Go 1st `60.0%` / Go 2nd `58.33%` | [`tools/p3_search_eval.py`](tools/p3_search_eval.py) `--opp-ckpt` (`120g CRN`, `ygoenv` V5 `SRC_HASH=f5b40d35b7`): **`tree_v2(Soup-A)`** sets all-time search-vs-W14 record at **`59.17%`** (`580.1 ms/search`, [`eval_soupa_treev2_vs_raw_w14_120g.json`](results/eval_soupa_treev2_vs_raw_w14_120g.json)); `tree_v2(R7-v2)` = `57.08% / 19d 57.89%` ([`expY1`](results/expY1_treev2_r7v2_vs_raw_w14_120g.json)); `tree_v2(R9-SoupA)` = `54.17% [8-3] / 19d 55.26% [8-2]` (`616.4 ms`, [`eval_r9_soupa_treev2_vs_raw_w14_120g.json`](results/eval_r9_soupa_treev2_vs_raw_w14_120g.json)); `Exp Y2` search-vs-search = `48.75%` ([`expY2`](results/expY2_treev2_r7v2_vs_treev2_w14_80g.json)) |
| **Model-Soup-Bootstrap RL (`R9-SoupA`, `12.3M` Steps)** | **Closed-20 `640g sample`: `53.59%`** (`Cross 53.75% p=0.040`)<br>**`CTO-ON 400g`: `54.12%` (`p=0.0293`)**<br>**`M1->EP 0.000%`**, `Under-MC 1.417` | Local `1x RTX 3090` (`tools/wave15/local_3090_r9_soupa*.sh`) warmstarted from `Soup-A`: `640g argmax 51.80%`, vs `bt2 52.50%`, vs `W13 54.75% (p=0.0066)`, Canon Critic `AUROC 0.9395 (BSS 0.5974)` / `ObsVal 0.8765`, `Under-MC All20` improved `1.528 -> 1.417 (WR 66.7%)`. *Honest trade-offs*: ECE `0.0272/0.0186` & `OW_v3 47.50%/49.17%` (from `canon=0.75`), targeted in `R10` (`canon=0.58`, [`canon`](results/eval_s4_d512_r9_soupa_190k_12m_3090_canon_both.json), [`cto`](results/eval_s4_d512_r9_soupa_190k_12m_3090_cto_on_argmax.json), [`ow_v3`](results/eval_s4_d512_r9_soupa_190k_12m_3090_ow_v3_both.json), [`m1ep`](results/m1ep_s4_d512_r9_soupa_190k_12m_3090.json), [`t1_xray`](results/t1_xray_s4_d512_r9_soupa_190k_12m_3090.json)) |
| **Opponent Archetype Belief** | **`99.59%` Turn 3+** (`96.54%` Turn 2) | All-time record on Wave 15.5 `bt2` canonical `400ep` locked-seed (`seed=90000`, `toggle_domain_rand=True`; W15: `99.51%`); unseen-deck `OW_v3`: `97.27%` (W15) / `96.96%` (`bt2`) |
| **Hidden Handtrap Inference** | **`0.8671` Macro AUROC** | W15 canonical within-deck hidden handtraps: Maxx "C" **`0.9544`**, Mulcharmy Fuwalos **`0.9403`**, Infinite Impermanence **`0.9269`** (unseen-deck `OW_v3`: `0.8093` `bt2` / `0.8021` W15) |
| **Value Discrimination & Calibration (Records)** | **AUROC (`bt2`): Critic `0.9411` / `0.9442` OW**<br>**`ObsRawVal 0.8782` / `0.8806` OW**<br>**ECE (W15): Critic `0.0071` / ObsVal `0.0120`** | `bt2` sets new all-time value-discrimination records (`Critic 0.9442` / `ObsVal 0.8806` on unseen `OW_v3`); W15 holds all-time calibration ECE records (`4.7x` unseen Critic ECE gain over W14) |
| **ExIt Search Absorption & R6 Teacher (`tree_v2`)** | **W12–W15: `+70 -> +53 -> +17 Elo`**<br>**Wave 15.5 `bt2`: `55.83%` / 19d `57.02%` (`p=0.0215`)** | `120g CRN` (`m=6, K=6, F=5, p=10`, `seed=210000`): W15 absorbed W14 search (`57.50% -> 52.50%`, `55/60` tied); `bt2`'s record value heads restored live search leverage (**`9-2` / 19d `9-1, p=0.0215`**), upgrading `bt2` to our strongest R6 search teacher |
| **Tactical Discipline & Blunders** | **`0 / 732` (`0.000%`) `M1->EP` (`bt2`)**<br>**Under-MC `ED = 1.333`** (`<= 1.35` gate, W15) | `M1->EP`: W15 `0/712` argmax / `1/743` sample; `bt2` `0/732` argmax / `1/679` (`0.147%`) sample; W15 Gate-1 T1 X-Ray improved all 3 buckets vs W14 |
| **Wave 15.5 (`bt2`) Open-World Breakthrough** | **`OW_v3` `53.33%` argmax (`15-7`)**<br>**`OW_v3` `54.58%` sample (`16-5, p=0.0266`)** | `16.38M` steps (`1x TPU v5e`, `ep=2`, `--opp-greedy`, `stop_frac=0.80`): reversed W15's `OW_v3` dip (`+4.58 pp` argmax); Closed-20 H2H vs W14 `50.31%` argmax / `51.95%` sample / `52.38%` CTO-ON (W14 retained as Closed-20 H2H Champion; `bt2` promoted as R6 teacher) |

---

## Why Modern TCGs Matter for Imperfect-Information RL

Classic game-AI benchmarks each isolate a subset of strategic reasoning: Go and Chess feature deep combinatorial tactics under **perfect information**; No-Limit Poker features **imperfect information** over compact action spaces; Stratego introduces large hidden deployment spaces with relatively homogeneous piece rules.

Modern competitive Yu-Gi-Oh! combines all of these challenges simultaneously inside a single deterministic rule engine (OCGCore):

- **Extreme Hidden Information & Dynamic Deduction**: Each player draws from a 40–60 card main deck plus a 15-card extra deck chosen from `>12,000` unique cards. Unlike Poker's static 52-card deck, even the *composition* of the opponent's deck is initially unknown and must be inferred online from revealed cards, play patterns, and observable priority-window cues.
- **Deep Combinatorial Action & Chain Stacks**: A single Turn 1 can span `30–80+` sequential decisions with up to `96` simultaneous legal actions, nested LIFO reactive chain stacks (where either player can interrupt any effect from hand), and hard once-per-turn / zone-placement / negation constraints.
- **High-Variance Risk-Reward Stopping Problems**: Draw-punishing handtraps (e.g., Maxx "C" and Mulcharmy Fuwalos) turn Turn 1 combo execution into an asymmetric stopping problem: over-extending hands the opponent lethal card advantage, while stopping too early leaves a vulnerable board.
- **Non-Transitive Metagames**: 20+ distinct archetypes form cyclic rock-paper-scissors matchups (`20x20` payoff matrices) where pure self-play without equilibrium regularization (R-NaD / MMD-KL / League) cycles or collapses.

---

## System Architecture & Cloud TPU Engineering

### 1. Asymmetric Actor-Critic with Structured Tokens & Calibrated Belief Feedback

During training, the Critic observes privileged hidden state (`oppo_info=True`, including the opponent's hidden hand and top-`k` deck ordering) to provide low-variance advantage estimates, while the Actor strictly receives zero-leak partial observations enforced by bit-exact Privileged-to-Imperfect Equivalence (PTIE) masking tests (`tests/test_engine_audit_fixes.py`).

```mermaid
flowchart LR
    subgraph OBS["Structured Observations (ygoenv V5)"]
        C["128 Card Slots (41B cards_ + 16B card_ext_)"]
        G["Global & Dynamic State (23B global_ + 48B dyn_)"]
        A["96 Legal Actions (12B actions_)"]
        H["128 Public History Events (14B h_actions_)"]
    end

    subgraph ENC["Shared Factorized Encoder (d=512, bfloat16)"]
        CE["Frozen Text Prior Embed_0 + Learnable Adapter_0"]
        PC["Phase-C Zero-Init Residual Gates"]
        TX["Transformer Card/History Self-Attention"]
    end

    subgraph ACT["Actor Backbone (8L d=512 + GRU 512, Partial Obs)"]
        AX["Action-to-Field Cross-Attn + Local Rel Emb"]
        GRU["Recurrent GRU State (512d)"]
        BEL["BeliefHead (Archetype + Within-Deck Handtraps)"]
        FILM["Stop-Grad FiLM Belief Feedback"]
        PI["Policy Logits (96 options)"]
        OV["Stop-Grad ObsValue + ObsRawValue Heads"]
    end

    subgraph CRIT["Privileged Critic (4L d=512, Train-Only)"]
        PRIV["Unmasked Opponent Hand + Top-K Deck Tokens"]
        VHEAD["HL-Gauss Distributional Value + Raw Win Prob"]
    end

    C --> CE --> PC --> TX
    G --> PC
    H --> TX
    TX --> AX
    A --> AX
    AX --> GRU
    GRU --> BEL
    BEL -->|"stop_gradient"| FILM
    FILM --> PI
    GRU --> PI
    GRU -->|"stop_gradient"| OV
    TX --> PRIV --> VHEAD
```

Key architectural choices proven via ablation:

- **Function-Preserving Scaling (`tools/net2wider_d256_to_d512.py`)**: Scaling directly from `6L d=256` (`1.79B` steps) to `8L/4L d=512` (`78.46M` trainable params) via **Net2WiderNet + Zero-Init Depth Stacking** preserves card-semantic alignment in `CardLookup/Adapter_0`. By contrast, training a randomly initialized `d=512` network via DAgger collapsed to **`46.25%`** against the smaller `6L` teacher.
- **Mandatory `stop_grad_obs_value=True`**: Decoupling `ObsValueHead` and `ObsRawValueHead` gradients from the shared Actor backbone prevents noisy partial-observation value targets from corrupting policy representations (removing `stop_grad` dropped H2H to `48.12%` and under-Maxx-C play by `-10.1 pp`).
- **Phase-C Structured Tokens (`ygoenv/ygoenv/ygopro/phase_c_obs.h`)**: `16B` per-card extensions (`card_ext_`: once-per-turn usage masks, chain membership, negation/targeting/attack flags) and `48B` dynamic globals (`dyn_`: column-level Impermanence locks, lingering handtrap flags, chain stack tracking, and priority-window flash cues under domain randomization).
- **TPU MXU & HBM Engineering**:
  - Pure JAX/Flax/Optax `pmap` across `4x TPU v5e` (`v5litepod-4`) in `bfloat16` compute with `fp32` master weights and optimizer states.
  - Card slot dimension padded to `128` (`max_cards=64` per side) for optimal TPU MXU tiling.
  - Achieved **`~3,796 SPS`**, **`5.33 GiB` peak HBM / `15.75 GiB`**, **`~44%` learner MFU / `~35%` end-to-end MFU**, and zero NaNs across `150M`-step waves.

### 2. Cloud TPU Self-Play League + PIMC Determinized Tree Search ExIt Loop

```mermaid
flowchart TD
    subgraph SIM["C++ ygoenv V5 Parallel EnvPool (512 Envs, Core Guard V4)"]
        ENV["OCGCore + Lua Bytecode Cache + CRN Paired Deals"]
    end

    subgraph TPU["Cloud TPU v5e Learner (4-Chip pmap, bfloat16)"]
        PPO["On-Policy PPO + UPGO + HL-Gauss Critic"]
        REG["Hybrid R-NaD + MMD-KL Regularization vs Frozen Anchors"]
        SA["Stratified Sharpened KL Search Aux (post-Adam s_vc scaling)"]
    end

    subgraph SEARCH["Offline / Async PIMC Tree Search (YGOSearchSession)"]
        BELW["Hypergeometric BeliefWorldSampler (K=6 worlds)"]
        TREE["tree_v2 / tree_v3_hybrid (m=6, F=5, p=10, clone_branches)"]
        AUDIT["Deep Shard Audit (0 dupes, 0 NaN, r(v,z)=0.717)"]
    end

    subgraph GATE["Iron Gate Evaluation & Nash Meta-Analysis"]
        EVAL["Closed-20 H2H + Held-Out OW + 400ep Calibration + 20x20 Nash"]
    end

    ENV -->|"Trajectories (3,796 SPS)"| PPO
    PPO --> REG
    REG -->|"Updated Policy"| ENV
    REG -->|"Champion Checkpoint"| BELW
    BELW --> TREE --> AUDIT
    AUDIT -->|"211k Verified 512d Shards"| SA
    SA --> REG
    REG --> EVAL
```

- **Hardened C++ Simulator (`ygoenv` V5)**: Built atop open-source `ygopro-core` and `envpool`, extended with **Core Guard V4** (`patch_ocgcore.py`: `100M` Lua instruction budget, `4M` group cap, compiled Lua bytecode caching -> `0` hangs and `0` Lua errors across `150M` steps), **Common Random Numbers (CRN)** paired deal seeding, and **`YGOSearchSession.clone_branches()`** (`search_session.h`) for bit-exact multi-ply tree branching without unsafe post-JAX `fork()`.
- **PIMC Determinized Tree Search (`ygoai/rl/jax/search_p3.py`)**: Samples `K=6` consistent hidden opponent hands/decks from the policy's calibrated hypergeometric-centered `BeliefWorldSampler`, expands `m=6` top root candidates (explicitly safeguarding `End Phase / Cancel` candidates under Maxx "C" with turn-boundary horizon alignment), evaluates depth-`p=10` rollouts under fixed pessimism (`opp_pessimism=0.50`), and logs unbiased full-game shards (`0` outcome filtering to prevent survivor bias).

---

## Empirical Findings & Honest Wave 15 Final Analysis

### Wave 12 → Wave 15.5 Trajectory (`d=512 8L/4L` Era, Open-Source `ygoenv` V5)

| Wave | `d=512` Steps | Adjacent H2H (`argmax` vs prev) | Held-Out OW H2H (`argmax` / `sample`) | Unseen-Deck OW Diag (`Critic` / `ObsVal` AUROC, ECE) | Canonical `400ep` Diag (`Critic` / `ObsVal`, Belief) | Live `tree_v2` Surplus (`120g CRN`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Wave 12** | `150M` | `51.88%` Cross / `49.17%` Mirror | `49.17%` / `50.62%` | `0.9074` (`0.0283`) / `0.8396` (`0.0145`) | — | **`60.00%`** (`14-2`, `p=0.0042`, `366.8 ms`, `+70 Elo`) |
| **Wave 13** | `300M` | `52.00%` Cross / `54.58%` Mirror | **`56.25%`** (`p=0.017`) / `51.67%` | `0.9195` (`0.0132`) / `0.8526` (`0.0133`) | — | **`58.33%`** (`12-1`, `p=0.0034`, `393.0 ms`, `+58 Elo`) |
| **Wave 14** *(Closed-20 H2H Champion)* | `450M` | `51.75%` Cross (`19d 53.02%`) / `51.67%` Mirror<br>*(`54.34%` vs W12, `p=5.37e-5`)* | **`55.00%`** (`p=0.036`) / `51.25%` | `0.8832` (`0.0514`) / `0.8186` (`0.0485`) | — | **`57.50%`** (`13-4`, `p=0.0490`, `488.4 ms`, `+53 Elo`) |
| **Wave 15** *(Calibrated Foundation)* | `600M` | `51.25%` (`640g`: Cross `51.00%`, Mirror `51.67%`)<br>**`CTO-ON 52.62%` (`+4.37 pp`)**; `1,040g` `51.78%`<br>*(`52.75% argmax` / `53.12% sample` vs W13)* | `48.75%` (`9-12`) / `50.83%` (`15-13`) *(60 unseen `OW_v3` decks)* | **`0.9289` (`0.0110`)** / **`0.8617` (`0.0161`)**<br>*(BSS `0.5497/0.3799`, `T3+ 97.27%`, Threat `0.8021`)* | **`0.9313` (`0.0071`)** / **`0.8759` (`0.0120`)**<br>**`T3+ 99.51%`**, Handtrap **`0.8671`** | **`52.50%`** (`4-1`, `p=0.3750`, `689.6 ms`, **`+17 Elo`**, `55/60` tied) |
| **Wave 15.5 (`bt2`)** *(R6 Search Teacher)* | `616.4M` (`+16.38M` `1x TPU v5e`) | `vs W14`: `50.31%` argmax / `51.95%` sample / **`52.38%` CTO-ON**<br>`vs W15`: `50.47%` argmax / `51.33%` sample | **`53.33%`** (`15-7`) / **`54.58%`** (`16-5`, **`p=0.0266`**) `vs W14` | **`0.9442` (`0.0252`)** / **`0.8806` (`0.0193`)**<br>*(BSS `0.6050/0.4184`, `T3+ 96.96%`, Threat `0.8093`)* | **`0.9411` (`0.0202`)** / **`ObsRawVal 0.8782`**<br>**`T3+ 99.59%`**, `M1->EP 0/732` | **`55.83%`** (`9-2`, `588.5 ms`, `+41 Elo`)<br>**19d `57.02%`** (`9-1`, **`p=0.0215`**) |
| **`Soup-A`** *(Convex-Basin Sibling Soup, 0 Extra Steps)* | `0` extra steps (`B_p01` + `R7-v2_BR` actor `0.5/0.5`; `R7-v2` critic `0.5`) | `vs W14` (`640g`): **`52.34%`** (`Cross 51.00%`, **`Mirror 54.58% p=0.0433`**)<br>**`CTO-ON 53.62%` (`p=0.0541`)**; **`1,040g 52.84%` (`70-41, p=0.0075`)**<br>*(`51.75%` vs `bt2`, `54.00%` vs W13)* | `50.83%` (`19d 51.43%`) / **`54.17%`** (`19d 54.29%`) `vs W14`<br>*(`1,280g` All-Domain argmax **`52.46%, p=0.0108`**)* | `0.9294` (`0.0166`) / `0.8513` (**`0.0112`**, **`4.3x`** vs W14)<br>*(**`T3+ 97.67%`**, Threat **`0.8118`**)* | `0.9346` (`0.0158`) / `0.8685` (**`0.0142`**)<br>**`T3+ 99.52%`**, `M1->EP 1/686 (0.146%)` | **vs raw W14: `59.17%`** (`71/120`, `12-1`, **`p=0.00342`**; **`19d 58.77%`**, `580 ms`) |
| **`R9-SoupA`** *(Soup-A Bootstrap RL)* | `+12.3M` (`1x RTX 3090`, `canon=0.75`) | `vs W14` (`640g`): **`53.59%` sample** (`Cross 53.75% p=0.040`, `Mirror 53.33%`) / `51.80%` argmax<br>**`CTO-ON 54.12%` (`p=0.0293`)**; `52.50%` vs `bt2`; **`54.75%` vs W13 (`p=0.0066`)** | `47.50%` / `49.17%` `vs W14`<br>*(honest dip from `canon=0.75` -> `R10 canon=0.58`)* | `0.9194` (`0.0150`) / `0.8277` (`0.0232`)<br>*(`T3+ 96.33%`, Threat `0.8105`)* | **`0.9395`** (`0.0272`, `BSS 0.5974`) / **`0.8765`** (`0.0186`)<br>**`M1->EP 0/713 (0.000%)`**, `Under-MC 1.417 (WR 66.7%)` | vs raw W14: `54.17%` (`65/120`, `8-3`; `19d 55.26%`, `616 ms`) |

### Complete Wave 15 Iron Gate Results & Honest Governance Decision

Wave 15 (`450M -> 600M`, `150M` steps on `v5litepod-4`) completed **100% of its 9-Step Iron Gate** on the open-source `ygoenv` V5 simulator (all unmodified raw JSON/JSONL artifacts committed in [`results/`](results/REPRODUCE.md)), yielding four clear structural breakthroughs alongside an honest H2H plateau:

- **1. Dramatic ExIt Search Absorption (`+70 Elo -> +53 Elo -> +17 Elo`)**: Across the identical locked-seed `120g CRN` benchmark (`tree_v2 m=6, K=6, F=5, p=10`, `seed=210000`), live search surplus over raw policy declined monotonically from **`60.00%` (`14-2`, `p = 0.0042`, `+70 Elo`)** on Wave 12 and **`57.50%` (`13-4`, `p = 0.0490`, `488.4 ms`, `disagree = 20.82%`, `+53 Elo`)** on Wave 14 down to **`52.50%` (`4-1`, `p = 0.3750`, `689.6 ms`, `19d 52.63%`, `disagree = 17.01%`, `55/60` pairs tied, `+17 Elo`)** on Wave 15—passing our `<= 55.0%` ExIt absorption gate and demonstrating that Wave 15 successfully internalized the W14-generation search teacher.
- **2. All-Time Record Calibration & Unseen-Deck Generalization**: On canonical `400ep` locked-seed diagnostics (`seed=90000`, `toggle_domain_rand=True`), Wave 15 set project records across every belief and value metric (`Critic AUROC = 0.9313 / ECE = 0.0071`, `ObsValue AUROC = 0.8759 / ECE = 0.0120`, `ObsRawValue = 0.8760 / ECE = 0.0126`, Opponent Archetype `T3+ = 99.51%`, `T2 = 96.51%`, Within-Deck Handtrap Macro `AUROC = 0.8671`). Crucially, on **60 completely unseen `OW_v3` deck variants (`400ep`)**, Wave 15 improved Critic `ECE` by **`4.7x`** (`0.0514 -> 0.0110`, `AUROC 0.8832 -> 0.9289`, `BSS = 0.5497`) and `ObsValue ECE` by **`3.0x`** (`0.0485 -> 0.0161`, `AUROC 0.8186 -> 0.8617`, `BSS = 0.3799`), with `97.27%` Turn-3+ unseen-deck belief accuracy and `0` draws.
- **3. Tactical Discipline & Zero-Blunder Execution**: `M1->EP` premature end-phase blunders hit **`0 / 712 (0.000%)` argmax** (`1 / 743 = 0.135%` sample). On Gate-1 stratified Turn-1 X-Ray (`w15 vs w14`, locked seeds), Wave 15 improved all three regimes: Solitaire Priority-10 (`ED 2.850 -> 2.938`, WR `67.5% -> 70.0%`), Live No-Maxx-C Priority-10 (`ED 1.862 -> 1.949`), and **Live Under-Maxx-C / Fuwalos discipline** (`Priority-10 ED 1.500 -> 1.333`, passing the `<= 1.35` gate; `All-20 ED 1.395 -> 1.243`).
- **4. `20x20` Meta-Game Nash Equilibrium (`4,560g argmax` CRN)**: `ChaosRitual` Nash dominance dropped **`-16.7 pp`** from `66.7%` (W14) to **`50.0%`** (W15: `ChaosRitual 50.0%`, `DarkMagicianChaosRitual 37.5%`, `Blitzclique 12.5%`), with broad matrix win-rate gains across complex archetypes (`DarkMagician +4.83 pp`, `Witchcrafter +4.60 pp`, `Elfnote +3.07 pp`, `Maliss +2.85 pp`, `Unchained +2.85 pp`, `Dracotail +2.41 pp`)—though complex combo decks still hold `0%` exact Nash support, leaving clear headroom for targeted next-generation search shards.

> **Anti-Goodhart Governance Decision**: Despite setting all-time records in calibration, belief, Turn-1 discipline, `CTO-ON` (`52.62%`, `+4.37 pp`), and ExIt search absorption (`+53 Elo -> +17 Elo`), Wave 15's Closed-20 `640g argmax` (`51.25%`, `33-25`, `p = 0.358`) and `OW_v3 argmax` (`48.75%`, `9-12`, `p = 0.664`) fell below our strict `>= 52.5%` promotion threshold. Under our Anti-Goodhart discipline, we **do NOT promote Wave 15 over Wave 14 as H2H Champion**; instead, we retain Wave 15 as our **all-time best-calibrated value/belief/Turn-1 warmstart foundation**.

Full `upd=0..4577` training trajectory analysis paired with our **Stage 2C / 2E** controlled ablations (`ObsRawVal AUROC 0.8968`, `Critic AUROC 0.9573`, **`59-26` paired sample sweeps, `p = 0.00044`**) confirmed the **three concrete levers** now under active testing in **Wave 15.5 (`36M`-step TPU v5e ablations)**:

1. **Unlocking `kl_adaptive` Step Size (`ga=2 + lr_max=4.5e-5` Throttling)**: Wave 15 held per-update PPO `approx_kl` around **`~0.0003`** (`~3x` below `target_kl=0.001`), starving policy displacement relative to value/belief fitting.
2. **Tightening Terminal Policy Entropy (`0.266 -> ~0.20`)**: Elevated entropy (`0.266` vs `0.248` in W14) helped value/belief coverage and `CTO-ON` (`+4.37 pp`) while softening stochastic `sample` tails (`49.30%`) and deterministic H2H sharpness.
3. **Stronger `SA:PPO` Ratio + Deterministic Anchors (`--opp-greedy`) + Fresh R6 Search Shards**: Replacing a `29:1` static Wave 14 shard bank with tighter **`4:1`–`8:1`** ExIt cycles, deterministic (`--opp-greedy`) league anchors, and fresh Wave 15-generated R6 shards targeting complex combo archetypes.

---

## Hard-Won Engineering Lessons & Negative Results

A full ledger of all 11 falsified hypotheses and root-cause analyses lives in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md). Highlights that frequently bite large-scale RL / ExIt pipelines:

- **Blindfolded Zero-Mask ExIt Bug**: `YGOSearchSession` (`oppo_info=False`) exports an all-zero `mask_` tensor because hidden cards are already stripped in C++. Passing those shards to the Actor with `info_mask=True` silently zeroed out all 128 card tokens during distillation, capping `search_aux_agree` at `~0.51` instead of `~0.79`. Fixed with an explicit all-zero mask guard and automated invariant test.
- **Stratified Reweighting Index Bug (`global_[:, 6]` vs `global_[:, 7]`)**: Reading `is_first` (`[:, 6]`) instead of `is_my_turn` (`[:, 7]`) inverted stratification weights across `45.26%` (`95,530 / 211,090`) of search shards, suppressing opponent-turn defensive states by `3.55x`. Caught by an independent read-only audit before Wave 15 and locked in `tests/test_w15_redteam_invariants.py`.
- **Adam Scale Invariance on `stop_grad` Value Heads**: Putting a scalar loss coefficient `s_vc=0.25` inside a dedicated Adam optimizer for `stop_gradient`-decoupled value heads cancels out (`grad * 0.25 / (|grad| * 0.25) = 1.0`), updating value heads at `4x` the intended rate. Fixed via post-Adam `optax.masked(optax.scale(s_vc), _is_actor_ov_leaf)`.
- **Pure Offline BC Destroys PPO Sharpness**: Soft KL distillation (`temp=1.0, ls=0.03`) toward high-entropy `pi_search` (`H ≈ 0.55`) flattened the sharp PPO policy (`H ≈ 0.25`), crashing held-out Open-World `sample` win rate to **`39.58%` (`p = 2.2e-5`)**. Online PPO interleaved with sharpened `search_aux` (`temp=0.35, ls=0.0`) is strictly necessary to preserve on-policy outcome verification.
- **Input Feature Dropout Breaks On-Policy PPO IS Ratios**: Enabling `card_ext_drop_rate=0.10` with `train=False` during rollouts and `train=True` during learner updates adds `0.015–0.035` noise to `approx_kl` even at zero weight change, immediately collapsing `kl_adaptive` learning rate to its floor.
- **Unconstrained `TurnOrderHead` Death Spiral**: Allowing free turn-order selection on a pool where all 20 archetypes prefer going first caused a temporarily weaker archetype (`Lunalight`) to escape to going second (`P(Go1st) -> 0.043`), starving itself of Turn-1 combo experience (`-16.25 pp`). Solved by zeroing `TurnOrderHead_out` (never `TurnOrderHead_mlp`!) and locking `turn_order_lr_mult=0` until dedicated blind-going-second archetypes join the pool.
- **Offline 1-Step `Layer_6/7`-Only Adapter (`A-23`, `tools/w15_exit_kl_distill.py --only-added-layers`)**: Fine-tuning only the top zero-init depth-stacked layers (`Layer_6/7`) via offline 1-step KL distillation reduced validation KL by **`-34.6%`** on held-out search shards, yet suffered a **`-3.0 pp` closed-loop H2H loss** against its frozen base (**`47.00%`, `p = 0.029`**) due to open-loop compounding exposure bias under multi-step autoregressive rollouts.
- **Online TD `CriticQ` VRPO Control Variate (`D-03`, `scripts/cleanba_p3_league.py --use-q-head`)**: Implementing an exact zero-bias action-value (`CriticQ`) variance-reduction control variate (`compute_centered_q_control_variate` + `compute_centered_cv_trace`) confirmed that at converged low policy entropy (`ent ≈ 0.265`), the learned action-advantage spread shrinks to `qStd = 0.001–0.002`, yielding only **`0.0%–0.4%` empirical variance reduction** (`~1:35` SNR). Large-batch multi-chip rollouts remain strictly superior for PPO gradient variance reduction.
- **Recursive Parent-Child Model Soup (`A-24`, `Soup-2A` & `Soup-2B`)**: Applying convex-basin averaging recursively to `Soup-A` and its own single RL child `R9-SoupA` (both `50/50` `Soup-2A` and `2/3-1/3` 3-way centroid `Soup-2B`) dropped Closed-20 `640g argmax` H2H vs `W14` to **`50.47%`** (`Soup-2A`) and **`50.78%`** (`Soup-2B`), kept `OW_v3 argmax` depressed (`48.75%` / `47.50%`), and regressed `Soup-2B M1->EP` sample blunder rate to **`0.431%` (`3 / 696`)** ([`soup2A`](results/eval_s4_d512_soup2A_soupa_r9_50_50_tourney_canon_argmax.json), [`soup2B`](results/eval_s4_d512_soup2B_3way_eq_tourney_canon_argmax.json), [`soup2B m1ep`](results/m1ep_s4_d512_soup2B_3way_eq.json)). Model Soup provides robust gains across **independent sibling branches** (`B_p01` + `R7-v2_BR` -> `Soup-A`), **not recursively** across a parent soup and its single RL child.

---

## Research Roadmap: Wave 15.5 Ablations, Tight-Loop Online ExIt & Open-World Scaling

1. **Wave 15.5 Controlled TPU v5e Ablations (`36M`-Step Warmstarts from Wave 15)**: Validate the three trajectory-verified levers before committing the next `150M`-step main run: (a) unlocking `kl_adaptive` step size above the `0.0003` floor, (b) annealing terminal policy entropy (`0.266 -> ~0.20`), and (c) combining a stronger `SA:PPO` ExIt ratio with deterministic (`--opp-greedy`) league anchors and fresh Wave 15 R6 search shards focused on complex combo archetypes.
2. **Tight-Loop Online ExIt (`30M–50M` Refresh Cycles)**: Replace static `150M`-step shard banks (`29:1` dilution) with tighter online ExIt cycles that refresh `tree_v2 / tree_v3_hybrid` shards every `30M–50M` steps—now critical since Wave 15 has already absorbed W14-generation `tree_v2` search down from `+53 Elo` (`57.50%`) to `+17 Elo` (`52.50%`).
3. **Expanding Archetype Diversity & `TurnOrderHead` Unlock**: Introduce blind-going-second archetypes alongside multi-layer partial-slice warmstarting (`BeliefHead` + `belief_fb_mlp`) and scale from 20 competitive archetypes toward 60–80+ open-world archetypes with `schema_v2` zero-violation deck randomization.
4. **Sub-Millisecond Copy-on-Write Search Backends & Adaptive Metagame**: Evaluate Copy-on-Write simulator cloning (`~5 us` per clone vs replay-based cloning) to unlock deeper infoset search beyond flat PIMC, paired with Nash meta-solvers (`tools/p4_meta_solver.py`) and `lua_err == 0` CRN-verified deck optimization once complex archetypes earn positive Nash support.

---

## Repository Structure & Open-Source Reproduction

### Directory Layout

```text
YGOAI/
├── ygoai/
│   ├── rl/jax/
│   │   ├── agent_p2.py              # Asymmetric Transformer+GRU Actor (8L) & Privileged Critic (4L)
│   │   ├── search_p3.py             # PIMC tree_v2 / tree_v3_hybrid & hypergeometric BeliefWorldSampler
│   │   ├── belief.py                # Opponent archetype + within-deck handtrap belief heads
│   │   ├── hl_gauss.py              # HL-Gauss distributional value loss & calibration utilities
│   │   ├── rnad.py                  # R-NaD + MMD-KL policy regularization
│   │   ├── transformer.py           # Action-field cross-attention & structured card attention blocks
│   │   └── modules.py               # Residual, FiLM, and normalization primitives
│   └── deck/                        # Multivariate hypergeometric opening-hand & Nash meta-game math
├── scripts/
│   └── cleanba_p3_league.py         # Pure JAX/Flax/Optax TPU pmap PPO+UPGO+R-NaD+ExIt league trainer
├── ygoenv/ygoenv/ygopro/
│   ├── ygopro.h                     # YGOProEnvImpl & YGOProEnv (PTIE masking, Phase-C obs, CRN)
│   ├── ygopro_types.h               # Modularized specs, profile counters, and card/action structs
│   ├── ygopro_messages.inl          # Modularized OCGCore message protocol decoder
│   ├── phase_c_obs.h                # 16B card_ext_ + 48B dyn_ structured observation tracker
│   ├── search_session.h             # Lock-free parallel YGOSearchSession + bit-exact clone_branches()
│   ├── ygopro.cpp                   # pybind11 module & profile telemetry exports
│   └── patch_ocgcore.py             # Idempotent Core Guard V4 patcher (Lua 100M cap, 4M group cap, bytecode cache)
├── tools/
│   ├── gcp_tpu_worker.py            # Cloud TPU v5e Spot orchestrator (GCS resumable staging, clean teardown)
│   ├── gcp_tpu_bootstrap.sh         # Remote TPU VM JAX + native C++ ygoenv build bootstrap
│   ├── build_ygopro_so.sh           # Full-chain -O3 -march=native -flto (+ optional PGO) C++ engine builder
│   ├── s2_eval.py                   # Locked-seed CRN H2H, belief accuracy, & value ECE/AUROC evaluator
│   ├── eval_openworld_heldout.py    # Held-out randomized deck generalization benchmark
│   ├── p3_search_eval.py            # Live CRN search-surplus benchmark (tree_v2 / tree_v3_hybrid)
│   ├── p4_tree_v2_shards.py         # Unbiased ExIt search shard collector (with NaN write guards)
│   ├── audit_search_shards_deep.py  # Shard deduplication, NaN/Inf, state-uniqueness & correlation auditor
│   ├── p4_meta_solver.py            # Payoff matrix & Nash equilibrium metagame solver
│   ├── p4_deck_randomization.py     # Schema-constrained legal deck variant generator
│   ├── net2wider_d256_to_d512.py    # Function-preserving Net2WiderNet + zero-init depth stacker
│   ├── model_soup.py                # Convex-basin Linear-Mode-Connectivity weighted parameter averaging
│   ├── w15_exit_kl_distill.py       # Offline KL-anchored ExIt distillation ablation harness (--only-added-layers)
│   ├── lium_h100/                   # Native Linux 1x H100 80GB bootstrap & Stage 0/1 reproduction scripts
│   ├── wave15/                      # Portable single-GPU RTX 3090 R9-SoupA, R10-OWBal & Soup-2 eval scripts
│   └── probe_{m1_to_ep,t1_split_xray}.py # Gameplay behavioral diagnostics
├── results/
│   ├── REPRODUCE.md                 # End-to-end verification guide & 1-to-1 metric-to-JSON lineage map
│   ├── GPU_PILOT_PLAN.md            # Measured 1x H100 80GB pilot results, Soup-A, R9-SoupA, A-24 & Phase-2 plan
│   ├── bench_h100_gpu_d512*.jsonl   # Unmodified 1x H100 80GB Stage 0 calibration logs (Bench A/B/C) & summary JSON
│   ├── s4_d512_h100_s2_r6.jsonl     # Unmodified Stage 2 Part-1 1x H100 training log (27.84M steps, 339 rows)
│   ├── audit_search_shards_w16_r6_200k.json # Deep audit of 199,649 P0-1 shards (58 files, r(v,z)=0.7316)
│   ├── eval_soupa_treev2_vs_raw_w14_120g.json # All-time search record: 59.17% (12-1, p=0.00342) vs raw W14
│   ├── eval_s4_d512_{soupA,r9_soupa,soup2A,soup2B}_*.json # Soup-A, R9-SoupA, & A-24 Soup-2 Iron Gate JSONs
│   ├── expY{1,2}_treev2_*.json      # Cross-model Exp Y tree_v2 inference search benchmark JSONs
│   ├── bench_rtx3090_gpu_d512.jsonl # Unmodified single-GPU RTX 3090 CUDA/JAX full d=512 training telemetry
│   ├── eval_w14_* / eval_w15_*.json # Unmodified raw CRN H2H, OW_v3, tree_v2, Nash, M1->EP, & T1 X-Ray JSONs
│   └── s4_d512_8l_w{14,15}_*.jsonl  # Unmodified 150M-step Cloud TPU v5litepod-4 training telemetry logs
├── tests/
│   ├── test_engine_audit_fixes.py   # Static & runtime PTIE zero-leak, Core Guard V4, & clone_branches tests
│   └── test_w15_redteam_invariants.py # Pure-Python automated regression suite for all P0/P1 invariants
└── docs/
    └── EXPERIMENT_LOG.md            # Detailed wave-by-wave quantitative ledger & negative results
```

### Quick Start & Open-Source `ygoenv` Setup

> **Pre-Trained Baseline Weights & Verification Assets**: Download the verified **Wave 14 (`d=512 8L/4L, 450M` steps)** `fp16` checkpoint and numeric benchmark assets from GitHub Release **[`v0.1-w14-baseline`](https://github.com/WarmyWind/YGOAI/releases/tag/v0.1-w14-baseline)** and follow **[`results/REPRODUCE.md`](results/REPRODUCE.md)** to verify SHA256 checksums and reproduce every evaluation metric.
>
> **Note on Copyrighted Game Assets**: This repository and its Releases contain **code, pure numerical tensors/IDs, and documentation only**—no compiled binaries and no copyrighted upstream `.lua` card scripts, artwork, or `cards.cdb` databases. Follow the upstream open-source `ygoenv` / OCGCore setup steps below to fetch them cleanly on Linux (Ubuntu 22.04+ / Cloud TPU VM).

1. **Install Python & JAX/Flax/Optax**:
   ```bash
   # Cloud TPU (v5e / v4):
   pip install "numpy<2" "jax[tpu]==0.4.30" "flax==0.8.5" "optax==0.2.5" \
     -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

   # Or GPU / CPU:
   # pip install "numpy<2" "jax[cuda12]==0.4.30" "flax==0.8.5" "optax==0.2.5"

   pip install -e ygoenv
   pip install -e .
   ```

2. **Fetch Open-Source Simulator Assets & Build `ygopro_ygoenv.so`**:
   ```bash
   # Downloads open-source mycard/ygopro-database & mycard/ygopro-scripts (per upstream ygo-agent Makefile)
   make assets script

   # Generate scripts/code_list.txt from your cards.cdb (or use upstream ygo-agent releases)
   python3 scripts/card/code_list.py

   # Build native -O3 -march=native -flto ygopro_ygoenv.so with Core Guard V4 (patch_ocgcore.py)
   bash tools/build_ygopro_so.sh
   ```

3. **Run Pure-Python Static Invariant Tests (No GPU/TPU Needed)**:
   ```bash
   python3 tests/test_engine_audit_fixes.py --static-only
   python3 tests/test_w15_redteam_invariants.py
   ```

4. **Run Single-GPU CUDA/JAX Training or Multi-Chip Cloud TPU Training**:
   ```bash
   # Single-GPU NVIDIA CUDA/JAX training smoke test (measured 388.1 SPS on RTX 3090; see results/GPU_PILOT_PLAN.md):
   cd scripts && python3 -u cleanba_p3_league.py \
     --actor-device-ids 0 --learner-device-ids 0 \
     --deck ../assets/deck_md_2026 --prior-file ../assets/embeddings/md_card_priors_bge_256.npz \
     --checkpoint ../checkpoints/s4_d512_8l_w14_phaseC_ws16.flax_model \
     --m1.num-layers 8 --m1.num-channels 512 --m1.critic-num-layers 4 --m1.stop-grad-obs-value \
     --max-options 96 --max-cards 64 --n-history-actions 128 --local-num-envs 64 --num-actor-threads 1 --num-steps 128 \
     --num-minibatches 32 --grad-accum-steps 8 --update-epochs 1 --actor-freeze-updates 0 --total-timesteps 131072

   # Or preview multi-chip Cloud TPU (v5litepod-4) CLI & GCS staging without provisioning any TPU VM:
   python3 tools/gcp_tpu_worker.py \
     --project YOUR_GCP_PROJECT \
     --gcs-bucket YOUR_GCS_BUCKET \
     --accelerator-type v5litepod-4 \
     --all-local-devices \
     --role main --num-layers 8 --critic-num-layers 4 --num-channels 512 \
     --max-options 96 --n-history-actions 128 --use-phase-c-obs \
     --stop-grad-obs-value --dry-run
   ```

---

## License, Attribution & Acknowledgments

- **License**: Released under the [MIT License](LICENSE).
- **Upstream Open-Source Foundations**: Built upon [sbl1996/ygo-agent](https://github.com/sbl1996/ygo-agent) (MIT License, Copyright 2024 Hastur), [sail-sg/envpool](https://github.com/sail-sg/envpool) (Apache License 2.0, Copyright 2021 Garena Online Private Limited), and [Fluorohydride/ygopro-core](https://github.com/Fluorohydride/ygopro-core).
- **Compute Acknowledgments**:
  - **[Lium](https://lium.io)**: Grateful acknowledgment for GPU compute grant support on **`1x NVIDIA H100 80GB HBM3`**, which enabled verified execution of Stage 0 (`d=512 8L/4L` CUDA/JAX calibration at `1,763.7 SPS`) and Stage 1 (`61,871` audited R6 PIMC search shards; see [`results/GPU_PILOT_PLAN.md`](results/GPU_PILOT_PLAN.md)).
  - **Google Cloud TPUs**: Large-scale JAX/Flax/Optax training experiments run on **Google Cloud TPUs (`v5e` / `v5litepod-4`)**. *(Additional research compute acknowledgments—including Google TPU Research Cloud (TRC) support upon award—will be maintained here as open-source research milestones progress.)*
