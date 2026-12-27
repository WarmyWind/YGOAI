# YGOAI Empirical Progression, Ablations & Negative Results Log

This document distills the quantitative experimental record across the `YGOAI` research lineage (`2.24B+` cumulative environment steps on the open-source `ygoenv` / OCGCore simulator in pure JAX/Flax/Optax), including controlled ablations and falsified hypotheses that shaped the current `d=512 8L/4L` architecture and Expert Iteration (ExIt) pipeline.

All metrics reported below are measured strictly inside the open-source `ygoenv` simulator (`YGOPro-v1`) under locked seeds and Common Random Numbers (CRN).

---

## 1. Training Lineage Overview

### Phase I — Foundation & `6L d=256` Era (`0 -> 1.79B` Steps)

| Stage / Wave | Architecture & Engine | Cumulative Steps | Key Algorithmic & Engine Milestones | Verified Simulator Metrics | Core Takeaway |
| --- | --- | --- | --- | --- | --- |
| **P0–P4.5** | `4L/6L d=256`; patched `ygoenv` | `~300M` | Fixed card-ID zeroing, public-card perspective flip, Critic RNN resets, and draw truncation; built batched JAX inference pipeline | Major step-throughput and training-stability gains after correctness audit | Fix simulator & observation correctness before scaling compute |
| **Wave 1–4** | `6L d=256`, Phase A/B obs | `300M -> 750M` | Column-aware negation tracking, priority-toggle domain randomization, open-world deck variants, initial `20x20` Nash analysis | Live `tree_v2` search reached `+108 Elo` (`65.0%`) at `295M` | Small offline ExIt (`13.5k` samples) destabilized policy; large unbiased online ExIt required |
| **Wave 5–7** | `6L d=256`, Phase C dual-path obs | `750M -> 1.19B` | Added `16B` per-card `card_ext_` + `48B` dynamic `dyn_` tokens with zero-init residual gates and PTIE zero-leak parity tests | Verified zero-leak bit-exact parity between privileged `oppo_info=True` masked and `oppo_info=False` | Strict PTIE parity guarantees Critic privilege without Actor leakage |
| **Wave 8–10** | `6L d=256` (`12.7M` Actor / `7.5M` Critic), **Core Guard V4**, `max_options=96` | `1.34B -> 1.64B` | Hard Lua instruction (`100M`) & group (`4M`) guards + bytecode caching (`0.0534` truncations/1M steps, `8,511 SPS` on TPU) | `w10 vs w9`: `50.43% (+3 Elo)`; `w10 vs w7`: `56.75% (+47 Elo)`; live `tree_v2` still `+59 Elo` (`58.44%`); TPU MFU only `14.45%` | `6L d=256` reached PPO plateau under `0.3%` trickle `search_aux`; motivated widening to `d=512 8L/4L` |
| **Wave 11** | `6L d=256 -> d=512 8L/4L` (`Net2WiderNet + Zero-Init`), `n_hist=128` | `1.79B` (`6L`) + transfer | Function-preserving width & depth scaling to `78.46M` trainable parameters | `w11 vs w10`: `argmax` Cross `51.5%`, Mirror `57.5%`, Open-World `argmax 55.0%`; random-init `d=512` DAgger collapsed to `46.25%` | `Net2WiderNet` preserves `1B+` steps of card-representation alignment; follow muP width LR scaling |

---

### Phase II — `d=512 8L/4L` Scaling Era (`0 -> 600M` Steps, V5 `ygoenv`)

All waves below share the `d_model=512` Asymmetric Actor-Critic (`Actor 8L` / `Critic 4L`, `head_dim=64`, `rnn_channels=512`, `max_options=96`, `n_history_actions=128`, `78.46M` trainable params) and V5 `ygoenv` engine (`clone_branches()` + turn-choice `my_extra` tokens).

| Wave | `d=512` Steps | Key Changes | Adjacent H2H (`argmax` Cross / Mirror) | Adjacent H2H (`sample` Cross / Mirror) | Multi-Wave Transitivity | Held-Out OW (`argmax` / `sample`) | Self-Play Diag (`Critic` / `ObsVal` AUROC, ECE) | Live `tree_v2` Search Surplus (`120g CRN`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Wave 12** | `150M` | First `d=512 8L/4L` TPU main run + V5 `clone_branches` | `51.88%` / `49.17%` (`vs w11`) | `51.00%` / `49.58%` (`vs w11`) | — | `49.17%` / `50.62%` | `0.9074` (`0.0283`) / `0.8396` (`0.0145`) | **`60.00%`** (`14-2`, `p=0.0042`, `366.8 ms`, `+70 Elo`) |
| **Wave 13** | `300M` | Warmstart from `w12_toreset` (`TurnOrderHead_out=0`, locked); native `512d` shards; `stop_grad_obs_value=True` | `52.00%` / `54.58%` (`vs w12`) | `53.25%` / `54.79%` | — | **`56.25%`** (`p=0.017`) / `51.67%` | `0.9195` (`0.0132`) / `0.8526` (`0.0133`) | **`58.33%`** (`12-1`, `p=0.0034`, `393.0 ms`, `+58 Elo`) |
| **Wave 14** | `450M` | `90k` `m6k6f5p10` shards; `ent 0.0014->0.0007`; `lr 7e-5->1.5e-5` | `51.75%` (`19d 53.02%`) / `51.67%` (`CTO-ON 48.25%`) | **`53.75%`** (`p=0.040`) / `49.58%` | **`54.34%`** (`1,280g`, `p=5.37e-5` `vs w12`: Cross `54.00/55.00%`, Mirror `53.96/54.17%`) | **`55.00%`** (`p=0.036`) / `51.25%` | `0.8832` (`0.0514`) / `0.8186` (`0.0485`) | **`57.50%`** (`13-4`, `p=0.0490`, `488.4 ms`, `disagree 20.82%`, `+53 Elo`) |
| **Wave 15** *(Final 9-Step Gate; retained as calibrated warmstart foundation)* | `600M` | Fixed zero-mask ExIt bug, `global_[:,7]` turn flag, post-Adam `s_vc=0.25` + `bal_s`, zero-violation `rand_v3`; `211,090` deduplicated `512d` shards (`62% tree_v2 / 38% tree_v3_hybrid`); `ga=2`, `lr_max=4.5e-5`, `sa_steps=1`, `stop_frac=0.85` | `51.25%` (`640g`: Cross `51.00% 19-15`, Mirror `51.67% 14-10`, `p=0.358`); **`CTO-ON 52.62%` (`+4.37 pp`)**; `1,040g` `51.78%` | `49.30%` (`30-34`; Cross `49.75%`, Mirror `48.54%`) | `52.75% argmax` (`30-19`, `p=0.152`) / `53.12% sample` (`35-22`, `p=0.111`) `vs w13` | `48.75%` (`9-12`, `p=0.664`) / `50.83%` (`15-13`, `p=0.851`) | **Unseen `OW_v3` `400ep`**: **`0.9289` (`0.0110`)** / **`0.8617` (`0.0161`)** (`BSS 0.5497/0.3799`, `T3+ 97.27%`)<br>**Canonical `400ep`**: **`0.9313` (`0.0071`)** / **`0.8759` (`0.0120`)** (`T3+ 99.51%`, Handtrap `0.8671`) | **`52.50%`** (`4-1`, `p=0.3750`, `689.6 ms`, `19d 52.63%`, `disagree 17.01%`, **`+17 Elo`**, `55/60` pairs tied) |

---

## 2. Controlled Causal Ablations (Stage 1 & Stage 2 Matrix)

Prior to launching Wave 15 on `v5litepod-4`, we ran controlled single-variable ablations on `d=512 8L/4L` starting from Wave 14:

| Experiment | Regime | Key Config | Value & Belief (`400ep` Locked-Seed Diag) | H2H vs Wave 14 (`880g sample` / `640g argmax`) | Causal Conclusion |
| --- | --- | --- | --- | --- | --- |
| **Stage 1A** | Pure offline BC ExIt | `temp=1.0`, `ls=0.03`, `kl_anchor=0.15` | `ObsRawVal AUROC 0.8611`; confirmed unblinded `agree 0.500 -> 0.791` | `OW_v3 sample` collapsed to **`39.58%` (`p=2.2e-5`)** | Soft KL toward high-entropy `pi_search` (`0.55`) flattens PPO policy sharpness (`0.25`) |
| **Stage 1B** | Pure offline BC (disagree-only, sharp) | `--disagree-only`, `temp=0.20`, `ls=0.0`, `kl_anchor=3.0` | Fixed `sample` collapse | Neutral (`~50.3%`) | Pure offline BC lacks on-policy outcome feedback to resolve small-sample disagreement noise |
| **Stage 2C (`br_search_36m`)** | Online PPO + sharpened `search_aux` (`36M`, `~4:1` PPO:SA ratio) | `sa=0.45`, `temp=0.35`, `ls=0.0`, `mmd=0.0015` | **Record single-agent calibration & belief**: `Critic 0.9573` (`Brier 0.0784`), `ObsVal 0.8963`, **`ObsRawVal 0.8968 (+0.060)`**, `Belief T3+ 99.45%`, `Within-Deck 0.8802` | **`56-29` paired `sample` sweeps (`p=0.0044`)** (`OW_v3 sample 54.58%, p=0.0266`); `argmax 51.02%` | Online RL + sharpened `search_aux` at high update ratio (`~4:1`) strongly lifts both value/belief and policy strength |
| **Stage 2D (`br_unchained`)** | Online PPO only (`sa=0.0` ablation of 2C) | `sa=0.0`, `mmd=0.0003` | Regressed across the board (`Critic 0.9573->0.9367`, `ObsVal 0.8963->0.8687`) | `argmax 50.16%` (Cross `51.12->50.50%`, Mirror `50.83->49.58%`) | Proves causal contribution of online `search_aux` (removing it degrades every head simultaneously) |
| **Stage 2E (`br_greedy_v1`)** | Online PPO + `search_aux` + `--opp-greedy` (`+18M`) | `sa=0.25`, `mmd=0.0005`, `--opp-greedy` | **`Belief T3+ 99.48%`**, `M1->EP 0.142%` | **`59-26` paired `sample` sweeps (`p=0.00044`)** (Cross `54.00% p=0.0166`, **`OW_v3 55.21% 15-3 p=0.0075`**); Mirror `argmax 52.50%` | Training against greedy opponents (`--opp-greedy`) sharpens deterministic play while preserving `OW_v3` generalization |

### Wave 15 Final 9-Step Iron Gate Summary & Governance Diagnosis

Wave 15 (`s4_d512_8l_w15_phaseC`, `450M -> 600M`) completed 100% of its 9-Step Iron Gate on the open-source `ygoenv` V5 simulator (`SRC_HASH=f5b40d35b7`):

- **Closed-20 H2H (`w15 vs w14`)**: `640g argmax = 51.25%` (`33-25` sweeps, `p = 0.358`; Cross `51.00%` `19-15`, Mirror `51.67%` `14-10`); `640g sample = 49.30%` (`30-34`; Cross `49.75%`, Mirror `48.54%`); `400g CTO-ON argmax = 52.62%` (`p = 0.108`, `+4.37 pp` over W14's `48.25%`; combined `1,040g argmax = 51.78%`); transitive `400g vs w13 = 52.75% argmax` (`30-19`, `p = 0.152`) / `53.12% sample` (`35-22`, `p = 0.111`).
- **Held-Out Unseen-Deck `OW_v3` (`60` unseen `schema_v2` variants, `0%` violations)**: H2H `argmax 48.75%` (`9-12`, `p = 0.664`) / `sample 50.83%` (`15-13`, `p = 0.851`). On **`400ep` unseen-deck self-play diagnostics**, Wave 15 achieved a major calibration breakthrough: Privileged Critic `AUROC = 0.9289` (`+0.0457` over W14's `0.8832`), **`ECE = 0.0110`** (`4.7x` improvement over `0.0514`), `BSS = 0.5497`; Partial-Obs `ObsValue AUROC = 0.8617` (`+0.0431` over W14's `0.8186`), **`ECE = 0.0161`** (`3.0x` improvement over `0.0485`), `BSS = 0.3799`; Unseen Belief `DeckAcc T2 = 91.33%`, `T3+ = 97.27%`, Within-Deck Threat Macro `AUROC = 0.8021`, `0` draws.
- **Canonical `400ep` Locked-Seed Diagnostics (`seed=90000`, `toggle_domain_rand=True`) — All-Time Records**: Opponent Archetype Accuracy **`99.51%`** at Turn 3+ (`96.51%` Turn 2); Within-Deck Hidden Handtrap Macro `AUROC = 0.8671` (`Maxx "C" 0.9544`, `Mulcharmy Fuwalos 0.9403`, `Infinite Impermanence 0.9269`); Critic `AUROC = 0.9313 / ECE = 0.0071`; `ObsValue AUROC = 0.8759 / ECE = 0.0120` (`ObsRawValue AUROC = 0.8760 / ECE = 0.0126`).
- **Tactical Discipline & Zero-Blunder Probes**: `M1->EP` probe (`40g argmax + 40g sample`): **`0 / 712 (0.000%)` argmax**, `1 / 743 (0.135%)` sample. Gate-1 Stratified Turn-1 X-Ray (`w15 vs w14`, locked seeds): Solitaire Priority-10 `ED = 2.938 (WR 70.0%)` vs W14 `2.850 (67.5%)`; Live No-Maxx-C Priority-10 `ED = 1.949` vs W14 `1.862`; **Live Under-Maxx-C / Fuwalos** Priority-10 **`ED = 1.333`** vs W14 `1.500` (passes `<= 1.35` gate; All-20 `ED = 1.243` vs W14 `1.395`).
- **Live PIMC Search Surplus Convergence (`120g CRN` `tree_v2 m6k6f5p10`, `seed=210000`)**: Dropped monotonically from **`60.00%`** (`14-2`, `p = 0.0042`, `366.8 ms`, `+70 Elo`) on Wave 12, **`58.33%`** (`12-1`, `p = 0.0034`, `393.0 ms`, `+58 Elo`) on Wave 13, and **`57.50%`** (`13-4`, `p = 0.0490`, `488.4 ms`, `disagree = 20.82%`, `+53 Elo`) on Wave 14 down to **`52.50%`** (`4-1` sweeps, `p = 0.3750`, `689.6 ms`, `19d 52.63%`, `disagree = 17.01%`, `55/60` seed pairs tied, **`+17 Elo`**) on Wave 15—passing the `<= 55.0%` ExIt absorption gate and confirming W15 internalized substantial W14-generation search signal.
- **`20x20` Meta-Game Nash Equilibrium (`4,560g argmax` CRN)**: `ChaosRitual` Nash weight dropped `-16.7 pp` from `66.7%` (W14: `ChaosRitual 66.7%`, `DarkMagicianChaosRitual 16.7%`, `Blitzclique 16.7%`) to **`50.0%`** (W15: `ChaosRitual 50.0%`, `DarkMagicianChaosRitual 37.5%`, `Blitzclique 12.5%`). Complex archetypes gained across the full payoff matrix (`DarkMagician +4.83 pp`, `Witchcrafter +4.60 pp`, `Elfnote +3.07 pp`, `Maliss +2.85 pp`, `Unchained +2.85 pp`, `Dracotail +2.41 pp`), yet complex combo archetypes still hold `0%` exact Nash support.
- **Anti-Goodhart Governance Decision & Wave 15.5 Levers**: Under our strict release discipline, Wave 15 is **not** promoted over Wave 14 as overall H2H Champion (`51.25% < 52.5%` Closed-20 argmax gate, `48.75% OW_v3 argmax`), and is retained as our **all-time best-calibrated value/belief/Turn-1 warmstart foundation**. Full `upd=0..4577` trajectory diagnostics compared against Stage 2C/2E confirmed the three levers now under test in **Wave 15.5 (`36M`-step TPU v5e ablations)**:
  1. **Unlocking `kl_adaptive` step size**: Wave 15's `ga=2 + lr_max=4.5e-5` held `approx_kl ~ 0.0003`, throttling policy movement.
  2. **Tightening terminal policy entropy (`0.266 -> ~0.20`)**: Higher entropy (`0.266` vs `0.248` in W14) improved calibration and `CTO-ON` while softening `sample` tails (`49.30%`).
  3. **Stronger `SA:PPO` ExIt ratio + deterministic (`--opp-greedy`) league anchors + fresh R6 search shards**: Replacing the `29:1` static Wave 14 shard bank with fresher, higher-ratio ExIt targeting complex combo archetypes.

---

## 2B. Post-Wave 15 Structural & Variance-Reduction Audits (`tools/audit_plasticity.py`, `tools/shadow_verify_vrpo.py`)

Before committing large GPU/TPU runs for Wave 15.5+, we ran two diagnostic audits directly on `w15_phaseC` and `w14_phaseC`:

1. **Net2WiderNet Continual Plasticity & Dormant-Layer Audit (`w15` vs `w14`, `5,120` stratified states across 20 decks; raw artifact [`results/plasticity_audit_w15_vs_w14.json`](../results/plasticity_audit_w15_vs_w14.json))**:
   - **Plasticity collapse ruled out**: `0.000` protected dormant neuron rate across all 8 layers and 20 archetypes, healthy normalized effective rank (`r_eff_norm = 0.2076–0.2694`), low GRU saturation (`6.02%`), and a W15/W14 causal adaptation loss-drop ratio of **`1.1704x`** (`0.5757` vs `0.4919` over 28 steps at `lr=1.5e-5`).
   - **Hidden zero-init depth-stacking bottleneck exposed**: Layer-ablation KL revealed that the two zero-init stacked layers added during Wave 11 (`6L -> 8L`) remained **`99.9%` asleep** even after `300M+` low-LR steps (`LlamaEncoderLayer_6` ablation KL `= 0.000107`, `LlamaEncoderLayer_7` ablation KL `= 0.000095`, vs `LlamaEncoderLayer_5 = 0.007755`, with `mlp_down_rms ~ 0.0021` vs `0.0164–0.0762` in Layers 0–5).
   - **Action**: Added opt-in `--added-layers-lr-mult` & `--added-layers-start-idx` in `scripts/cleanba_p3_league.py` (strictly bounded `< num_layers` to exclude history layers) to wake up Layers 6–7 for **`+33%` effective Transformer depth at zero extra FLOPs or inference latency**.
2. **VRPO Zero-Bias Centered Q-Boosting Shadow Verification (`ygoai/rl/jax/agent_p2.py`, `ygoai/rl/jax/rnad.py`, `tools/shadow_verify_vrpo.py`)**:
   - Implemented an opt-in (`use_q_head=False`) zero-init Dueling FiLM + Action-Attention scalar `q_adv` head paired with exact zero-bias VRPO control variates (`compute_centered_q_control_variate`, `compute_centered_cv_trace`, and distributed `lax.psum` `compute_adaptive_beta_star`).
   - **Gates 1–4 PASS**: Soft-policy expectation error `= 1.56e-7`, `--opp-greedy` zero-bias guard `= 0.0`, GAE algebraic trace error `= 2.38e-7`, distributed `beta*` cross-device error `= 0.0`, synthetic variance reduction `= 41.8%`, zero-init / PTIE leakage `= 0.0`, and measured RTX 3090 interleaved training overhead `= +3.10%`.
   - **Gate 5 honestly held in shadow mode (`beta = 0`)**: On `3,677` offline partially-observable action pairs, the shadow Q-head reached **`0.5613` held-out Q-ranking AUROC (`z = +7.44 sigma`)** — statistically real signal, but below our pre-registered `>= 0.60` live-activation bar pending privileged online RL warmup before enabling `beta > 0`.

---

## 2C. P5 v2 600-Hand Zero-Recipe Full-T1 Ceiling Probe (`tools/p5_contingent_t1_synth.py`)

To measure how much of the complex-archetype strength gap stems purely from Turn-1 combo execution vs. Turn-2+ interaction, we ran a read-only 600-hand offline ceiling probe (`100` hands each across `6` complex archetypes, `beam_width=32`, `27.68M` C++ `ygoenv` steps, `26.28M` RTX 3090 forward states, `0` Lua errors; raw artifact [`results/p5_v2_ceiling_probe_w15.json`](../results/p5_v2_ceiling_probe_w15.json)):

- **Zero-Selection-Bias Confirmation Exposes `+5.12 pp` Winner's Curse**: Evaluating the selected line `tau_star` vs. raw `tau_W15` on `16` fresh unseen CRN confirmation games per hand (`k_eval=16, k_confirm=16`) revealed that naive in-sample `max-of-7` selection inflated gains by `+5.12 pp` (`+8.29 pp` in-sample `[+7.36, +9.25 pp]` -> **`+3.17 pp` unbiased confirmed gain**, `43.41% -> 46.58%`, 95% CI `[+2.09, +4.21 pp]`, `confirm_dJ = +0.0311` `[+0.0202, +0.0416]`).
- **Per-Archetype Unbiased Confirmation (`6/6` positive, `0/6 >= +8.0 pp`)**: `Maliss +5.87 pp [+2.81, +9.17]`, `Dracotail +3.73 pp [+1.15, +6.57]`, `Unchained +3.57 pp [+1.17, +5.91]`, `Yummy +2.15 pp [-0.12, +4.51]`, `Branded +1.91 pp [-0.23, +4.10]`, `Lunalight +1.78 pp [-0.71, +4.39]`.
- **Pre-Registered Gate Verdict (`v2_ceiling_gate_pass = FALSE`)**: Strictly against our pre-registered thresholds (`+5.0 pp` overall / `+0.05 dJ` / `>= 2` archetypes `>= +8.0 pp`), the T1-only ceiling gate **did not pass** — honestly proving that isolated Turn-1 re-planning alone cannot close the complex-deck gap without general-turn `P0-1` selection-aligned search distillation and Turn-2+ interaction improvements.
- **4.61h Steady-State Hardware Profile (`16,590.7 s`, excluding `jit_warmup_s = 101.8 s`)**: GPU inference **`48.64%`**, C++ stepping **`22.41%`**, `replay + clone = 22.82%` (`spawn 15.74% + clone 7.07%`; `44.56%` inside `t1_synth` alone), and Python overhead **`6.13%`** — empirically confirming that a C++ Copy-on-Write simulator rewrite is **not** justified on RTX 3090 yet.

---

## 3. Falsified Hypotheses & Engineering Pitfalls (Negative Results Library)

Sharing what *failed*—and why—often saves more compute than reporting headline wins:

| ID | Falsified Approach | Observed Failure | Root Cause | Verified Remedy |
| --- | --- | --- | --- | --- |
| **F-01** | Random-init `d=512` DAgger distillation | Dropped to `46.25%` vs the smaller `6L d=256` teacher | Destroyed `1B+` steps of `CardLookup/Adapter_0` semantic alignment | Function-preserving **`Net2WiderNet + Zero-Init Depth Stacking`** |
| **F-02** | `search_aux` forward pass with `eval_mode=False` on `oppo_info=False` shards | `search_aux_agree` stuck at `~0.51` (true agreement `0.79`) | `YGOSearchSession` exports zero `mask_` (already sanitized in C++); `info_mask=True` zeroed out all 128 card tokens during distillation | Guard with `jnp.any(mask != 0)` fallback to all-ones; verified by automated invariant tests |
| **F-03** | Reading `global_[:, 6]` as `is_my_turn` in stratified ExIt reweighting | Inverted weights on `95,530 / 211,090` (`45.26%`) shard rows (`T2p_OppTurn` crushed `3.55x`) | `global_[:, 6]` is `is_first`, whereas `global_[:, 7]` is `is_my_turn` | Fixed to `global_[:, 7]` in `cleanba_p3_league.py` & `w15_exit_kl_distill.py` + regression test |
| **F-04** | Unscaled `s_vc` loss weight inside a dedicated Adam optimizer for `stop_grad` value heads | Value heads effectively updated at `4x` intended step size (`1.0x` instead of `0.25x`) | Adam is scale-invariant per independent leaf when gradients are decoupled via `stop_gradient` | Apply post-Adam `optax.masked(optax.scale(s_vc), _is_actor_ov_leaf)` + `bal_s` stratification |
| **F-05** | `search_aux_val_coef=0.15` without `stop_grad_obs_value` | H2H fell to `48.12%`, OW `-3.96 pp`, under-Maxx-C `-10.1 pp` | Value gradients from noisy search targets corrupted the shared Actor backbone | Mandatory `--stop-grad-obs-value` on all `d=512` runs |
| **F-06** | Unconstrained `TurnOrderHead` on an all-going-first 20-deck pool | Going-first collapse spiral on `Lunalight` (`P(Go1st) -> 0.043`, `-16.25 pp`) | Temporarily weaker going-first deck escaped to going second, starving its own going-first combo data | Zero `TurnOrderHead_out` (never `TurnOrderHead_mlp`!) & lock `lr_mult=0` until blind-2nd decks enter the pool |
| **F-07** | Filtering search shards by game outcome (`z_outcome`) | Severe survivor bias harming draw-handtrap stop lines and defensive play | Discarding losing games removes high-value supervision where stopping early was optimal despite losing | Keep 100% unbiased shards; apply horizon-aligned search & stratified reweighting instead |
| **F-08** | Stochastic input feature dropout (`card_ext_drop_rate=0.10`) inside on-policy PPO | Added `0.015–0.035` noise into `approx_kl` at zero weight change, pinning `kl_adaptive` LR to floor | Violates the fundamental PPO invariant `theta == theta_old => ratio == 1.0` (rollout `train=False` vs learner `train=True`) | Strictly `--card-ext-drop-rate 0.0` during on-policy PPO |
| **F-09** | `dynamic_risk=True`, unbalanced search `(m=6, K=4)`, or excessive rollout depth `p=16` | Lost to fixed `opp_pessimism=0.50` twice; `(m=6, K=4)` hit winner's curse (`51.67%`); `p=16` compounded rollout error (`56.67%`, `1185 ms`) | When worlds `K <` action width `m`, high-variance actions win by noise; long rollouts amplify model bias | Sweet spot: `tree_v2 (m=6, K=6, F=5, p=10)` + fixed `opp_pessimism=0.50` + non-T1 `tree_v3_hybrid` |
| **F-10** | Unconstrained deck randomization without archetype schemas (`rand_v2`) | Broke `33.3%` train / `35.0%` test variants (deleted Extra Deck bosses; diluted Maxx "C" `-64%`, inflated Nibiru `18.8x`) | Naive flex substitution overwrote core Extra Deck slots and unanchored staple rates | `schema_v2`-constrained `rand_v3`: `0/180` broken decks, realistic handtrap frequencies |
| **F-11** | In-process `fork()` snapshots inside a JAX/TPU/CUDA process | Multithreaded deadlocks / undefined behavior | Forking after accelerator runtime thread pools initialize corrupts locks | Never call `fork()` post-JAX init; use lock-free C++ `clone_branches()` or Copy-on-Write simulator backends |
