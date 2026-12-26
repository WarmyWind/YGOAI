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
| **Wave 12** | `150M` | First `d=512 8L/4L` TPU main run + V5 `clone_branches` | `51.88%` / `49.17%` (`vs w11`) | `51.00%` / `49.58%` (`vs w11`) | — | `49.17%` / `50.62%` | `0.9074` (`0.0283`) / `0.8396` (`0.0145`) | **`60.00%`** (`14-2`, `p=0.0042`) |
| **Wave 13** | `300M` | Warmstart from `w12_toreset` (`TurnOrderHead_out=0`, locked); native `512d` shards; `stop_grad_obs_value=True` | `52.00%` / `54.58%` (`vs w12`) | `53.25%` / `54.79%` | — | **`56.25%`** (`p=0.017`) / `51.67%` | `0.9195` (`0.0132`) / `0.8526` (`0.0133`) | **`58.33%`** (`10-1`, `p=0.0117`) |
| **Wave 14** | `450M` | `90k` `m6k6f5p10` shards; `ent 0.0014->0.0007`; `lr 7e-5->1.5e-5` | `51.75%` (`19d 53.02%`) / `51.67%` (`CTO-ON 48.25%`) | **`53.75%`** (`p=0.040`) / `49.58%` | **`54.34%`** (`1,280g`, `p=5.37e-5` `vs w12`) | **`55.00%`** (`p=0.036`) / `51.25%` | `0.8832` (`0.0514`) / `0.8186` (`0.0485`) | **`60.00%`** (`14-2`, `p=0.0042`, `451.5 ms` upgraded `tree_v2`) |
| **Wave 15** *(Steps 1–2 preliminary; Steps 3–7 running)* | `600M` | Fixed zero-mask ExIt bug, `global_[:,7]` turn flag, post-Adam `s_vc=0.25` + `bal_s`, zero-violation `rand_v3`; `211,090` deduplicated `512d` shards (`62% tree_v2 / 38% tree_v3_hybrid`); `ga=2`, `lr_max=4.5e-5`, `sa_steps=1`, `stop_frac=0.85` | `51.25%` overall (`640g argmax`); **`CTO-ON 52.62%` (`+4.37 pp`)**; `1,040g` incl. CTO `51.78%` | `49.30%` *(see diagnosis below)* | *Eval in progress* | *Eval in progress* | **`0.9313` (`0.0071`)** / **`0.8759` (`0.0120`)**; Belief `T3+ 99.51%`, Handtrap `0.8671` | *Eval in progress* |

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

### Wave 15 Preliminary Diagnosis (Why Calibration Hit an All-Time Record While Policy Gain Was Modest)

Comparing Wave 15 (`150M`, `v5litepod-4`) against Stage 2C/2E cleanly isolates three scaling bottlenecks:

1. **Throttled PPO Displacement**: Combining `grad_accum_steps=2` with a conservative `lr_max=4.5e-5` held per-update `approx_kl` around `~0.0003` (far below the `target_kl=0.001` budget), limiting policy movement.
2. **Higher Terminal Entropy**: Wave 15 finished with higher policy entropy (`0.266` vs `0.248` in Wave 14), improving value/belief coverage (`Critic ECE 0.0071`, `ObsVal ECE 0.0120`) and `CTO-ON` (`+4.37 pp`), while softening `sample(T=1.0)` tails (`49.30%`).
3. **Static-Bank `29:1` Dilution Ratio**: Across `150M` steps on a fixed `211k` Wave 14 shard bank, the PPO-to-`search_aux` displacement ratio was `~29:1` (versus `~4:1` in Stage 2C/2E). This directly motivates **Tight-Loop Online ExIt**: refreshing fresh search shards every `30M–50M` steps on a tighter actor-search-learner cycle instead of amortizing one static shard bank over `150M` steps.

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
