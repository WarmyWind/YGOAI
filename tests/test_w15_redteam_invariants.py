#!/usr/bin/env python3
"""Automated invariant regression harness for all 2026-12-24 Wave 15 Red-Team P0 & P1 fixes.

Pure-Python stdlib (runs on Windows host AND Linux/WSL2/Colab with zero GPU/JAX needed).
"""
from __future__ import annotations

import json
import pathlib
import py_compile
import sys
from collections import Counter

REPO = pathlib.Path(__file__).resolve().parents[1]


def check_lf_and_compile():
    targets = [
        REPO / "scripts" / "cleanba_p3_league.py",
        REPO / "tools" / "w15_exit_kl_distill.py",
        REPO / "tools" / "gcp_tpu_worker.py",
        REPO / "tools" / "p4_deck_randomization.py",
        REPO / "tools" / "p4_tree_v2_shards.py",
        REPO / "tools" / "s2_eval.py",
        REPO / "tools" / "eval_openworld_heldout.py",
        REPO / "tools" / "audit_plasticity.py",
        REPO / "tools" / "shadow_verify_vrpo.py",
        REPO / "tools" / "p5_contingent_t1_synth.py",
        REPO / "tools" / "model_soup.py",
        REPO / "tools" / "p3_search_eval.py",
        REPO / "ygoai" / "rl" / "jax" / "search_p3.py",
        REPO / "ygoai" / "rl" / "jax" / "agent_p2.py",
        REPO / "ygoai" / "rl" / "jax" / "rnad.py",
    ]
    for p in targets:
        raw = p.read_bytes()
        assert raw.count(b"\r") == 0, f"CRLF detected in {p}"
        py_compile.compile(str(p), doraise=True)


def check_cleanba_and_worker():
    src = (REPO / "scripts" / "cleanba_p3_league.py").read_text(encoding="utf-8")
    # P0-1: Zero-mask blindfolded ExIt guard
    assert 'has_m = jnp.any(s_obs["mask_"] != 0, axis=(1, 2), keepdims=True)' in src
    assert 's_obs_eff = {**s_obs, "mask_": jnp.where(has_m, s_obs["mask_"], jnp.ones_like(s_obs["mask_"]))}' in src
    # P0-3: card_ext_drop_rate enabled in apply_fn
    assert "(args.adapter_drop_rate > 0.0 or args.card_ext_drop_rate > 0.0)" in src
    # P0-4: init_self skipped when anchor_ckpts or resume_state active (incl. Spot preemption retries)
    assert "Skipping init_self" in src and "not args.anchor_ckpts and not args.resume_state" in src
    # W15 Release Gate P0-1: global_[:, 7] is is_my_turn (NOT global_[:, 6] which is is_first!)
    assert 'is_my_t_s = (s_obs["global_"][:, 7].astype(jnp.int32) == 1)' in src, "P0-1 regression: must use global_[:, 7]"
    assert 's_obs["global_"][:, 6]' not in src, "P0-1 regression: global_[:, 6] found in cleanba_p3_league.py!"
    w15_d = (REPO / "tools" / "w15_exit_kl_distill.py").read_text(encoding="utf-8")
    assert 'is_my_t = (batch_obs["global_"][:, 7].astype(jnp.int32) == 1)' in w15_d, "P0-1 regression in w15_exit_kl_distill.py"
    # W15 Release Gate P0-2: post-Adam optax.scale(s_vc) on ObsValue/ObsRawValue + bal_s-weighted s_val_loss
    assert "optax.masked(optax.scale(s_vc), _is_actor_ov_leaf)" in src, "P0-2 regression: missing post-Adam s_vc scale!"
    assert "v_w = jnp.where(v_ok, bal_s, 0.0)" in src, "P0-2 regression: s_val_loss missing bal_s stratification!"
    assert "search_aux_ema_agree" in src, "P1-3 regression: missing EMA smoothing on search_aux_agree_cap!"
    # P1: ws16 anchor fallback + opp_greedy default False
    assert '"_ws16.flax_model"' in src
    assert "opp_greedy: bool = False" in src
    # P1: treev3hyb v_search loading + ObsRawValueHead training
    assert 'startswith(("treev2_unbiased_", "treev3hyb_unbiased_"))' in src
    assert "return_obs_value=True, return_raw_value=True" in src
    # P1: actor_freeze_updates also freezes search_aux
    assert "and actor_lr_scale > 0.0" in src
    # P1: F8 atomic save ordering (.flax_state written BEFORE main .flax_model commit sentinel)
    do_w = src.split("def _do_write():", 1)[1].split("if async_io:", 1)[0]
    assert do_w.index(".flax_state") < do_w.index("_write_atomic_bytes(out_p, raw_ckpt"), (
        "F8 violation: main .flax_model must be written LAST after .flax_state!"
    )

    wrk = (REPO / "tools" / "gcp_tpu_worker.py").read_text(encoding="utf-8")
    assert '"--ema-tau", type=float, default=-1.0' in wrk
    assert "if args.ema_tau >= 0:" in wrk
    assert "--search-aux-stratified-reweight" in wrk
    # W15 Release Gate P0-3: preflight shard staging MUST NOT cap at 20 (bank has 23+ shards)
    assert "args.gcs_search_subdir, max_uploads=0," in wrk, "P0-3 regression: preflight max_uploads must be 0!"
    # W15 Release Gate P1-3: /tmp/.flax_pushed only touched after all 3 checkpoint files succeed
    assert r'if [ \"$flax_ok\" = \"1\" ]; then touch /tmp/.flax_pushed' in wrk, "P1-3 regression: .flax_pushed race!"
    # W15 Release Gate P0-4: executable test verifying ZERO duplicate CLI flags in build_league_cli_args()
    import importlib.util, types
    spec = importlib.util.spec_from_file_location("gcp_tpu_worker_testmod", REPO / "tools" / "gcp_tpu_worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for role in ("main", "exp1", "exp2"):
        fake_args = types.SimpleNamespace(
            role=role, total_timesteps=150000000, total_schedule_steps=150000000,
            snapshot_interval=300, threat_bank="v3", num_layers=8, num_channels=512,
            rnn_channels=512, critic_width=512, head_dim=64, n_history_actions=128,
            local_num_envs=128, local_env_threads=12, num_actor_threads=1, num_steps=64,
            num_minibatches=32, grad_accum_steps=2, update_epochs=1, save_interval=250,
            log_frequency=20, pool_sync_interval=100, learning_rate=4e-5, all_local_devices=True,
            wave_tag="w15", lr_schedule="kl_adaptive", reg_mode="hybrid", rnad_replace_interval=200,
            upgo_coef=0.35, max_pool_snapshots=12, ent_coef=0.0014, ent_coef_end=0.0009,
            pbrs_coef=0.0, pbrs_min=0.0, rnad_eta=0.012, mmd_kl_coef=0.005, ema_tau=0.006,
            target_kl=0.001, lr_max=4.5e-5, critic_lr_max=4.5e-5, obs_value_lr_mult=1.0,
            lr_min_ratio=0.25, phase_c_lr_mult=1.0, lr_cooldown_frac=0.25, lr_cooldown_min=1e-5,
            logit_z_coef=1e-5, logit_excess_coef=2e-5, logit_excess_margin=12.0,
            use_raw_value_head=True, use_critic_opp_cond=True, use_history_actor_emb=True,
            public_event_history=True, double_buffer_envpool=True, split_league_forward=True,
            adaptive_deck_weights=False, warmstart=False,
            stop_grad_obs_value=True, card_tokens_128=True, deck_order_critic=True,
            deck_order_top_k=8, deck_weight_mode="learning_progress", crn_group_size=2,
            crn_baseline_coef=0.0, plr_prob=0.15, turn_order_explore_eps=0.0,
            turn_order_prior_kl_coef=0.0, exploiter_reset_ckpt="", critic_num_layers=4,
            critic_rnn_type="none", anchor_ckpts="w14,w13,w12", exploiter_reset_wr=0.0,
            exploiter_reset_updates=0, deck_rand_manifest="../assets/deck_md_2026_rand_manifest_v3.json",
            deck_rand_canon_frac=0.80, use_phase_b_dyn=True, use_phase_c_obs=True,
            card_ext_drop_rate=0.0, use_action_field_xattn=True, toggle_domain_rand=True,
            history_actor_classes=6, use_action_local_rel=True, use_state_skip_residual=True,
            use_belief_policy_feedback=True, adapter_drop_rate=0.0, belief_info_weight=True,
            use_turn_order_head=True, turn_order_lr_mult=0.0, reset_turn_order_out=True,
            gcs_search_subdir="search_shards_v5_unbiased_w15_all", search_aux_coef=0.55,
            search_aux_batch_size=128, search_aux_interval=1, search_aux_disagree_weight=1.5,
            search_aux_temp=0.35, search_aux_label_smooth=0.0, search_aux_min_buffer=30000,
            search_aux_lr_max=2.5e-5, search_aux_agree_cap=0.86, search_aux_mmd_cap=0.032,
            search_aux_stop_frac=0.85, search_aux_min_mult=0.30, search_aux_steps=1,
            search_aux_val_coef=0.25, search_aux_val_z_blend=0.50, search_aux_max_buffer=240000,
            search_aux_under_mc_weight=1.0, search_aux_stratified_reweight=True,
            search_aux_zero_rstate=False, search_aux_prefix="treev2_unbiased_w14_,treev3hyb_unbiased_w15_",
            max_options=96, max_cards=64,
        )
        cli = mod.build_league_cli_args(fake_args, "test_run", "w14.flax_model", 150000000, False)
        flags = [t for t in cli if t.startswith("--")]
        dups = {k: v for k, v in Counter(flags).items() if v > 1}
        assert not dups, f"P0-4 duplicate CLI flags for role={role}: {dups}"
        assert cli[cli.index("--pbrs-coef") + 1] == "0.0"


def check_search_and_eval():
    sp = (REPO / "ygoai" / "rl" / "jax" / "search_p3.py").read_text(encoding="utf-8")
    assert "def _hyp_at_least_one(" in sp, "BeliefWorldSampler hypergeometric prior center missing"
    assert "is_t1_under_mc" in sp, "T1 under-Maxx-C horizon alignment missing"
    assert "int(a_arr[ai, 7]) == 3 or int(a_arr[ai, 4]) == 9" in sp, "Under-MC End/Cancel candidate guarantee missing"
    assert "self.t1_deep_combo and is_t1_first and (not is_t1_under_mc)" in sp, "t1_deep_combo must not overwrite under-MC stop slot"

    s2e = (REPO / "tools" / "s2_eval.py").read_text(encoding="utf-8")
    assert "seed_base=90000," in s2e and "seed_base=90000 + s_off" not in s2e

    ow = (REPO / "tools" / "eval_openworld_heldout.py").read_text(encoding="utf-8")
    assert '"toggle_domain_rand": bool(toggle_domain_rand)' in ow
    assert "choose_turn_order=(not args.no_choose_turn_order)" in ow



def check_rand_v3_against_schema_v2():
    manifest_p = REPO / "assets" / "deck_md_2026_rand_manifest_v3.json"
    schema_p = REPO / "assets" / "deck_md_2026_schema_v2.json"
    if not manifest_p.exists() or not schema_p.exists():
        print("RAND_V3_SCHEMA_V2_SKIP (optional deck assets not present)")
        return
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    schema = json.loads(schema_p.read_text(encoding="utf-8"))["archetypes"]

    def parse_ydk(path: pathlib.Path):
        main, extra, sec = [], [], None
        for ln in path.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s == "#main": sec = "main"
            elif s == "#extra": sec = "extra"
            elif s.startswith("!"): sec = "side"
            elif s.isdigit():
                (main if sec == "main" else extra if sec == "extra" else []).append(int(s))
        return main, extra

    violations = []
    mc_cnts, fuw_cnts, nib_cnts = [], [], []
    all_entries = [e for e in manifest["train"] if e["style"] != "canonical"] + list(manifest["test"])
    assert len(all_entries) == 180, f"Expected 180 randomized variants, got {len(all_entries)}"
    for e in list(manifest["train"]) + list(manifest["test"]):
        yp = REPO / e["path"]
        assert b"\r" not in yp.read_bytes(), f"CRLF detected in {e['path']} (breaks C++ init_ygopro!)"
    for e in all_entries:
        arch = e["archetype"]
        sc = schema[arch]
        main, extra = parse_ydk(REPO / e["path"])
        mc_m, mc_e = Counter(main), Counter(extra)
        # Core main & extra exact preservation
        for k, v in sc["core_main"].items():
            if mc_m[int(k)] < int(v):
                violations.append(f"{e['name']}: missing core_main {k} ({mc_m[int(k)]} < {v})")
        for k, v in sc["core_extra"].items():
            if mc_e[int(k)] < int(v):
                violations.append(f"{e['name']}: missing core_extra {k} ({mc_e[int(k)]} < {v})")
        # Forbidden techs
        forb = {int(x) for x in sc["forbidden_techs"]}
        bad_f = (set(mc_m.keys()) | set(mc_e.keys())) & forb
        if bad_f:
            violations.append(f"{e['name']}: forbidden tech {bad_f}")
        # Size bounds
        lo, hi = sc["size_bounds"]
        if not (lo <= len(main) <= hi):
            violations.append(f"{e['name']}: main len {len(main)} outside [{lo},{hi}]")
        if len(extra) > 15:
            violations.append(f"{e['name']}: extra len {len(extra)} > 15")
        # Atomic packages
        for pkg in sc.get("atomic_packages", []):
            if any(mc_m[int(c)] > 0 for c in pkg.get("if_any_main", [])):
                for rc in pkg.get("require_extra", []):
                    if mc_e[int(rc)] < 1:
                        violations.append(f"{e['name']}: atomic pkg {pkg['name']} missing extra {rc}")
        mc_cnts.append(mc_m[23434538])
        fuw_cnts.append(mc_m[42141493])
        nib_cnts.append(mc_m[27204311])

    assert not violations, f"schema_v2 violations ({len(violations)}):\n" + "\n".join(violations[:20])
    avg_mc = sum(mc_cnts) / len(mc_cnts)
    avg_fuw = sum(fuw_cnts) / len(fuw_cnts)
    avg_nib = sum(nib_cnts) / len(nib_cnts)
    assert avg_mc >= 0.75, f"Maxx C diluted too low: {avg_mc:.3f}"
    assert avg_fuw >= 1.50, f"Fuwalos diluted too low: {avg_fuw:.3f}"
    assert avg_nib <= 0.65, f"Nibiru inflated too high: {avg_nib:.3f}"
    print(
        f"RAND_V3_SCHEMA_V2_PASS variants=180 violations=0 "
        f"avg_maxx_c={avg_mc:.3f} avg_fuwalos={avg_fuw:.3f} avg_nibiru={avg_nib:.3f}"
    )


def check_lazy_opp_hbm_ordering() -> None:
    """Prevent single-chip TPU/GPU E0101 HBM OOM on snapshot updates:
    1. opp_queues must transport CPU-only ('__cpu_lazy__', ...) handles, never eager device_put trees;
    2. rollout_worker must drop old opp_vars=None before calling _materialize_opp_vars;
    3. snapshot save & opp_queues.put must occur BEFORE params_queues.put wakes the actor thread."""
    src = (REPO / "scripts/cleanba_p3_league.py").read_text(encoding="utf-8")
    assert '"__cpu_lazy__"' in src, "Missing lazy CPU opponent queue transport in cleanba_p3_league.py"
    assert "_attach_gpu_embed0(ov_spec[1], ov_spec[2], actor_device)" in src, (
        "_materialize_opp_vars must bind actor_device (rollout parameter name)"
    )
    assert "opp_vars = None\n                        opp_vars, cur_opp_cpu_id = _materialize_opp_vars(new_ov)" in src, (
        "rollout_worker must free old opp_vars=None before allocating new opponent on device"
    )
    loop_blk = src[src.index("updates_since_exp_reset += 1"):src.index("train_time = time.perf_counter() - t_tr0")]
    i_snap = loop_blk.index("args.snapshot_interval > 0")
    i_opp = loop_blk.index("for q_idx, q_o in enumerate(opp_queues):")
    i_par = loop_blk.index("q_p = params_queues[")
    assert i_snap < i_opp < i_par, (
        f"Expected snapshot ({i_snap}) < opp_queues.put ({i_opp}) < params_queues.put ({i_par}) to avoid HBM race!"
    )


def check_tier0_codex_invariants() -> None:
    """Lock all Tier 0 P0-1..P0-5 fixes from independent RL expert audit:
    1. P0-1: build_selection_aligned_exit_pi strictly satisfies argmax(pi_search) == chosen_act even
       on adversarial low-prior discovery (p_A/p_B=4, Q_B - Q_A = 0.09, c_prior=0.04) where legacy inverts;
       and all 3 search agents call build_selection_aligned_exit_pi instead of legacy (q-max)/q_temp+log_p.
    2. P0-2: all 4 _b_obs_val sites index a_rets[3] (obs_val), never a_rets[2] (belief=None).
    3. P0-3: eval_openworld_heldout.py defaults sample_seed_offset=0 and supports independent opp_stochastic.
    4. P0-4: BeliefWorldSampler matches hand U set_st draw count for SETTABLE_STAPLE_CODES and removes dead p_fd_st.
    5. P0-5 / P1-1: R-NaD uses frozen behavior logits (not mutable new_logits); unified Actor Adam preserves critic_train."""
    sp = (REPO / "ygoai/rl/jax/search_p3.py").read_text(encoding="utf-8")
    assert "def build_selection_aligned_exit_pi(" in sp
    assert sp.count("build_selection_aligned_exit_pi(") >= 4, "All 3 search agents must call build_selection_aligned_exit_pi"
    assert "/ max(self.q_temp, 1e-3) + log_p" not in sp, "Legacy prior-overweighting formula still active in search_p3.py!"
    assert "else a_rets[2]" not in sp, "Latent _b_obs_val None-index bug still present in search_p3.py!"
    assert sp.count("else a_rets[3]") == 4, f"Expected all 4 _b_obs_val sites to index a_rets[3], got {sp.count('else a_rets[3]')}"
    assert "np.exp(0.5 * (p_fd_st - 0.5))" not in sp, "Dead constant p_fd_st multiplier still present in BeliefWorldSampler!"
    assert "union_draw_n" in sp and "SETTABLE_STAPLE_CODES" in sp

    # Live pure-Python numerical verification of P0-1 adversarial case (p_A=0.60, p_B=0.15, dQ=0.09, c_prior=0.04)
    import math
    c_prior, exit_t, q_leg_t = 0.04, 0.035, 0.10
    p_a, p_b = 0.60, 0.15
    q_a, q_b = 0.00, 0.09
    fs_a = q_a + c_prior * math.log(p_a)
    fs_b = q_b + c_prior * math.log(p_b)
    assert fs_b > fs_a, "Adversarial test premise: live search must prefer low-prior discovery B"
    m_fs = max(fs_a, fs_b)
    ea, eb = math.exp((fs_a - m_fs) / exit_t), math.exp((fs_b - m_fs) / exit_t)
    pi_b_new = eb / (ea + eb)
    assert pi_b_new > 0.65, f"Selection-aligned target must strongly prefer B, got {pi_b_new:.4f}"
    la = (q_a - q_b) / q_leg_t + math.log(p_a)
    lb = (q_b - q_b) / q_leg_t + math.log(p_b)
    pi_b_old = math.exp(lb - max(la, lb)) / (math.exp(la - max(la, lb)) + math.exp(lb - max(la, lb)))
    assert pi_b_old < 0.45, f"Sanity check: legacy formula should have inverted B (<0.45), got {pi_b_old:.4f}"

    ow = (REPO / "tools/eval_openworld_heldout.py").read_text(encoding="utf-8")
    assert '"--sample-seed-offset", type=int, default=0' in ow
    assert '"--opp-stochastic"' in ow
    assert "seed_base + 5000" not in ow

    cl = (REPO / "scripts/cleanba_p3_league.py").read_text(encoding="utf-8")
    rnad_blk = cl[cl.index("if apply_rnad:"):cl.index("if apply_mmd:")]
    assert "jax.lax.stop_gradient(logits).reshape(" in rnad_blk, "R-NaD must use frozen behavior logits, not mutable new_logits!"
    assert "jax.lax.stop_gradient(new_logits)" not in rnad_blk
    assert "search_aux_unified_opt" in cl and "search_aux_target_key" in cl
    assert 'new_p = {**new_p, "critic": agent_state.params["critic"]}' in cl

    lh = (REPO / "tools/lium_h100/lium_h100_stage0_stage1.sh").read_text(encoding="utf-8")
    assert "--exit-temp 0.035" in lh
    assert "bench_h100_gpu_d512_e128_s64_mb8" in lh


def check_vrpo_and_plasticity_invariants() -> None:
    """Verify VRPO zero-init Q-head, --opp-greedy zero-bias guard, distributed beta*, and Layer 6-7 wake-up LR."""
    ap2 = (REPO / "ygoai/rl/jax/agent_p2.py").read_text(encoding="utf-8")
    assert "use_q_head: bool = False" in ap2
    assert "return_q_values=False" in ap2
    assert 'name="CriticQ_ln_a"' in ap2
    assert 'name="CriticQ_attn"' in ap2
    assert 'name="CriticQ_out"' in ap2
    assert "q_adv = jnp.where(mask, jnp.float32(0.0), q_adv)" in ap2

    rn = (REPO / "ygoai/rl/jax/rnad.py").read_text(encoding="utf-8")
    assert "def compute_centered_q_control_variate(" in rn
    assert "def compute_centered_cv_trace(" in rn
    assert "def compute_adaptive_beta_star(" in rn
    assert "c_t = jnp.where(greedy_b, jnp.float32(0.0), q_taken - q_bar_soft)" in rn
    assert "jax.lax.psum(sxz, axis_name=axis_name)" in rn

    cl = (REPO / "scripts/cleanba_p3_league.py").read_text(encoding="utf-8")
    assert "added_layers_lr_mult: float = 1.0" in cl
    assert "added_layers_start_idx: int = 6" in cl
    assert "al_end = int(args.m1.num_layers)" in cl
    assert "args.num_layers" not in cl, "Args has m1.num_layers, never top-level args.num_layers!"
    assert "def _is_actor_added_layer_leaf(" in cl
    assert "range(al_start, al_end)" in cl, "Must bound added layers strictly below num_layers to exclude history layers!"
    # VRPO (D-03) cleanba_p3_league.py wiring invariants
    assert "use_q_head: bool = False" in cl
    assert 'vrpo_beta_mode: Literal["off", "shadow", "adaptive", "fixed"] = "off"' in cl
    assert "return_q_values=args.use_q_head" in cl
    assert "def _is_critic_q_leaf(" in cl
    assert "q_sa_all = jax.lax.stop_gradient(new_values)[:, None] + q_adv_out.astype(jnp.float32)" in cl
    assert "is_opp_greedy_flat =" in cl
    assert "compute_centered_q_control_variate(" in cl
    assert "compute_centered_cv_trace(" in cl
    assert 'ep0_vrpo_suff = jax.lax.psum(ep0_vrpo_suff, axis_name="local_devices")' in cl
    assert 'if args.vrpo_beta_mode in ("adaptive", "fixed"):' in cl
    # L6/7-Only Search-Residual Adapter flag in w15_exit_kl_distill.py & --opp-ckpt in p3_search_eval.py
    w15d = (REPO / "tools/w15_exit_kl_distill.py").read_text(encoding="utf-8")
    assert "--only-added-layers" in w15d and "if args.only_added_layers:" in w15d
    p3e = (REPO / "tools/p3_search_eval.py").read_text(encoding="utf-8")
    assert '"--opp-ckpt"' in p3e


def check_jax011_multidevice_invariants() -> None:
    """Lock JAX 0.8..0.11+ multi-device compatibility (zero removed legacy pmap helpers)."""
    cl = (REPO / "scripts/cleanba_p3_league.py").read_text(encoding="utf-8")
    assert "def _device_put_sharded_compat(" in cl
    assert "def _replicate_compat(" in cl
    assert "def _unreplicate_compat(" in cl
    assert "def _first_scalar(" in cl
    assert "jax.make_array_from_single_device_arrays(" in cl
    # Ensure zero calls to removed JAX 0.8..0.11 APIs outside docstrings
    code_lines = [ln for ln in cl.splitlines() if not ln.strip().startswith(("#", '"""'))]
    code_txt = "\n".join(code_lines)
    assert "jax.device_put_sharded(" not in code_txt, "Removed in JAX 0.8..0.11!"
    assert "jax.device_put_replicated(" not in code_txt, "Removed in JAX 0.8..0.11!"
    assert "flax.jax_utils." not in code_txt, "flax.jax_utils calls removed jax.device_put_replicated in JAX 0.9..0.11!"


if __name__ == "__main__":
    check_lf_and_compile()
    check_cleanba_and_worker()
    check_search_and_eval()
    check_rand_v3_against_schema_v2()
    check_lazy_opp_hbm_ordering()
    check_tier0_codex_invariants()
    check_vrpo_and_plasticity_invariants()
    check_jax011_multidevice_invariants()
    print("ALL_W15_REDTEAM_INVARIANT_CHECKS_PASS")

