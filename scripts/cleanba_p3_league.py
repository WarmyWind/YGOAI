#!/usr/bin/env python3
"""P3 League Trainer: PFSP Opponent Pool + Exploiter + R-NaD/MMD + PTIE HL-Gauss + PBRS + Belief Head."""
import gc
import json
import math
import os
import platform

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false"
    if "microsoft" in platform.release().lower()
    else "",
)

import queue
import random
import re
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import List, Literal, NamedTuple, Optional

import flax
import jax
if (
    not hasattr(jax.core, "get_opaque_trace_state")
    and hasattr(jax, "extend")
    and hasattr(jax.extend, "core")
    and hasattr(jax.extend.core, "get_opaque_trace_state")
):
    jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state
import jax.numpy as jnp
import numpy as np
import optax
import tyro
import ygoenv
from rich.pretty import pprint

_DEV_SHARDING_CACHE: dict = {}


def _get_dev_sharding(devices):
    key = tuple(devices)
    sh = _DEV_SHARDING_CACHE.get(key)
    if sh is None:
        mesh = jax.sharding.Mesh(np.array(devices), ("_dev",))
        sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("_dev"))
        _DEV_SHARDING_CACHE[key] = sh
    return sh


def _device_put_sharded_compat(shards, devices):
    """JAX 0.4..0.11+ drop-in replacement for removed jax.device_put_sharded."""
    sharding = _get_dev_sharding(devices)
    arrs = [jax.device_put(jnp.expand_dims(jnp.asarray(x), 0), d) for x, d in zip(shards, devices)]
    global_shape = (len(devices),) + tuple(arrs[0].shape[1:])
    return jax.make_array_from_single_device_arrays(global_shape, sharding, arrs)


def _replicate_compat(tree, devices):
    """JAX 0.4..0.11+ drop-in replacement for flax.jax_utils.replicate (no jax.device_put_replicated)."""
    sharding = _get_dev_sharding(devices)

    def _rep_leaf(x):
        x_arr = jnp.asarray(x)
        x_exp = jnp.expand_dims(x_arr, 0)
        arrs = [jax.device_put(x_exp, d) for d in devices]
        return jax.make_array_from_single_device_arrays((len(devices),) + tuple(x_arr.shape), sharding, arrs)

    return jax.tree.map(_rep_leaf, tree)


def _unreplicate_compat(tree):
    """JAX 0.4..0.11+ drop-in replacement for flax.jax_utils.unreplicate (avoids Shardy x[0] hazards)."""
    def _first_shard(x):
        shs = getattr(x, "addressable_shards", None)
        if shs:
            d = shs[0].data
            return d[0] if d.ndim == x.ndim else d
        return x[0]

    return jax.tree.map(_first_shard, tree)


def _first_scalar(x) -> float:
    """Safely extract scalar float from either 1-device scalar or multi-device pmap output."""
    shs = getattr(x, "addressable_shards", None)
    if shs:
        return float(np.asarray(shs[0].data).reshape(-1)[0])
    return float(np.asarray(x).reshape(-1)[0])

from ygoai.rl.env import EnvPreprocess, RecordEpisodeStatistics
from ygoai.rl.jax import (
    clipped_surrogate_pg_loss,
    entropy_loss,
    importance_sampling_ratios,
    mse_loss,
    policy_gradient_loss,
    truncated_gae,
    truncated_gae_sep,
    vtrace,
    vtrace_sep,
)
from ygoai.rl.jax.agent_p2 import ModelArgsP2, RNNAgentP2, warmstart_merge_params
from ygoai.rl.jax.belief import belief_loss_fn, extract_belief_targets, load_threat_bank
from ygoai.rl.jax.hl_gauss import HLGaussTransform
from ygoai.rl.jax.pbrs import compute_pbrs_rewards, compute_state_potential
from ygoai.rl.jax.rnad import (
    compute_centered_cv_trace,
    compute_centered_q_control_variate,
    compute_rnad_rewards,
    ema_update_actor_params,
    safe_kl_categorical,
    truncated_gae_sep_dense,
)
from ygoai.rl.jax.utils import TrainState, categorical_sample, compute_logit_reg, masked_normalize
from ygoai.rl.league import LeagueManager, _attach_gpu_embed0, _make_actor_lite_payload, _strip_embed0_cpu
from ygoai.utils import init_ygopro, load_card_priors


@dataclass
class Args:
    exp_name: str = "p3_league"
    seed: int = 1
    log_frequency: int = 10
    save_interval: int = 150
    checkpoint: Optional[str] = "../checkpoints/p2_champion.flax_model"
    timeout: int = 0
    debug: bool = False

    log_dir: str = "../runs_p3"
    run_name: Optional[str] = None
    ckpt_dir: str = "../checkpoints"

    # Env
    env_id: str = "YGOPro-v1"
    deck: str = "../assets/deck_md"
    deck1: Optional[str] = None
    deck2: Optional[str] = None
    code_list_file: str = "code_list.txt"
    prior_file: Optional[str] = "../assets/embeddings/md_card_priors_256.npz"
    use_priors: bool = True
    oppo_info: bool = True
    max_options: int = 48
    max_cards: int = 64
    n_history_actions: int = 32
    greedy_reward: bool = False
    prune_lossless: bool = True
    prune_place: int = 0
    prune_position: int = 0
    skip_oppo_hidden_tokens: bool = True
    public_event_history: bool = False

    # RL hyperparameters
    total_timesteps: int = 4915200
    learning_rate: float = 2e-4
    lr_schedule: Literal["constant", "kl_adaptive", "linear"] = "constant"
    lr_min_ratio: float = 0.25
    lr_max: float = 5e-4
    critic_lr_max: float = 0.0
    lr_cooldown_frac: float = 0.0
    lr_cooldown_min: float = 1.2e-4
    target_kl: float = 0.015
    phase_c_lr_mult: float = 1.0
    obs_value_lr_mult: float = 1.0
    local_num_envs: int = 32
    local_env_threads: Optional[int] = 6
    num_actor_threads: int = 2
    num_steps: int = 128
    anneal_lr: bool = False
    gamma: float = 1.0
    num_minibatches: int = 4
    grad_accum_steps: int = 1
    actor_freeze_updates: int = 0
    update_epochs: int = 2
    norm_adv: bool = False

    upgo: bool = True
    upgo_coef: float = 0.5
    sep_value: bool = True  # True -> truncated_gae_sep_dense preserves dense PBRS + R-NaD without opp lambda^k decay
    value: Literal["vtrace", "gae"] = "gae"
    gae_lambda: float = 0.95
    c_clip_min: float = 0.001
    c_clip_max: float = 1.007
    rho_clip_min: float = 0.001
    rho_clip_max: float = 1.007
    ppo_clip: bool = True
    clip_coef: float = 0.25
    dual_clip_coef: Optional[float] = 3.0

    ent_coef: float = 0.01
    ent_coef_end: Optional[float] = None
    vf_coef: float = 1.0
    max_grad_norm: float = 1.0

    # P2/P3 shaping & value
    use_hl_gauss: bool = True
    hl_v_min: float = -1.2
    hl_v_max: float = 1.2
    hl_num_bins: int = 51
    hl_sigma_ratio: float = 0.75
    pbrs_coef: float = 0.15
    pbrs_min: float = 0.05
    pbrs_anneal: bool = True
    belief_coef: float = 0.20

    # P4.5 / S2-M2 Architecture, Optimization & State Persistence
    choose_turn_order: bool = False
    turn_order_explore_eps: float = 0.0
    turn_order_prior_kl_coef: float = 0.0
    logit_z_coef: float = 0.0
    logit_excess_coef: float = 0.0
    logit_excess_margin: float = 12.0
    use_dyn_feats: bool = False
    use_phase_b_dyn: bool = False
    use_phase_c_obs: bool = False
    card_ext_drop_rate: float = 0.0
    use_action_field_xattn: bool = False
    toggle_domain_rand: bool = False
    enable_toggle_control: bool = False
    use_obs_value: bool = False
    obs_val_coef: float = 0.5
    use_raw_value_head: bool = False
    use_critic_opp_cond: bool = False
    use_history_actor_emb: bool = False
    history_actor_classes: int = 3
    use_action_local_rel: bool = False
    use_state_skip_residual: bool = False
    use_belief_policy_feedback: bool = False
    adapter_drop_rate: float = 0.0
    card_tokens_128: bool = True
    stop_grad_obs_value: bool = True
    use_turn_order_head: bool = False
    turn_order_lr_mult: float = 1.0
    reset_turn_order_out: bool = False
    added_layers_lr_mult: float = 1.0
    added_layers_start_idx: int = 6
    use_q_head: bool = False
    vrpo_beta_mode: Literal["off", "shadow", "adaptive", "fixed"] = "off"
    vrpo_beta_fixed: float = 0.0
    vrpo_beta_cap: float = 1.0
    vrpo_beta_ema_tau: float = 0.10
    vrpo_warmup_updates: int = 50
    vrpo_q_loss_coef: float = 0.5
    vrpo_q_lr_mult: float = 5.0
    critic_num_layers: int = 0
    critic_rnn_type: Optional[str] = None
    threat_bank: Literal["v1", "v2", "v3"] = "v1"
    belief_info_weight: bool = False
    search_aux_dir: str = ""
    search_aux_coef: float = 0.0
    search_aux_batch_size: int = 32
    search_aux_interval: int = 2
    search_aux_min_buffer: int = 0
    search_aux_max_buffer: int = 160000
    search_aux_disagree_weight: float = 3.0
    search_aux_under_mc_weight: float = 1.0
    search_aux_temp: float = 0.7
    search_aux_label_smooth: float = 0.0
    search_aux_lr_max: float = 0.0
    search_aux_agree_cap: float = 0.0
    search_aux_mmd_cap: float = 0.05
    search_aux_stop_frac: float = 1.0
    search_aux_min_mult: float = 0.0
    search_aux_steps: int = 1
    search_aux_val_coef: float = 0.0
    search_aux_val_z_blend: float = 0.5
    search_aux_stratified_reweight: bool = False
    search_aux_prefix: str = ""
    search_aux_zero_rstate: bool = False
    search_aux_target_key: str = "pi_search"
    search_aux_margin_weight: bool = False
    search_aux_disagree_only: bool = False
    search_aux_dq_floor: float = -1.0
    search_aux_dq_scale: float = 0.12
    search_aux_dq_cap: float = 4.0
    search_aux_unified_opt: bool = False
    search_aux_norm_cap: float = 0.20
    search_aux_max_lambda: float = 0.10
    warmstart: bool = False
    resume_state: Optional[str] = None
    total_schedule_steps: int = 0
    wave_tag: str = "m2"

    # P3 League / PFSP / R-NaD / MMD
    deck_rand_manifest: str = ""
    sp_ratio: float = 0.5
    fixed_opponent: Optional[str] = None
    opp_greedy: bool = False  # Use greedy argmax on league/fixed opponent rows (for argmax Best-Response Exploiters)
    league_seeds: str = ""
    anchor_ckpts: str = ""
    max_pool_snapshots: int = 12
    snapshot_interval: int = 150
    opp_swap_interval: int = 10
    pfsp_p: float = 2.0
    pfsp_floor: float = 0.05
    rnad_eta: float = 0.03
    rnad_clip: float = 0.25
    mmd_kl_coef: float = 0.02
    ema_tau: float = 0.008
    reg_mode: Literal["rnad_hard", "mmd_only", "hybrid"] = "hybrid"
    rnad_replace_interval: int = 200
    adaptive_deck_weights: bool = False
    deck_weight_mode: Literal["uniform", "learning_progress", "meta_prior", "legacy_inv_wr"] = "uniform"
    deck_weight_uniform_mix: float = 0.30
    deck_rand_canon_frac: float = 0.50
    deck_order_critic: bool = False
    deck_order_top_k: int = 8
    crn_group_size: int = 1
    crn_baseline_coef: float = 0.0
    plr_prob: float = 0.0
    plr_obs_val_mask: bool = True
    exploiter_reset_wr: float = 0.0
    exploiter_reset_updates: int = 0
    exploiter_reset_ckpt: str = ""
    league_pool_dir: str = ""
    pool_sync_interval: int = 25
    pool_focus_prefix: str = ""
    dedup_init_external: bool = True

    m1: ModelArgsP2 = field(default_factory=lambda: ModelArgsP2())

    actor_device_ids: List[int] = field(default_factory=lambda: [0])
    learner_device_ids: List[int] = field(default_factory=lambda: [0])
    all_local_devices: bool = False
    concurrency: bool = True
    double_buffer_envpool: bool = False
    split_league_forward: bool = False
    bfloat16: bool = True
    thread_affinity: bool = False

    # Runtime filled
    local_batch_size: int = 0
    local_minibatch_size: int = 0
    world_size: int = 1
    local_rank: int = 0
    num_envs: int = 0
    batch_size: int = 0
    minibatch_size: int = 0
    num_updates: int = 0
    num_embeddings: Optional[tuple] = None
    freeze_id: Optional[bool] = None
    deck_names: Optional[List[str]] = None
    real_seed: Optional[int] = None
    num_deck_classes: int = 5
    num_threat_classes: int = 12


class Transition(NamedTuple):
    obs: dict
    dones: jnp.ndarray
    mains: jnp.ndarray
    actions: jnp.ndarray
    logits: jnp.ndarray
    rewards: jnp.ndarray
    next_dones: jnp.ndarray
    next_truncs: jnp.ndarray
    info_deck: jnp.ndarray
    info_to_play: jnp.ndarray
    is_sp: jnp.ndarray
    opp_meta: jnp.ndarray
    crn_deal_mean: jnp.ndarray
    is_plr: jnp.ndarray


def make_env(
    args: Args,
    seed: int,
    num_envs: int,
    num_threads: int,
    thread_affinity_offset: int = -1,
    async_reset: bool = False,
    crn_sp_env_count: int = -1,
):
    if not args.thread_affinity:
        thread_affinity_offset = -1
    envs = ygoenv.make(
        task_id=args.env_id,
        env_type="gymnasium",
        num_envs=num_envs,
        num_threads=num_threads,
        thread_affinity_offset=thread_affinity_offset,
        seed=seed,
        deck1=args.deck1,
        deck2=args.deck2,
        max_options=args.max_options,
        max_cards=args.max_cards,
        n_history_actions=args.n_history_actions,
        async_reset=async_reset,
        greedy_reward=args.greedy_reward,
        play_mode="self",
        timeout=args.timeout,
        oppo_info=args.oppo_info,
        prune_lossless=args.prune_lossless,
        prune_place=args.prune_place,
        prune_position=args.prune_position,
        skip_oppo_hidden_tokens=args.skip_oppo_hidden_tokens,
        choose_turn_order=args.choose_turn_order,
        public_event_history=args.public_event_history,
        crn_group_size=args.crn_group_size,
        crn_sp_env_count=crn_sp_env_count,
        deck_order_critic=args.deck_order_critic,
        deck_order_top_k=args.deck_order_top_k,
        toggle_domain_rand=args.toggle_domain_rand,
        enable_toggle_control=args.enable_toggle_control,
    )
    envs.num_envs = num_envs
    return envs


def create_agent(args: Args, actor: bool = True, eval_mode: bool = False) -> RNNAgentP2:
    dtype = jnp.bfloat16 if args.bfloat16 else jnp.float32
    m_dict = asdict(args.m1)
    if not args.use_hl_gauss:
        m_dict["hl_gauss_bins"] = 1
    m_dict["num_deck_classes"] = int(args.num_deck_classes)
    m_dict["num_threat_classes"] = int(args.num_threat_classes)
    m_dict["use_dyn_feats"] = bool(args.use_dyn_feats)
    m_dict["use_phase_b_dyn"] = bool(args.use_phase_b_dyn)
    m_dict["use_phase_c_obs"] = bool(args.use_phase_c_obs)
    m_dict["card_ext_drop_rate"] = float(args.card_ext_drop_rate)
    m_dict["use_action_field_xattn"] = bool(args.use_action_field_xattn)
    m_dict["use_obs_value"] = bool(args.use_obs_value)
    m_dict["use_raw_value_head"] = bool(args.use_raw_value_head)
    m_dict["use_critic_opp_cond"] = bool(args.use_critic_opp_cond)
    m_dict["use_history_actor_emb"] = bool(args.use_history_actor_emb)
    m_dict["history_actor_classes"] = int(args.history_actor_classes)
    m_dict["use_action_local_rel"] = bool(args.use_action_local_rel)
    m_dict["use_state_skip_residual"] = bool(args.use_state_skip_residual)
    m_dict["use_belief_policy_feedback"] = bool(args.use_belief_policy_feedback)
    m_dict["adapter_drop_rate"] = float(args.adapter_drop_rate)
    m_dict["card_tokens_128"] = bool(args.card_tokens_128)
    m_dict["stop_grad_obs_value"] = bool(args.stop_grad_obs_value)
    m_dict["use_turn_order_head"] = bool(args.use_turn_order_head)
    m_dict["use_q_head"] = bool(args.use_q_head)
    if args.critic_num_layers > 0:
        m_dict["critic_num_layers"] = int(args.critic_num_layers)
    if args.critic_rnn_type:
        m_dict["critic_rnn_type"] = str(args.critic_rnn_type)
    return RNNAgentP2(
        embedding_shape=args.num_embeddings,
        use_priors=args.use_priors,
        dtype=dtype,
        param_dtype=jnp.float32,
        freeze_id=bool(args.freeze_id),
        actor=actor,
        eval=eval_mode,
        **m_dict,
    )


def get_actor_variables(agent_state):
    batch_stats = getattr(agent_state, "batch_stats", None)
    variables = {"params": agent_state.params["actor"]}
    if batch_stats is not None and batch_stats.get("actor"):
        variables["batch_stats"] = batch_stats["actor"]
    return variables


def reshape_minibatch(x, multi_step, num_minibatches, num_steps, key=None):
    if key is not None:
        x = jax.random.permutation(key, x, axis=1 if multi_step else 0)
    n_mb = num_minibatches
    if multi_step:
        x = jnp.reshape(x, (num_steps, n_mb, -1) + x.shape[2:])
        x = x.transpose(1, 0, *range(2, x.ndim))
        x = x.reshape(n_mb, -1, *x.shape[3:])
    else:
        x = jnp.reshape(x, (n_mb, -1) + x.shape[1:])
    return x


def advantage_fn(
    args: Args,
    next_v,
    values,
    rewards,
    next_dones,
    mains,
    ratios=None,
    next_truncs=None,
    use_upgo: Optional[bool] = None,
):
    upgo_flag = args.upgo if use_upgo is None else bool(use_upgo)
    if args.value == "gae":
        if args.sep_value:
            return truncated_gae_sep_dense(
                next_v, values, rewards, next_dones, mains,
                args.gamma, args.gae_lambda, upgo_flag,
                next_truncs=next_truncs, upgo_coef=args.upgo_coef,
            )
        return truncated_gae(next_v, values, rewards, next_dones, mains, args.gamma, args.gae_lambda, upgo_flag)
    adv_fn = vtrace_sep if args.sep_value else vtrace
    if ratios is None:
        ratios = jnp.ones_like(values)
    return adv_fn(
        next_v, ratios, values, rewards, next_dones, mains, args.gamma,
        args.rho_clip_min, args.rho_clip_max, args.c_clip_min, args.c_clip_max, upgo_flag,
    )


def _file_sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _extract_update_num(name: str) -> int:
    m = re.search(r"(?:_u|_upd)(\d+)", name)
    return int(m.group(1)) if m else -1


def _build_opp_cond(is_sp, mains, opp_meta) -> jnp.ndarray:
    """Continuous 8-dim opponent conditioning vector (B, 8); dims 3..7 are 0 in self-play."""
    sp_f = jnp.asarray(is_sp, dtype=jnp.float32).reshape((-1,))
    m_f = jnp.asarray(mains, dtype=jnp.float32).reshape((-1,))
    meta_f = jnp.asarray(opp_meta, dtype=jnp.float32).reshape((-1, 5))
    has_ext = jnp.any(meta_f[:, 2:] > 0.5, axis=-1)
    is_lg_opp = ((~jnp.asarray(is_sp, dtype=jnp.bool_).reshape((-1,))) & has_ext).astype(jnp.float32)
    return jnp.concatenate(
        [sp_f[:, None], m_f[:, None], is_lg_opp[:, None], meta_f * (1.0 - sp_f[:, None])],
        axis=-1,
    )


def _extract_hlo_cost(compiled_obj) -> tuple:
    """Safely extract (flops, bytes_accessed) from a JAX compiled executable's cost_analysis()."""
    try:
        ca = compiled_obj.cost_analysis()
        if isinstance(ca, list):
            ca = ca[0] if ca else {}
        if isinstance(ca, dict):
            return float(ca.get("flops", 0.0) or 0.0), float(ca.get("bytes accessed", 0.0) or 0.0)
    except Exception:
        pass
    return 0.0, 0.0


def _build_env_sampler(
    actor, n_sp: int, n_lg: int, batch_n: int, split_league: bool,
    metrics_dict: Optional[dict] = None, turn_order_explore_eps: float = 0.0,
    opp_greedy: bool = False,
):
    """Build JIT-compiled inference kernels; E2 optionally skips/half-batches Opp turns."""
    n_lg_half = max(1, (n_lg + 1) // 2) if n_lg > 0 else 1
    tc_eps = float(np.clip(turn_order_explore_eps, 0.0, 1.0))

    def _apply_tc_explore(logits, obs, active_mask):
        if tc_eps <= 0.0 or "dyn_" not in obs:
            return logits
        is_tc = (obs["dyn_"][:, 15] == 1) & active_mask
        l_f32 = logits.astype(jnp.float32)
        p = jax.nn.softmax(l_f32, axis=-1)
        is_first2 = jnp.arange(logits.shape[-1])[None, :] < 2
        p_beh = (1.0 - tc_eps) * p + tc_eps * jnp.where(is_first2, 0.5, 0.0)
        beh_l = jnp.where(is_first2, jnp.log(jnp.maximum(p_beh, 1e-12)), jnp.asarray(-1e9, dtype=jnp.float32))
        return jnp.where(is_tc[:, None], beh_l.astype(logits.dtype), logits)

    if n_lg <= 0:
        @jax.jit
        def _infer_sp_only(main_vars, obs, r1, r2, done, main, key):
            (r1_n, r2_n), logits = actor.apply(
                main_vars, obs, (r1, r2), done, main, train=False, return_belief=False
            )
            logits = _apply_tc_explore(logits, obs, jnp.ones((batch_n,), dtype=jnp.bool_))
            action, key = categorical_sample(logits, key)
            return r1_n, r2_n, action, logits, key

        def infer_fn(main_vars, _opp_vars, dev_obs, r1, r2, r_opp, dev_main, dev_done, _main_np, key):
            r1_n, r2_n, action, logits, key = _infer_sp_only(main_vars, dev_obs, r1, r2, dev_done, dev_main, key)
            return r1_n, r2_n, r_opp, action, logits, key

        return infer_fn

    if not split_league:
        @jax.jit
        def _infer_merged(main_vars, opp_vars, obs, r1, r2, r_opp, done, main, key):
            (r1_n, r2_n), logits_main = actor.apply(
                main_vars, obs, (r1, r2), done, main, train=False, return_belief=False
            )
            logits_main = _apply_tc_explore(logits_main, obs, (jnp.arange(batch_n) < n_sp) | main)
            obs_lg = jax.tree.map(lambda t: t[n_sp:], obs)
            r_opp_raw, logits_opp = actor.apply(
                opp_vars, obs_lg, r_opp, done[n_sp:], None, train=False, return_belief=False
            )
            is_opp_lg = (~main[n_sp:])[:, None]
            r_opp_n = jax.tree.map(
                lambda rn, ro: jnp.where(done[n_sp:, None], jnp.zeros_like(rn), jnp.where(is_opp_lg, rn, ro)),
                r_opp_raw, r_opp,
            )
            logits_lg = jnp.where(is_opp_lg, logits_opp, logits_main[n_sp:])
            logits = jnp.concatenate([logits_main[:n_sp], logits_lg], axis=0) if n_sp > 0 else logits_lg
            action, key = categorical_sample(logits, key)
            if opp_greedy:
                is_opp_all = (jnp.arange(batch_n) >= n_sp) & (~main)
                action = jnp.where(is_opp_all, jnp.argmax(logits, axis=-1).astype(action.dtype), action)
            return r1_n, r2_n, r_opp_n, action, logits, key

        compiled_ref = [None]

        def infer_fn(main_vars, opp_vars, dev_obs, r1, r2, r_opp, dev_main, dev_done, _main_np, key):
            if compiled_ref[0] is None:
                try:
                    c_fn = _infer_merged.lower(main_vars, opp_vars, dev_obs, r1, r2, r_opp, dev_done, dev_main, key).compile()
                    fl, by = _extract_hlo_cost(c_fn)
                    if metrics_dict is not None and fl > 0.0:
                        gfl_step = fl / 1e9 / max(1, batch_n)
                        metrics_dict["hlo_inf_gflops_per_step"] = gfl_step
                        print(
                            f"[xla-cost:infer] backend={jax.default_backend()} batch={batch_n} "
                            f"hlo_gflops_per_env_step={gfl_step:.4f} mb_per_step={by / 1e6 / max(1, batch_n):.2f}",
                            flush=True,
                        )
                    compiled_ref[0] = c_fn
                except Exception:
                    compiled_ref[0] = _infer_merged
            try:
                return compiled_ref[0](main_vars, opp_vars, dev_obs, r1, r2, r_opp, dev_done, dev_main, key)
            except Exception:
                compiled_ref[0] = _infer_merged
                return _infer_merged(main_vars, opp_vars, dev_obs, r1, r2, r_opp, dev_done, dev_main, key)

        return infer_fn

    @jax.jit
    def _step_main_only(main_vars, obs, r1, r2, done, main):
        (r1_n, r2_n), logits_main = actor.apply(
            main_vars, obs, (r1, r2), done, main, train=False, return_belief=False
        )
        logits_main = _apply_tc_explore(logits_main, obs, (jnp.arange(batch_n) < n_sp) | main)
        return r1_n, r2_n, logits_main

    @jax.jit
    def _sample_no_opp(logits_main, r_opp, done_lg, key):
        r_opp_n = jax.tree.map(lambda x: jnp.where(done_lg[:, None], jnp.zeros_like(x), x), r_opp)
        action, key = categorical_sample(logits_main, key)
        return r_opp_n, action, logits_main, key

    @jax.jit
    def _step_opp_half(logits_main, opp_vars, obs, r_opp, done_lg, idx_lg_pad, valid_half, key):
        safe_idx = jnp.minimum(idx_lg_pad, n_lg - 1)
        obs_h = jax.tree.map(lambda t: t[n_sp + safe_idx], obs)
        r_h = jax.tree.map(lambda x: x[safe_idx], r_opp)
        d_h = done_lg[safe_idx]
        r_opp_h, logits_opp_h = actor.apply(opp_vars, obs_h, r_h, d_h, None, train=False, return_belief=False)
        scatter_l_idx = jnp.where(valid_half, n_sp + idx_lg_pad, batch_n)
        logits = logits_main.at[scatter_l_idx].set(logits_opp_h, mode="drop")
        scatter_r_idx = jnp.where(valid_half, idx_lg_pad, n_lg)

        def _scatter_r(r_full, r_sub):
            r_out = r_full.at[scatter_r_idx].set(r_sub, mode="drop")
            return jnp.where(done_lg[:, None], jnp.zeros_like(r_out), r_out)

        r_opp_n = jax.tree.map(_scatter_r, r_opp, r_opp_h)
        action, key = categorical_sample(logits, key)
        if opp_greedy:
            opp_mask = jnp.zeros((batch_n,), dtype=jnp.bool_).at[scatter_l_idx].set(valid_half, mode="drop")
            action = jnp.where(opp_mask, jnp.argmax(logits, axis=-1).astype(action.dtype), action)
        return r_opp_n, action, logits, key

    @jax.jit
    def _step_opp_full(logits_main, opp_vars, obs, r_opp, done_lg, main_lg, key):
        obs_lg = jax.tree.map(lambda t: t[n_sp:], obs)
        r_opp_raw, logits_opp = actor.apply(opp_vars, obs_lg, r_opp, done_lg, None, train=False, return_belief=False)
        is_opp_lg = (~main_lg)[:, None]
        r_opp_n = jax.tree.map(
            lambda rn, ro: jnp.where(done_lg[:, None], jnp.zeros_like(rn), jnp.where(is_opp_lg, rn, ro)),
            r_opp_raw, r_opp,
        )
        logits_lg = jnp.where(is_opp_lg, logits_opp, logits_main[n_sp:])
        logits = jnp.concatenate([logits_main[:n_sp], logits_lg], axis=0) if n_sp > 0 else logits_lg
        action, key = categorical_sample(logits, key)
        if opp_greedy:
            opp_all = jnp.concatenate([jnp.zeros((n_sp,), dtype=jnp.bool_), ~main_lg], axis=0) if n_sp > 0 else (~main_lg)
            action = jnp.where(opp_all, jnp.argmax(logits, axis=-1).astype(action.dtype), action)
        return r_opp_n, action, logits, key

    def infer_fn(main_vars, opp_vars, dev_obs, r1, r2, r_opp, dev_main, dev_done, main_np, key):
        r1_n, r2_n, logits_main = _step_main_only(main_vars, dev_obs, r1, r2, dev_done, dev_main)
        opp_rows = np.flatnonzero(~main_np[n_sp:])
        n_opp = len(opp_rows)
        if n_opp == 0:
            r_opp_n, action, logits, key = _sample_no_opp(logits_main, r_opp, dev_done[n_sp:], key)
        elif n_opp <= n_lg_half:
            idx_pad = np.empty(n_lg_half, dtype=np.int32)
            idx_pad[:n_opp] = opp_rows
            idx_pad[n_opp:] = n_lg
            valid_half = np.zeros(n_lg_half, dtype=np.bool_)
            valid_half[:n_opp] = True
            r_opp_n, action, logits, key = _step_opp_half(
                logits_main, opp_vars, dev_obs, r_opp, dev_done[n_sp:],
                jnp.asarray(idx_pad), jnp.asarray(valid_half), key,
            )
        else:
            r_opp_n, action, logits, key = _step_opp_full(
                logits_main, opp_vars, dev_obs, r_opp, dev_done[n_sp:], dev_main[n_sp:], key
            )
        return r1_n, r2_n, r_opp_n, action, logits, key

    return infer_fn


def rollout(
    key: jax.random.PRNGKey,
    args: Args,
    rollout_queue,
    params_queue,
    opp_queue,
    result_queue,
    actor_device,
    device_thread_id: int,
    metrics_dict: dict,
    stop_event: threading.Event,
    plr_state_ref: Optional[dict] = None,
):
    local_seed = args.real_seed + device_thread_id * args.local_num_envs
    np.random.seed(local_seed)

    N = args.local_num_envs
    use_double_buf = bool(args.double_buffer_envpool and N >= 4 and (N % 2 == 0))
    actor = create_agent(args, actor=True, eval_mode=False)

    def _init_main_players(batch_n: int, n_sp_b: int, n_lg_b: int) -> np.ndarray:
        mp = np.zeros(batch_n, dtype=np.int64)
        if n_sp_b > 0:
            sp_mp = np.concatenate([np.zeros(n_sp_b // 2, dtype=np.int64), np.ones(n_sp_b - n_sp_b // 2, dtype=np.int64)])
            np.random.shuffle(sp_mp)
            mp[:n_sp_b] = sp_mp
        if n_lg_b > 0:
            lg_mp = np.concatenate([np.zeros(n_lg_b // 2, dtype=np.int64), np.ones(n_lg_b - n_lg_b // 2, dtype=np.int64)])
            np.random.shuffle(lg_mp)
            mp[n_sp_b:] = lg_mp
        return mp

    if use_double_buf:
        H = N // 2
        h_sp = int(round(H * args.sp_ratio))
        h_lg = H - h_sp
        half_th = max(1, (args.local_env_threads or N) // 2)
        base_aff = device_thread_id * (args.local_env_threads or N)
        env_slots = []
        for s_i in range(2):
            ev = make_env(
                args, local_seed + s_i * H, H, half_th,
                thread_affinity_offset=(base_aff + s_i * half_th), async_reset=True,
                crn_sp_env_count=h_sp,
            )
            ev = RecordEpisodeStatistics(EnvPreprocess(ev, skip_mask=not args.oppo_info))
            ev.async_reset()
            env_slots.append(ev)
        is_sp_half = np.zeros(H, dtype=np.bool_)
        is_sp_half[:h_sp] = True
        is_sp_full = np.concatenate([is_sp_half, is_sp_half], axis=0)
        slot_state = []
        for s_i, ev in enumerate(env_slots):
            o0, _r0, _d0, i0 = ev.recv()
            r10 = actor.init_rnn_state(H)
            r20 = actor.init_rnn_state(H)
            ro0 = actor.init_rnn_state(max(1, h_lg))
            r10, r20, ro0 = jax.device_put([r10, r20, ro0], actor_device)
            slot_state.append({
                "env": ev,
                "obs": o0,
                "tp": i0["to_play"],
                "deck": i0["deck"],
                "done": np.zeros(H, dtype=np.bool_),
                "trunc": np.zeros(H, dtype=np.bool_),
                "deal_seed": np.asarray(i0.get("deal_seed", np.zeros(H, dtype=np.int64)), dtype=np.int64).copy(),
                "r1": r10,
                "r2": r20,
                "r_opp": ro0,
                "mp": _init_main_players(H, h_sp, h_lg),
                "is_sp": is_sp_half,
            })
        has_lg = h_lg > 0
        infer_step = _build_env_sampler(
            actor, h_sp, h_lg, H, args.split_league_forward,
            metrics_dict=metrics_dict, turn_order_explore_eps=args.turn_order_explore_eps,
            opp_greedy=args.opp_greedy,
        )

        def _stack_double(obs_a_l, obs_b_l, act_a_l, act_b_l, log_a_l, log_b_l):
            obs_a = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_a_l)
            obs_b = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_b_l)
            obs_s = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=1), obs_a, obs_b)
            act_s = jnp.concatenate([jnp.stack(act_a_l, axis=0), jnp.stack(act_b_l, axis=0)], axis=1)
            log_s = jnp.concatenate([jnp.stack(log_a_l, axis=0), jnp.stack(log_b_l, axis=0)], axis=1)
            return obs_s, act_s, log_s
    else:
        n_sp = int(round(N * args.sp_ratio))
        n_lg = N - n_sp
        envs = make_env(
            args, local_seed, N, args.local_env_threads or N,
            thread_affinity_offset=device_thread_id * (args.local_env_threads or N), async_reset=False,
            crn_sp_env_count=n_sp,
        )
        envs = RecordEpisodeStatistics(EnvPreprocess(envs, skip_mask=not args.oppo_info))
        o0, i0 = envs.reset()
        r10 = actor.init_rnn_state(N)
        r20 = actor.init_rnn_state(N)
        ro0 = actor.init_rnn_state(max(1, n_lg))
        r10, r20, ro0 = jax.device_put([r10, r20, ro0], actor_device)
        is_sp_full = np.zeros(N, dtype=np.bool_)
        is_sp_full[:n_sp] = True
        single = {
            "env": envs,
            "obs": o0,
            "tp": i0["to_play"],
            "deck": i0["deck"],
            "done": np.zeros(N, dtype=np.bool_),
            "trunc": np.zeros(N, dtype=np.bool_),
            "deal_seed": np.asarray(i0.get("deal_seed", np.zeros(N, dtype=np.int64)), dtype=np.int64).copy(),
            "r1": r10,
            "r2": r20,
            "r_opp": ro0,
            "mp": _init_main_players(N, n_sp, n_lg),
            "is_sp": is_sp_full,
        }
        has_lg = n_lg > 0
        infer_step = _build_env_sampler(
            actor, n_sp, n_lg, N, args.split_league_forward,
            metrics_dict=metrics_dict, turn_order_explore_eps=args.turn_order_explore_eps,
            opp_greedy=args.opp_greedy,
        )

        def _stack_single(obs_l, act_l, log_l):
            return (
                jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_l),
                jnp.stack(act_l, axis=0),
                jnp.stack(log_l, axis=0),
            )

    @jax.jit
    def _concat_rstate(ra, rb):
        return jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), ra, rb)

    global_step = 0
    avg_sp_returns, avg_lg_scores, avg_lg_draws, avg_ep_lens, avg_truncs = (
        deque(maxlen=1000), deque(maxlen=1000), deque(maxlen=1000), deque(maxlen=1000), deque(maxlen=1000)
    )
    n_actors = args.num_actor_threads * len(args.actor_device_ids)
    cur_opp_name = None
    cur_opp_cpu_id = None
    opp_vars = None
    cur_opp_meta = np.zeros((5,), dtype=np.float32)
    plr_seed_outcomes: dict = {}
    # M1+M2: Priority + staleness PLR pool (seed -> (score, last_update)) initialized from resumed state
    init_plr_seeds = list((plr_state_ref or {}).get("seeds") or [])
    plr_pool_meta: dict = {int(s): (1.0, 0) for s in init_plr_seeds if int(s) > 0}
    plr_pool_set = set(plr_pool_meta.keys())
    plr_pool_arr = np.fromiter(plr_pool_set, dtype=np.int64, count=len(plr_pool_set)) if plr_pool_set else np.empty(0, dtype=np.int64)
    plr_arr_dirty = False
    plr_dirty = bool(plr_pool_set and args.plr_prob > 0.0)
    plr_max_size = 1024

    def _unpack_opp_item(item):
        if isinstance(item, tuple) and len(item) >= 3:
            return item[0], item[1], np.asarray(item[2], dtype=np.float32).reshape((5,))
        return item[0], item[1], np.zeros((5,), dtype=np.float32)

    def _materialize_opp_vars(ov_spec):
        if isinstance(ov_spec, tuple) and len(ov_spec) == 3 and ov_spec[0] == "__cpu_lazy__":
            return _attach_gpu_embed0(ov_spec[1], ov_spec[2], actor_device), id(ov_spec[1])
        return ov_spec, None

    def _record_done_slice(
        c_main, mp_arr, is_sp_arr, c_deck, c_tp_arr, c_deal_arr, n_done, n_trunc, n_info,
        opp_name, lg_outcomes, step_k, off_idx, ep_start_arr, finished_eps, cur_upd,
    ):
        nonlocal plr_dirty, plr_arr_dirty
        for idx, d in enumerate(n_done):
            if not d:
                continue
            g_idx = off_idx + idx
            avg_truncs.append(1.0 if bool(n_trunc[idx]) else 0.0)
            ep_r = float(n_info["r"][idx]) * (1.0 if c_main[idx] else -1.0)
            avg_ep_lens.append(int(n_info["l"][idx]))
            s0_out = float(n_info["r"][idx]) * (1.0 if int(c_tp_arr[idx]) == 0 else -1.0)
            f_seed = int(c_deal_arr[idx])
            # M2: Strictly isolate CRN & PLR to Self-Play envs ONLY (never mix League opponent matchups!)
            if is_sp_arr[idx] and f_seed > 0:
                finished_eps.append((g_idx, int(ep_start_arr[g_idx]), step_k, f_seed, s0_out))
                if args.plr_prob > 0.0:
                    outs = plr_seed_outcomes.get(f_seed)
                    if outs is None:
                        if len(plr_seed_outcomes) >= 2048:
                            plr_seed_outcomes.pop(next(iter(plr_seed_outcomes)))
                        outs = []
                        plr_seed_outcomes[f_seed] = outs
                    outs.append(s0_out)
                    div = float(max(outs) - min(outs)) if len(outs) >= 2 else 0.0
                    if div > 1e-4:
                        if f_seed not in plr_pool_set and len(plr_pool_meta) >= plr_max_size:
                            # Evict lowest priority = score / (1 + 0.002 * staleness)
                            evict_k = min(
                                plr_pool_meta.keys(),
                                key=lambda sk: plr_pool_meta[sk][0] / (1.0 + 0.002 * max(0, cur_upd - plr_pool_meta[sk][1])),
                            )
                            del plr_pool_meta[evict_k]
                            plr_pool_set.discard(evict_k)
                        plr_pool_meta[f_seed] = (div, int(cur_upd))
                        plr_pool_set.add(f_seed)
                        plr_dirty = True
                        plr_arr_dirty = True
                    elif len(outs) >= 4 and f_seed in plr_pool_set:
                        # Seed became deterministic/solved -> evict from PLR pool
                        del plr_pool_meta[f_seed]
                        plr_pool_set.discard(f_seed)
                        plr_dirty = True
                        plr_arr_dirty = True
            ep_start_arr[g_idx] = step_k + 1
            if is_sp_arr[idx]:
                avg_sp_returns.append(ep_r)
            else:
                if abs(ep_r) <= 1e-6:
                    score = 0.5
                    avg_lg_draws.append(1.0)
                else:
                    score = 1.0 if ep_r > 0 else 0.0
                    avg_lg_draws.append(0.0)
                avg_lg_scores.append(score)
                main_dk = int(c_deck[idx, mp_arr[idx]])
                opp_dk = int(c_deck[idx, 1 - mp_arr[idx]])
                if opp_name is not None:
                    lg_outcomes.append((opp_name, score, main_dk, opp_dk))

    for update in range(1, args.num_updates + 2):
        if stop_event.is_set():
            break
        inference_time = 0.0
        env_time = 0.0
        if not (args.concurrency and update == 2):
            params = None
            while not stop_event.is_set():
                try:
                    params = params_queue.get(timeout=0.2)
                    break
                except queue.Empty:
                    continue
            if stop_event.is_set() or params is None:
                break

        if has_lg:
            if opp_vars is None:
                while not stop_event.is_set():
                    try:
                        cur_opp_name, ov_spec, cur_opp_meta = _unpack_opp_item(opp_queue.get(timeout=0.2))
                        opp_vars, cur_opp_cpu_id = _materialize_opp_vars(ov_spec)
                        break
                    except queue.Empty:
                        continue
            else:
                try:
                    new_name, new_ov, new_meta = _unpack_opp_item(opp_queue.get_nowait())
                    new_cpu_id = id(new_ov[1]) if (isinstance(new_ov, tuple) and len(new_ov) == 3 and new_ov[0] == "__cpu_lazy__") else None
                    if new_name != cur_opp_name or (new_cpu_id is not None and new_cpu_id != cur_opp_cpu_id):
                        cur_opp_name = new_name
                        # Release old ~185 MB opponent HBM buffer BEFORE allocating new opponent on device
                        opp_vars = None
                        opp_vars, cur_opp_cpu_id = _materialize_opp_vars(new_ov)
                        cur_opp_meta = new_meta
                        # D5: Clear stale opponent RNN hidden states on checkpoint swap
                        if use_double_buf:
                            for sl in slot_state:
                                sl["r_opp"] = jax.tree.map(jnp.zeros_like, sl["r_opp"])
                        else:
                            single["r_opp"] = jax.tree.map(jnp.zeros_like, single["r_opp"])
                    else:
                        cur_opp_meta = new_meta
                except queue.Empty:
                    pass
            if stop_event.is_set():
                break

        league_outcomes = []
        finished_eps = []
        ep_start_arr = np.zeros(N, dtype=np.int32)
        T = args.num_steps
        dones_buf = np.empty((T, N), dtype=np.bool_)
        next_dones_buf = np.empty((T, N), dtype=np.bool_)
        next_truncs_buf = np.empty((T, N), dtype=np.bool_)
        mains_buf = np.empty((T, N), dtype=np.bool_)
        rewards_buf = np.empty((T, N), dtype=np.float32)
        deck_buf = np.empty((T, N, 2), dtype=np.int32)
        tp_buf = np.empty((T, N), dtype=np.int32)
        crn_deal_mean_buf = np.zeros((T, N), dtype=np.float32)
        is_plr_buf = np.zeros((T, N), dtype=np.bool_)
        opp_meta_row = np.where(is_sp_full[:, None], 0.0, cur_opp_meta[None, :]).astype(np.float32)
        opp_meta_buf = np.broadcast_to(opp_meta_row[None, :, :], (T, N, 5)).copy()
        is_sp_buf = np.broadcast_to(is_sp_full[None, :], (T, N)).copy()

        t_roll0 = time.perf_counter()
        if use_double_buf:
            H = N // 2
            init_rstate = _concat_rstate(
                (slot_state[0]["r1"], slot_state[0]["r2"]),
                (slot_state[1]["r1"], slot_state[1]["r2"]),
            )
            obs_lists = ([], [])
            act_lists = ([], [])
            log_lists = ([], [])

            def _launch_slot(si: int):
                nonlocal key, inference_time
                sl = slot_state[si]
                m_np = sl["tp"] == sl["mp"]
                t_i0 = time.perf_counter()
                d_o, d_m, d_d = jax.device_put((sl["obs"], m_np, sl["done"]), actor_device)
                sl["r1"], sl["r2"], sl["r_opp"], act, lgt, key = infer_step(
                    params, opp_vars, d_o, sl["r1"], sl["r2"], sl["r_opp"], d_m, d_d, m_np, key
                )
                c_act = np.asarray(jax.device_get(act))
                inference_time += time.perf_counter() - t_i0
                obs_lists[si].append(d_o)
                act_lists[si].append(act)
                log_lists[si].append(lgt)
                sl["c_done"] = sl["done"]
                sl["c_main"] = m_np
                sl["c_deck"] = sl["deck"]
                sl["c_tp"] = sl["tp"]
                sl["c_deal"] = sl["deal_seed"]
                sl["env"].send(c_act)

            _launch_slot(0)
            _launch_slot(1)
            for _k in range(T):
                global_step += N * n_actors * args.world_size
                for si in (0, 1):
                    sl = slot_state[si]
                    t_e0 = time.perf_counter()
                    n_obs, n_rew, n_done, n_info = sl["env"].recv()
                    env_time += time.perf_counter() - t_e0
                    n_trunc = np.asarray(n_info.get("truncated", np.zeros(H, dtype=np.bool_)), dtype=np.bool_)
                    off = si * H
                    sli = slice(off, off + H)
                    dones_buf[_k, sli] = sl["c_done"]
                    mains_buf[_k, sli] = sl["c_main"]
                    rewards_buf[_k, sli] = n_rew
                    next_dones_buf[_k, sli] = n_done
                    next_truncs_buf[_k, sli] = n_trunc
                    deck_buf[_k, sli] = sl["c_deck"]
                    tp_buf[_k, sli] = sl["c_tp"]
                    if plr_pool_set:
                        if plr_arr_dirty:
                            plr_pool_arr = np.fromiter(plr_pool_set, dtype=np.int64, count=len(plr_pool_set))
                            plr_arr_dirty = False
                        is_plr_buf[_k, sli] = np.isin(sl["c_deal"], plr_pool_arr) & sl["is_sp"]
                    _record_done_slice(
                        sl["c_main"], sl["mp"], sl["is_sp"], sl["c_deck"], sl["c_tp"], sl["c_deal"],
                        n_done, n_trunc, n_info, cur_opp_name, league_outcomes, _k, off, ep_start_arr, finished_eps, update,
                    )
                    sl["obs"] = n_obs
                    sl["done"] = n_done
                    sl["trunc"] = n_trunc
                    sl["tp"] = n_info["to_play"]
                    sl["deck"] = n_info["deck"]
                    sl["deal_seed"] = np.asarray(n_info.get("deal_seed", sl["deal_seed"]), dtype=np.int64).copy()
                    if _k + 1 < T:
                        _launch_slot(si)

            next_obs_dev = jax.tree.map(
                lambda a, b: jnp.concatenate([a, b], axis=0),
                jax.device_put(slot_state[0]["obs"], actor_device),
                jax.device_put(slot_state[1]["obs"], actor_device),
            )
            next_main = np.concatenate([
                slot_state[0]["mp"] == slot_state[0]["tp"],
                slot_state[1]["mp"] == slot_state[1]["tp"],
            ], axis=0)
            obs_s, act_s, log_s = _stack_double(obs_lists[0], obs_lists[1], act_lists[0], act_lists[1], log_lists[0], log_lists[1])
        else:
            init_rstate = jax.tree.map(lambda x: x.copy(), (single["r1"], single["r2"]))
            obs_list, act_list, log_list = [], [], []
            for _k in range(T):
                global_step += N * n_actors * args.world_size
                main = single["tp"] == single["mp"]

                t_inf = time.perf_counter()
                dev_obs, dev_main, dev_done = jax.device_put((single["obs"], main, single["done"]), actor_device)
                single["r1"], single["r2"], single["r_opp"], action, logits, key = infer_step(
                    params, opp_vars, dev_obs, single["r1"], single["r2"], single["r_opp"], dev_main, dev_done, main, key
                )
                cpu_action = np.asarray(jax.device_get(action))
                inference_time += time.perf_counter() - t_inf

                obs_list.append(dev_obs)
                act_list.append(action)
                log_list.append(logits)

                c_done = single["done"]
                c_deck = single["deck"]
                c_tp = single["tp"]
                c_deal = single["deal_seed"]
                t_env = time.perf_counter()
                next_obs, next_reward, next_done, info = single["env"].step(cpu_action)
                env_time += time.perf_counter() - t_env
                n_trunc = np.asarray(info.get("truncated", np.zeros(N, dtype=np.bool_)), dtype=np.bool_)

                dones_buf[_k] = c_done
                mains_buf[_k] = main
                rewards_buf[_k] = next_reward
                next_dones_buf[_k] = next_done
                next_truncs_buf[_k] = n_trunc
                deck_buf[_k] = c_deck
                tp_buf[_k] = c_tp
                if plr_pool_set:
                    if plr_arr_dirty:
                        plr_pool_arr = np.fromiter(plr_pool_set, dtype=np.int64, count=len(plr_pool_set))
                        plr_arr_dirty = False
                    is_plr_buf[_k] = np.isin(c_deal, plr_pool_arr) & single["is_sp"]

                _record_done_slice(
                    main, single["mp"], single["is_sp"], c_deck, c_tp, c_deal,
                    next_done, n_trunc, info, cur_opp_name, league_outcomes, _k, 0, ep_start_arr, finished_eps, update,
                )
                single["obs"] = next_obs
                single["done"] = next_done
                single["trunc"] = n_trunc
                single["tp"] = info["to_play"]
                single["deck"] = info["deck"]
                single["deal_seed"] = np.asarray(info.get("deal_seed", single["deal_seed"]), dtype=np.int64).copy()

            next_obs_dev = jax.device_put(single["obs"], actor_device)
            next_main = single["mp"] == single["tp"]
            obs_s, act_s, log_s = _stack_single(obs_list, act_list, log_list)

        rollout_dt = time.perf_counter() - t_roll0
        if args.crn_group_size > 1 and args.crn_baseline_coef > 0.0 and finished_eps:
            # M2: Unbiased leave-one-out GRPO deal-relative advantage (Self-Play only): ep_ret - mean_{j!=i}(ep_ret_j)
            seed_groups: dict = {}
            for item in finished_eps:
                seed_groups.setdefault(item[3], []).append(item[4])
            for g_idx, st_t, en_t, f_seed, s0_out in finished_eps:
                grp = seed_groups.get(f_seed)
                if grp is not None and len(grp) >= 2:
                    mean_other_s0 = (sum(grp) - s0_out) / float(len(grp) - 1)
                    grpo_s0 = float(s0_out - mean_other_s0)
                    # Tag non-zero sentinel slightly away from 0 if exact tie? No, store residual and use mask from finished_eps
                    tp_slice = tp_buf[st_t : en_t + 1, g_idx]
                    # Encode exact deal-relative advantage; use tiny epsilon 1e-5 only to distinguish "valid 0.0" from "no CRN"
                    val_s0 = grpo_s0 if abs(grpo_s0) > 1e-5 else 1e-5
                    crn_deal_mean_buf[st_t : en_t + 1, g_idx] = np.where(tp_slice == 0, val_s0, -val_s0)
        if plr_dirty and args.plr_prob > 0.0 and device_thread_id == 0:
            import ygoenv.ygopro as _yg
            cur_seeds = list(plr_pool_meta.keys())
            _yg.set_plr_seeds(cur_seeds, float(args.plr_prob))
            if plr_state_ref is not None:
                plr_state_ref["seeds"] = cur_seeds
            plr_dirty = False
        if league_outcomes and result_queue is not None:
            result_queue.put(league_outcomes)

        (
            d_dones, d_mains, d_rewards, d_next_dones, d_next_truncs,
            d_deck, d_tp, d_is_sp, d_opp_meta, d_crn_mean, d_is_plr, d_next_main, d_next_is_sp, d_next_opp_meta,
        ) = jax.device_put(
            (
                dones_buf, mains_buf, rewards_buf, next_dones_buf, next_truncs_buf,
                deck_buf, tp_buf, is_sp_buf, opp_meta_buf, crn_deal_mean_buf, is_plr_buf,
                next_main, is_sp_full, opp_meta_row,
            ),
            actor_device,
        )
        stacked = Transition(
            obs=obs_s,
            dones=d_dones,
            mains=d_mains,
            actions=act_s,
            logits=log_s,
            rewards=d_rewards,
            next_dones=d_next_dones,
            next_truncs=d_next_truncs,
            info_deck=d_deck,
            info_to_play=d_tp,
            is_sp=d_is_sp,
            opp_meta=d_opp_meta,
            crn_deal_mean=d_crn_mean,
            is_plr=d_is_plr,
        )
        next_data = (next_obs_dev, d_next_main, d_next_is_sp, d_next_opp_meta)
        if device_thread_id == 0:
            metrics_dict["avg_sp_ret"] = float(np.mean(avg_sp_returns)) if avg_sp_returns else 0.0
            metrics_dict["avg_lg_wr"] = float(np.mean(avg_lg_scores)) if avg_lg_scores else 0.5
            metrics_dict["avg_draw_rate"] = float(np.mean(avg_lg_draws)) if avg_lg_draws else 0.0
            metrics_dict["avg_length"] = float(np.mean(avg_ep_lens)) if avg_ep_lens else 0.0
            metrics_dict["avg_trunc_rate"] = float(np.mean(avg_truncs)) if avg_truncs else 0.0
            metrics_dict["inf_time"] = inference_time
            metrics_dict["env_time"] = env_time
            metrics_dict["rollout_time"] = rollout_dt
            metrics_dict["opp_name"] = cur_opp_name or "self"

        payload = (global_step, update, stacked, init_rstate, next_data)
        if not args.concurrency:
            jax.block_until_ready((obs_s, act_s, log_s, next_obs_dev, d_next_opp_meta))
        while not stop_event.is_set():
            try:
                rollout_queue.put(payload, timeout=0.2)
                break
            except queue.Full:
                continue

    if use_double_buf:
        for sl in slot_state:
            sl["env"].close()
    else:
        single["env"].close()


def _run_rollout_safe(*a):
    try:
        rollout(*a)
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(1)


def main():
    args = tyro.cli(Args)
    local_devices = jax.local_devices()
    if args.all_local_devices:
        args.actor_device_ids = list(range(len(local_devices)))
        args.learner_device_ids = list(range(len(local_devices)))
    learner_devices = [local_devices[i] for i in args.learner_device_ids]
    actor_devices = [local_devices[i] for i in args.actor_device_ids]
    n_learners = len(learner_devices)
    n_actor_devs = len(actor_devices)
    total_actor_threads = args.num_actor_threads * n_actor_devs
    assert total_actor_threads % n_learners == 0, (
        f"Total actor threads ({total_actor_threads}) must divide cleanly by n_learners ({n_learners})"
    )
    threads_per_learner = total_actor_threads // n_learners
    num_envs_dev = int(args.local_num_envs * threads_per_learner)
    assert num_envs_dev % args.num_minibatches == 0, (
        f"Per-learner envs ({num_envs_dev}) must divide cleanly by num_minibatches ({args.num_minibatches})"
    )
    args.local_batch_size = int(args.local_num_envs * args.num_steps * total_actor_threads)
    args.local_minibatch_size = int(args.local_batch_size // args.num_minibatches)

    _cache_dir = os.path.expanduser("~/.cache/jax")
    try:
        jax.config.update("jax_compilation_cache_dir", _cache_dir)
    except Exception:
        try:
            from jax.experimental.compilation_cache import compilation_cache as cc
            cc.set_cache_dir(_cache_dir)
        except Exception:
            pass

    args.num_envs = args.local_num_envs * total_actor_threads
    args.batch_size = args.local_batch_size
    args.minibatch_size = args.local_minibatch_size
    args.num_updates = max(1, args.total_timesteps // args.local_batch_size)
    args.local_env_threads = args.local_env_threads or args.local_num_envs

    embeddings = load_card_priors(args.prior_file, args.code_list_file)
    args.num_embeddings = (embeddings.shape[0] - 1, embeddings.shape[1])
    args.freeze_id = True if args.freeze_id is None else args.freeze_id

    staple_ids_np, threat_names, ht_mask_np = load_threat_bank(args.code_list_file, version=args.threat_bank)
    args.num_threat_classes = len(threat_names)

    learner_device = learner_devices[0]
    actor_device = actor_devices[0]
    print(f"[devices] n_learners={n_learners} learner_devices={learner_devices} actor_devices={actor_devices}", flush=True)

    run_name = args.run_name or f"{args.exp_name}__{args.seed}__{int(time.time())}"
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = log_dir / f"{run_name}.jsonl"
    league_json_path = log_dir / f"{run_name}_league_state.json"

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.crn_group_size > 1 and args.crn_baseline_coef <= 0.0 and args.plr_prob <= 0.0:
        print(
            f"[WARN:M2] crn_group_size={args.crn_group_size} with crn_baseline_coef=0 and plr_prob=0 "
            "degrades into positively correlated duplicate deals! Forcing crn_group_size=1.",
            flush=True,
        )
        args.crn_group_size = 1

    random.seed(args.seed)
    seed = random.randint(0, int(1e8))
    init_key = jax.random.PRNGKey(seed)
    random.seed(seed)
    args.real_seed = random.randint(0, int(1e8))

    key = jax.random.PRNGKey(args.real_seed)
    if n_learners > 1:
        key, *l_keys = jax.random.split(key, n_learners + 1)
        learner_key = _device_put_sharded_compat(l_keys, learner_devices)
    else:
        key, learner_key = jax.random.split(key, 2)
        learner_key = jax.device_put(learner_key, learner_device)
    actor_keys = jax.random.split(key, len(actor_devices) * args.num_actor_threads)

    deck, deck_names = init_ygopro(args.env_id, "english", args.deck, args.code_list_file, return_deck_names=True)
    args.deck_names = sorted(deck_names)
    args.num_deck_classes = max(5, len(args.deck_names))
    pool_deck_archs = list(args.deck_names)
    pool_is_canonical = [True] * len(args.deck_names)

    def _expand_arch_weights_to_pool(arch_w_list: List[float]) -> List[float]:
        """Map archetype-level weights (len=K) onto the full registered pool (canonical + open-world variants)."""
        arch_to_w = {a: max(1e-6, float(w)) for a, w in zip(args.deck_names, arch_w_list)}
        n_vars_by_arch: Dict[str, int] = {}
        for a, is_c in zip(pool_deck_archs, pool_is_canonical):
            if not is_c:
                n_vars_by_arch[a] = n_vars_by_arch.get(a, 0) + 1
        c_frac = float(np.clip(args.deck_rand_canon_frac, 0.05, 0.95))
        out_w = []
        for a, is_c in zip(pool_deck_archs, pool_is_canonical):
            aw = arch_to_w.get(a, 1.0 / max(1, len(args.deck_names)))
            nv = n_vars_by_arch.get(a, 0)
            if nv <= 0:
                out_w.append(aw)
            elif is_c:
                out_w.append(aw * c_frac)
            else:
                out_w.append(aw * (1.0 - c_frac) / float(nv))
        return out_w

    if args.deck_rand_manifest:
        from ygoenv.ygopro import register_deck
        tools_dir = Path(__file__).resolve().parents[1] / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        from md_deck_validator import parse_ydk
        manifest = json.loads(Path(args.deck_rand_manifest).read_text(encoding="utf-8"))
        reg_cnt = 0
        for entry in manifest.get("train", []):
            dname = entry["name"]
            arch = entry["archetype"]
            if dname in args.deck_names:
                continue
            yp = Path(__file__).resolve().parents[1] / entry["path"]
            m_cards, e_cards, _ = parse_ydk(yp)
            register_deck(dname, m_cards, e_cards, archetype_name=arch, add_to_random_pool=True)
            pool_deck_archs.append(arch)
            pool_is_canonical.append(False)
            reg_cnt += 1
        if reg_cnt > 0:
            init_pool_w = _expand_arch_weights_to_pool([1.0] * len(args.deck_names))
            ygoenv.ygopro.set_deck_weights(init_pool_w)
        print(
            f"[deck-rand] Registered {reg_cnt} randomized variants into pool "
            f"(total={len(pool_deck_archs)}, canonical_share={args.deck_rand_canon_frac*100:.0f}%, "
            f"Belief Head keeps {len(args.deck_names)} archetypes)",
            flush=True,
        )
    args.deck1 = args.deck1 or deck
    args.deck2 = args.deck2 or deck
    pprint(args)

    envs = make_env(args, 0, 2, 1)
    sample_obs = jax.tree.map(lambda x: jnp.array([x]), envs.observation_space.sample())
    envs.close()
    del envs

    hl_gauss = HLGaussTransform(args.hl_v_min, args.hl_v_max, args.hl_num_bins, args.hl_sigma_ratio)

    def linear_schedule(count):
        frac = 1.0 - (count // (args.num_minibatches * args.update_epochs)) / max(1, args.num_updates)
        return args.learning_rate * jnp.maximum(frac, 0.1)

    actor = create_agent(args, actor=True, eval_mode=False)
    actor_variables = flax.core.unfreeze(
        actor.init(
            init_key,
            sample_obs,
            actor.init_rnn_state(1),
            return_belief=True,
            return_obs_value=args.use_obs_value,
            return_raw_value=args.use_raw_value_head,
        )
    )
    critic = create_agent(args, actor=False, eval_mode=False)
    init_opp_cond = jnp.zeros((1, 8), dtype=jnp.float32) if args.use_critic_opp_cond else None
    critic_variables = flax.core.unfreeze(
        critic.init(
            init_key,
            sample_obs,
            critic.init_rnn_state(1),
            return_raw_value=args.use_raw_value_head,
            return_q_values=args.use_q_head,
            opp_cond=init_opp_cond,
        )
    )

    actor_template = {"params": actor_variables["params"], "batch_stats": {}}
    critic_template = {"params": critic_variables["params"], "batch_stats": {}}

    per_device_embed0 = {
        dev: jax.device_put(embeddings.astype(np.float32), dev)
        for dev in set(learner_devices + actor_devices)
    }
    shared_gpu_embed0 = per_device_embed0[learner_device]
    actor_variables["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0
    critic_variables["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0

    if args.checkpoint:
        with open(args.checkpoint, "rb") as f:
            raw_ckpt = f.read()
        if args.warmstart:
            loaded_src = flax.serialization.msgpack_restore(raw_ckpt)
            src_meta = {}
            src_meta_p = Path(args.checkpoint).with_name(Path(args.checkpoint).stem + "_meta.json")
            if src_meta_p.exists():
                try:
                    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
                except Exception:
                    src_meta = {}
            src_m1 = src_meta.get("m1", {}) if isinstance(src_meta, dict) else {}
            src_a_card = src_m1.get("num_layers")
            src_a_hist = src_m1.get("history_layers")
            src_c_card = (src_m1.get("critic_num_layers") or src_m1.get("num_layers")) if src_m1 else None
            tgt_c_card = args.m1.critic_num_layers if args.m1.critic_num_layers > 0 else args.m1.num_layers
            actor_variables, a_stats = warmstart_merge_params(
                actor_variables,
                loaded_src["actor"],
                tgt_card_layers=args.m1.num_layers,
                tgt_history_layers=args.m1.history_layers,
                src_card_layers=src_a_card,
                src_history_layers=src_a_hist,
                zero_init_new_layers=True,
            )
            critic_variables, c_stats = warmstart_merge_params(
                critic_variables,
                loaded_src["critic"],
                tgt_card_layers=tgt_c_card,
                tgt_history_layers=args.m1.history_layers,
                src_card_layers=src_c_card,
                src_history_layers=src_a_hist,
                zero_init_new_layers=True,
            )
            print(
                f"[init:warmstart] Actor copied={a_stats['copied']} partial={a_stats.get('partial_copied', 0)} skipped={a_stats['skipped']} "
                f"remap_hist={a_stats['remapped_history_layers']} zero_new={a_stats['new_zero_init_layers']} | "
                f"Critic copied={c_stats['copied']} partial={c_stats.get('partial_copied', 0)} skipped={c_stats['skipped']} "
                f"remap_hist={c_stats['remapped_history_layers']} zero_new={c_stats['new_zero_init_layers']}",
                flush=True,
            )
        else:
            loaded = flax.serialization.from_bytes({"actor": actor_template, "critic": critic_template}, raw_ckpt)
            actor_variables = flax.core.unfreeze(loaded["actor"])
            critic_variables = flax.core.unfreeze(loaded["critic"])
        actor_variables["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0
        critic_variables["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0
        print(f"[init] Loaded actor + critic from {args.checkpoint}", flush=True)

    if args.reset_turn_order_out:
        to_out = actor_variables["params"].get("TurnOrderHead_out")
        if isinstance(to_out, dict):
            pre_norms = {k: float(jnp.linalg.norm(v)) for k, v in to_out.items()}
            actor_variables["params"]["TurnOrderHead_out"] = {
                k: jnp.zeros_like(v) for k, v in to_out.items()
            }
            print(
                f"[init] Reset actor TurnOrderHead_out -> 0.0 (pre_l2={pre_norms}; TurnOrderHead_mlp preserved)",
                flush=True,
            )

    init_params = {"actor": actor_variables["params"], "critic": critic_variables["params"]}

    def _strip_embed0_in_tree(p_tree):
        out = flax.core.unfreeze(p_tree)
        if "EncoderP2_0" in out and "CardLookup" in out["EncoderP2_0"] and "Embed_0" in out["EncoderP2_0"]["CardLookup"]:
            out["EncoderP2_0"] = dict(out["EncoderP2_0"])
            out["EncoderP2_0"]["CardLookup"] = dict(out["EncoderP2_0"]["CardLookup"])
            out["EncoderP2_0"]["CardLookup"]["Embed_0"] = dict(out["EncoderP2_0"]["CardLookup"]["Embed_0"])
            out["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = np.zeros((0,), dtype=np.float32)
        return out

    def _attach_embed0_in_tree(p_tree, emb_arr):
        out = flax.core.unfreeze(p_tree)
        if "EncoderP2_0" in out and "CardLookup" in out["EncoderP2_0"] and "Embed_0" in out["EncoderP2_0"]["CardLookup"]:
            cur_emb = out["EncoderP2_0"]["CardLookup"]["Embed_0"].get("embedding")
            if cur_emb is None or np.asarray(cur_emb).size == 0:
                out["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = emb_arr
        return out

    def make_param_labels(tree, freeze_id: bool):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (k,)) for k, v in node.items()}
            if freeze_id and "CardLookup" in path and "Embed_0" in path:
                return "frozen"
            if len(path) > 0 and path[0] == "actor":
                return "actor_train"
            return "critic_train"
        return _walk(tree, ())

    def _mk_train_tx(lr):
        return optax.apply_if_finite(
            optax.chain(
                optax.clip_by_global_norm(args.max_grad_norm),
                optax.adam(learning_rate=lr, eps=1e-5),
            ),
            max_consecutive_errors=20,
        )

    vrpo_q_mult = float(args.vrpo_q_lr_mult) if args.use_q_head else 1.0
    _CRITIC_Q_NAMES = (
        "CriticQ_ln_a", "CriticQ_ln_s", "CriticQ_ln_h",
        "CriticQ_sg", "CriticQ_sb", "CriticQ_a", "CriticQ_attn", "CriticQ_out",
    )

    def _is_critic_q_leaf(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            return (len(path) > 0 and path[0] == "critic") and any(seg in _CRITIC_Q_NAMES for seg in path)
        return _walk(tree, ())

    def _mk_critic_tx(lr):
        chain_ops = [optax.clip_by_global_norm(args.max_grad_norm), optax.adam(learning_rate=lr, eps=1e-5)]
        if vrpo_q_mult != 1.0:
            chain_ops.append(optax.masked(optax.scale(vrpo_q_mult), _is_critic_q_leaf))
        return optax.apply_if_finite(optax.chain(*chain_ops), max_consecutive_errors=20)

    pc_mult = float(args.phase_c_lr_mult)
    ov_mult = float(args.obs_value_lr_mult)
    to_mult = float(args.turn_order_lr_mult)
    al_mult = float(args.added_layers_lr_mult)
    al_start = int(args.added_layers_start_idx)
    al_end = int(args.m1.num_layers)
    def _is_actor_pc_leaf(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            return (len(path) > 0 and path[0] == "actor") and any(
                seg in ("dyn_phase_c_zero_proj", "card_ext_zero_proj", "af_xattn_zero_proj") or seg.startswith("pc_")
                for seg in path
            )
        return _walk(tree, ())

    def _is_actor_ov_leaf(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            return (len(path) > 0 and path[0] == "actor") and any(
                seg in ("ObsValueHead", "ObsRawValueHead") for seg in path
            )
        return _walk(tree, ())

    def _is_actor_to_leaf(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            return (len(path) > 0 and path[0] == "actor") and any(
                seg in ("TurnOrderHead_mlp", "TurnOrderHead_out") for seg in path
            )
        return _walk(tree, ())

    def _is_actor_added_layer_leaf(tree):
        """Target ONLY zero-init expanded card-transformer layers [al_start, al_end), strictly excluding history layers (>= num_layers)."""
        target_names = {f"LlamaEncoderLayer_{i}" for i in range(al_start, al_end)} | {
            f"EncoderLayer_{i}" for i in range(al_start, al_end)
        }
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            return (len(path) > 0 and path[0] == "actor") and any(seg in target_names for seg in path)
        return _walk(tree, ())

    def _mk_actor_tx(lr):
        chain_ops = [optax.clip_by_global_norm(args.max_grad_norm), optax.adam(learning_rate=lr, eps=1e-5)]
        if pc_mult != 1.0:
            chain_ops.append(optax.masked(optax.scale(pc_mult), _is_actor_pc_leaf))
        if ov_mult != 1.0:
            chain_ops.append(optax.masked(optax.scale(ov_mult), _is_actor_ov_leaf))
        if to_mult != 1.0:
            chain_ops.append(optax.masked(optax.scale(to_mult), _is_actor_to_leaf))
        if al_mult != 1.0 and al_start < al_end:
            chain_ops.append(optax.masked(optax.scale(al_mult), _is_actor_added_layer_leaf))
        return optax.apply_if_finite(optax.chain(*chain_ops), max_consecutive_errors=20)

    param_labels = make_param_labels(init_params, bool(args.freeze_id))
    actor_tx = optax.inject_hyperparams(_mk_actor_tx)(lr=float(args.learning_rate))
    critic_tx = optax.inject_hyperparams(_mk_critic_tx)(lr=float(args.learning_rate))
    tx = optax.multi_transform(
        {"frozen": optax.set_to_zero(), "actor_train": actor_tx, "critic_train": critic_tx},
        param_labels,
    )
    agent_state = TrainState.create(
        apply_fn=None,
        params=init_params,
        tx=tx,
        batch_stats={"actor": actor_variables.get("batch_stats", {}), "critic": critic_variables.get("batch_stats", {})},
    )

    use_rnad_or_mmd = (args.rnad_eta > 0.0) or (args.mmd_kl_coef > 0.0)
    reg_actor_vars = {
        "params": jax.tree.map(jnp.copy, actor_variables["params"]),
        "batch_stats": actor_variables.get("batch_stats", {}),
    }
    resumed_step_offset = 0
    resumed_global_step = 0
    resumed_learner_step = 0
    resumed_resume_count = 0
    resumed_plr_seeds: list = []
    resumed_cur_lr = None
    resumed_base_cur_lr = None
    resumed_vrpo_beta_ema = 0.0
    if args.resume_state and Path(args.resume_state).exists():
        try:
            raw_st = flax.serialization.msgpack_restore(Path(args.resume_state).read_bytes())
            r_params_raw = flax.core.unfreeze(raw_st["params"])
            r_params_raw["actor"] = _attach_embed0_in_tree(r_params_raw["actor"], shared_gpu_embed0)
            r_params_raw["critic"] = _attach_embed0_in_tree(r_params_raw["critic"], shared_gpu_embed0)
            r_params = flax.serialization.from_state_dict(
                {"actor": _attach_embed0_in_tree(agent_state.params["actor"], shared_gpu_embed0),
                 "critic": _attach_embed0_in_tree(agent_state.params["critic"], shared_gpu_embed0)},
                r_params_raw,
            )
            r_reg_raw = flax.core.unfreeze(raw_st["reg_actor_vars"])
            r_reg_raw["params"] = _attach_embed0_in_tree(r_reg_raw["params"], shared_gpu_embed0)
            r_reg = flax.serialization.from_state_dict(reg_actor_vars, r_reg_raw)
            r_bs = flax.serialization.from_state_dict(agent_state.batch_stats, raw_st.get("batch_stats", agent_state.batch_stats))
            resumed_step_offset = int(raw_st.get("step", 0))
            resumed_global_step = int(raw_st.get("global_step", 0))
            resumed_learner_step = int(raw_st.get("learner_step_offset", resumed_step_offset))
            resumed_resume_count = int(raw_st.get("resume_count", 0)) + 1
            raw_plr = raw_st.get("plr_seeds", None)
            if raw_plr is not None:
                resumed_plr_seeds = [int(s) for s in np.asarray(raw_plr).reshape(-1).tolist() if int(s) > 0]
            if "cur_lr" in raw_st:
                resumed_cur_lr = float(raw_st["cur_lr"])
            if "base_cur_lr" in raw_st:
                resumed_base_cur_lr = float(raw_st["base_cur_lr"])
            if "vrpo_beta_ema" in raw_st:
                resumed_vrpo_beta_ema = float(raw_st["vrpo_beta_ema"])
            restored_opt = agent_state.opt_state
            try:
                restored_opt = flax.serialization.from_state_dict(agent_state.opt_state, raw_st["opt_state"])
                opt_msg = "split actor/critic optimizer"
            except Exception as oe:
                opt_msg = f"fresh split optimizer (legacy opt_state mismatch: {oe})"
            agent_state = agent_state.replace(
                params=r_params,
                opt_state=restored_opt,
                batch_stats=r_bs,
                step=jnp.int32(resumed_step_offset),
            )
            reg_actor_vars = r_reg
            # M1: Derive fresh environment & PRNG seeds on every resume so Spot preemptions never replay identical deals!
            eff_seed = int(args.seed) + resumed_resume_count * 10007
            random.seed(eff_seed)
            args.real_seed = random.randint(0, int(1e8))
            key = jax.random.PRNGKey(args.real_seed)
            if n_learners > 1:
                key, *l_keys = jax.random.split(key, n_learners + 1)
                learner_key = _device_put_sharded_compat(l_keys, learner_devices)
            else:
                key, learner_key = jax.random.split(key, 2)
                learner_key = jax.device_put(learner_key, learner_device)
            actor_keys = jax.random.split(key, len(actor_devices) * args.num_actor_threads)
            print(
                f"[init:resume-state] Restored params, reg_actor_vars & {opt_msg} from {args.resume_state} "
                f"(opt_step={resumed_step_offset}, global_step={resumed_global_step}, cur_lr={resumed_cur_lr}, "
                f"resume_count={resumed_resume_count}, new_real_seed={args.real_seed}, plr_seeds={len(resumed_plr_seeds)})",
                flush=True,
            )
        except Exception as e:
            print(f"[init:resume-state] Warning: could not restore {args.resume_state} ({e}); starting fresh optimizer.", flush=True)

    agent_state = jax.device_put(agent_state, learner_device)
    reg_actor_vars = jax.device_put(reg_actor_vars, learner_device)
    if "EncoderP2_0" in reg_actor_vars["params"] and "CardLookup" in reg_actor_vars["params"]["EncoderP2_0"]:
        reg_actor_vars["params"]["EncoderP2_0"]["CardLookup"]["Embed_0"]["embedding"] = shared_gpu_embed0
    critic_rstate_carry = jax.device_put(critic.init_rnn_state(num_envs_dev), learner_device)

    # Initialize LeagueManager if sp_ratio < 1.0
    n_lg_envs = args.local_num_envs - int(round(args.local_num_envs * args.sp_ratio))
    league = None
    if n_lg_envs > 0:
        league = LeagueManager(
            actor_template, critic_template,
            shared_gpu_embed0=shared_gpu_embed0,
            device=actor_device,
            pfsp_p=args.pfsp_p,
            pfsp_floor=args.pfsp_floor,
        )
        if args.fixed_opponent:
            p_opp = Path(args.fixed_opponent)
            league.add_opponent_from_ckpt(p_opp.stem, "fixed", str(p_opp))
        elif args.league_seeds:
            for item in args.league_seeds.split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    o_name, o_path = item.split("=", 1)
                else:
                    o_path = item
                    o_name = Path(o_path).stem
                league.add_opponent_from_ckpt(o_name, "seed", o_path)
        else:
            def _norm_stem(s: str) -> str:
                st = Path(s).stem
                return st[:-5] if st.endswith("_ws16") else st
            anchor_stems = set()
            if args.anchor_ckpts:
                for _it in args.anchor_ckpts.split(","):
                    _it = _it.strip()
                    if not _it:
                        continue
                    _ap = _it.split("=", 1)[1] if "=" in _it else _it
                    anchor_stems.add(_norm_stem(_ap))
            init_stem = _norm_stem(str(args.checkpoint or "")) if args.checkpoint else ""
            if not args.anchor_ckpts and not args.resume_state and not (init_stem and init_stem in anchor_stems):
                league.add_opponent_vars("init_self", "seed", str(args.checkpoint or ""), actor_variables)
            else:
                print(f"[league] Skipping init_self (anchors/resume active: init='{init_stem}', anchors={sorted(anchor_stems)})", flush=True)
        if args.anchor_ckpts:
            for item in args.anchor_ckpts.split(","):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    a_name, a_path = item.split("=", 1)
                else:
                    a_path = item
                    a_name = f"anchor_{Path(a_path).stem}"
                if not Path(a_path).exists():
                    for cand_dir in (args.league_pool_dir, args.ckpt_dir):
                        if not cand_dir:
                            continue
                        for ext in (".actor_lite", ".flax_model", "_ws16.flax_model", ""):
                            cp = Path(cand_dir) / f"{a_path}{ext}"
                            if cp.exists():
                                a_path = str(cp)
                                break
                        if Path(a_path).exists():
                            break
                if Path(a_path).exists():
                    league.add_opponent_from_ckpt(a_name, "anchor", a_path)
                else:
                    print(f"[league WARN] Skipping missing anchor ckpt: {item}", flush=True)
        print(f"[league] Seeded {len(league.opponents)} opponents: {list(league.opponents.keys())}", flush=True)

    if n_learners > 1:
        agent_state = _replicate_compat(agent_state, learner_devices)
        reg_actor_vars = _replicate_compat(reg_actor_vars, learner_devices)
        critic_rstate_carry = _replicate_compat(critic_rstate_carry, learner_devices)

    def _extract_dev_shard(arr, target_dev):
        for sh in getattr(arr, "addressable_shards", ()):
            if sh.device == target_dev:
                d = sh.data
                return d[0] if d.ndim == arr.ndim else d
        return jax.device_put(arr[0], target_dev)

    def get_actor_vars_for_dev_idx(state, d_idx: int):
        t_dev = actor_devices[d_idx]
        if n_learners == 1:
            v = get_actor_variables(state)
            return v if t_dev == learner_device else jax.device_put(v, t_dev)
        src_dev = learner_devices[d_idx % n_learners]
        p_actor = jax.tree.map(lambda x: _extract_dev_shard(x, src_dev), state.params["actor"])
        bs_all = getattr(state, "batch_stats", None)
        out = {"params": p_actor}
        if bs_all is not None and bs_all.get("actor"):
            out["batch_stats"] = jax.tree.map(lambda x: _extract_dev_shard(x, src_dev), bs_all["actor"])
        return out if src_dev == t_dev else jax.device_put(out, t_dev)

    def unreplicate_if_needed(tree):
        return _unreplicate_compat(tree) if n_learners > 1 else tree

    seen_pool_mtimes: dict = {}
    seen_pool_hashes: dict = {}
    snap_dir = ckpt_dir / f"{run_name}_snapshots"

    def sync_external_pool() -> int:
        if league is None or not args.league_pool_dir or args.fixed_opponent:
            return 0
        pool_dir = Path(args.league_pool_dir)
        if not pool_dir.exists():
            return 0
        candidates = {}
        for p in sorted(pool_dir.glob("*.actor_lite")):
            candidates[p.stem] = p
        for p in sorted(pool_dir.glob("*.flax_model")):
            if p.stem not in candidates:
                candidates[p.stem] = p
        def _strip_ws16(name: str) -> str:
            return name[:-5] if name.endswith("_ws16") else name

        anchor_base_stems = {
            _strip_ws16(k[len("anchor_"):])
            for k in league.opponents
            if k.startswith("anchor_")
        }
        changed = 0
        for stem, p in sorted(candidates.items()):
            stem_base = _strip_ws16(stem)
            if (
                stem == run_name
                or stem.startswith(run_name + "_")
                or stem.startswith("smoke_")
                or f"anchor_{stem}" in league.opponents
                or (args.dedup_init_external and stem_base in anchor_base_stems)
            ):
                continue
            if args.pool_focus_prefix and not stem.startswith(args.pool_focus_prefix):
                continue
            try:
                st = p.stat()
                sig = (int(st.st_mtime_ns), int(st.st_size))
                if st.st_size <= 0 or seen_pool_mtimes.get(stem) == sig:
                    continue
                # M1: Content SHA256 dedup — never hot-reload or reset ema_wr when only mtime changed!
                sha = _file_sha256(p)
                seen_pool_mtimes[stem] = sig
                if seen_pool_hashes.get(stem) == sha:
                    continue
                u_num = _extract_update_num(stem)
                res = league.upsert_opponent_from_ckpt(
                    stem, "external", str(p), created_update=max(0, u_num), content_sha256=sha
                )
                seen_pool_hashes[stem] = sha
                if res is None:
                    continue
                changed += 1
                verb = "Added" if res else "Hot-swapped"
                print(f"[league:hot-reload] {verb} external opponent '{stem}' from {p.name} ({st.st_size / 1e6:.1f} MB, sha={sha[:8]})", flush=True)
            except Exception as e:
                print(f"[league:hot-reload] Warning skipping {p.name}: {e}", flush=True)
        if changed > 0 and (args.dedup_init_external or args.pool_focus_prefix) and "init_self" in league.opponents and len(league.opponents) > 1:
            del league.opponents["init_self"]
            print("[league:hot-reload] Dropped placeholder init_self in favor of active external pool targets.", flush=True)
        return changed

    sync_external_pool()
    if league is not None and resumed_resume_count > 0 and league_json_path.exists():
        rest_info = league.load_state(str(league_json_path), snapshot_dirs=[str(snap_dir), str(ckpt_dir)])
        print(
            f"[league:resume] Restored league state from {league_json_path.name}: {rest_info} "
            f"(main_elo={league.main_elo:.1f}, pool_size={len(league.opponents)})",
            flush=True,
        )

    def apply_fn(actor_vars, critic_vars, obs, a_rstate0, c_rstate0, dones, mains, opp_cond=None, train=True, drop_key=None):
        use_drop = bool(train and (args.adapter_drop_rate > 0.0 or args.card_ext_drop_rate > 0.0) and drop_key is not None)
        if use_drop:
            ka, kc = jax.random.split(drop_key)
            rets_a = actor.apply(
                actor_vars, obs, a_rstate0, dones, mains,
                train=train, return_belief=args.m1.use_belief,
                return_obs_value=args.use_obs_value,
                return_raw_value=args.use_raw_value_head,
                rngs={"dropout": ka},
            )
            rets_c = critic.apply(
                critic_vars, obs, c_rstate0, dones,
                train=train, return_raw_value=args.use_raw_value_head,
                return_q_values=args.use_q_head, opp_cond=opp_cond,
                rngs={"dropout": kc},
            )
        else:
            rets_a = actor.apply(
                actor_vars, obs, a_rstate0, dones, mains,
                train=train, return_belief=args.m1.use_belief,
                return_obs_value=args.use_obs_value,
                return_raw_value=args.use_raw_value_head,
            )
            rets_c = critic.apply(
                critic_vars, obs, c_rstate0, dones,
                train=train, return_raw_value=args.use_raw_value_head,
                return_q_values=args.use_q_head, opp_cond=opp_cond,
            )
        obs_val_raw = None
        obs_raw_val_out = None
        q_adv_out = None
        if args.use_raw_value_head:
            (r1, r2), new_logits, bel_out, obs_val_raw, obs_raw_val_out = rets_a
            threat_logits, deck_logits = bel_out if bel_out is not None else (None, None)
            if args.use_q_head:
                c_rstate, critic_raw, critic_raw_val, q_adv_out = rets_c
            else:
                c_rstate, critic_raw, critic_raw_val = rets_c
        else:
            critic_raw_val = None
            if args.use_obs_value:
                (r1, r2), new_logits, bel_out, obs_val_raw = rets_a
                threat_logits, deck_logits = bel_out if bel_out is not None else (None, None)
            elif args.m1.use_belief:
                (r1, r2), new_logits, (threat_logits, deck_logits) = rets_a
            else:
                (r1, r2), new_logits = rets_a
                threat_logits, deck_logits = None, None
            if args.use_q_head:
                c_rstate, critic_raw, q_adv_out = rets_c
            else:
                c_rstate, critic_raw = rets_c
        return (
            c_rstate, (r1, r2), new_logits, critic_raw,
            threat_logits, deck_logits, obs_val_raw, obs_raw_val_out, critic_raw_val, q_adv_out,
        )

    def compute_next_value(critic_vars, next_c_rstate, next_obs, next_main, next_opp_cond=None):
        rets = critic.apply(
            critic_vars, next_obs, next_c_rstate,
            train=False, return_raw_value=args.use_raw_value_head, opp_cond=next_opp_cond,
        )
        critic_raw = rets[1]
        nv = hl_gauss.logits_to_value(critic_raw) if args.use_hl_gauss else critic_raw.squeeze(-1).astype(jnp.float32)
        nv = jnp.where(next_main, jax.lax.stop_gradient(nv), -jax.lax.stop_gradient(nv))
        if args.use_raw_value_head:
            raw_v = rets[2]
            nrv = hl_gauss.logits_to_value(raw_v) if args.use_hl_gauss else raw_v.squeeze(-1).astype(jnp.float32)
            nrv = jnp.where(next_main, jax.lax.stop_gradient(nrv), -jax.lax.stop_gradient(nrv))
        else:
            nrv = None
        return nv, nrv

    def get_advantage_loss(
        params, batch_stats, init_a_rstate, init_c_rstate, obs, dones, next_dones, next_truncs,
        mains, actions, logits, rewards, mask, next_data, info_deck, info_to_play,
        is_sp, opp_meta, crn_deal_mean, is_plr, reg_logits, mb_drop_key, pbrs_coef, ent_coef, vrpo_beta_used,
    ):
        next_obs, next_main, next_is_sp, next_opp_meta = next_data
        num_envs_mb = jax.tree.leaves(next_obs)[0].shape[0]
        num_steps_mb = dones.shape[0] // num_envs_mb

        opp_cond = _build_opp_cond(is_sp, mains, opp_meta) if args.use_critic_opp_cond else None
        next_opp_cond = _build_opp_cond(next_is_sp, next_main, next_opp_meta) if args.use_critic_opp_cond else None

        actor_vars = {"params": params["actor"], "batch_stats": batch_stats.get("actor", {})}
        critic_vars = {"params": params["critic"], "batch_stats": batch_stats.get("critic", {})}
        (
            next_c_rstate, _next_a_rstate, new_logits, critic_raw,
            threat_logits, deck_logits, obs_val_raw, obs_raw_val_out, critic_raw_val, q_adv_out,
        ) = apply_fn(
            actor_vars, critic_vars, obs, init_a_rstate, init_c_rstate, dones, mains,
            opp_cond=opp_cond, train=True, drop_key=mb_drop_key,
        )

        new_values = hl_gauss.logits_to_value(critic_raw) if args.use_hl_gauss else critic_raw.squeeze(-1).astype(jnp.float32)
        next_v, next_raw_v = compute_next_value(critic_vars, next_c_rstate, next_obs, next_main, next_opp_cond)

        potentials = compute_state_potential(obs["global_"], obs.get("cards_")).reshape((num_steps_mb, num_envs_mb))
        next_potential = compute_state_potential(next_obs["global_"], next_obs.get("cards_"))
        dones_t = dones.reshape((num_steps_mb, num_envs_mb))
        next_dones_t = next_dones.reshape((num_steps_mb, num_envs_mb))
        next_truncs_t = next_truncs.reshape((num_steps_mb, num_envs_mb))
        mains_t = mains.reshape((num_steps_mb, num_envs_mb))

        shaped_rewards = compute_pbrs_rewards(
            rewards.reshape((num_steps_mb, num_envs_mb)),
            potentials, next_potential,
            mains_t, next_main, next_dones_t,
            gamma=args.gamma, coef=pbrs_coef, next_truncs=next_truncs_t,
        )

        # R-NaD reward transformation + MMD KL penalty wrt reference policy (B3 supports rnad_hard / mmd_only / hybrid)
        apply_rnad = use_rnad_or_mmd and (args.reg_mode in ("rnad_hard", "hybrid")) and (args.rnad_eta > 0.0)
        apply_mmd = use_rnad_or_mmd and (args.mmd_kl_coef > 0.0)
        if apply_rnad:
            reg_logits_sg = jax.lax.stop_gradient(reg_logits)
            rnad_active_t = (~dones_t) & (is_sp.reshape((num_steps_mb, num_envs_mb)) | mains_t)
            # P1-1 Fix: use frozen behavior policy `logits` (not mutable `new_logits`) so R-NaD reward
            # targets stay invariant across multiple PPO epochs; differentiable MMD-KL remains below.
            shaped_rewards = compute_rnad_rewards(
                shaped_rewards,
                jax.lax.stop_gradient(logits).reshape((num_steps_mb, num_envs_mb, -1)),
                reg_logits_sg.reshape((num_steps_mb, num_envs_mb, -1)),
                actions.reshape((num_steps_mb, num_envs_mb)),
                mains_t, dones_t, eta=args.rnad_eta, clip_reg=args.rnad_clip, active_mask=rnad_active_t,
            )
        if apply_mmd:
            mmd_kl_vec = safe_kl_categorical(new_logits, jax.lax.stop_gradient(reg_logits))
        else:
            mmd_kl_vec = jnp.zeros_like(new_values)

        shaped_rewards = jnp.where(dones_t, 0.0, shaped_rewards).reshape((-1,))

        ratios = importance_sampling_ratios(new_logits, logits, actions)
        reshape_t = lambda x: jnp.reshape(x, (num_steps_mb, num_envs_mb) + x.shape[1:])
        ratios_t, new_v_t, rew_t = jax.tree.map(reshape_t, (ratios, new_values, shaped_rewards))
        target_values, advantages = advantage_fn(
            args, next_v, new_v_t, rew_t, next_dones_t, mains_t, ratios_t, next_truncs=next_truncs_t
        )
        target_values = target_values.reshape((-1,))
        advantages = advantages.reshape((-1,))
        if args.crn_group_size > 1 and args.crn_baseline_coef > 0.0:
            # M2: Unbiased GRPO-GAE blend on completed Self-Play CRN episodes (no V(s_t)-V(s_0) distortion!)
            crn_flat = crn_deal_mean.reshape((-1,))
            has_crn = (jnp.abs(crn_flat) > 1e-7).astype(jnp.float32) * is_sp.reshape((-1,)).astype(jnp.float32)
            grpo_adv = jnp.where(jnp.abs(crn_flat) <= 2e-5, 0.0, crn_flat)
            c_blend = float(np.clip(args.crn_baseline_coef, 0.0, 1.0))
            advantages = jnp.where(has_crn > 0.5, (1.0 - c_blend) * advantages + c_blend * grpo_adv, advantages)

        mask_f = mask.astype(jnp.float32)
        pg_mask = mask_f * jnp.where(is_sp.reshape((-1,)) | mains, 1.0, 0.0)
        n_valids_v = jnp.maximum(jnp.sum(mask_f), 1.0)
        n_valids_pg = jnp.maximum(jnp.sum(pg_mask), 1.0)

        # D-03 VRPO: Privileged Dueling CriticQ head + zero-bias centered control-variate trace A_t^CV.
        # Strictly zero-leak (Critic-only), exact --opp-greedy zero guard, exact global sufficient statistics.
        if args.use_q_head and q_adv_out is not None:
            q_sa_all = jax.lax.stop_gradient(new_values)[:, None] + q_adv_out.astype(jnp.float32)
            a_mask_flat = (obs["actions_"][:, :, 3] == 0).at[:, 0].set(False)
            n_legal_flat = jnp.sum((~a_mask_flat).astype(jnp.float32), axis=-1)
            is_opp_greedy_flat = (
                (~is_sp.reshape((-1,))) & (~mains)
                if args.opp_greedy
                else jnp.zeros_like(mains, dtype=jnp.bool_)
            )
            q_taken = jnp.take_along_axis(
                jnp.where(a_mask_flat, 0.0, q_sa_all),
                actions[:, None].astype(jnp.int32),
                axis=-1,
            )[:, 0]
            q_td_vec = 0.5 * (q_taken - target_values) ** 2
            lg_beh_m = jnp.where(a_mask_flat, -1e9, jax.lax.stop_gradient(logits).astype(jnp.float32))
            mu_beh = jax.nn.softmax(lg_beh_m, axis=-1)
            mu_beh = jnp.where(a_mask_flat, 0.0, mu_beh)
            mu_beh = mu_beh / jnp.maximum(jnp.sum(mu_beh, axis=-1, keepdims=True), 1e-12)
            q_bar_adv = jnp.sum(mu_beh * jnp.where(a_mask_flat, 0.0, q_adv_out.astype(jnp.float32)), axis=-1)
            soft_m = mask_f * (~is_opp_greedy_flat).astype(jnp.float32)
            q_center_loss = jnp.sum(jnp.where(soft_m > 0.5, q_bar_adv ** 2, 0.0)) / jnp.maximum(jnp.sum(soft_m), 1.0)
            q_loss_m = jnp.sum(jnp.where(mask_f > 0.5, q_td_vec, 0.0)) / n_valids_v + 0.05 * q_center_loss

            _, _, c_t = compute_centered_q_control_variate(
                jax.lax.stop_gradient(reshape_t(q_sa_all)),
                jax.lax.stop_gradient(reshape_t(logits)),
                reshape_t(a_mask_flat),
                reshape_t(actions),
                reshape_t(is_opp_greedy_flat),
            )
            c_t = jnp.where(dones_t, jnp.float32(0.0), c_t)
            cv_adv_t = compute_centered_cv_trace(
                c_t, next_dones_t, mains_t, gamma=args.gamma, gae_lambda=args.gae_lambda
            )
            cv_adv = jax.lax.stop_gradient(cv_adv_t.reshape((-1,)))

            vrpo_m = pg_mask * (n_legal_flat > 1.5).astype(jnp.float32)
            x_v = jnp.where(vrpo_m > 0.5, jax.lax.stop_gradient(advantages), 0.0)
            z_v = jnp.where(vrpo_m > 0.5, cv_adv, 0.0)
            qc_m = soft_m * (n_legal_flat > 1.5).astype(jnp.float32)
            c_flat = jax.lax.stop_gradient(c_t.reshape((-1,)))
            td_adv_flat = jax.lax.stop_gradient(target_values - new_values)
            qc_c = jnp.where(qc_m > 0.5, c_flat, 0.0)
            qc_y = jnp.where(qc_m > 0.5, td_adv_flat, 0.0)
            vrpo_suff = jnp.stack([
                jnp.sum(x_v), jnp.sum(z_v), jnp.sum(x_v * x_v), jnp.sum(z_v * z_v), jnp.sum(x_v * z_v), jnp.sum(vrpo_m),
                jnp.sum(qc_c), jnp.sum(qc_y), jnp.sum(qc_c * qc_c), jnp.sum(qc_y * qc_y), jnp.sum(qc_c * qc_y), jnp.sum(qc_m),
                jax.lax.stop_gradient(q_loss_m) * n_valids_v, n_valids_v,
            ])
            if args.vrpo_beta_mode in ("adaptive", "fixed"):
                advantages = advantages + jnp.asarray(vrpo_beta_used, dtype=jnp.float32) * cv_adv
        else:
            q_loss_m = jnp.float32(0.0)
            vrpo_suff = jnp.zeros((14,), dtype=jnp.float32)

        if args.norm_adv:
            advantages = masked_normalize(advantages, pg_mask, eps=1e-8)
        logratio = jnp.log(jnp.maximum(ratios, 1e-12))
        approx_kl = (ratios - 1.0) - logratio

        if args.ppo_clip:
            pg_loss = clipped_surrogate_pg_loss(ratios, advantages, args.clip_coef, args.dual_clip_coef)
        else:
            pg_advs = jnp.clip(ratios, args.rho_clip_min, args.rho_clip_max) * advantages
            pg_loss = policy_gradient_loss(new_logits, actions, pg_advs)

        v_loss = hl_gauss.loss(critic_raw, target_values) if args.use_hl_gauss else mse_loss(target_values, new_values)
        ent_loss = entropy_loss(new_logits)

        pg_loss_m = jnp.sum(jnp.where(pg_mask > 0.5, pg_loss, 0.0)) / n_valids_pg
        ent_loss_m = jnp.sum(jnp.where(pg_mask > 0.5, ent_loss, 0.0)) / n_valids_pg
        approx_kl_m = jnp.sum(jnp.where(pg_mask > 0.5, approx_kl, 0.0)) / n_valids_pg
        mmd_kl_m = jnp.sum(jnp.where(pg_mask > 0.5, mmd_kl_vec, 0.0)) / n_valids_pg
        v_loss_m = jnp.sum(jnp.where(mask_f > 0.5, v_loss, 0.0)) / n_valids_v

        tv_safe = jnp.where(mask_f > 0.5, target_values, 0.0)
        nv_safe = jnp.where(mask_f > 0.5, new_values, 0.0)
        tv_m = jnp.sum(tv_safe) / n_valids_v
        var_y = jnp.sum(jnp.where(mask_f > 0.5, (tv_safe - tv_m) ** 2, 0.0)) / n_valids_v
        var_err = jnp.sum(jnp.where(mask_f > 0.5, (tv_safe - nv_safe) ** 2, 0.0)) / n_valids_v
        explained_var = 1.0 - var_err / jnp.maximum(var_y, 1e-6)

        vf_scale = 0.5 * args.vf_coef if (args.use_raw_value_head and critic_raw_val is not None) else args.vf_coef
        total_loss = (
            pg_loss_m
            - ent_coef * ent_loss_m
            + vf_scale * v_loss_m
            + (args.mmd_kl_coef * mmd_kl_m if apply_mmd else 0.0)
            + (float(args.vrpo_q_loss_coef) * q_loss_m if (args.use_q_head and q_adv_out is not None) else 0.0)
        )
        if args.turn_order_prior_kl_coef > 0.0 and ("dyn_" in obs) and (obs["dyn_"].shape[-1] >= 16):
            # Wave 5 Turn-Order Exploration Barrier Cure: non-vanishing forward KL(Unif(2)||pi_2) on dyn[15]==1 only
            is_tc_pg = (obs["dyn_"][:, 15] == 1).astype(jnp.float32) * pg_mask
            log_p_tc = jax.nn.log_softmax(new_logits[:, :2].astype(jnp.float32), axis=-1)
            tc_kl_vec = -0.5 * (log_p_tc[:, 0] + log_p_tc[:, 1])
            n_tc_pg = jnp.maximum(jnp.sum((is_tc_pg > 0.5).astype(jnp.float32)), 1.0)
            tc_kl_m = jnp.sum(jnp.where(is_tc_pg > 0.5, tc_kl_vec, 0.0)) / n_tc_pg
            total_loss = total_loss + float(args.turn_order_prior_kl_coef) * tc_kl_m

        # Wave 7: Soft logit z-loss + clamped centered excess-logit L2 (single source of truth in utils.py)
        lg_valid = (new_logits.astype(jnp.float32) > -1e8) & (pg_mask[:, None] > 0.5)
        l_reg, logit_abs_max, l_var_m, lse_sq_m = compute_logit_reg(
            new_logits, lg_valid, pg_mask,
            z_coef=args.logit_z_coef, exc_coef=args.logit_excess_coef, exc_margin=args.logit_excess_margin,
        )
        logit_std = jnp.sqrt(jnp.maximum(l_var_m, 0.0))
        if args.logit_z_coef > 0.0 or (args.logit_excess_coef > 0.0 and args.logit_excess_margin > 0.0):
            total_loss = total_loss + l_reg

        if args.m1.use_belief and args.belief_coef > 0.0 and threat_logits is not None:
            y_threat, y_deck = extract_belief_targets(
                obs["cards_"], info_deck, info_to_play, jnp.asarray(staple_ids_np, dtype=jnp.int32),
                handtrap_mask=jnp.asarray(ht_mask_np, dtype=bool),
                num_deck_classes=args.num_deck_classes,
                obs_mask=obs.get("mask_"),
            )
            if args.belief_info_weight:
                # Wave 4B: Public-only informative-step importance weighting (1.0 base + 1.0 early hidden + 2.0 flash/5th summon)
                turn_v = obs["global_"][:, 4].astype(jnp.int32)
                opp_h_n = obs["global_"][:, 16].astype(jnp.int32)
                opp_sz_n = obs["global_"][:, 18].astype(jnp.int32)
                early_hid = ((turn_v <= 4) & ((opp_h_n > 0) | (opp_sz_n > 0))).astype(jnp.float32)
                if ("dyn_" in obs) and (obs["dyn_"].shape[-1] >= 24):
                    fm = obs["dyn_"][:, 22].astype(jnp.int32)
                    fc = obs["dyn_"][:, 23].astype(jnp.int32) & 0x0F
                    my_sum = obs["dyn_"][:, 8].astype(jnp.int32)
                    flash_or_5th = ((fm != 0) | (fc > 0) | (my_sum >= 4)).astype(jnp.float32)
                else:
                    flash_or_5th = jnp.zeros_like(early_hid)
                bel_step_w = 1.0 + 1.0 * early_hid + 2.0 * flash_or_5th
            else:
                bel_step_w = None
            b_loss, _, _, deck_acc = belief_loss_fn(
                threat_logits, deck_logits, y_threat, y_deck, pg_mask,
                exclude_public_fd_st=True, step_weights=bel_step_w,
            )
            total_loss = total_loss + args.belief_coef * b_loss
        else:
            b_loss = jnp.float32(0.0)
            deck_acc = jnp.float32(0.0)

        # Downweight/mask PLR-oversampled high-variance episodes from ObsValueHead so calibration stays unbiased
        ov_mask = pg_mask * (1.0 - is_plr.reshape((-1,)).astype(jnp.float32)) if args.plr_obs_val_mask else pg_mask
        n_valids_ov = jnp.maximum(jnp.sum(ov_mask), 1.0)
        if obs_val_raw is not None and args.obs_val_coef > 0.0:
            ov_vec = hl_gauss.loss(obs_val_raw, target_values) if args.use_hl_gauss else mse_loss(target_values, obs_val_raw.squeeze(-1).astype(jnp.float32))
            ov_loss = jnp.sum(jnp.where(ov_mask > 0.5, ov_vec, 0.0)) / n_valids_ov
            total_loss = total_loss + args.obs_val_coef * ov_loss
        else:
            ov_loss = jnp.float32(0.0)

        if args.use_raw_value_head and critic_raw_val is not None:
            raw_rews_t = jnp.where(dones_t, 0.0, rewards.reshape((num_steps_mb, num_envs_mb)))
            new_rv = hl_gauss.logits_to_value(critic_raw_val) if args.use_hl_gauss else critic_raw_val.squeeze(-1).astype(jnp.float32)
            raw_targets, _ = advantage_fn(
                args, next_raw_v, reshape_t(new_rv), raw_rews_t, next_dones_t, mains_t,
                next_truncs=next_truncs_t, use_upgo=False,
            )
            raw_targets = raw_targets.reshape((-1,))
            raw_v_vec = hl_gauss.loss(critic_raw_val, raw_targets) if args.use_hl_gauss else mse_loss(raw_targets, new_rv)
            raw_v_loss = jnp.sum(jnp.where(mask_f > 0.5, raw_v_vec, 0.0)) / n_valids_v
            total_loss = total_loss + vf_scale * raw_v_loss
            if obs_raw_val_out is not None and args.obs_val_coef > 0.0:
                raw_ov_vec = hl_gauss.loss(obs_raw_val_out, raw_targets) if args.use_hl_gauss else mse_loss(raw_targets, obs_raw_val_out.squeeze(-1).astype(jnp.float32))
                raw_ov_loss = jnp.sum(jnp.where(ov_mask > 0.5, raw_ov_vec, 0.0)) / n_valids_ov
                total_loss = total_loss + args.obs_val_coef * raw_ov_loss
        else:
            raw_v_loss = jnp.float32(0.0)

        # A6: Do NOT zero non-finite total_loss; optax.apply_if_finite handles skipping bad steps safely
        aux = (
            next_c_rstate,
            pg_loss_m, v_loss_m, ent_loss_m,
            jax.lax.stop_gradient(approx_kl_m),
            jax.lax.stop_gradient(b_loss),
            jax.lax.stop_gradient(deck_acc),
            jax.lax.stop_gradient(mmd_kl_m),
            jax.lax.stop_gradient(explained_var),
            jax.lax.stop_gradient(ov_loss),
            jax.lax.stop_gradient(raw_v_loss),
            jax.lax.stop_gradient(logit_abs_max),
            jax.lax.stop_gradient(logit_std),
            jax.lax.stop_gradient(lse_sq_m),
            jax.lax.stop_gradient(vrpo_suff),
        )
        return total_loss, aux

    def _set_opt_lr(opt_state, lr_val, actor_lr_scale=1.0):
        inners = dict(opt_state.inner_states)
        base_lr = jnp.asarray(lr_val, dtype=jnp.float32)
        a_lr = base_lr * jnp.asarray(actor_lr_scale, dtype=jnp.float32)
        c_cap = float(args.critic_lr_max)
        c_lr = jnp.minimum(base_lr, jnp.asarray(c_cap, dtype=jnp.float32)) if c_cap > 0.0 else base_lr
        for k, k_lr in (("actor_train", a_lr), ("critic_train", c_lr)):
            if k in inners:
                inj_st = inners[k].inner_state
                new_inj = inj_st._replace(hyperparams={"lr": k_lr})
                inners[k] = inners[k]._replace(inner_state=new_inj)
        return opt_state._replace(inner_states=inners)

    def _trainable_grad_norm(grad_sub, label_sub, target_lbl: str):
        leaves = [
            g for g, lbl in zip(jax.tree.leaves(grad_sub), jax.tree.leaves(label_sub))
            if lbl == target_lbl
        ]
        return optax.global_norm(leaves) if leaves else jnp.float32(0.0)

    def _perm_minibatch(x, perm, multi_step: bool):
        if perm is not None:
            x = jnp.take(x, perm, axis=1 if multi_step else 0)
        return reshape_minibatch(x, multi_step, args.num_minibatches, num_steps_fixed, key=None)

    num_steps_fixed = int(args.num_steps)
    grad_accum_steps = max(1, int(args.grad_accum_steps))
    if args.num_minibatches % grad_accum_steps != 0:
        raise ValueError(
            f"num_minibatches ({args.num_minibatches}) must be divisible by grad_accum_steps ({grad_accum_steps})"
        )
    num_macro_steps = args.num_minibatches // grad_accum_steps

    def single_device_update(agent_state, critic_rstate0, reg_vars, s_storage, s_init_r, s_next, key, pbrs_coef, ent_coef, cur_lr, do_hard_reg_copy, actor_lr_scale, vrpo_beta_used):
        storage = jax.tree.map(lambda *x: jnp.hstack(x), *s_storage)
        next_data, init_a_rstate = [jax.tree.map(lambda *x: jnp.concatenate(x), *x) for x in [s_next, s_init_r]]
        num_steps = storage.rewards.shape[0]
        agent_state = agent_state.replace(opt_state=_set_opt_lr(agent_state.opt_state, cur_lr, actor_lr_scale))
        loss_grad_fn = jax.value_and_grad(get_advantage_loss, has_aux=True)

        if use_rnad_or_mmd:
            # Bit-exact Opt 3: forward-only reg_vars (train=False, stop_gradient) packs up to 16 envs per scan step
            reg_n_mb = int(args.num_minibatches)
            for _div in (4, 2):
                if (
                    args.num_minibatches >= _div * 2
                    and args.num_minibatches % _div == 0
                    and (num_envs_dev % (args.num_minibatches // _div) == 0)
                    and (num_envs_dev // (args.num_minibatches // _div) <= 16)
                ):
                    reg_n_mb = args.num_minibatches // _div
                    break
            r_init_r = jax.tree.map(
                lambda x: reshape_minibatch(x, False, reg_n_mb, num_steps, key=None),
                init_a_rstate,
            )
            r_obs = jax.tree.map(lambda x: reshape_minibatch(x, True, reg_n_mb, num_steps, key=None), storage.obs)
            r_dones = reshape_minibatch(storage.dones, True, reg_n_mb, num_steps, key=None)
            r_mains = reshape_minibatch(storage.mains, True, reg_n_mb, num_steps, key=None)

            def _calc_reg(_, mb):
                mb_ir, mb_obs, mb_d, mb_m = mb
                _, rl = actor.apply(reg_vars, mb_obs, mb_ir, mb_d, mb_m, train=False, return_belief=False)
                rl = jax.lax.stop_gradient(rl)
                return None, rl.reshape((num_steps, -1, rl.shape[-1]))

            _, reg_mb = jax.lax.scan(_calc_reg, None, (r_init_r, r_obs, r_dones, r_mains))
            reg_logits_full = jax.lax.stop_gradient(
                reg_mb.transpose(1, 0, 2, 3).reshape((num_steps, -1, reg_mb.shape[-1]))
            )
        else:
            reg_logits_full = jnp.zeros_like(storage.logits)

        all_stats = []
        new_critic_rstate_carry = critic_rstate0
        ep0_vrpo_suff = jnp.zeros((14,), dtype=jnp.float32)
        for ep_idx in range(args.update_epochs):
            key, subkey, drop_root = jax.random.split(key, 3)
            mb_drop_keys = jax.random.split(drop_root, args.num_minibatches)
            perm = jax.random.permutation(subkey, num_envs_dev) if args.update_epochs > 1 else None
            b_init_a = jax.tree.map(lambda x: _perm_minibatch(x, perm, False), init_a_rstate)
            b_init_c = jax.tree.map(lambda x: _perm_minibatch(x, perm, False), critic_rstate0)
            b_next = jax.tree.map(lambda x: _perm_minibatch(x, perm, False), next_data)
            b_stor = jax.tree.map(lambda x: _perm_minibatch(x, perm, True), storage)
            b_reg_logits = _perm_minibatch(reg_logits_full, perm, True)
            b_mask = ~b_stor.dones

            scan_inputs = (
                b_init_a, b_init_c, b_stor.obs, b_stor.dones, b_stor.next_dones, b_stor.next_truncs,
                b_stor.mains, b_stor.actions, b_stor.logits, b_stor.rewards,
                b_mask, b_next, b_stor.info_deck, b_stor.info_to_play,
                b_stor.is_sp, b_stor.opp_meta, b_stor.crn_deal_mean, b_stor.is_plr,
                b_reg_logits, mb_drop_keys,
            )
            if grad_accum_steps == 1:
                def update_minibatch(st_loop, minibatch):
                    (loss, aux), grads = loss_grad_fn(
                        st_loop.params, st_loop.batch_stats, *minibatch, pbrs_coef, ent_coef, vrpo_beta_used
                    )
                    if n_learners > 1:
                        grads = jax.lax.pmean(grads, axis_name="local_devices")
                    actor_gn = _trainable_grad_norm(grads["actor"], param_labels["actor"], "actor_train")
                    critic_gn = _trainable_grad_norm(grads["critic"], param_labels["critic"], "critic_train")
                    st_loop = st_loop.apply_gradients(grads=grads)
                    return st_loop, (aux[0], (loss, *aux[1:14], jax.lax.stop_gradient(actor_gn), jax.lax.stop_gradient(critic_gn)), aux[14])

                agent_state, (end_c_mb, ep_s, ep_vrpo) = jax.lax.scan(update_minibatch, agent_state, scan_inputs)
            else:
                macro_inputs = jax.tree.map(
                    lambda x: x.reshape((num_macro_steps, grad_accum_steps) + x.shape[1:]),
                    scan_inputs,
                )

                def update_macro_step(st_loop, macro_batch):
                    zero_grads = jax.tree.map(jnp.zeros_like, st_loop.params)

                    def _micro_step(grad_acc, minibatch):
                        (loss, aux), grads = loss_grad_fn(
                            st_loop.params, st_loop.batch_stats, *minibatch, pbrs_coef, ent_coef, vrpo_beta_used
                        )
                        grad_acc = jax.tree.map(lambda a, b: a + b, grad_acc, grads)
                        return grad_acc, (aux[0], (loss, *aux[1:14]), aux[14])

                    grad_sum, (end_c_micro, micro_s, micro_vrpo) = jax.lax.scan(_micro_step, zero_grads, macro_batch)
                    grads = jax.tree.map(lambda g: g / jnp.float32(grad_accum_steps), grad_sum)
                    if n_learners > 1:
                        grads = jax.lax.pmean(grads, axis_name="local_devices")
                    actor_gn = _trainable_grad_norm(grads["actor"], param_labels["actor"], "actor_train")
                    critic_gn = _trainable_grad_norm(grads["critic"], param_labels["critic"], "critic_train")
                    st_loop = st_loop.apply_gradients(grads=grads)
                    micro_lmax = micro_s[11].max()
                    micro_mean = jax.tree.map(lambda x: x.mean(axis=0), micro_s)
                    macro_s = (
                        *micro_mean[:11],
                        micro_lmax,
                        *micro_mean[12:],
                        jax.lax.stop_gradient(actor_gn),
                        jax.lax.stop_gradient(critic_gn),
                    )
                    return st_loop, (end_c_micro, macro_s, jnp.sum(micro_vrpo, axis=0))

                agent_state, (end_c_macro, ep_s, ep_vrpo) = jax.lax.scan(update_macro_step, agent_state, macro_inputs)
                end_c_mb = jax.tree.map(
                    lambda x: x.reshape((args.num_minibatches,) + x.shape[2:]),
                    end_c_macro,
                )
            all_stats.append(ep_s)
            if ep_idx == 0:
                ep0_vrpo_suff = jnp.sum(ep_vrpo, axis=0)
                flat_end_c = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), end_c_mb)
                if perm is not None:
                    inv_perm = jnp.argsort(perm)
                    new_critic_rstate_carry = jax.tree.map(lambda x: jnp.take(x, inv_perm, axis=0), flat_end_c)
                else:
                    new_critic_rstate_carry = flat_end_c

        lmax_val = jnp.stack([xs[11] for xs in all_stats]).max()
        reduced = jax.tree.map(lambda *xs: jnp.stack(xs).mean(), *all_stats)
        if n_learners > 1:
            reduced = jax.lax.pmean(reduced, axis_name="local_devices")
            lmax_val = jax.lax.pmax(lmax_val, axis_name="local_devices")
            ep0_vrpo_suff = jax.lax.psum(ep0_vrpo_suff, axis_name="local_devices")
        reduced = (*reduced[:11], lmax_val, *reduced[12:])
        # Exact global VRPO sufficient-statistic reduction across full rollout & all learner devices
        vsx, vsz, vsx2, vsz2, vsxz, vsn = ep0_vrpo_suff[0], ep0_vrpo_suff[1], ep0_vrpo_suff[2], ep0_vrpo_suff[3], ep0_vrpo_suff[4], ep0_vrpo_suff[5]
        vsn_d = jnp.maximum(vsn, 1.0)
        vmx, vmz = vsx / vsn_d, vsz / vsn_d
        v_var_x = jnp.maximum(vsx2 / vsn_d - vmx * vmx, 0.0)
        v_var_z = jnp.maximum(vsz2 / vsn_d - vmz * vmz, 0.0)
        v_cov_xz = vsxz / vsn_d - vmx * vmz
        vrpo_beta_star = jnp.clip(jnp.where(vsn >= 2.0, -v_cov_xz / (v_var_z + 1e-8), 0.0), 0.0, 1.0)
        v_var_after = jnp.maximum(v_var_x + 2.0 * vrpo_beta_star * v_cov_xz + (vrpo_beta_star ** 2) * v_var_z, 0.0)
        vrpo_var_red_pct = jnp.where(v_var_x > 1e-8, (1.0 - v_var_after / v_var_x) * 100.0, 0.0)
        qsc, qsy, qsc2, qsy2, qscy, qsn = ep0_vrpo_suff[6], ep0_vrpo_suff[7], ep0_vrpo_suff[8], ep0_vrpo_suff[9], ep0_vrpo_suff[10], ep0_vrpo_suff[11]
        qsn_d = jnp.maximum(qsn, 1.0)
        qmc, qmy = qsc / qsn_d, qsy / qsn_d
        qvc = jnp.maximum(qsc2 / qsn_d - qmc * qmc, 0.0)
        qvy = jnp.maximum(qsy2 / qsn_d - qmy * qmy, 0.0)
        qcov = qscy / qsn_d - qmc * qmy
        vrpo_q_adv_std = jnp.sqrt(qvc)
        vrpo_q_corr = jnp.where((qsn >= 2.0) & (qvc > 1e-12) & (qvy > 1e-12), qcov / jnp.sqrt(qvc * qvy), 0.0)
        vrpo_q_loss_g = ep0_vrpo_suff[12] / jnp.maximum(ep0_vrpo_suff[13], 1.0)
        if use_rnad_or_mmd:
            if args.reg_mode == "rnad_hard":
                new_reg_p = jax.tree.map(
                    lambda rp, ap: jnp.where(do_hard_reg_copy, jax.lax.stop_gradient(jnp.copy(ap)), rp),
                    reg_vars["params"], agent_state.params["actor"],
                )
                reg_vars = {"params": new_reg_p, "batch_stats": reg_vars["batch_stats"]}
            elif float(args.ema_tau) > 0.0:
                new_reg_p = ema_update_actor_params(reg_vars["params"], agent_state.params["actor"], tau=args.ema_tau)
                reg_vars = {"params": new_reg_p, "batch_stats": reg_vars["batch_stats"]}
        nf_cnt = sum(
            agent_state.opt_state.inner_states[k].inner_state.inner_state.notfinite_count.astype(jnp.float32)
            for k in ("actor_train", "critic_train")
            if k in agent_state.opt_state.inner_states
        )
        return agent_state, new_critic_rstate_carry, reg_vars, (*reduced, nf_cnt, vrpo_q_loss_g, vrpo_q_adv_std, vrpo_q_corr, vrpo_beta_star, vrpo_var_red_pct), key

    if n_learners > 1:
        learner_update_fn = jax.pmap(
            single_device_update,
            axis_name="local_devices",
            devices=learner_devices,
            in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None, None, None, None),
        )
    else:
        learner_update_fn = jax.jit(single_device_update)

    # Wave 4B: Online / Re-analyze Search-Assisted RL (policy-only KL(pi_search || pi_theta) aux step,
    # using a dedicated optax.multi_transform so ObsValueHead / ObsRawValueHead / BeliefHead / Critic
    # AND their PPO Adam momenta remain 100% BIT-UNTOUCHED!)
    search_aux_fn = None
    search_opt_state = None
    search_buf_data = None
    search_seen_shards: dict = {}
    search_shard_chunks: dict = {}
    search_aux_last_kl = 0.0
    search_aux_last_agree = 0.0
    search_aux_ema_agree = 0.0
    last_mmd_kl = 0.0
    rng_search = np.random.default_rng(args.seed + 777 + resumed_resume_count * 313)

    def _build_search_param_labels(tree):
        def _walk(node, path):
            if isinstance(node, dict):
                return {k: _walk(v, path + (str(k),)) for k, v in node.items()}
            if len(path) == 0 or path[0] != "actor":
                return "frozen"
            if any(b in path for b in ("BeliefHead_0", "TurnOrderHead_mlp", "TurnOrderHead_out")):
                return "frozen"
            if float(args.search_aux_val_coef) <= 0.0 and any(b in path for b in ("ObsValueHead", "ObsRawValueHead")):
                return "frozen"
            if bool(args.freeze_id) and "CardLookup" in path and "Embed_0" in path:
                return "frozen"
            return "policy"
        return _walk(tree, ())

    if args.search_aux_dir and args.search_aux_coef > 0.0:
        s_temp = float(max(0.1, args.search_aux_temp))
        s_dw = float(max(1.0, args.search_aux_disagree_weight))
        s_umc = float(max(1.0, args.search_aux_under_mc_weight))
        s_ls = float(np.clip(args.search_aux_label_smooth, 0.0, 0.25))
        s_vc = float(max(0.0, args.search_aux_val_coef)) if args.use_obs_value else 0.0
        s_strat_rw = bool(args.search_aux_stratified_reweight)
        s_margin_w = bool(args.search_aux_margin_weight)
        s_dis_only = bool(args.search_aux_disagree_only)
        s_dq_floor = float(args.search_aux_dq_floor)
        s_dq_scale = float(max(0.01, args.search_aux_dq_scale))
        s_dq_cap = float(max(0.2, args.search_aux_dq_cap))
        s_unified = bool(args.search_aux_unified_opt)
        s_norm_cap = float(max(0.0, args.search_aux_norm_cap))
        s_max_lam = float(max(0.0, args.search_aux_max_lambda))
        s_use_raw_v = bool(args.use_raw_value_head)
        search_param_labels = _build_search_param_labels(init_params)
        search_ov_mask = _is_actor_ov_leaf(init_params)

        def _mk_search_tx(lr):
            # P0-2 Fix: Adam is scale-invariant on disjoint stop-grad ObsValue/ObsRawValue leaves;
            # apply post-Adam optax.scale(s_vc) so search_aux_val_coef truly scales value-head step size.
            chain_ops = [
                optax.clip_by_global_norm(args.max_grad_norm),
                optax.adam(learning_rate=lr, eps=1e-5),
            ]
            if s_vc > 0.0 and s_vc != 1.0:
                chain_ops.append(optax.masked(optax.scale(s_vc), _is_actor_ov_leaf))
            return optax.apply_if_finite(optax.chain(*chain_ops), max_consecutive_errors=20)

        if s_unified:
            search_tx = None
            search_opt_state = jax.device_put(jnp.zeros((), dtype=jnp.float32), learner_device)
            if n_learners > 1:
                search_opt_state = _replicate_compat(search_opt_state, learner_devices)
            print(f"[search-aux] Unified single-Actor-Adam enabled (norm_cap={s_norm_cap}, max_lambda={s_max_lam}; 0 separate opt_state HBM).", flush=True)
        else:
            search_policy_tx = optax.inject_hyperparams(_mk_search_tx)(lr=float(args.learning_rate) * float(args.search_aux_coef))
            search_tx = optax.multi_transform({"policy": search_policy_tx, "frozen": optax.set_to_zero()}, search_param_labels)
            search_opt_state = jax.device_put(search_tx.init(init_params), learner_device)
            if n_learners > 1:
                search_opt_state = _replicate_compat(search_opt_state, learner_devices)

        def _search_aux_step(agent_state, s_opt_st, s_obs, s_rstate, s_pi, s_val, s_dq, s_lr, ppo_actor_gn):
            def _s_loss(params):
                a_vars = {"params": params["actor"], "batch_stats": agent_state.batch_stats.get("actor", {})}
                bsz = s_obs["global_"].shape[0]
                done_z = jnp.zeros((bsz,), dtype=jnp.bool_)
                main_o = jnp.ones((bsz,), dtype=jnp.bool_)
                r_in = (s_rstate.astype(jnp.bfloat16 if args.bfloat16 else jnp.float32),
                        s_rstate.astype(jnp.bfloat16 if args.bfloat16 else jnp.float32))
                # P0-1 Fix: YGOSearchSession (oppo_info=False) already strips hidden opponent cards in C++
                # and emits an all-zero mask_. Passing all-zero mask_ into info_mask=True actor zeroes all 128 cards!
                has_m = jnp.any(s_obs["mask_"] != 0, axis=(1, 2), keepdims=True)
                s_obs_eff = {**s_obs, "mask_": jnp.where(has_m, s_obs["mask_"], jnp.ones_like(s_obs["mask_"]))}
                s_ov_raw = None
                s_orv_raw = None
                if s_vc > 0.0:
                    if s_use_raw_v:
                        _, logits, _, s_ov_raw, s_orv_raw = actor.apply(
                            a_vars, s_obs_eff, r_in, done_z, main_o,
                            train=False, return_belief=False, return_obs_value=True, return_raw_value=True,
                        )
                    else:
                        _, logits, _, s_ov_raw = actor.apply(
                            a_vars, s_obs_eff, r_in, done_z, main_o,
                            train=False, return_belief=False, return_obs_value=True, return_raw_value=False,
                        )
                else:
                    _, logits = actor.apply(
                        a_vars, s_obs_eff, r_in, done_z, main_o,
                        train=False, return_belief=False, return_obs_value=False, return_raw_value=False,
                    )
                a_mask = (s_obs["actions_"][:, :, 3] == 0).at[:, 0].set(False)
                valid = (~a_mask).astype(jnp.float32)
                p_raw = jnp.where(a_mask, 0.0, jnp.maximum(s_pi.astype(jnp.float32), 0.0))
                p_pow = jnp.where(p_raw > 1e-8, jnp.power(jnp.maximum(p_raw, 1e-8), 1.0 / s_temp), 0.0)
                p_sum = jnp.maximum(jnp.sum(p_pow, axis=-1, keepdims=True), 1e-8)
                p_tgt = p_pow / p_sum
                if s_ls > 0.0:
                    n_v_row = jnp.maximum(jnp.sum(valid, axis=-1, keepdims=True), 1.0)
                    p_tgt = (1.0 - s_ls) * p_tgt + s_ls * (valid / n_v_row)
                log_p_theta = jax.nn.log_softmax(jnp.where(a_mask, -1e9, logits.astype(jnp.float32)), axis=-1)
                log_p_tgt = jnp.where(p_tgt > 1e-8, jnp.log(jnp.maximum(p_tgt, 1e-8)), 0.0)
                kl_vec = jnp.sum(jnp.where(p_tgt > 1e-8, p_tgt * (log_p_tgt - log_p_theta), 0.0), axis=-1)
                msg_id_s = s_obs["actions_"][:, 0, 3].astype(jnp.int32)
                turn_s = s_obs["global_"][:, 4].astype(jnp.int32)
                phase_s = s_obs["global_"][:, 5].astype(jnp.int32)
                # P0-1 Fix: ygopro.h feat(6)=is_first, feat(7)=is_my_turn!
                is_my_t_s = (s_obs["global_"][:, 7].astype(jnp.int32) == 1)
                opp_b_s = s_obs["global_"][:, 17].astype(jnp.int32) + s_obs["global_"][:, 18].astype(jnp.int32)
                cl_s = s_obs["dyn_"][:, 0].astype(jnp.int32) if "dyn_" in s_obs else jnp.zeros_like(msg_id_s)
                tgt_top = jnp.argmax(p_tgt, axis=-1)
                tgt_verb = jnp.take_along_axis(s_obs["actions_"][:, :, 4].astype(jnp.int32), tgt_top[:, None], axis=1)[:, 0]
                is_strat_s = (msg_id_s != 11) & (msg_id_s != 5)
                is_bat_s = (msg_id_s == 8) | ((phase_s >= 3) & (phase_s <= 7))
                is_triv_c = (msg_id_s == 2) & (cl_s == 0) & (opp_b_s == 0) & (tgt_verb == 9) & (~is_bat_s)
                bal_s = jnp.where(is_bat_s, 2.5, jnp.where(is_triv_c, 0.25, 1.0))
                is_under_mc = (
                    (jnp.bitwise_and(s_obs["dyn_"][:, 30].astype(jnp.int32), 0x0A) != 0)
                    if "dyn_" in s_obs else jnp.zeros((bsz,), dtype=jnp.bool_)
                )
                if s_strat_rw:
                    # Rebalance winner/snowball skew (T2p_MyTurn_NoMC ~55% -> 0.5x; scarce T1_OppTurn_HT ~2.6% -> 3.0x; T2p_OppTurn -> 1.8x)
                    is_t2p_my_nomc = (turn_s >= 2) & is_my_t_s & (~is_under_mc) & (~is_bat_s)
                    is_t1_opp = (turn_s <= 1) & (~is_my_t_s)
                    is_t2p_opp = (turn_s >= 2) & (~is_my_t_s) & (~is_triv_c)
                    bal_s = jnp.where(is_t1_opp, bal_s * 3.0, jnp.where(is_t2p_opp, bal_s * 1.8, jnp.where(is_t2p_my_nomc, bal_s * 0.5, bal_s)))
                if s_umc > 1.0 and "dyn_" in s_obs:
                    bal_s = jnp.where(is_under_mc, bal_s * s_umc, bal_s)
                valid_row = (jnp.sum(p_raw, axis=-1) > 0.5) & (jnp.sum(valid, axis=-1) > 1.5) & is_strat_s
                agree = (tgt_top == jnp.argmax(jnp.where(a_mask, -1e9, logits), axis=-1))
                if s_margin_w:
                    top2_p = jax.lax.top_k(p_tgt, 2)[0]
                    m_w = 0.25 + 0.75 * jnp.clip(top2_p[:, 0] - top2_p[:, 1], 0.0, 1.0)
                else:
                    m_w = 1.0
                if s_dq_floor >= 0.0:
                    dq_f = s_dq.astype(jnp.float32)
                    dq_w = jnp.where(dq_f >= 0.0, jnp.clip((dq_f - s_dq_floor) / s_dq_scale, 0.0, s_dq_cap), 1.0)
                else:
                    dq_w = jnp.ones((bsz,), dtype=jnp.float32)
                if s_dis_only:
                    w_row = jnp.where(valid_row & (~agree), dq_w * bal_s * m_w, 0.0)
                    w_den = jnp.maximum(jnp.sum(valid_row.astype(jnp.float32) * bal_s), 1.0)
                else:
                    w_row = jnp.where(valid_row, jnp.where(agree, 1.0, s_dw * dq_w) * bal_s * m_w, 0.0)
                    w_den = jnp.maximum(jnp.sum(w_row), 1.0)
                kl_mean = jnp.sum(w_row * kl_vec) / w_den
                agree_rate = jnp.sum(jnp.where(valid_row, agree.astype(jnp.float32), 0.0)) / jnp.maximum(jnp.sum(valid_row.astype(jnp.float32)), 1.0)
                s_obj = kl_mean
                if s_vc > 0.0 and (s_ov_raw is not None or s_orv_raw is not None):
                    v_tgt = s_val.astype(jnp.float32)
                    v_ok = jnp.isfinite(v_tgt) & valid_row
                    v_safe = jnp.where(v_ok, jnp.clip(v_tgt, -1.15, 1.15), 0.0)
                    v_w = jnp.where(v_ok, bal_s, 0.0)
                    v_den = jnp.maximum(jnp.sum(v_w), 1.0)
                    s_val_loss = jnp.float32(0.0)
                    n_vh = 0
                    if s_ov_raw is not None:
                        ov_v = hl_gauss.loss(s_ov_raw, v_safe) if args.use_hl_gauss else mse_loss(v_safe, s_ov_raw.squeeze(-1).astype(jnp.float32))
                        s_val_loss = s_val_loss + jnp.sum(jnp.where(v_ok, v_w * ov_v, 0.0)) / v_den
                        n_vh += 1
                    if s_orv_raw is not None:
                        orv_v = hl_gauss.loss(s_orv_raw, v_safe) if args.use_hl_gauss else mse_loss(v_safe, s_orv_raw.squeeze(-1).astype(jnp.float32))
                        s_val_loss = s_val_loss + jnp.sum(jnp.where(v_ok, v_w * orv_v, 0.0)) / v_den
                        n_vh += 1
                    if n_vh > 0:
                        s_obj = s_obj + s_vc * (s_val_loss / float(n_vh))
                if args.logit_z_coef > 0.0 or (args.logit_excess_coef > 0.0 and args.logit_excess_margin > 0.0):
                    slg_v = (~a_mask) & (logits.astype(jnp.float32) > -1e8) & valid_row[:, None]
                    s_lreg, _, _, _ = compute_logit_reg(
                        logits, slg_v, valid_row,
                        z_coef=args.logit_z_coef, exc_coef=args.logit_excess_coef, exc_margin=args.logit_excess_margin,
                    )
                    s_obj = s_obj + s_lreg
                return s_obj, (jax.lax.stop_gradient(kl_mean), jax.lax.stop_gradient(agree_rate))

            (_, (kl_m, agr_m)), grads = jax.value_and_grad(_s_loss, has_aux=True)(agent_state.params)
            if n_learners > 1:
                grads = jax.lax.pmean(grads, axis_name="local_devices")
                kl_m = jax.lax.pmean(kl_m, axis_name="local_devices")
                agr_m = jax.lax.pmean(agr_m, axis_name="local_devices")
            if s_unified:
                # P0-5 Fix: Unified single Actor Adam with adaptive gradient-norm cap; critic_train stays bit-untouched!
                grads_pol = jax.tree.map(
                    lambda g, lbl: g if lbl == "policy" else jnp.zeros_like(g),
                    grads, search_param_labels,
                )
                s_gn = optax.global_norm(grads_pol)
                lam_s = jnp.minimum(
                    jnp.float32(s_max_lam),
                    jnp.float32(s_norm_cap) * jnp.maximum(jnp.asarray(ppo_actor_gn, dtype=jnp.float32), 1e-4) / (s_gn + 1e-8),
                )
                grads_scaled = jax.tree.map(lambda g: g * lam_s, grads_pol)
                cur_inners = dict(agent_state.opt_state.inner_states)
                if "actor_train" in cur_inners:
                    inj_a = cur_inners["actor_train"].inner_state
                    cur_inners["actor_train"] = cur_inners["actor_train"]._replace(
                        inner_state=inj_a._replace(hyperparams={"lr": jnp.asarray(s_lr, dtype=jnp.float32)})
                    )
                opt_st_in = agent_state.opt_state._replace(inner_states=cur_inners)
                updates, new_opt_st = agent_state.tx.update(grads_scaled, opt_st_in, agent_state.params)
                if s_vc > 0.0 and s_vc != 1.0:
                    updates = jax.tree.map(lambda u, is_ov: u * s_vc if is_ov else u, updates, search_ov_mask)
                updates = jax.tree.map(
                    lambda u, lbl: u if lbl == "policy" else jnp.zeros_like(u),
                    updates, search_param_labels,
                )
                new_p = optax.apply_updates(agent_state.params, updates)
                # Preserve critic_train Adam moments & params 100% bit-exact untouched
                new_inners = dict(new_opt_st.inner_states)
                if "critic_train" in agent_state.opt_state.inner_states:
                    new_inners["critic_train"] = agent_state.opt_state.inner_states["critic_train"]
                new_opt_st = new_opt_st._replace(inner_states=new_inners)
                new_p = {**new_p, "critic": agent_state.params["critic"]}
                return agent_state.replace(params=new_p, opt_state=new_opt_st), s_opt_st, kl_m, agr_m
            inners = dict(s_opt_st.inner_states)
            if "policy" in inners:
                inj = inners["policy"].inner_state
                inners["policy"] = inners["policy"]._replace(inner_state=inj._replace(hyperparams={"lr": jnp.asarray(s_lr, dtype=jnp.float32)}))
            s_opt_st = s_opt_st._replace(inner_states=inners)
            updates, s_opt_st = search_tx.update(grads, s_opt_st, agent_state.params)
            new_p = optax.apply_updates(agent_state.params, updates)
            return agent_state.replace(params=new_p), s_opt_st, kl_m, agr_m

        if n_learners > 1:
            search_aux_fn = jax.pmap(_search_aux_step, axis_name="local_devices", devices=learner_devices, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None))
        else:
            search_aux_fn = jax.jit(_search_aux_step)

    def sync_search_shards():
        nonlocal search_buf_data
        if not (args.search_aux_dir and args.search_aux_coef > 0.0):
            return 0
        sdir = Path(args.search_aux_dir)
        if not sdir.exists():
            return 0
        changed = False
        pfx = str(args.search_aux_prefix or "").strip()
        pfxs = [x.strip() for x in pfx.split(",") if x.strip()]
        live_files = sorted(
            (p for p in sdir.glob("*.npz") if ".tmp" not in p.name and (not pfxs or any(p.name.startswith(x) for x in pfxs))),
            key=lambda x: x.stat().st_mtime,
        )
        live_names = {p.name for p in live_files}
        for stale in list(search_shard_chunks.keys()):
            if stale not in live_names:
                search_shard_chunks.pop(stale, None)
                search_seen_shards.pop(stale, None)
                changed = True
        for p in live_files:
            try:
                st = p.stat()
                sig = (st.st_size, int(getattr(st, "st_mtime_ns", int(st.st_mtime))))
                if search_seen_shards.get(p.name) == sig:
                    continue
                with np.load(str(p), allow_pickle=False) as z:
                    pi_key = str(args.search_aux_target_key or "pi_search")
                    if pi_key not in z:
                        pi_key = "pi_search"
                    if pi_key not in z or "cards_" not in z:
                        if p.name in search_shard_chunks:
                            search_shard_chunks.pop(p.name, None)
                            changed = True
                        search_seen_shards[p.name] = sig
                        continue
                    is_s = z["is_search"].astype(bool) if "is_search" in z else np.ones((len(z[pi_key]),), dtype=bool)
                    msg_ids_sh = z["actions_"][:, 0, 3].astype(np.int32)
                    is_strat_sh = (msg_ids_sh != 11) & (msg_ids_sh != 5)
                    idx = np.nonzero(is_s & is_strat_sh & (np.sum(z[pi_key].astype(np.float32), axis=-1) > 0.5))[0]
                    if len(idx) == 0:
                        if p.name in search_shard_chunks:
                            search_shard_chunks.pop(p.name, None)
                            changed = True
                        search_seen_shards[p.name] = sig
                        continue
                    ha = z["h_actions_"][idx].astype(np.uint8)
                    if ha.shape[1] < args.n_history_actions:
                        pad_w = args.n_history_actions - ha.shape[1]
                        ha = np.pad(ha, ((0, 0), (0, pad_w), (0, 0)), mode="constant")
                    elif ha.shape[1] > args.n_history_actions:
                        ha = ha[:, : args.n_history_actions, :]
                    cards_a = z["cards_"][idx].astype(np.uint8)
                    if "card_ext_" in z:
                        ce_a = z["card_ext_"][idx].astype(np.uint8)
                        if ce_a.shape[-1] < 16:
                            ce_a = np.pad(ce_a, ((0, 0), (0, 0), (0, 16 - ce_a.shape[-1])), mode="constant")
                    else:
                        ce_a = np.zeros((len(idx), cards_a.shape[1], 16), dtype=np.uint8)
                    mask_a = z["mask_"][idx].astype(np.uint8)
                    act_a = z["actions_"][idx].astype(np.uint8)
                    pi_a = z[pi_key][idx].astype(np.float32)
                    if ce_a.shape[1] != cards_a.shape[1] or mask_a.shape[1] != cards_a.shape[1]:
                        raise ValueError(f"card axis mismatch: cards={cards_a.shape} ext={ce_a.shape} mask={mask_a.shape}")
                    if act_a.shape[1] != pi_a.shape[1]:
                        raise ValueError(f"action axis mismatch: actions={act_a.shape} pi={pi_a.shape}")
                    target_nc = int(args.max_cards) * 2
                    target_mo = int(args.max_options)
                    if cards_a.shape[1] > target_nc or act_a.shape[1] > target_mo:
                        print(
                            f"[search-aux] Warning skipping shard {p.name}: shard dims "
                            f"(nc={cards_a.shape[1]}, mo={act_a.shape[1]}) exceed runtime "
                            f"(target_nc={target_nc}, target_mo={target_mo}); refusing to truncate probability mass",
                            flush=True,
                        )
                        if p.name in search_shard_chunks:
                            search_shard_chunks.pop(p.name, None)
                            changed = True
                        search_seen_shards[p.name] = sig
                        continue
                    if cards_a.shape[1] < target_nc:
                        pad_c = target_nc - cards_a.shape[1]
                        cards_a = np.pad(cards_a, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
                        ce_a = np.pad(ce_a, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
                        mask_a = np.pad(mask_a, ((0, 0), (0, pad_c), (0, 0)), mode="constant")
                    if act_a.shape[1] < target_mo:
                        pad_m = target_mo - act_a.shape[1]
                        act_a = np.pad(act_a, ((0, 0), (0, pad_m), (0, 0)), mode="constant")
                        pi_a = np.pad(pi_a, ((0, 0), (0, pad_m)), mode="constant")
                    dyn_a = z["dyn_"][idx].astype(np.uint8) if "dyn_" in z else np.zeros((len(idx), 48), dtype=np.uint8)
                    if dyn_a.shape[-1] < 48:
                        dyn_a = np.pad(dyn_a, ((0, 0), (0, 48 - dyn_a.shape[-1])), mode="constant")
                    target_rc = int(args.m1.rnn_channels)
                    if (
                        bool(args.search_aux_zero_rstate)
                        or ("rstate" not in z)
                        or (z["rstate"].ndim != 2)
                        or (int(z["rstate"].shape[-1]) != target_rc)
                    ):
                        rs_a = np.zeros((len(idx), target_rc), dtype=np.float32)
                    else:
                        rs_a = z["rstate"][idx].astype(np.float32)
                    if "v_search" in z and p.name.startswith(("treev2_unbiased_", "treev3hyb_unbiased_")):
                        v_s_arr = z["v_search"][idx].astype(np.float32)
                        zb = float(np.clip(args.search_aux_val_z_blend, 0.0, 1.0))
                        if zb > 0.0 and "z_outcome" in z:
                            z_o_arr = z["z_outcome"][idx].astype(np.float32)
                            ok_z = np.isfinite(z_o_arr) & (np.abs(z_o_arr) > 1e-6)
                            v_s_arr = np.where(ok_z & np.isfinite(v_s_arr), (1.0 - zb) * v_s_arr + zb * z_o_arr, v_s_arr)
                    else:
                        v_s_arr = np.full((len(idx),), np.nan, dtype=np.float32)
                    if "q_best" in z and "q_second" in z:
                        dq_a = np.maximum(z["q_best"][idx].astype(np.float32) - z["q_second"][idx].astype(np.float32), 0.0)
                        dq_a = np.where(np.isfinite(dq_a), dq_a, 0.0).astype(np.float32)
                    else:
                        dq_a = np.full((len(idx),), -1.0, dtype=np.float32)
                    chunk = {
                        "cards_": cards_a,
                        "card_ext_": ce_a,
                        "global_": z["global_"][idx].astype(np.uint8),
                        "dyn_": dyn_a,
                        "actions_": act_a,
                        "h_actions_": ha,
                        "mask_": mask_a,
                        "rstate": rs_a,
                        "pi_search": pi_a,
                        "v_search": v_s_arr,
                        "dq": dq_a,
                    }
                # Overwrite by filename (prevents 10-16x duplicate inflation when an active .npz grows in place!)
                search_shard_chunks[p.name] = chunk
                search_seen_shards[p.name] = sig
                changed = True
            except Exception as e:
                print(f"[search-aux] Warning skipping shard {p.name}: {e}", flush=True)
        if not changed:
            return 0
        ordered_chunks = [search_shard_chunks[p.name] for p in live_files if p.name in search_shard_chunks]
        if not ordered_chunks:
            search_buf_data = None
            return 0
        merged = {k: np.concatenate([c[k] for c in ordered_chunks], axis=0) for k in ordered_chunks[0].keys()}
        max_n = int(max(1024, args.search_aux_max_buffer))
        if len(merged["pi_search"]) > max_n:
            merged = {k: v[-max_n:] for k, v in merged.items()}
        search_buf_data = merged
        print(f"[search-aux] Loaded {len(ordered_chunks)} unique shard(s) -> rolling buffer N={len(search_buf_data['pi_search'])} search states", flush=True)
        return len(search_buf_data["pi_search"])

    sync_search_shards()

    params_queues, rollout_queues, opp_queues, queue_devices = [], [], [], []
    result_queue = queue.Queue()
    metrics_dict = {}
    stop_event = threading.Event()
    rollout_threads = []
    rng_pfsp = np.random.default_rng(args.seed + 99 + resumed_resume_count * 10007)
    plr_state_ref = {"seeds": list(resumed_plr_seeds)}
    if resumed_plr_seeds and args.plr_prob > 0.0:
        import ygoenv.ygopro as _yg
        _yg.set_plr_seeds(resumed_plr_seeds, float(args.plr_prob))

    for d_idx, a_dev in enumerate(actor_devices):
        actor_vars_dev = get_actor_vars_for_dev_idx(agent_state, d_idx)
        for t_id in range(args.num_actor_threads):
            actor_thread_id = d_idx * args.num_actor_threads + t_id
            params_queues.append(queue.Queue(maxsize=1))
            rollout_queues.append(queue.Queue(maxsize=1))
            opp_queues.append(queue.Queue(maxsize=2))
            queue_devices.append(a_dev)
            if league is not None:
                opp0 = league.sample_opponent(rng_pfsp)
                opp_queues[-1].put((
                    opp0.name,
                    ("__cpu_lazy__", opp0.actor_vars_cpu, per_device_embed0[a_dev]),
                    league.get_opp_cond_features(opp0.name),
                ))
            else:
                opp_queues[-1].put(("self", actor_vars_dev, np.zeros((5,), dtype=np.float32)))

            th = threading.Thread(
                target=_run_rollout_safe,
                args=(
                    jax.device_put(actor_keys[actor_thread_id], a_dev),
                    args, rollout_queues[-1], params_queues[-1], opp_queues[-1], result_queue,
                    a_dev, actor_thread_id, metrics_dict, stop_event, plr_state_ref,
                ),
                daemon=False,
            )
            th.start()
            rollout_threads.append(th)
            params_queues[-1].put(actor_vars_dev)

    def save_meta():
        m1_dict = asdict(args.m1)
        m1_dict["num_deck_classes"] = int(args.num_deck_classes)
        m1_dict["num_threat_classes"] = int(args.num_threat_classes)
        m1_dict["use_dyn_feats"] = bool(args.use_dyn_feats)
        m1_dict["use_phase_b_dyn"] = bool(args.use_phase_b_dyn)
        m1_dict["use_phase_c_obs"] = bool(args.use_phase_c_obs)
        m1_dict["card_ext_drop_rate"] = float(args.card_ext_drop_rate)
        m1_dict["use_action_field_xattn"] = bool(args.use_action_field_xattn)
        m1_dict["use_obs_value"] = bool(args.use_obs_value)
        m1_dict["use_raw_value_head"] = bool(args.use_raw_value_head)
        m1_dict["use_critic_opp_cond"] = bool(args.use_critic_opp_cond)
        m1_dict["use_history_actor_emb"] = bool(args.use_history_actor_emb)
        m1_dict["history_actor_classes"] = int(args.history_actor_classes)
        m1_dict["use_action_local_rel"] = bool(args.use_action_local_rel)
        m1_dict["use_state_skip_residual"] = bool(args.use_state_skip_residual)
        m1_dict["use_belief_policy_feedback"] = bool(args.use_belief_policy_feedback)
        m1_dict["adapter_drop_rate"] = float(args.adapter_drop_rate)
        m1_dict["card_tokens_128"] = bool(args.card_tokens_128)
        m1_dict["stop_grad_obs_value"] = bool(args.stop_grad_obs_value)
        m1_dict["use_turn_order_head"] = bool(args.use_turn_order_head)
        m1_dict["use_q_head"] = bool(args.use_q_head)
        if args.critic_num_layers > 0:
            m1_dict["critic_num_layers"] = int(args.critic_num_layers)
        if args.critic_rnn_type:
            m1_dict["critic_rnn_type"] = str(args.critic_rnn_type)
        meta = {
            "exp_name": args.exp_name,
            "run_name": run_name,
            "wave_tag": args.wave_tag,
            "m1": m1_dict,
            "n_history_actions": int(args.n_history_actions),
            "max_options": int(args.max_options),
            "max_cards": int(args.max_cards),
            "num_deck_classes": int(args.num_deck_classes),
            "num_threat_classes": int(args.num_threat_classes),
            "deck_names": list(args.deck_names or []),
            "prior_file": args.prior_file,
            "use_dyn_feats": bool(args.use_dyn_feats),
            "use_phase_b_dyn": bool(args.use_phase_b_dyn),
            "use_phase_c_obs": bool(args.use_phase_c_obs),
            "card_ext_drop_rate": float(args.card_ext_drop_rate),
            "use_action_field_xattn": bool(args.use_action_field_xattn),
            "toggle_domain_rand": bool(args.toggle_domain_rand),
            "enable_toggle_control": bool(args.enable_toggle_control),
            "use_obs_value": bool(args.use_obs_value),
            "use_raw_value_head": bool(args.use_raw_value_head),
            "use_critic_opp_cond": bool(args.use_critic_opp_cond),
            "use_history_actor_emb": bool(args.use_history_actor_emb),
            "history_actor_classes": int(args.history_actor_classes),
            "use_action_local_rel": bool(args.use_action_local_rel),
            "use_state_skip_residual": bool(args.use_state_skip_residual),
            "use_belief_policy_feedback": bool(args.use_belief_policy_feedback),
            "adapter_drop_rate": float(args.adapter_drop_rate),
            "belief_info_weight": bool(args.belief_info_weight),
            "search_aux_coef": float(args.search_aux_coef),
            "card_tokens_128": bool(args.card_tokens_128),
            "stop_grad_obs_value": bool(args.stop_grad_obs_value),
            "use_turn_order_head": bool(args.use_turn_order_head),
            "use_q_head": bool(args.use_q_head),
            "vrpo_beta_mode": str(args.vrpo_beta_mode),
            "deck_order_critic": bool(args.deck_order_critic),
            "choose_turn_order": bool(args.choose_turn_order),
            "public_event_history": bool(args.public_event_history),
            "threat_bank": args.threat_bank,
            "num_embeddings": list(args.num_embeddings) if args.num_embeddings else None,
            "train_args": {
                "seed": int(args.seed),
                "total_timesteps": int(args.total_timesteps),
                "learning_rate": float(args.learning_rate),
                "lr_schedule": str(args.lr_schedule),
                "lr_min_ratio": float(args.lr_min_ratio),
                "lr_max": float(args.lr_max),
                "target_kl": float(args.target_kl),
                "local_num_envs": int(args.local_num_envs),
                "num_actor_threads": int(args.num_actor_threads),
                "num_steps": int(args.num_steps),
                "batch_size": int(args.batch_size),
                "minibatch_size": int(args.minibatch_size),
                "num_minibatches": int(args.num_minibatches),
                "update_epochs": int(args.update_epochs),
                "ent_coef": float(args.ent_coef),
                "ent_coef_end": float(args.ent_coef_end) if args.ent_coef_end is not None else None,
                "vf_coef": float(args.vf_coef),
                "clip_coef": float(args.clip_coef),
                "dual_clip_coef": float(args.dual_clip_coef) if args.dual_clip_coef is not None else None,
                "gamma": float(args.gamma),
                "gae_lambda": float(args.gae_lambda),
                "upgo": bool(args.upgo),
                "upgo_coef": float(args.upgo_coef),
                "pbrs_coef": float(args.pbrs_coef),
                "pbrs_min": float(args.pbrs_min),
                "pbrs_anneal": bool(args.pbrs_anneal),
                "belief_coef": float(args.belief_coef),
                "obs_val_coef": float(args.obs_val_coef),
                "sp_ratio": float(args.sp_ratio),
                "pfsp_p": float(args.pfsp_p),
                "pfsp_floor": float(args.pfsp_floor),
                "reg_mode": str(args.reg_mode),
                "rnad_eta": float(args.rnad_eta),
                "rnad_clip": float(args.rnad_clip),
                "mmd_kl_coef": float(args.mmd_kl_coef),
                "ema_tau": float(args.ema_tau),
                "rnad_replace_interval": int(args.rnad_replace_interval),
                "adaptive_deck_weights": bool(args.adaptive_deck_weights),
                "deck_weight_mode": str(args.deck_weight_mode),
                "crn_group_size": int(args.crn_group_size),
                "crn_baseline_coef": float(args.crn_baseline_coef),
                "plr_prob": float(args.plr_prob),
                "plr_obs_val_mask": bool(args.plr_obs_val_mask),
                "deck_order_top_k": int(args.deck_order_top_k),
                "total_schedule_steps": int(args.total_schedule_steps),
                "double_buffer_envpool": bool(args.double_buffer_envpool),
                "split_league_forward": bool(args.split_league_forward),
                "actor_device_ids": list(args.actor_device_ids),
                "learner_device_ids": list(args.learner_device_ids),
                "devices": [str(d) for d in learner_devices],
            },
        }
        meta_p = ckpt_dir / f"{run_name}_meta.json"
        tmp_m = meta_p.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_m, meta_p)
        return meta_p

    def _safe_replace(tmp_p: Path, out_p: Path, non_fatal: bool = False):
        for attempt in range(5):
            try:
                os.replace(tmp_p, out_p)
                return True
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.5 * (2 ** attempt))
                elif non_fatal:
                    print(f"[WARN] DrvFs lock busy replacing {out_p.name}; skipping this publish cycle.", flush=True)
                    try:
                        tmp_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return False
                else:
                    raise

    _io_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt_io")
    _io_fut = [None]

    def _flush_pending_io():
        if _io_fut[0] is not None:
            _io_fut[0].result()
            _io_fut[0] = None

    def _write_atomic_bytes(out_p: Path, raw_bytes: bytes, suffix: str, non_fatal: bool = False):
        tmp_p = out_p.with_suffix(suffix)
        with open(tmp_p, "wb") as f:
            f.write(raw_bytes)
            f.flush()
            os.fsync(f.fileno())
        _safe_replace(tmp_p, out_p, non_fatal=non_fatal)

    def save_actor_lite(filename: str, target_dir: Optional[Path] = None):
        _flush_pending_io()
        payload = _make_actor_lite_payload(get_actor_vars_for_dev_idx(agent_state, 0))
        base_d = target_dir if target_dir is not None else ckpt_dir
        base_d.mkdir(parents=True, exist_ok=True)
        out_p = base_d / filename
        _write_atomic_bytes(out_p, flax.serialization.to_bytes(payload), ".actor_lite.tmp", non_fatal=True)
        return out_p

    def save_checkpoint(filename: str, extra_filenames: Optional[List[str]] = None, async_io: bool = False):
        _flush_pending_io()
        unrep = jax.device_get(unreplicate_if_needed(agent_state))
        is_main_ckpt = (filename == f"{run_name}.flax_model")
        unrep_reg = jax.device_get(unreplicate_if_needed(reg_actor_vars)) if is_main_ckpt else None
        actor_lite_payload = _make_actor_lite_payload(get_actor_vars_for_dev_idx(agent_state, 0)) if is_main_ckpt else None
        snap_global_step = int(cur_global_step_ref[0])
        snap_cur_lr = float(cur_lr_ref[0])
        snap_base_cur_lr = float(base_cur_lr_ref[0])
        snap_upd_off = int(resumed_learner_step + cur_upd_ref[0])
        snap_vrpo_beta_ema = float(vrpo_beta_ema_ref[0])
        snap_plr_seeds = np.asarray(plr_state_ref.get("seeds") or [], dtype=np.int64)
        extra_list = list(extra_filenames) if extra_filenames else []
        out_p = ckpt_dir / filename

        def _do_write():
            payload = {
                "actor": {"params": unrep.params["actor"], "batch_stats": unrep.batch_stats.get("actor", {})},
                "critic": {"params": unrep.params["critic"], "batch_stats": unrep.batch_stats.get("critic", {})},
            }
            raw_ckpt = flax.serialization.to_bytes(payload)
            for ex_fn in extra_list:
                _write_atomic_bytes(ckpt_dir / ex_fn, raw_ckpt, ".flax_model.tmp", non_fatal=False)
            save_meta()
            if is_main_ckpt:
                _write_atomic_bytes(
                    ckpt_dir / f"{run_name}.actor_lite",
                    flax.serialization.to_bytes(actor_lite_payload),
                    ".actor_lite.tmp",
                    non_fatal=True,
                )
                state_payload = {
                    "params": {
                        "actor": _strip_embed0_in_tree(unrep.params["actor"]),
                        "critic": _strip_embed0_in_tree(unrep.params["critic"]),
                    },
                    "opt_state": unrep.opt_state,
                    "batch_stats": unrep.batch_stats,
                    "reg_actor_vars": {
                        "params": _strip_embed0_in_tree(unrep_reg["params"]),
                        "batch_stats": unrep_reg.get("batch_stats", {}),
                    },
                    "step": np.int32(int(unrep.step)),
                    "global_step": np.int64(snap_global_step),
                    "cur_lr": np.float32(snap_cur_lr),
                    "base_cur_lr": np.float32(snap_base_cur_lr),
                    "learner_step_offset": np.int64(snap_upd_off),
                    "resume_count": np.int32(resumed_resume_count),
                    "vrpo_beta_ema": np.float32(snap_vrpo_beta_ema),
                    "plr_seeds": snap_plr_seeds,
                }
                _write_atomic_bytes(
                    ckpt_dir / f"{run_name}.flax_state",
                    flax.serialization.to_bytes(state_payload),
                    ".flax_state.tmp",
                    non_fatal=False,
                )
            # F8 Fix: atomically write main .flax_model LAST as the GCS sync commit sentinel
            _write_atomic_bytes(out_p, raw_ckpt, ".flax_model.tmp", non_fatal=False)

        if async_io:
            _io_fut[0] = _io_exec.submit(_do_write)
        else:
            _do_write()
        return out_p

    save_meta()
    stop_requested = False

    def _graceful_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[signal] Caught signal {signum}; will save checkpoint cleanly after current update.", flush=True)

    signal.signal(signal.SIGINT, _graceful_signal)
    signal.signal(signal.SIGTERM, _graceful_signal)

    start_wall = time.perf_counter()
    warmup_wall = None
    warmup_step = resumed_global_step
    effective_lr_sched = "linear" if (args.anneal_lr and args.lr_schedule == "constant") else str(args.lr_schedule)
    if args.total_schedule_steps > 0:
        total_sched_steps = int(args.total_schedule_steps)
    elif resumed_global_step > 0:
        total_sched_steps = int(resumed_global_step) + int(args.total_timesteps)
    else:
        total_sched_steps = int(args.total_timesteps)
    if effective_lr_sched == "kl_adaptive" and resumed_base_cur_lr is not None:
        cur_lr = float(resumed_base_cur_lr)
    elif effective_lr_sched == "kl_adaptive" and resumed_cur_lr is not None:
        cur_lr = float(resumed_cur_lr)
        _r_cd_frac = float(args.lr_cooldown_frac)
        if 0.0 < _r_cd_frac < 1.0 and resumed_global_step > 0:
            _r_frac = min(1.0, resumed_global_step / float(max(1, total_sched_steps)))
            if _r_frac > (1.0 - _r_cd_frac):
                _r_cd_t = min(1.0, (_r_frac - (1.0 - _r_cd_frac)) / _r_cd_frac)
                _r_cd_min = float(args.lr_cooldown_min)
                if _r_cd_t < 0.999 and cur_lr > _r_cd_min:
                    _inv_lr = (cur_lr - _r_cd_min * _r_cd_t) / (1.0 - _r_cd_t)
                    cur_lr = max(float(args.learning_rate) * float(args.lr_min_ratio), min(float(args.lr_max), _inv_lr))
                    print(
                        f"[init:resume-lr] Inverted legacy cooled cur_lr={resumed_cur_lr:.6g} "
                        f"(frac={_r_frac:.4f}, cd_t={_r_cd_t:.4f}) -> base_cur_lr={cur_lr:.6g}",
                        flush=True,
                    )
    else:
        cur_lr = float(args.learning_rate)
    updates_since_exp_reset = 0
    cur_global_step_ref = [resumed_global_step]
    cur_lr_ref = [cur_lr]
    base_cur_lr_ref = [cur_lr]
    cur_upd_ref = [0]
    vrpo_beta_ema = float(resumed_vrpo_beta_ema)
    vrpo_beta_ema_ref = [vrpo_beta_ema]

    compiled_learner_fn = None
    hlo_upd_tflops = 0.0
    try:
        for learner_step in range(1, args.num_updates + 1):
            cur_upd_ref[0] = learner_step
            t_d0 = time.perf_counter()
            s_stor, s_init, s_next = [], [], []
            run_global_step = 0
            if n_learners == 1:
                for q_i, q in enumerate(rollout_queues):
                    gs, _upd, st_t, ir_t, nd_t = q.get()
                    run_global_step = gs
                    if queue_devices[q_i] != learner_device:
                        st_t, ir_t, nd_t = jax.device_put((st_t, ir_t, nd_t), learner_device)
                    s_stor.append(st_t)
                    s_init.append(ir_t)
                    s_next.append(nd_t)
            else:
                for t_id in range(threads_per_learner):
                    st_devs, ir_devs, nd_devs = [], [], []
                    for l_idx in range(n_learners):
                        q_idx = l_idx * threads_per_learner + t_id
                        gs, _upd, st_t, ir_t, nd_t = rollout_queues[q_idx].get()
                        run_global_step = gs
                        if queue_devices[q_idx] != learner_devices[l_idx]:
                            st_t, ir_t, nd_t = jax.device_put((st_t, ir_t, nd_t), learner_devices[l_idx])
                        st_devs.append(st_t)
                        ir_devs.append(ir_t)
                        nd_devs.append(nd_t)
                    s_stor.append(jax.tree.map(lambda *xs: _device_put_sharded_compat(list(xs), learner_devices), *st_devs))
                    s_init.append(jax.tree.map(lambda *xs: _device_put_sharded_compat(list(xs), learner_devices), *ir_devs))
                    s_next.append(jax.tree.map(lambda *xs: _device_put_sharded_compat(list(xs), learner_devices), *nd_devs))
            global_step = resumed_global_step + run_global_step
            cur_global_step_ref[0] = global_step
            data_time = time.perf_counter() - t_d0

            if league is not None:
                while True:
                    try:
                        outcomes = result_queue.get_nowait()
                        for o_name, score_val, dk, odk in outcomes:
                            league.record_result(o_name, score_val, deck_idx=dk, opp_deck_idx=odk)
                    except queue.Empty:
                        break

            if learner_step == 5:
                warmup_wall = time.perf_counter()
                warmup_step = global_step

            frac = min(1.0, global_step / float(max(1, total_sched_steps)))
            pbrs_coef_cur = args.pbrs_coef - (args.pbrs_coef - args.pbrs_min) * frac if args.pbrs_anneal else args.pbrs_coef
            ent_coef_cur = (
                args.ent_coef - (args.ent_coef - float(args.ent_coef_end)) * frac
                if args.ent_coef_end is not None else args.ent_coef
            )
            if effective_lr_sched == "linear":
                cur_lr = float(args.learning_rate) * max(float(args.lr_min_ratio), 1.0 - frac)
            in_cooldown = False
            eff_lr = cur_lr
            cd_frac = float(args.lr_cooldown_frac)
            if 0.0 < cd_frac < 1.0 and frac > (1.0 - cd_frac):
                in_cooldown = True
                cd_t = min(1.0, (frac - (1.0 - cd_frac)) / cd_frac)
                cd_min = float(args.lr_cooldown_min)
                eff_lr = cur_lr * (1.0 - cd_t) + min(cur_lr, cd_min) * cd_t
            cur_lr_ref[0] = eff_lr
            do_hard_copy = bool(
                args.reg_mode == "rnad_hard" and args.rnad_replace_interval > 0 and (learner_step % args.rnad_replace_interval == 0)
            )

            actor_lr_scale = 0.0 if learner_step <= int(args.actor_freeze_updates) else 1.0
            eff_upd_vrpo = resumed_learner_step + learner_step
            if (not args.use_q_head) or args.vrpo_beta_mode in ("off", "shadow") or eff_upd_vrpo <= int(args.vrpo_warmup_updates):
                vrpo_beta_used = 0.0
            elif args.vrpo_beta_mode == "fixed":
                vrpo_beta_used = float(np.clip(args.vrpo_beta_fixed, 0.0, args.vrpo_beta_cap))
            else:
                vrpo_beta_used = float(np.clip(vrpo_beta_ema, 0.0, args.vrpo_beta_cap))
            t_tr0 = time.perf_counter()
            upd_args = (
                agent_state, critic_rstate_carry, reg_actor_vars,
                s_stor, s_init, s_next, learner_key,
                np.float32(pbrs_coef_cur), np.float32(ent_coef_cur), np.float32(eff_lr),
                np.bool_(do_hard_copy), np.float32(actor_lr_scale), np.float32(vrpo_beta_used),
            )
            if compiled_learner_fn is None:
                try:
                    c_upd = learner_update_fn.lower(*upd_args).compile()
                    fl_u, by_u = _extract_hlo_cost(c_upd)
                    # XLA cost_analysis() on jax.lax.scan reports a single scan iteration (1 / num_minibatches)
                    scan_mult = max(1, int(args.num_minibatches))
                    hlo_upd_tflops = (fl_u * scan_mult * max(1, n_learners)) / 1e12
                    print(
                        f"[xla-cost:learner] backend={jax.default_backend()} n_learners={n_learners} scan_mb={scan_mult} "
                        f"update_tflops={hlo_upd_tflops:.3f} gflops_per_env_step={hlo_upd_tflops * 1e3 / max(1, args.batch_size):.4f} "
                        f"bytes_gb={(by_u * scan_mult * max(1, n_learners)) / 1e9:.2f}",
                        flush=True,
                    )
                    compiled_learner_fn = c_upd
                except Exception as _ce:
                    print(f"[xla-cost:learner] fallback to lazy jit ({_ce})", flush=True)
                    compiled_learner_fn = learner_update_fn
            agent_state, critic_rstate_carry, reg_actor_vars, stats, learner_key = compiled_learner_fn(*upd_args)
            do_search_aux = (
                search_aux_fn is not None
                and search_buf_data is not None
                and actor_lr_scale > 0.0
                and frac < float(args.search_aux_stop_frac)
                and len(search_buf_data["pi_search"]) >= max(max(1, n_learners) * int(args.search_aux_batch_size), int(args.search_aux_min_buffer))
                and (learner_step % max(1, int(args.search_aux_interval)) == 0)
            )
            # Bit-exact Opt 4b: pre-slice CPU search_aux NumPy batches while TPU pmap executes asynchronously
            prepped_search_batches = []
            if do_search_aux:
                tot_sb = max(1, n_learners) * int(args.search_aux_batch_size)
                s_lr_val = eff_lr * float(args.search_aux_coef)
                if args.search_aux_lr_max > 0.0:
                    s_lr_val = min(s_lr_val, float(args.search_aux_lr_max))
                if float(args.search_aux_min_mult) > 0.0:
                    s_prog = min(1.0, max(0.0, float(frac) / max(1e-6, float(args.search_aux_stop_frac))))
                    s_min_m = float(np.clip(args.search_aux_min_mult, 0.0, 1.0))
                    s_cos_m = s_min_m + 0.5 * (1.0 - s_min_m) * (1.0 + math.cos(math.pi * s_prog))
                    s_lr_val *= s_cos_m
                if args.search_aux_agree_cap > 0.0 and search_aux_ema_agree > float(args.search_aux_agree_cap):
                    s_lr_val *= 0.15 if search_aux_ema_agree > float(args.search_aux_agree_cap) + 0.02 else 0.5
                if args.search_aux_mmd_cap > 0.0 and last_mmd_kl > float(args.search_aux_mmd_cap):
                    s_lr_val *= 0.15
                s_lr_cur = np.float32(s_lr_val)
                n_s_steps = max(1, int(args.search_aux_steps))
                for _si in range(n_s_steps):
                    s_idx = rng_search.integers(0, len(search_buf_data["pi_search"]), size=tot_sb)
                    s_obs_np = {k: search_buf_data[k][s_idx] for k in ("cards_", "card_ext_", "global_", "dyn_", "actions_", "h_actions_", "mask_")}
                    s_rs_np = (
                        np.zeros((tot_sb, int(args.m1.rnn_channels)), dtype=np.float32)
                        if args.search_aux_zero_rstate
                        else search_buf_data["rstate"][s_idx]
                    )
                    s_pi_np = search_buf_data["pi_search"][s_idx]
                    s_val_np = search_buf_data["v_search"][s_idx]
                    s_dq_np = search_buf_data["dq"][s_idx]
                    if n_learners > 1:
                        _sa_sh = _get_dev_sharding(learner_devices)
                        s_obs_in = jax.tree.map(lambda a: jax.device_put(a.reshape((n_learners, int(args.search_aux_batch_size)) + a.shape[1:]), _sa_sh), s_obs_np)
                        s_rs_in = jax.device_put(s_rs_np.reshape((n_learners, int(args.search_aux_batch_size)) + s_rs_np.shape[1:]), _sa_sh)
                        s_pi_in = jax.device_put(s_pi_np.reshape((n_learners, int(args.search_aux_batch_size)) + s_pi_np.shape[1:]), _sa_sh)
                        s_val_in = jax.device_put(s_val_np.reshape((n_learners, int(args.search_aux_batch_size))), _sa_sh)
                        s_dq_in = jax.device_put(s_dq_np.reshape((n_learners, int(args.search_aux_batch_size))), _sa_sh)
                        prepped_search_batches.append((s_obs_in, s_rs_in, s_pi_in, s_val_in, s_dq_in))
                    else:
                        prepped_search_batches.append((s_obs_np, s_rs_np, s_pi_np, s_val_np, s_dq_np))
            stats[0].block_until_ready()
            if do_search_aux:
                _ppo_agn = _first_scalar(stats[14])
                _s_lr_eff = np.float32(eff_lr) if bool(args.search_aux_unified_opt) else s_lr_cur
                for (s_obs_in, s_rs_in, s_pi_in, s_val_in, s_dq_in) in prepped_search_batches:
                    agent_state, search_opt_state, s_kl_j, s_ag_j = search_aux_fn(
                        agent_state, search_opt_state, s_obs_in, s_rs_in, s_pi_in, s_val_in, s_dq_in, _s_lr_eff, np.float32(_ppo_agn)
                    )
                    search_aux_last_kl = _first_scalar(s_kl_j)
                    search_aux_last_agree = _first_scalar(s_ag_j)
                    search_aux_ema_agree = (
                        search_aux_last_agree
                        if search_aux_ema_agree <= 0.0
                        else (0.9 * search_aux_ema_agree + 0.1 * search_aux_last_agree)
                    )
            elif search_aux_fn is not None and frac >= float(args.search_aux_stop_frac):
                # Permanently finished search_aux phase (frac is monotonic): release HBM optimizer state & executable
                search_opt_state = None
                search_aux_fn = None
                search_buf_data = None
                gc.collect()
                print(f"[search-aux] Stopped at frac={frac:.4f} >= {args.search_aux_stop_frac}; released HBM opt_state & shard buffer.", flush=True)
            actor_vars_gpu = get_actor_vars_for_dev_idx(agent_state, 0)

            updates_since_exp_reset += 1
            if learner_step < args.num_updates:
                if league is not None and not args.fixed_opponent and args.snapshot_interval > 0 and (learner_step % args.snapshot_interval == 0):
                    eff_upd = resumed_learner_step + learner_step
                    snap_name = f"{run_name}_u{eff_upd}"
                    snap_p = save_checkpoint(f"{snap_name}.flax_model")
                    snap_lite_p = save_actor_lite(f"{snap_name}.actor_lite", target_dir=snap_dir)
                    league.add_opponent_vars(
                        snap_name, "snapshot", str(snap_lite_p), actor_vars_gpu,
                        elo=league.main_elo, created_update=eff_upd,
                    )
                    if args.max_pool_snapshots > 0:
                        pruned = league.prune_snapshots(max_snapshots=args.max_pool_snapshots)
                        if pruned > 0:
                            print(f"[league] Pruned {pruned} old snapshots (log-spaced retention, max {args.max_pool_snapshots}).", flush=True)
                    league.save_state(str(league_json_path))
                    gc.collect()

                pool_changed = 0
                if args.league_pool_dir and args.pool_sync_interval > 0 and (learner_step % args.pool_sync_interval == 0):
                    is_exploiter_mode = (args.exploiter_reset_wr > 0.0 or args.exploiter_reset_updates > 0)
                    can_publish_pool = (not is_exploiter_mode) or (updates_since_exp_reset >= 100)
                    if not args.debug and can_publish_pool:
                        if not (learner_step % args.save_interval == 0):
                            save_actor_lite(f"{run_name}.actor_lite")
                        save_actor_lite(f"{run_name}.actor_lite", target_dir=Path(args.league_pool_dir))
                    pool_changed = sync_external_pool()
                if args.search_aux_dir and search_aux_fn is not None and args.pool_sync_interval > 0 and (learner_step % args.pool_sync_interval == 0):
                    sync_search_shards()

                # Queue lazy CPU opponent swap BEFORE waking actor via params_queues so actor always consumes
                # opp_queue immediately and never holds 2x opponent param trees on TPU/GPU HBM simultaneously.
                if league is not None and not args.fixed_opponent and (pool_changed > 0 or (args.opp_swap_interval > 0 and (learner_step % args.opp_swap_interval == 0))):
                    for q_idx, q_o in enumerate(opp_queues):
                        opp_pick = league.sample_opponent(rng_pfsp)
                        a_dev = queue_devices[q_idx]
                        while True:
                            try:
                                q_o.get_nowait()
                            except queue.Empty:
                                break
                        q_o.put((
                            opp_pick.name,
                            ("__cpu_lazy__", opp_pick.actor_vars_cpu, per_device_embed0[a_dev]),
                            league.get_opp_cond_features(opp_pick.name),
                        ))

                if args.concurrency:
                    for d_idx in range(len(actor_devices)):
                        dev_vars = get_actor_vars_for_dev_idx(agent_state, d_idx)
                        for t_id in range(args.num_actor_threads):
                            q_p = params_queues[d_idx * args.num_actor_threads + t_id]
                            while True:
                                try:
                                    q_p.get_nowait()
                                except queue.Empty:
                                    break
                            q_p.put(dev_vars)

            train_time = time.perf_counter() - t_tr0
            stats_vals = [_first_scalar(x) for x in stats]
            (
                loss, pg_l, v_l, ent_l, approx_kl, b_l, deck_acc, mmd_kl, ev, ov_l, raw_v_l,
                logit_abs_max, logit_std, lse_sq_m, actor_gn, critic_gn, nf_cnt,
                vrpo_q_l, vrpo_q_std, vrpo_q_corr, vrpo_b_star, vrpo_vred_pct,
            ) = stats_vals
            if args.use_q_head and np.isfinite(vrpo_b_star):
                _tau_b = float(np.clip(args.vrpo_beta_ema_tau, 0.01, 1.0))
                vrpo_beta_ema = (1.0 - _tau_b) * vrpo_beta_ema + _tau_b * float(np.clip(vrpo_b_star, 0.0, args.vrpo_beta_cap))
                vrpo_beta_ema_ref[0] = vrpo_beta_ema
            logit_lse_rms = float(np.sqrt(max(0.0, lse_sq_m)))
            if np.isfinite(mmd_kl):
                last_mmd_kl = float(mmd_kl)
            if any(np.isnan(v) or np.isinf(v) for v in (loss, pg_l, v_l, ent_l)):
                print(f"[WARN] Non-finite scalar stats at update {learner_step} (notfinite_cnt={int(nf_cnt)}); guarded by apply_if_finite.", flush=True)

            if effective_lr_sched == "kl_adaptive" and learner_step >= max(5, int(args.actor_freeze_updates) + 5):
                if approx_kl > 2.0 * args.target_kl:
                    cur_lr = max(float(args.learning_rate) * float(args.lr_min_ratio), cur_lr * 0.8)
                elif approx_kl < 0.5 * args.target_kl and not in_cooldown:
                    cur_lr = min(float(args.lr_max), cur_lr * 1.05)
                cur_lr_ref[0] = eff_lr if in_cooldown else cur_lr
                base_cur_lr_ref[0] = cur_lr

            if (args.adaptive_deck_weights or args.deck_weight_mode != "uniform") and league is not None and (learner_step % args.log_frequency == 0) and args.deck_names:
                arch_w = league.archetype_sampling_weights(
                    len(args.deck_names), uniform_mix=args.deck_weight_uniform_mix, mode=args.deck_weight_mode
                )
                ygoenv.ygopro.set_deck_weights(_expand_arch_weights_to_pool([float(w) for w in arch_w]))

            # N2 + M8: Check winrate against latest main opponent (numeric update / created_update / mtime fallback)
            # and reset ONLY Exploiter actor params + actor_train Adam state (preserving critic_train Adam momentum!)
            latest_main_opp = None
            if league is not None and args.pool_focus_prefix:
                focused_opps = [o for o in league.opponents.values() if o.name.startswith(args.pool_focus_prefix)]
                if focused_opps:
                    def _opp_recency_key(o):
                        u_n = _extract_update_num(o.name)
                        mt = 0.0
                        if o.ckpt_path:
                            try:
                                mt = Path(o.ckpt_path).stat().st_mtime
                            except OSError:
                                mt = 0.0
                        return (u_n, o.created_update, mt, o.name)
                    latest_main_opp = max(focused_opps, key=_opp_recency_key)
            exp_trigger_wr = (
                latest_main_opp.ema_wr
                if (latest_main_opp is not None and latest_main_opp.games >= 200)
                else metrics_dict.get("avg_lg_wr", 0.5)
            )
            if (
                (args.exploiter_reset_wr > 0.0 or args.exploiter_reset_updates > 0)
                and league is not None
                and updates_since_exp_reset >= 50
                and (
                    (args.exploiter_reset_updates > 0 and updates_since_exp_reset >= args.exploiter_reset_updates)
                    or (
                        args.exploiter_reset_wr > 0.0
                        and updates_since_exp_reset >= 200
                        and exp_trigger_wr >= args.exploiter_reset_wr
                    )
                )
            ):
                live_main_src = (
                    latest_main_opp.ckpt_path
                    if (
                        latest_main_opp is not None
                        and latest_main_opp.ckpt_path
                        and Path(latest_main_opp.ckpt_path).exists()
                    )
                    else ""
                )
                reset_src = live_main_src or args.exploiter_reset_ckpt.strip() or (str(args.checkpoint) if args.checkpoint else "")
                if reset_src and Path(reset_src).exists():
                    if not args.debug and updates_since_exp_reset >= 100:
                        save_checkpoint(f"{run_name}_matured.flax_model")
                        if args.league_pool_dir:
                            save_actor_lite(f"{run_name}.actor_lite", target_dir=Path(args.league_pool_dir))
                            save_actor_lite(f"{run_name}_matured.actor_lite", target_dir=Path(args.league_pool_dir))
                    unrep_reset = jax.device_get(unreplicate_if_needed(agent_state))
                    reset_cpu = league.load_actor_from_ckpt(reset_src)
                    new_a_p = _attach_embed0_in_tree(reset_cpu["params"], shared_gpu_embed0)
                    # Cast fp16 compact ws16 weights to exact float32 dtype matching compiled agent_state.params!
                    new_a_p = jax.tree.map(
                        lambda a, ref: np.asarray(a, dtype=ref.dtype),
                        new_a_p,
                        unrep_reset.params["actor"],
                    )
                    new_p = dict(unrep_reset.params)
                    new_p["actor"] = new_a_p
                    # M8: Reset ONLY actor_train optimizer state; keep critic_train Adam momentum intact!
                    fresh_opt_all = tx.init(new_p)
                    kept_inners = dict(unrep_reset.opt_state.inner_states)
                    if "actor_train" in fresh_opt_all.inner_states:
                        kept_inners["actor_train"] = fresh_opt_all.inner_states["actor_train"]
                    kept_opt = unrep_reset.opt_state._replace(inner_states=kept_inners)
                    fresh_state = unrep_reset.replace(params=new_p, opt_state=kept_opt)
                    agent_state = jax.device_put(fresh_state, learner_device)
                    reg_actor_vars = jax.device_put({"params": jax.tree.map(jnp.copy, new_a_p), "batch_stats": {}}, learner_device)
                    if n_learners > 1:
                        agent_state = _replicate_compat(agent_state, learner_devices)
                        reg_actor_vars = _replicate_compat(reg_actor_vars, learner_devices)
                    for o in league.opponents.values():
                        if not args.pool_focus_prefix or o.name.startswith(args.pool_focus_prefix):
                            o.ema_wr = 0.5
                    updates_since_exp_reset = 0
                    print(
                        f"[league:exploiter-reset] Archived matured exploiter & reset actor (preserving critic Adam) to {Path(reset_src).name} at update {learner_step} "
                        f"(trigger_wr={exp_trigger_wr:.3f}, target={latest_main_opp.name if latest_main_opp else 'pool'}).",
                        flush=True,
                    )

            if learner_step % args.log_frequency == 0 or learner_step == args.num_updates:
                sps = int((global_step - warmup_step) / max(1e-6, time.perf_counter() - warmup_wall)) if warmup_wall else int(
                    (global_step - resumed_global_step) / max(1e-6, time.perf_counter() - start_wall)
                )
                prof_stats = ygoenv.ygopro.get_profile_stats()
                now_str = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M:%S")
                rec = {
                    "update": learner_step,
                    "global_step": global_step,
                    "sps": sps,
                    "train_time": round(train_time, 3),
                    "data_time": round(data_time, 3),
                    "loss": round(loss, 5),
                    "pg_loss": round(pg_l, 5),
                    "v_loss": round(v_l, 5),
                    "raw_v_loss": round(raw_v_l, 5),
                    "ent_loss": round(ent_l, 5),
                    "logit_abs_max": round(logit_abs_max, 3),
                    "logit_std": round(logit_std, 4),
                    "logit_lse_rms": round(logit_lse_rms, 4),
                    "actor_grad_norm": round(actor_gn, 4),
                    "critic_grad_norm": round(critic_gn, 4),
                    "cur_ent_coef": round(ent_coef_cur, 5),
                    "cur_lr": round(eff_lr, 7),
                    "notfinite_cnt": int(nf_cnt),
                    "approx_kl": round(approx_kl, 5),
                    "belief_loss": round(b_l, 5),
                    "obs_val_loss": round(ov_l, 5),
                    "deck_acc": round(deck_acc, 4),
                    "mmd_kl": round(mmd_kl, 5),
                    "pbrs_coef": round(pbrs_coef_cur, 5),
                    "explained_var": round(ev, 4),
                    "avg_sp_ret": round(metrics_dict.get("avg_sp_ret", 0.0), 4),
                    "avg_lg_wr": round(metrics_dict.get("avg_lg_wr", 0.5), 4),
                    "avg_draw_rate": round(metrics_dict.get("avg_draw_rate", 0.0), 4),
                    "avg_length": round(metrics_dict.get("avg_length", 0.0), 1),
                    "avg_trunc_rate": round(metrics_dict.get("avg_trunc_rate", 0.0), 5),
                    "env_exceptions": int(prof_stats.get("env_exceptions", 0)),
                    "lua_errors": int(prof_stats.get("lua_errors", 0)),
                    "lua_guard_trips": int(prof_stats.get("lua_guard_trips", 0)),
                    "lua_instr_trips": int(prof_stats.get("lua_instr_trips", 0)),
                    "lua_group_trips": int(prof_stats.get("lua_group_trips", 0)),
                    "proc_guard_trips": int(prof_stats.get("proc_guard_trips", 0)),
                    "max_seen_groups": int(prof_stats.get("max_seen_groups", 0)),
                    "max_seen_lua_ticks": int(prof_stats.get("max_seen_lua_ticks", 0)),
                    "cards_truncated": int(prof_stats.get("cards_truncated", 0)),
                    "options_truncated": int(prof_stats.get("options_truncated", 0)),
                    "max_seen_cards": int(prof_stats.get("max_seen_cards", 0)),
                    "max_seen_options": int(prof_stats.get("max_seen_options", 0)),
                    "inf_time": round(metrics_dict.get("inf_time", 0.0), 3),
                    "env_time": round(metrics_dict.get("env_time", 0.0), 3),
                    "hlo_upd_tflops": round(hlo_upd_tflops, 3),
                    "hlo_inf_gflops_per_step": round(float(metrics_dict.get("hlo_inf_gflops_per_step", 0.0)), 4),
                    "tpu_learner_mfu": round(hlo_upd_tflops / max(1e-6, train_time * 197.0 * max(1, n_learners)), 4) if hlo_upd_tflops > 0 else 0.0,
                    "tpu_e2e_mfu": round(
                        (sps * ((hlo_upd_tflops * 1e3 / max(1, args.batch_size)) + float(metrics_dict.get("hlo_inf_gflops_per_step", 0.0))))
                        / (197000.0 * max(1, n_learners)),
                        4,
                    ) if hlo_upd_tflops > 0 else 0.0,
                    "main_elo": round(league.main_elo, 2) if league else 1500.0,
                    "pool_size": len(league.opponents) if league else 1,
                    "search_aux_kl": round(search_aux_last_kl, 5) if search_aux_fn is not None else 0.0,
                    "search_aux_agree": round(search_aux_last_agree, 4) if search_aux_fn is not None else 0.0,
                    "vrpo_q_loss": round(vrpo_q_l, 5) if args.use_q_head else 0.0,
                    "vrpo_q_adv_std": round(vrpo_q_std, 5) if args.use_q_head else 0.0,
                    "vrpo_q_corr": round(vrpo_q_corr, 4) if args.use_q_head else 0.0,
                    "vrpo_beta_star": round(vrpo_b_star, 4) if args.use_q_head else 0.0,
                    "vrpo_var_red_pct": round(vrpo_vred_pct, 2) if args.use_q_head else 0.0,
                    "vrpo_beta_used": round(vrpo_beta_used, 4) if args.use_q_head else 0.0,
                }
                with open(jsonl_path, "a", encoding="utf-8") as jf:
                    jf.write(json.dumps(rec) + "\n")
                if league is not None:
                    league.save_state(str(league_json_path), deck_weight_mode=args.deck_weight_mode, deck_weight_uniform_mix=args.deck_weight_uniform_mix)
                ov_str = f" ov={ov_l:.3f}" if args.use_obs_value else ""
                sa_str = f" sKL={search_aux_last_kl:.3f} sAg={search_aux_last_agree:.2f}" if (search_aux_fn is not None and search_buf_data is not None) else ""
                vq_str = f" qL={vrpo_q_l:.3f} qStd={vrpo_q_std:.3f} qR={vrpo_q_corr:+.3f} b*={vrpo_b_star:.2f} vR={vrpo_vred_pct:.1f}% bU={vrpo_beta_used:.2f}" if args.use_q_head else ""
                print(
                    f"{now_str} upd={learner_step}/{args.num_updates} step={global_step} SPS={sps} "
                    f"t_tr={train_time:.2f}s t_da={data_time:.2f}s inf={rec['inf_time']:.2f}s env={rec['env_time']:.2f}s | pg={pg_l:.4f} vf={v_l:.4f} "
                    f"ent={ent_l:.3f} kl={approx_kl:.4f} lMax={logit_abs_max:.1f} lStd={logit_std:.2f} lRms={logit_lse_rms:.2f} gnA={actor_gn:.2f} gnC={critic_gn:.2f} lr={eff_lr:.2e} mmd={mmd_kl:.4f} bel={b_l:.3f}{ov_str}{sa_str}{vq_str} d_acc={deck_acc:.3f} ev={ev:.3f} "
                    f"lg_wr={rec['avg_lg_wr']:.3f} dr={rec['avg_draw_rate']:.3f} tr={rec['avg_trunc_rate']:.4f} lua_e={rec['lua_errors']} elo={rec['main_elo']:.1f}",
                    flush=True,
                )

            if not args.debug and ((args.save_interval > 0 and learner_step % args.save_interval == 0) or learner_step == args.num_updates or stop_requested):
                # Bit-exact Opt 5: single msgpack serialize + async background write (synchronous at end/signal)
                is_final_or_stop = (learner_step == args.num_updates or stop_requested)
                save_checkpoint(
                    f"{run_name}.flax_model",
                    extra_filenames=[f"{run_name}_upd{learner_step}.flax_model"],
                    async_io=(not is_final_or_stop),
                )
                if league is not None:
                    league.save_state(str(league_json_path), deck_weight_mode=args.deck_weight_mode, deck_weight_uniform_mix=args.deck_weight_uniform_mix)
            if stop_requested:
                if args.debug:
                    save_checkpoint(f"{run_name}.flax_model")
                    if league is not None:
                        league.save_state(str(league_json_path), deck_weight_mode=args.deck_weight_mode, deck_weight_uniform_mix=args.deck_weight_uniform_mix)
                print(f"[signal] Saved graceful checkpoint at update {learner_step}/{args.num_updates}; exiting cleanly.", flush=True)
                break
            if (not args.concurrency) and learner_step < args.num_updates:
                jax.block_until_ready(agent_state.params)
                for d_idx in range(len(actor_devices)):
                    dev_vars = get_actor_vars_for_dev_idx(agent_state, d_idx)
                    for t_id in range(args.num_actor_threads):
                        q_p = params_queues[d_idx * args.num_actor_threads + t_id]
                        while True:
                            try:
                                q_p.get_nowait()
                            except queue.Empty:
                                break
                        q_p.put(dev_vars)
    finally:
        _flush_pending_io()
        _io_exec.shutdown(wait=True)
        stop_event.set()
        for q in rollout_queues:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        for q in params_queues + opp_queues:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for th in rollout_threads:
            th.join(timeout=15.0)
    print(f"P3 League training complete. Log: {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
