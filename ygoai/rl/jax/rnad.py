"""R-NaD & Magnetic Mirror Descent (MMD) regularization utilities for 2-player zero-sum RL."""
from typing import Any, Optional

import jax
import jax.numpy as jnp


def safe_kl_categorical(new_logits: jnp.ndarray, ref_logits: jnp.ndarray) -> jnp.ndarray:
    """Compute KL(pi_new || pi_ref) strictly ignoring masked illegal actions (<= -1e6)."""
    new_l = jnp.asarray(new_logits, dtype=jnp.float32)
    ref_l = jnp.asarray(ref_logits, dtype=jnp.float32)
    legal = jnp.isfinite(new_l) & jnp.isfinite(ref_l) & (new_l > -1e6) & (ref_l > -1e6)
    has_legal = jnp.any(legal, axis=-1, keepdims=True)
    # Fallback to action 0 with finite 0.0 logit only if all actions were somehow masked, preventing NaN
    fallback = jax.nn.one_hot(0, new_l.shape[-1], dtype=jnp.bool_)
    legal_safe = jnp.where(has_legal, legal, fallback)
    safe_new = jnp.where(has_legal, jnp.where(legal, new_l, -1e9), jnp.where(fallback, 0.0, -1e9))
    safe_ref = jnp.where(has_legal, jnp.where(legal, ref_l, -1e9), jnp.where(fallback, 0.0, -1e9))
    log_p = jax.nn.log_softmax(safe_new, axis=-1)
    log_q = jax.nn.log_softmax(safe_ref, axis=-1)
    p = jax.nn.softmax(safe_new, axis=-1)
    kl_terms = jnp.where(legal_safe & (p > 1e-12), p * (log_p - log_q), 0.0)
    kl = jnp.sum(kl_terms, axis=-1)
    return jnp.where(has_legal[..., 0], kl, 0.0)


def safe_log_prob_diff(
    new_logits: jnp.ndarray,
    ref_logits: jnp.ndarray,
    actions: jnp.ndarray,
) -> jnp.ndarray:
    """Compute log pi_new(a|s) - log pi_ref(a|s) safely over legal actions."""
    new_l = jnp.asarray(new_logits, dtype=jnp.float32)
    ref_l = jnp.asarray(ref_logits, dtype=jnp.float32)
    legal = (new_l > -1e6) & (ref_l > -1e6)
    has_legal = jnp.any(legal, axis=-1, keepdims=True)
    legal_safe = jnp.where(has_legal, legal, jax.nn.one_hot(0, new_l.shape[-1], dtype=jnp.bool_))
    safe_new = jnp.where(legal_safe, new_l, -1e9)
    safe_ref = jnp.where(legal_safe, ref_l, -1e9)

    log_p = jax.nn.log_softmax(safe_new, axis=-1)
    log_q = jax.nn.log_softmax(safe_ref, axis=-1)
    one_hot = jax.nn.one_hot(actions, new_l.shape[-1], dtype=jnp.float32)
    diff = jnp.sum((log_p - log_q) * one_hot, axis=-1)
    # Only penalize finite legal choices
    valid_a = jnp.sum(legal_safe.astype(jnp.float32) * one_hot, axis=-1) > 0.5
    diff = jnp.where(valid_a & has_legal[..., 0], diff, 0.0)
    return jnp.clip(diff, -20.0, 20.0)


def compute_rnad_rewards(
    rewards: jnp.ndarray,
    new_logits: jnp.ndarray,
    reg_logits: jnp.ndarray,
    actions: jnp.ndarray,
    mains: jnp.ndarray,
    dones: jnp.ndarray,
    eta: float = 0.03,
    clip_reg: float = 0.25,
    active_mask: Any = None,
) -> jnp.ndarray:
    """
    Apply R-NaD reward transformation in acting-player view for zero-sum alternating games:
        r'_t = r_t - clip(eta * (log pi_theta(a_t|s_t) - log pi_reg(a_t|s_t)), -clip_reg, +clip_reg)
    Zeroes regularization on masked/reset padding steps (`dones == True`) and non-active steps
    (e.g. frozen League opponents when `active_mask` is supplied).
    """
    del mains  # rewards in truncated_gae / truncated_gae_sep_dense are in acting-player perspective
    raw = jnp.asarray(rewards, dtype=jnp.float32)
    if eta <= 0.0:
        return raw
    log_diff = safe_log_prob_diff(new_logits, reg_logits, actions)
    delta = jnp.clip(jnp.asarray(eta, dtype=jnp.float32) * log_diff, -clip_reg, clip_reg)
    act_m = ~jnp.asarray(dones, dtype=jnp.bool_)
    if active_mask is not None:
        act_m = act_m & jnp.asarray(active_mask, dtype=jnp.bool_)
    delta = jnp.where(act_m, delta, 0.0)
    return raw - jax.lax.stop_gradient(delta)


def truncated_gae_sep_dense(
    next_v: jnp.ndarray,
    values: jnp.ndarray,
    rewards: jnp.ndarray,
    next_dones: jnp.ndarray,
    mains: jnp.ndarray,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    upgo: bool = True,
    next_truncs: Any = None,
    upgo_coef: float = 0.5,
):
    """
    Two-player separated GAE + UPGO preserving ALL dense intermediate zero-sum rewards
    (PBRS + R-NaD) accumulated across alternating opponent segments, without decaying
    Main's GAE trace by lambda^k over opponent micro-actions.
    Correctly distinguishes true terminals (`terminated`) from time-limit truncations (`truncated`).
    """
    gamma_f = jnp.asarray(gamma, dtype=jnp.float32)
    lam_f = jnp.asarray(gae_lambda, dtype=jnp.float32)
    nv = jnp.asarray(next_v, dtype=jnp.float32)
    if next_truncs is None:
        next_terms = jnp.asarray(next_dones, dtype=jnp.bool_)
    else:
        next_terms = jnp.asarray(next_dones, dtype=jnp.bool_) & (~jnp.asarray(next_truncs, dtype=jnp.bool_))

    def _loop(carry, inp):
        (lg1, nv1, acc_r1, disc1, lr1, nq1), (lg2, nv2, acc_r2, disc2, lr2, nq2) = carry
        cur_v, next_done, next_term, r_t, main1 = inp

        nd = jnp.asarray(next_done, dtype=jnp.bool_)
        nt = jnp.asarray(next_term, dtype=jnp.bool_)
        z = jnp.zeros_like(nv1)
        o = jnp.ones_like(disc1)

        cur_v_sg = jax.lax.stop_gradient(cur_v)
        trunc_v1 = jnp.where(main1, cur_v_sg, -cur_v_sg)
        trunc_v2 = -trunc_v1

        lg1 = jnp.where(nd, z, lg1)
        lg2 = jnp.where(nd, z, lg2)
        nv1 = jnp.where(nd, jnp.where(nt, z, trunc_v1), nv1)
        nv2 = jnp.where(nd, jnp.where(nt, z, trunc_v2), nv2)
        acc_r1 = jnp.where(nd, z, acc_r1)
        acc_r2 = jnp.where(nd, z, acc_r2)
        disc1 = jnp.where(nd, o, disc1)
        disc2 = jnp.where(nd, o, disc2)
        lr1 = jnp.where(nd, jnp.where(nt, z, trunc_v1), lr1)
        lr2 = jnp.where(nd, jnp.where(nt, z, trunc_v2), lr2)
        nq1 = jnp.where(nd, jnp.where(nt, z, trunc_v1), nq1)
        nq2 = jnp.where(nd, jnp.where(nt, z, trunc_v2), nq2)

        r_p1 = jnp.where(main1, r_t, -r_t)
        r_p2 = -r_p1
        tot_r1 = r_p1 + gamma_f * acc_r1
        tot_r2 = r_p2 + gamma_f * acc_r2
        d1 = gamma_f * disc1
        d2 = gamma_f * disc2

        delta1 = tot_r1 + d1 * nv1 - cur_v
        delta2 = tot_r2 + d2 * nv2 - cur_v
        adv1 = delta1 + d1 * lam_f * lg1
        adv2 = delta2 + d2 * lam_f * lg2

        ret1 = tot_r1 + d1 * jnp.where(nq1 >= nv1, lr1, nv1)
        ret2 = tot_r2 + d2 * jnp.where(nq2 >= nv2, lr2, nv2)
        q1 = tot_r1 + d1 * nv1
        q2 = tot_r2 + d2 * nv2

        adv_out = jnp.where(main1, adv1, adv2)
        ret_out = jnp.where(main1, ret1, ret2)

        main2 = ~main1
        lg1_n = jnp.where(main1, adv1, lg1)
        nv1_n = jnp.where(main1, cur_v, nv1)
        acc_r1_n = jnp.where(main1, z, tot_r1)
        disc1_n = jnp.where(main1, o, d1)
        lr1_n = jnp.where(main1, ret1, lr1)
        nq1_n = jnp.where(main1, q1, nq1)

        lg2_n = jnp.where(main2, adv2, lg2)
        nv2_n = jnp.where(main2, cur_v, nv2)
        acc_r2_n = jnp.where(main2, z, tot_r2)
        disc2_n = jnp.where(main2, o, d2)
        lr2_n = jnp.where(main2, ret2, lr2)
        nq2_n = jnp.where(main2, q2, nq2)

        next_carry = (
            (lg1_n, nv1_n, acc_r1_n, disc1_n, lr1_n, nq1_n),
            (lg2_n, nv2_n, acc_r2_n, disc2_n, lr2_n, nq2_n),
        )
        return next_carry, (adv_out, ret_out)

    z0 = jnp.zeros_like(nv)
    o0 = jnp.ones_like(nv)
    carry0 = (
        (z0, nv, z0, o0, nv, nv),
        (z0, -nv, z0, o0, -nv, -nv),
    )
    _, (advantages, returns) = jax.lax.scan(
        _loop,
        carry0,
        (
            jnp.asarray(values, dtype=jnp.float32),
            next_dones,
            next_terms,
            jnp.asarray(rewards, dtype=jnp.float32),
            jnp.asarray(mains, dtype=jnp.bool_),
        ),
        reverse=True,
    )
    targets = jax.lax.stop_gradient(jnp.asarray(values, dtype=jnp.float32) + advantages)
    if upgo:
        advantages = advantages + jnp.asarray(upgo_coef, dtype=jnp.float32) * (
            returns - jnp.asarray(values, dtype=jnp.float32)
        )
    return targets, advantages


def compute_centered_q_control_variate(
    q_sa_all: jnp.ndarray,
    behavior_logits: jnp.ndarray,
    action_mask: jnp.ndarray,
    actions: jnp.ndarray,
    is_opp_greedy: jnp.ndarray,
):
    """Compute exact zero-mean centered Q control variate c_t = q(s_t, a_t) - E_{a~mu_t}[q(s_t, a)].

    Args:
      q_sa_all: [..., A] scalar Q values from privileged Critic Q-head.
      behavior_logits: [..., A] rollout behavior policy logits.
      action_mask: [..., A] bool True for ILLEGAL actions.
      actions: [...] int32 taken actions.
      is_opp_greedy: [...] bool True on --opp-greedy opponent rows where rollout took argmax
        while `behavior_logits` remained soft; forces c_t == 0 identically to avoid bias!
    Returns:
      (q_taken, q_bar, c_t) each with shape [...], float32.
    """
    q_f = jnp.asarray(q_sa_all, dtype=jnp.float32)
    mask_b = jnp.asarray(action_mask, dtype=jnp.bool_)
    lg_m = jnp.where(mask_b, -1e9, jnp.asarray(behavior_logits, dtype=jnp.float32))
    mu = jax.nn.softmax(lg_m, axis=-1)
    mu = jnp.where(mask_b, 0.0, mu)
    mu = mu / jnp.maximum(jnp.sum(mu, axis=-1, keepdims=True), 1e-12)

    q_safe = jnp.where(mask_b, 0.0, q_f)
    q_bar_soft = jnp.sum(mu * q_safe, axis=-1)
    a_idx = jnp.asarray(actions, dtype=jnp.int32)[..., None]
    q_taken = jnp.take_along_axis(q_safe, a_idx, axis=-1)[..., 0]

    greedy_b = jnp.asarray(is_opp_greedy, dtype=jnp.bool_)
    q_bar = jnp.where(greedy_b, q_taken, q_bar_soft)
    c_t = jnp.where(greedy_b, jnp.float32(0.0), q_taken - q_bar_soft)
    return q_taken, q_bar, c_t


def compute_centered_cv_trace(
    c_vals: jnp.ndarray,
    next_dones: jnp.ndarray,
    mains: jnp.ndarray,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> jnp.ndarray:
    """Two-player separated zero-bias VRPO control-variate trace A_t^CV = -Trace_{lambda,gamma}(s_t * c_t).

    Exact structural match to `truncated_gae_sep_dense` for zero-sum alternating two-player games:
    each player's future centered action noise c_k (with sign +1 for self, -1 for opponent) is
    accumulated across opponent segments without decaying self's trace over opponent micro-actions.
    Since E[c_k | I_k] == 0 on every step k >= t, E[A_t^CV | I_t] == 0 to machine precision (<2e-16).
    Note: at acting step t itself, c_t is NOT subtracted from A_t^CV (the actor's own step-t action
    deviation c_t is the signal, while FUTURE steps k > t contribute zero-mean noise to remove!).
    """
    gamma_f = jnp.asarray(gamma, dtype=jnp.float32)
    lam_f = jnp.asarray(gae_lambda, dtype=jnp.float32)
    c_f = jnp.asarray(c_vals, dtype=jnp.float32)

    def _loop(carry, inp):
        (tr1, acc1, disc1), (tr2, acc2, disc2) = carry
        c_t, next_done, main1 = inp
        nd = jnp.asarray(next_done, dtype=jnp.bool_)
        z = jnp.zeros_like(tr1)
        o = jnp.ones_like(disc1)

        tr1 = jnp.where(nd, z, tr1)
        tr2 = jnp.where(nd, z, tr2)
        acc1 = jnp.where(nd, z, acc1)
        acc2 = jnp.where(nd, z, acc2)
        disc1 = jnp.where(nd, o, disc1)
        disc2 = jnp.where(nd, o, disc2)

        # Future control variate strictly AFTER current decision t:
        # acc_p holds future opponent centered noise accumulated since p's next decision;
        # tr_p holds discounted lambda-trace starting at p's next decision.
        cv1_future = -(gamma_f * acc1 + (gamma_f * disc1) * lam_f * tr1)
        cv2_future = -(gamma_f * acc2 + (gamma_f * disc2) * lam_f * tr2)
        cv_out = jnp.where(main1, cv1_future, cv2_future)

        # Now fold step t's centered c_t into carries for earlier steps (< t):
        c_p1 = jnp.where(main1, c_t, -c_t)
        c_p2 = -c_p1
        d1 = gamma_f * disc1
        d2 = gamma_f * disc2

        tot_c1 = c_p1 + gamma_f * acc1
        tot_c2 = c_p2 + gamma_f * acc2
        tr1_cur = tot_c1 + d1 * lam_f * tr1
        tr2_cur = tot_c2 + d2 * lam_f * tr2

        main2 = ~main1
        tr1_n = jnp.where(main1, tr1_cur, tr1)
        acc1_n = jnp.where(main1, z, tot_c1)
        disc1_n = jnp.where(main1, o, d1)

        tr2_n = jnp.where(main2, tr2_cur, tr2)
        acc2_n = jnp.where(main2, z, tot_c2)
        disc2_n = jnp.where(main2, o, d2)

        return ((tr1_n, acc1_n, disc1_n), (tr2_n, acc2_n, disc2_n)), cv_out

    z0 = jnp.zeros_like(c_f[0])
    o0 = jnp.ones_like(c_f[0])
    carry0 = ((z0, z0, o0), (z0, z0, o0))
    _, cv_adv = jax.lax.scan(
        _loop,
        carry0,
        (c_f, jnp.asarray(next_dones, dtype=jnp.bool_), jnp.asarray(mains, dtype=jnp.bool_)),
        reverse=True,
    )
    return cv_adv


def compute_adaptive_beta_star(
    score_x: jnp.ndarray,
    score_z: jnp.ndarray,
    valid_mask: jnp.ndarray,
    axis_name: Optional[str] = None,
) -> jnp.ndarray:
    """Distributed exact variance-minimizing VRPO gate beta* = clip(-Cov(X, Z) / (Var(Z) + 1e-8), 0, 1).

    Reduces local sufficient statistics (sum_x, sum_z, sum_x2, sum_z2, sum_xz, sum_n) via lax.psum
    when `axis_name` is provided (NEVER pmean of local covariances!).
    """
    m = jnp.asarray(valid_mask, dtype=jnp.float32)
    x = jnp.where(m > 0.5, jnp.asarray(score_x, dtype=jnp.float32), 0.0)
    z = jnp.where(m > 0.5, jnp.asarray(score_z, dtype=jnp.float32), 0.0)
    sx = jnp.sum(x)
    sz = jnp.sum(z)
    sxz = jnp.sum(x * z)
    sz2 = jnp.sum(z * z)
    sn = jnp.sum(m)
    if axis_name is not None:
        sx = jax.lax.psum(sx, axis_name=axis_name)
        sz = jax.lax.psum(sz, axis_name=axis_name)
        sxz = jax.lax.psum(sxz, axis_name=axis_name)
        sz2 = jax.lax.psum(sz2, axis_name=axis_name)
        sn = jax.lax.psum(sn, axis_name=axis_name)
    denom = jnp.maximum(sn, 1.0)
    mx = sx / denom
    mz = sz / denom
    cov_xz = sxz / denom - mx * mz
    var_z = jnp.maximum(sz2 / denom - mz * mz, 0.0)
    beta_raw = -cov_xz / (var_z + 1e-8)
    return jnp.clip(jnp.where(sn >= 2.0, beta_raw, 0.0), 0.0, 1.0)


def ema_update_actor_params(reg_params: Any, cur_params: Any, tau: float = 0.008) -> Any:
    """EMA update reg_params <- (1 - tau) * reg_params + tau * cur_params, skipping frozen Embed_0."""
    tau_f = jnp.asarray(tau, dtype=jnp.float32)

    def _upd(path, r, c):
        keys = tuple(getattr(p, "key", str(p)) for p in path)
        if "CardLookup" in keys and "Embed_0" in keys:
            return r
        return r + tau_f * (c - r)

    return jax.tree_util.tree_map_with_path(_upd, reg_params, cur_params)
