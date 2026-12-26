"""Zero-sum alternating-player Potential-Based Reward Shaping (PBRS)."""
import jax
import jax.numpy as jnp


def compute_state_potential(obs_global: jnp.ndarray, obs_cards: jnp.ndarray = None) -> jnp.ndarray:
    """Strictly antisymmetric potential Phi(s, to_play) in (-0.25, 0.25) from public global/card features."""
    g = jnp.asarray(obs_global, dtype=jnp.float32)
    me_lp = g[..., 0] * 256.0 + g[..., 1]
    op_lp = g[..., 2] * 256.0 + g[..., 3]
    lp_diff = (jnp.clip(me_lp, 0.0, 16000.0) - jnp.clip(op_lp, 0.0, 16000.0)) / 8000.0

    hand_diff = (g[..., 9] - g[..., 16]) / 6.0
    if obs_cards is not None:
        c = jnp.asarray(obs_cards, dtype=jnp.int32)
        loc = c[..., 2]
        owner = c[..., 4]
        ov = c[..., 6]
        non_ov = (ov == 0)
        my_mon = jnp.sum(((loc == 3) & (owner == 0) & non_ov).astype(jnp.float32), axis=-1)
        op_mon = jnp.sum(((loc == 3) & (owner == 1) & non_ov).astype(jnp.float32), axis=-1)
        my_st = jnp.sum(((loc == 4) & (owner == 0) & non_ov).astype(jnp.float32), axis=-1)
        op_st = jnp.sum(((loc == 4) & (owner == 1) & non_ov).astype(jnp.float32), axis=-1)
        mzone_diff = (my_mon - op_mon) / 5.0
        szone_diff = (my_st - op_st) / 5.0
    else:
        mzone_diff = (g[..., 10] - g[..., 17]) / 5.0
        szone_diff = (g[..., 11] - g[..., 18]) / 5.0
    grave_diff = jnp.tanh((g[..., 12] - g[..., 19]) / 10.0)

    raw_score = (
        0.60 * lp_diff
        + 0.50 * hand_diff
        + 0.80 * mzone_diff
        + 0.50 * szone_diff
        + 0.20 * grave_diff
    )
    return 0.25 * jnp.tanh(0.8 * raw_score)


def compute_pbrs_rewards(
    raw_rewards: jnp.ndarray,
    potentials: jnp.ndarray,
    next_potential: jnp.ndarray,
    mains: jnp.ndarray,
    next_main: jnp.ndarray,
    next_dones: jnp.ndarray,
    gamma: float = 1.0,
    coef: float = 0.15,
    next_truncs: jnp.ndarray = None,
) -> jnp.ndarray:
    """Compute telescoping alternating-player PBRS shaped rewards (time-major: T, B)."""
    raw_rewards = jnp.asarray(raw_rewards, dtype=jnp.float32)
    potentials = jnp.asarray(potentials, dtype=jnp.float32)
    next_potential = jnp.asarray(next_potential, dtype=jnp.float32)

    shifted_potentials = jnp.concatenate([potentials[1:], next_potential[None, :]], axis=0)
    shifted_mains = jnp.concatenate([mains[1:], next_main[None, :]], axis=0)
    same_player = (mains == shifted_mains)
    sign = jnp.where(same_player, 1.0, -1.0)
    # Zero out next potential at episode boundary so reset state's potential never leaks across games
    not_done = 1.0 - jnp.asarray(next_dones, dtype=jnp.float32)
    # Wait: if truncated at boundary, cancel shaping at that step so truncated delta_t stays clean
    shaping = jnp.asarray(coef, dtype=jnp.float32) * (
        jnp.asarray(gamma, dtype=jnp.float32) * sign * shifted_potentials * not_done - potentials
    )
    if next_truncs is not None:
        shaping = jnp.where(jnp.asarray(next_truncs, dtype=jnp.bool_), 0.0, shaping)
    return raw_rewards + jax.lax.stop_gradient(shaping)
