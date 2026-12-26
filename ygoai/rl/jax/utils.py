from typing import Any, Callable

import jax
import jax.numpy as jnp

from flax import core, struct
from flax.linen.fp8_ops import OVERWRITE_WITH_GRADIENT

import optax

import numpy as np


def masked_mean(x, valid):
    x = jnp.where(valid, x, jnp.zeros_like(x))
    return x.sum() / valid.sum()


def masked_normalize(x, valid, eps=1e-8):
    valid_f = jnp.asarray(valid, dtype=jnp.float32)
    x = jnp.where(valid_f > 0.5, x, jnp.zeros_like(x))
    n = jnp.maximum(valid_f.sum(), 1.0)
    mean = x.sum() / n
    variance = jnp.where(valid_f > 0.5, jnp.square(x - mean), jnp.zeros_like(x)).sum() / n
    return (x - mean) / jnp.sqrt(variance + eps)


def categorical_sample(logits, key):
    # sample action: Gumbel-softmax trick
    # see https://stats.stackexchange.com/questions/359442/sampling-from-a-categorical-distribution
    key, subkey = jax.random.split(key)
    u = jax.random.uniform(subkey, shape=logits.shape)
    action = jnp.argmax(logits - jnp.log(-jnp.log(u)), axis=-1)
    return action, key


class RunningMeanStd:
    """Tracks the mean, variance and count of values."""

    # https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    def __init__(self, epsilon=1e-4, shape=()):
        """Tracks the mean, variance and count of values."""
        self.mean = np.zeros(shape, "float64")
        self.var = np.ones(shape, "float64")
        self.count = epsilon

    def update(self, x):
        """Updates the mean, var and count from a batch of samples."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        """Updates from batch mean, variance and count moments."""
        self.mean, self.var, self.count = update_mean_var_count_from_moments(
            self.mean, self.var, self.count, batch_mean, batch_var, batch_count
        )


def update_mean_var_count_from_moments(
    mean, var, count, batch_mean, batch_var, batch_count
):
    """Updates the mean, var and count using the previous mean, var, count and batch values."""
    delta = batch_mean - mean
    tot_count = count + batch_count

    new_mean = mean + delta * batch_count / tot_count
    m_a = var * count
    m_b = batch_var * batch_count
    M2 = m_a + m_b + np.square(delta) * count * batch_count / tot_count
    new_var = M2 / tot_count
    new_count = tot_count

    return new_mean, new_var, new_count


class TrainState(struct.PyTreeNode):
    step: int
    apply_fn: Callable = struct.field(pytree_node=False)
    params: core.FrozenDict[str, Any] = struct.field(pytree_node=True)
    tx: optax.GradientTransformation = struct.field(pytree_node=False)
    opt_state: optax.OptState = struct.field(pytree_node=True)
    batch_stats: core.FrozenDict[str, Any] = struct.field(pytree_node=True)

    def apply_gradients(self, *, grads, **kwargs):
        """Updates ``step``, ``params``, ``opt_state`` and ``**kwargs`` in return value.

        Note that internally this function calls ``.tx.update()`` followed by a call
        to ``optax.apply_updates()`` to update ``params`` and ``opt_state``.

        Args:
            grads: Gradients that have the same pytree structure as ``.params``.
            **kwargs: Additional dataclass attributes that should be ``.replace()``-ed.

        Returns:
            An updated instance of ``self`` with ``step`` incremented by one, ``params``
            and ``opt_state`` updated by applying ``grads``, and additional attributes
            replaced as specified by ``kwargs``.
        """
        if OVERWRITE_WITH_GRADIENT in grads:
            grads_with_opt = grads['params']
            params_with_opt = self.params['params']
        else:
            grads_with_opt = grads
            params_with_opt = self.params

        updates, new_opt_state = self.tx.update(
            grads_with_opt, self.opt_state, params_with_opt
        )
        new_params_with_opt = optax.apply_updates(params_with_opt, updates)

        # As implied by the OWG name, the gradients are used directly to update the
        # parameters.
        if OVERWRITE_WITH_GRADIENT in grads:
            new_params = {
                'params': new_params_with_opt,
                OVERWRITE_WITH_GRADIENT: grads[OVERWRITE_WITH_GRADIENT],
            }
        else:
            new_params = new_params_with_opt
            return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    @classmethod
    def create(cls, *, apply_fn, params, tx, **kwargs):
        """Creates a new instance with ``step=0`` and initialized ``opt_state``."""
        # We exclude OWG params when present because they do not need opt states.
        params_with_opt = (
            params['params'] if OVERWRITE_WITH_GRADIENT in params else params
        )
        opt_state = tx.init(params_with_opt)
        return cls(
            step=0,
            apply_fn=apply_fn,
            params=params,
            tx=tx,
            opt_state=opt_state,
            **kwargs,
        )


def compute_logit_reg(
    logits,
    valid_mask,
    row_mask,
    z_coef: float = 0.0,
    exc_coef: float = 0.0,
    exc_margin: float = 12.0,
    exc_clamp: float = 80.0,
):
    """Soft logit regularization (z-loss + clamped centered-excess L2) and stats in float32."""
    z = logits.astype(jnp.float32)
    vb = valid_mask.astype(jnp.bool_)
    vf = vb.astype(jnp.float32)
    n_v = jnp.sum(vf, axis=-1)
    active = (row_mask.astype(jnp.float32) > 0.5) & (n_v > 0.5)
    n_act = jnp.maximum(jnp.sum(active.astype(jnp.float32)), 1.0)
    n_v_safe = jnp.maximum(n_v, 1.0)

    z_zero = jnp.where(vb, z, 0.0)
    z_for_lse = jnp.where(vb, z_zero, -1e9)
    lse = jax.nn.logsumexp(z_for_lse, axis=-1)
    lse = jnp.where(active, jnp.clip(lse, -200.0, 200.0), 0.0)
    lse_sq_m = jnp.sum(lse * lse) / n_act

    z_mean = jnp.sum(z_zero, axis=-1, keepdims=True) / n_v_safe[:, None]
    diff = jnp.where(vb, z_zero - z_mean, 0.0)
    exc = jnp.minimum(jax.nn.relu(jnp.abs(diff) - float(exc_margin)), float(exc_clamp))
    exc_row = jnp.sum(jnp.where(vb, exc * exc, 0.0), axis=-1) / n_v_safe
    exc_m = jnp.sum(jnp.where(active, exc_row, 0.0)) / n_act

    var_row = jnp.sum(jnp.where(vb, diff * diff, 0.0), axis=-1) / n_v_safe
    var_m = jax.lax.stop_gradient(jnp.sum(jnp.where(active, var_row, 0.0)) / n_act)
    abs_max = jax.lax.stop_gradient(jnp.max(jnp.where(vb & active[:, None], jnp.abs(z_zero), 0.0)))
    reg_loss = float(z_coef) * lse_sq_m + float(exc_coef) * exc_m
    return reg_loss, abs_max, var_m, jax.lax.stop_gradient(lse_sq_m)
