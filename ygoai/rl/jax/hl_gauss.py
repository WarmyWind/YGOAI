"""Histogram Loss with Gaussian target smoothing (HL-Gauss) in FP32."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class HLGaussTransform:
    v_min: float = -1.2
    v_max: float = 1.2
    num_bins: int = 51
    sigma_ratio: float = 0.75

    @property
    def bin_width(self) -> float:
        return (self.v_max - self.v_min) / float(self.num_bins)

    @property
    def sigma(self) -> float:
        return self.sigma_ratio * self.bin_width

    @property
    def support(self) -> jnp.ndarray:
        return jnp.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=jnp.float32)

    @property
    def centers(self) -> jnp.ndarray:
        s = self.support
        return 0.5 * (s[:-1] + s[1:])

    def transform_to_probs(self, target: jnp.ndarray) -> jnp.ndarray:
        target = jnp.asarray(target, dtype=jnp.float32)
        target = jnp.clip(target, self.v_min, self.v_max)
        support = self.support
        # Reshape support to broadcast against target's trailing axis
        bshape = (1,) * target.ndim + (self.num_bins + 1,)
        support_b = jnp.reshape(support, bshape)
        denom = jnp.sqrt(2.0) * self.sigma
        cdf = jax.scipy.special.erf((support_b - target[..., None]) / denom)
        probs = cdf[..., 1:] - cdf[..., :-1]
        probs = jnp.maximum(probs, 0.0)
        probs_sum = jnp.sum(probs, axis=-1, keepdims=True)
        probs = probs / jnp.maximum(probs_sum, 1e-12)
        return probs

    def logits_to_value(self, logits: jnp.ndarray) -> jnp.ndarray:
        logits_f32 = jnp.asarray(logits, dtype=jnp.float32)
        probs = jax.nn.softmax(logits_f32, axis=-1)
        centers = self.centers
        return jnp.sum(probs * centers, axis=-1)

    def loss(self, logits: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
        logits_f32 = jnp.asarray(logits, dtype=jnp.float32)
        target_probs = jax.lax.stop_gradient(self.transform_to_probs(target))
        log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
        return -jnp.sum(target_probs * log_probs, axis=-1)
