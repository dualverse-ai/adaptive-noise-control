"""Shared primitives for Adaptive Noise Control (ANC).

The functions in this module are deliberately small and side-effect free.  They
are used by all three trainers and make the variance convention explicit:
``variance(z)`` is the conditional variance of a bipolar stochastic unit,
``4 p (1-p)``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class RunningMoments(NamedTuple):
    mean: jax.Array
    variance: jax.Array


def preactivation_normalize(raw: jax.Array, moments: RunningMoments | None = None,
                           *, eps: float = 1e-4) -> tuple[jax.Array, RunningMoments]:
    """Normalize the last axis and return normalized values and moments."""
    axes = tuple(range(raw.ndim - 1))
    mean = jnp.mean(raw, axis=axes)
    variance = jnp.maximum(jnp.mean((raw - mean) ** 2, axis=axes), eps)
    normalized = (raw - mean) / jnp.sqrt(variance)
    return normalized, RunningMoments(mean, variance)


def update_running_moments(old: RunningMoments, batch: RunningMoments,
                           rate: float = 0.05) -> RunningMoments:
    """Exponential update used for deterministic evaluation."""
    return RunningMoments((1 - rate) * old.mean + rate * batch.mean,
                          (1 - rate) * old.variance + rate * batch.variance)


def bipolar_probability(z: jax.Array, temperature: jax.Array | float) -> jax.Array:
    return jax.nn.sigmoid(z / jnp.maximum(temperature, 1e-6))


def conditional_variance(z: jax.Array, temperature: jax.Array | float) -> jax.Array:
    """Return ``Var(h | z)`` for a bipolar Bernoulli-sigmoid unit."""
    p = bipolar_probability(z, temperature)
    return 4.0 * p * (1.0 - p)


def sample_binary(z: jax.Array, temperature: jax.Array | float, key: jax.Array,
                  *, unipolar: bool = False, deterministic: bool = False) -> jax.Array:
    """Sample a logistic Bernoulli unit as bipolar or unipolar output."""
    p = bipolar_probability(z, temperature)
    draw = (p >= 0.5) if deterministic else jax.random.bernoulli(key, p)
    if unipolar:
        return draw.astype(z.dtype)
    return 2.0 * draw.astype(z.dtype) - 1.0


def sample_binary_with_gradient(z: jax.Array, temperature: jax.Array | float, key: jax.Array,
                                *, unipolar: bool = False,
                                deterministic: bool = False) -> jax.Array:
    """Sample a unit while carrying the Bernoulli expectation in its tangent."""
    draw = sample_binary(z, temperature, key, unipolar=unipolar, deterministic=deterministic)
    if deterministic:
        return draw
    expectation = bipolar_probability(z, temperature)
    expectation = expectation if unipolar else 2.0 * expectation - 1.0
    return draw + jax.lax.stop_gradient(expectation - draw)


def score_function(z: jax.Array, output: jax.Array,
                   temperature: jax.Array | float) -> jax.Array:
    """Logistic score ``d log p(output|z) / dz`` for bipolar outputs."""
    signed = output * z / jnp.maximum(temperature, 1e-6)
    return output * jax.nn.sigmoid(-signed) / jnp.maximum(temperature, 1e-6)


def homeostatic_temperature(temperature: jax.Array, measured_variance: jax.Array,
                            target_variance: jax.Array | float, *, gain: float = 0.25,
                            eps: float = 2e-4, minimum: float = 1e-4,
                            maximum: float = 100.0) -> jax.Array:
    """Move temperature toward a target conditional output variance."""
    ratio = (jnp.asarray(target_variance) + eps) / (measured_variance + eps)
    correction = jnp.clip(jnp.log(jnp.maximum(ratio, 1e-8)), -1.0, 1.0)
    return jnp.clip(temperature * jnp.exp(gain * correction), minimum, maximum)


def quantize_xnor(weights: jax.Array, *, axis: tuple[int, ...] | None = None
                  ) -> tuple[jax.Array, jax.Array]:
    """XNOR-Net per-output scale and sign quantization."""
    if axis is None:
        axis = tuple(range(weights.ndim - 1))
    scale = jnp.maximum(jnp.mean(jnp.abs(weights), axis=axis, keepdims=True), 1e-8)
    quantized = jnp.where(weights >= 0, 1.0, -1.0) * scale
    return quantized, scale


def straight_through_quantize(weights: jax.Array) -> jax.Array:
    quantized, _ = quantize_xnor(weights)
    return weights + jax.lax.stop_gradient(quantized - weights)


def local_reward(message: jax.Array, hidden: jax.Array, *, residual_scale: float = 1.0,
                 unipolar: bool = False) -> jax.Array:
    centered = hidden - 0.5 if unipolar else hidden
    return residual_scale * centered * message


def layer_rms_normalize(value: jax.Array, eps: float = 1e-6) -> jax.Array:
    rms = jnp.sqrt(jnp.mean(value * value) + eps)
    return value / rms


def dual_clip_factor(ratio: jax.Array, advantage: jax.Array, clip: float = 0.2,
                     ratio_cap: float = 2.0) -> jax.Array:
    """Dual-clip PPO multiplier used for raw-pixel Atari."""
    clipped = jnp.clip(ratio, 1.0 - clip, 1.0 + clip)
    outside = (advantage < 0) & (ratio > ratio_cap)
    return jnp.where(outside, 0.0, jnp.minimum(ratio * advantage, clipped * advantage))
