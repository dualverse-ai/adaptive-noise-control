"""Supervised image-classification trainers for the ANC paper methods."""

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import datasets


METHODS = (
    "wm_anc",
    "wm_anc_binary",
    "backprop",
    "ste",
    "plain_wm",
    "pure_reinforce",
)
WM_METHODS = ("wm_anc", "wm_anc_binary", "plain_wm", "pure_reinforce")
CONV_GAP_STAGES = {
    2: (1, 1),
    4: (1, 1, 2),
    8: (2, 3, 3),
    16: (4, 6, 6),
    32: (8, 12, 12),
}
NHWC = ("NHWC", "HWIO", "NHWC")


@dataclass(frozen=True)
class Config:
    dataset: str = "mnist"
    method: str = "wm_anc"
    arch: str = "conv_gap"
    data_dir: str | None = None
    out: str = "."
    seed: int = 0
    depth: int = 8
    filters: int = 64
    width: int = 2048
    dense_layers: int = 0
    epochs: int = 100
    batch_size: int = 16
    eval_batch_size: int = 256
    lr: float = 0.001
    lr_schedule: str = "cosine"
    matmul_precision: str = "bf16"
    grad_accum: int = 1
    grad_clip: float = 0.0
    weight_decay: float = 0.03
    head_weight_decay: float = 0.03
    l1_lr_scale: float = 0.3
    head_lr_mult: float = 0.5
    label_smoothing: float = 0.1
    dropout_rate: float = 0.2
    var_target_start: float = 0.24
    var_target_end: float = 0.06
    homeo_start_frac: float = 0.10
    homeo_end_frac: float = 0.85
    sigma_init: float = 0.5
    sigma_max: float = 10000.0
    preact_norm: bool = True
    skip_connections: bool = True
    unipolar: bool = False
    fixed_temp: bool = False
    binary_weights: bool = False
    post_linear_skip: bool = False
    pool_mode: str = "avg"
    augment: bool = False
    augment_padding: str = "reflect"
    stoch_eval_draws: int = 16
    eval_every: int = 5
    eval_final_epochs: int = 10

    @property
    def wm(self):
        return self.method in WM_METHODS

    @property
    def batch_preact_norm(self):
        return self.wm and self.preact_norm and self.method != "plain_wm"

    @property
    def norm(self):
        return self.batch_preact_norm or self.method in ("backprop", "ste")

    @property
    def binary(self):
        return self.wm or self.method == "ste"

    @property
    def stochastic(self):
        return self.wm

    @property
    def uses_binary_weights(self):
        return self.binary_weights or self.method == "wm_anc_binary"

    @property
    def uses_unipolar(self):
        return self.unipolar or self.method == "plain_wm"

    @property
    def uses_fixed_temp(self):
        return self.fixed_temp or self.method == "plain_wm"


class Layer(NamedTuple):
    input_shape: tuple
    output_shape: tuple
    weight_shape: tuple
    stride: int
    transform: str
    alpha: float
    pool_output: bool = False
    skip_scale: float = 0.0
    pooled_input: bool = False

    @property
    def stream_shape(self):
        if self.pool_output:
            height, width, channels = self.output_shape
            return height // 2, width // 2, channels
        return self.output_shape


def conv_gap_stages(depth):
    try:
        return CONV_GAP_STAGES[depth]
    except KeyError:
        supported = ", ".join(map(str, CONV_GAP_STAGES))
        raise ValueError(f"depth must be one of {supported} (got {depth})") from None


def architecture(cfg, image_shape):
    """Build the paper's three-stage convolutional trunk and GAP head."""
    depth = 8 if cfg.arch == "conv8_gap" else cfg.depth
    stages = conv_gap_stages(depth)
    pool_after = tuple(sum(stages[:index]) - 1 for index in range(1, len(stages)))
    multipliers = tuple(
        2 ** stage for stage, count in enumerate(stages) for _ in range(count)
    )
    layers = []
    shape = image_shape
    for index, multiplier in enumerate(multipliers):
        channels = cfg.filters * multiplier
        output = (*shape[:2], channels)
        skip_scale = (
            (1.0 if index == 1 else 1 / math.sqrt(2))
            if cfg.post_linear_skip and index in (1, 3, 4, 6, 7)
            and shape == output and cfg.skip_connections else 0.0
        )
        layer = Layer(
            shape,
            output,
            (3, 3, shape[-1], channels),
            1,
            "",
            1.0,
            index in pool_after,
            skip_scale,
            index > 0 and layers[-1].pool_output if layers else False,
        )
        layers.append(layer)
        shape = layer.stream_shape

    dense_count = cfg.dense_layers
    transform = "gmp" if dense_count and cfg.uses_binary_weights and cfg.pool_mode == "max" else "gap"
    if dense_count == 0:
        transform = "gap"
    for index in range(dense_count):
        fan_in = shape[-1] if transform in ("gap", "gmp") else math.prod(shape)
        alpha = 1.0 if index == 0 else 1 / math.sqrt(dense_count - 1)
        layer = Layer(shape, (cfg.width,), (fan_in, cfg.width), 0, transform, alpha)
        layers.append(layer)
        shape, transform = (cfg.width,), ""
    layers.append(Layer(shape, (10,), (shape[-1], 10), 0, transform, 1.0))
    return tuple(layers)


class Params(NamedTuple):
    w: jax.Array
    b: jax.Array


class Stats(NamedTuple):
    mean: jax.Array
    second: jax.Array


class Adam(NamedTuple):
    m: Params
    v: Params
    count: jax.Array


class Optimizer(NamedTuple):
    adam: Adam
    total: Params
    count: jax.Array


class Hidden(NamedTuple):
    params: Params
    stats: Stats
    sigma: jax.Array
    variance: jax.Array


class WMState(NamedTuple):
    hidden: tuple
    head: Params
    optimizers: tuple


class BPState(NamedTuple):
    params: tuple
    stats: tuple
    optimizers: tuple


class Trace(NamedTuple):
    x: jax.Array
    spin: jax.Array
    score: jax.Array
    std: jax.Array
    mask: jax.Array
    z_hat: jax.Array | tuple = ()
    pool_source: jax.Array | tuple = ()


def zeros(params):
    return jax.tree_util.tree_map(jnp.zeros_like, params)


def init(cfg, layers, key):
    params, stats, hidden, optimizers = [], [], [], []
    keys = random.split(key, len(layers))
    for index, (layer, subkey) in enumerate(zip(layers, keys)):
        is_hidden = index < len(layers) - 1
        scale = math.sqrt((1 if cfg.binary or not is_hidden else 2) / math.prod(layer.weight_shape[:-1]))
        if is_hidden and not layer.stride and not layer.transform:
            scale /= math.sqrt(1 + layer.alpha ** 2)
        weight = scale * random.normal(subkey, layer.weight_shape, dtype=jnp.float32)
        bias = jnp.zeros(layer.output_shape[-1], dtype=jnp.float32)
        params.append(Params(weight, bias))
        layer_stats = Stats(jnp.zeros_like(bias), jnp.ones_like(bias))
        stats.append(layer_stats)
        adam = Adam(zeros(params[-1]), zeros(params[-1]), jnp.int32(0))
        total = zeros(params[-1]) if cfg.wm and cfg.grad_accum > 1 else Params((), ())
        optimizers.append(Optimizer(adam, total, jnp.int32(0)))
        if is_hidden and cfg.wm:
            hidden.append(Hidden(params[-1], layer_stats, jnp.full_like(bias, cfg.sigma_init),
                                 jnp.zeros_like(bias)))
    if cfg.wm:
        return WMState(tuple(hidden), params[-1], tuple(optimizers))
    return BPState(tuple(params), tuple(stats[:-1]), tuple(optimizers))


def operators(cfg, *, force_fp32=False):
    dtype = (jnp.bfloat16 if cfg.matmul_precision == "bf16"
             and not cfg.uses_binary_weights and not force_fp32
             else jnp.float32)
    precision = lax.Precision.HIGHEST if dtype == jnp.float32 else None

    def dot(left, right):
        return jnp.matmul(left.astype(dtype), right.astype(dtype), precision=precision,
                          preferred_element_type=jnp.float32)

    def conv(left, right, stride, padding, lhs_dilation=None, rhs_dilation=None):
        return lax.conv_general_dilated(
            left.astype(dtype), right.astype(dtype), (stride, stride), padding,
            lhs_dilation=lhs_dilation, rhs_dilation=rhs_dilation,
            dimension_numbers=NHWC, precision=precision,
            preferred_element_type=jnp.float32,
        )

    return dot, conv


def average_pool(images):
    batch, height, width, channels = images.shape
    images = images[:, :height // 2 * 2, :width // 2 * 2]
    return images.reshape(batch, height // 2, 2, width // 2, 2, channels).mean(axis=(2, 4))


def pool_blocks(images):
    batch, height, width, channels = images.shape
    images = images[:, :height // 2 * 2, :width // 2 * 2]
    return images.reshape(batch, height // 2, 2, width // 2, 2, channels)


def pool_forward(images, mode):
    return pool_blocks(images).max(axis=(2, 4)) if mode == "max" else average_pool(images)


def pool_relay(credit, source):
    batch, height, width, channels = source.shape
    blocks = pool_blocks(source)
    winners = blocks == blocks.max(axis=(2, 4), keepdims=True)
    shares = credit[:, :, None, :, None, :] / winners.sum(axis=(2, 4), keepdims=True)
    pixels = (winners * shares).reshape(batch, height // 2 * 2, width // 2 * 2, channels)
    return jnp.pad(pixels, ((0, 0), (0, height % 2), (0, width % 2), (0, 0)))


def average_pool_relay(credit, shape):
    height, width, channels = shape
    blocks = credit.reshape(credit.shape[0], height // 2, width // 2, channels) * 0.25
    pixels = blocks.repeat(2, axis=1).repeat(2, axis=2)
    return jnp.pad(pixels, ((0, 0), (0, height % 2), (0, width % 2), (0, 0)))


def flatten(images, layer, pool_mode="avg"):
    if layer.transform == "gap":
        return images.mean(axis=(1, 2), dtype=jnp.float32)
    if layer.transform == "gmp":
        return images.max(axis=(1, 2))
    if layer.transform == "pool":
        images = pool_forward(images, pool_mode)
    return images.reshape(images.shape[0], -1) if layer.transform else images


def unflatten(factor, layer, pool_source=()):
    if layer.transform == "gap":
        height, width, channels = layer.input_shape
        return jnp.broadcast_to(factor[:, None, None, :] / (height * width),
                                (factor.shape[0], height, width, channels))
    if layer.transform == "gmp":
        winners = pool_source == pool_source.max(axis=(1, 2), keepdims=True)
        return winners * (factor[:, None, None, :] / winners.sum(axis=(1, 2), keepdims=True))
    if layer.transform == "pool":
        if isinstance(pool_source, tuple):
            return average_pool_relay(factor, layer.input_shape)
        return pool_relay(factor, pool_source)
    return factor.reshape((factor.shape[0], *layer.input_shape))


def linear(images, weight, layer, ops):
    dot, conv = ops
    return conv(images, weight, layer.stride, "SAME") if layer.stride else dot(images, weight)


@jax.custom_jvp
def xnor_linear(images, weight):
    image_sign = jnp.where(images >= 0.0, 1, -1).astype(jnp.int8)
    weight_sign = jnp.where(weight >= 0.0, 1, -1).astype(jnp.int8)
    dots = lax.dot_general(
        image_sign, weight_sign,
        (((images.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    return dots.astype(weight.dtype) * jnp.abs(weight[:, 0])


@xnor_linear.defjvp
def xnor_linear_jvp(primals, tangents):
    images, weight = primals
    image_tangent, weight_tangent = tangents
    return xnor_linear(images, weight), image_tangent @ weight.T + images @ weight_tangent.T


def binarize_weight(weight, active):
    if not active:
        return weight
    axes = tuple(range(weight.ndim - 1))
    scale = jnp.maximum(jnp.mean(jnp.abs(weight), axis=axes, keepdims=True), 1e-8)
    return jnp.where(weight >= 0.0, 1.0, -1.0).astype(weight.dtype) * scale


def same_padding(layer):
    totals = ((output - 1) * layer.stride + 3 - size
              for size, output in zip(layer.input_shape[:2], layer.output_shape[:2]))
    return tuple((total // 2, total - total // 2) for total in totals)


def binary_contraction(index, layer, cfg):
    if not (cfg.uses_binary_weights and not cfg.uses_unipolar and index > 0):
        return False
    if not cfg.post_linear_skip and (cfg.skip_connections and layer.stride or not layer.stride):
        return False
    return cfg.pool_mode == "max" or (
        not layer.pooled_input and layer.transform not in ("gap", "gmp", "pool")
    )


def hidden_linear(images, weight, index, layer, cfg, ops):
    if not binary_contraction(index, layer, cfg):
        return linear(images, weight, layer, ops)
    if not layer.stride:
        return xnor_linear(images, weight.T)
    padding = same_padding(layer)
    padded = jnp.pad(images, ((0, 0), *padding, (0, 0)), constant_values=-1)
    height, width, _ = layer.output_shape
    stride = layer.stride
    windows = jnp.concatenate([
        padded[:, dy:dy + height * stride:stride, dx:dx + width * stride:stride, :]
        for dy in range(3) for dx in range(3)
    ], axis=-1)
    return xnor_linear(windows, weight.reshape(-1, weight.shape[-1]).T)


def weight_contraction(factor, images, layer, ops, *, binary=False):
    dot, conv = ops
    if layer.stride:
        padding = same_padding(layer)
        if binary:
            images = jnp.pad(images, ((0, 0), *padding, (0, 0)), constant_values=-1)
            padding = "VALID"
        gradient = conv(images.transpose(3, 1, 2, 0), factor.transpose(1, 2, 0, 3), 1,
                        padding, rhs_dilation=(layer.stride,) * 2)
        return gradient.transpose(1, 2, 0, 3)
    return dot(images.T, factor)


def contract(factor, images, mask, layer, ops, *, binary=False):
    weight = weight_contraction(factor, images, layer, ops, binary=binary)
    count = jnp.maximum(mask.sum(), 1)
    bias = factor.sum(axis=tuple(range(factor.ndim - 1))) / count
    return Params(weight / count, bias)


def relay(factor, weight, layer, ops, pool_source=()):
    dot, conv = ops
    if layer.stride:
        padding = tuple((2 - lower, size - (output - 1) * layer.stride - 1 + lower)
                        for (lower, _), size, output in zip(same_padding(layer),
                                                           layer.input_shape, layer.output_shape))
        return conv(factor, weight[::-1, ::-1].swapaxes(2, 3), 1, padding,
                    lhs_dilation=(layer.stride,) * 2)
    return unflatten(dot(factor, weight.T), layer, pool_source)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def bp_bf16_linear(images, weight, layer, ops):
    return linear(images, weight, layer, ops)


def bp_bf16_linear_fwd(images, weight, layer, ops):
    images_bf16 = images.astype(jnp.bfloat16)
    weight_bf16 = weight.astype(jnp.bfloat16)
    return linear(images_bf16, weight_bf16, layer, ops), (images_bf16, weight_bf16)


def bp_bf16_linear_bwd(layer, ops, saved, factor):
    images, weight = saved
    factor_bf16 = factor.astype(jnp.bfloat16)
    image_gradient = (relay(factor_bf16, weight, layer, ops) if layer.stride
                      else ops[0](factor_bf16, weight.T))
    weight_gradient = weight_contraction(factor_bf16, images, layer, ops)
    return image_gradient, weight_gradient


bp_bf16_linear.defvjp(bp_bf16_linear_fwd, bp_bf16_linear_bwd)


def batch_mask(mask, value):
    return mask.reshape((mask.size,) + (1,) * (value.ndim - 1))


def channel_mean(value, mask):
    spatial_size = math.prod(value.shape[1:-1])
    return (value * batch_mask(mask, value)).sum(axis=tuple(range(value.ndim - 1))) / jnp.maximum(
        mask.sum() * spatial_size, 1
    )


def preactivation(raw, bias, stats, enabled, *, var_mode=False):
    if not enabled:
        return raw + bias, jnp.ones_like(bias)
    variance = stats.second if var_mode else stats.second - stats.mean ** 2
    std = jnp.sqrt(jnp.maximum(variance, 1e-4))
    return (raw - stats.mean) / std + bias, std


def update_stats(stats, raw, mask, *, batch_mean=None, batch_var=None):
    if batch_mean is not None:
        return Stats(0.9 * stats.mean + 0.1 * batch_mean,
                     0.9 * stats.second + 0.1 * batch_var)
    mean = channel_mean(raw, mask)
    return Stats(0.95 * stats.mean + 0.05 * mean,
                 0.95 * stats.second + 0.05 * channel_mean(raw ** 2, mask))


def batch_standardize(raw, mask):
    mean = channel_mean(raw, mask)
    centered = raw - mean
    variance = jnp.maximum(channel_mean(centered ** 2, mask), 1e-4)
    std = jnp.sqrt(variance)
    return centered / std, std, mean, variance


def training_preactivation(raw, bias, stats, mask, cfg):
    if cfg.batch_preact_norm:
        z_hat, std, mean, variance = batch_standardize(raw, mask)
        return z_hat + bias, std, update_stats(stats, raw, mask,
                                               batch_mean=mean, batch_var=variance)
    z, std = preactivation(raw, bias, stats, cfg.norm)
    return z, std, update_stats(stats, raw, mask) if cfg.norm else stats


def sign(value):
    return jnp.where(value >= 0, 1.0, -1.0)


@jax.custom_jvp
def ste(value):
    return sign(value)


@ste.defjvp
def ste_jvp(primals, tangents):
    (value,), (tangent,) = primals, tangents
    return sign(value), tangent * (jnp.abs(value) <= 1)


def binary_activation(value, unipolar=False):
    return (value > 0).astype(value.dtype) if unipolar else sign(value)


def noisy_sign(value, sigma, key, unipolar=False):
    noise = random.logistic(key, value.shape, dtype=value.dtype)
    return binary_activation(value + sigma * noise, unipolar)


def signed_activation(value, cfg):
    return 2 * value - 1 if cfg.uses_unipolar else value


def credit_activation(value, cfg):
    return value - 0.5 if cfg.uses_unipolar else value


def score(value, spin, sigma):
    normalized = spin * value / sigma
    return spin * jax.nn.sigmoid(-normalized) / sigma


def activation_variance(value, sigma):
    tail = jax.nn.sigmoid(-jnp.abs(value / sigma))
    return 4 * tail * (1 - tail)


def homeostasis(sigma, variance, target, *, sigma_max=100.0):
    ratio = (target * 0.5 + 1e-4) / (variance * 0.5 + 1e-4)
    return jnp.clip(sigma * jnp.exp(0.25 * jnp.clip(jnp.log(ratio), -1, 1)),
                    1e-4, sigma_max)


def residual_layer(layer, cfg):
    if not cfg.skip_connections or cfg.post_linear_skip:
        return False
    if layer.stride:
        return layer.input_shape == layer.output_shape
    return not layer.transform and layer.input_shape == layer.output_shape


def wm_stream_dtype(layer, cfg):
    if (cfg.matmul_precision == "bf16" and not cfg.uses_binary_weights
            and not (layer.pool_output or residual_layer(layer, cfg))):
        return jnp.bfloat16
    return jnp.float32


def next_stream(images, hidden, layer, cfg):
    stream = images.astype(hidden.dtype) + layer.alpha * hidden if residual_layer(layer, cfg) else hidden
    return pool_forward(stream, cfg.pool_mode) if layer.pool_output else stream


def stream_credit(credit, layer, cfg, source=()):
    if not layer.pool_output:
        return credit
    if cfg.pool_mode == "max":
        return pool_relay(credit, source)
    return average_pool_relay(credit, layer.output_shape)


def skip_preactivation(value, stream, layer):
    return value + layer.skip_scale * stream if layer.skip_scale else value


def stage_stream(stream, hidden, layer, cfg):
    if not cfg.post_linear_skip or not layer.stride or layer.pool_output:
        return None
    return stream + hidden if layer.skip_scale else hidden


def head_input(images, stream, cfg):
    return stream / math.sqrt(3) if cfg.post_linear_skip and cfg.dense_layers == 0 else images


def wm_forward(hidden, images, mask, key, target_variance, layer, cfg, ops,
               *, index=0, stream=None):
    presynaptic = flatten(images, layer, cfg.pool_mode)
    weight = binarize_weight(hidden.params.w, cfg.uses_binary_weights and index > 0)
    raw = hidden_linear(presynaptic, weight, index, layer, cfg, ops)
    z_hat = ()
    if cfg.batch_preact_norm:
        z_hat, std, mean, variance = batch_standardize(raw, mask)
        stats = update_stats(hidden.stats, raw, mask, batch_mean=mean, batch_var=variance)
        value = z_hat + hidden.params.b
        if cfg.matmul_precision == "bf16" and not cfg.post_linear_skip:
            z_hat = z_hat.astype(jnp.bfloat16)
    else:
        value, std, stats = training_preactivation(raw, hidden.params.b, hidden.stats, mask, cfg)
    value = skip_preactivation(value, stream, layer)
    spin = noisy_sign(value, hidden.sigma, key, cfg.uses_unipolar)
    local_score = score(value, signed_activation(spin, cfg), hidden.sigma)
    variance_now = channel_mean(activation_variance(value, hidden.sigma), mask)
    pool_source = ()
    if layer.pool_output and cfg.pool_mode == "max":
        pool_source = (images.astype(spin.dtype) + layer.alpha * spin
                       if residual_layer(layer, cfg) else spin)
    elif layer.transform in ("gmp", "pool") and cfg.pool_mode == "max":
        pool_source = images
    trace = Trace(presynaptic, spin.astype(jnp.int8), local_score, std, mask, z_hat, pool_source)
    next_sigma = hidden.sigma if cfg.uses_fixed_temp else homeostasis(
        hidden.sigma, variance_now, target_variance, sigma_max=cfg.sigma_max,
    )
    sigma = (jnp.where(variance <= 1e-4, hidden.sigma, next_sigma)
             if cfg.batch_preact_norm else next_sigma)
    updated = hidden._replace(stats=stats, sigma=sigma, variance=variance_now)
    spin = spin.astype(wm_stream_dtype(layer, cfg))
    return next_stream(images, spin, layer, cfg), trace, updated


def batch_norm_project(factor, z_hat, std, mask):
    factor_mean = channel_mean(factor, mask)
    product_mean = channel_mean(factor * z_hat, mask)
    product_mean = jnp.where(std > jnp.sqrt(jnp.float32(1e-4)), product_mean, 0.0)
    valid = batch_mask(mask, factor)
    return jnp.where(valid, (factor - factor_mean - z_hat * product_mean) / std, 0.0)


def wm_gradient(trace, credit, layer, cfg, ops, *, emit, binary=False):
    if cfg.method == "pure_reinforce":
        valid = batch_mask(trace.mask, trace.score)
        reward = jnp.broadcast_to(batch_mask(credit, trace.score), trace.score.shape)
        reward = jnp.where(valid, reward, 0.0)
    else:
        valid = batch_mask(trace.mask, credit)
        outgoing_credit = jnp.where(valid, credit, 0.0)
        activation = credit_activation(trace.spin, cfg)
        scale = 1.0 if cfg.post_linear_skip else layer.alpha
        reward = scale * activation * outgoing_credit
    factor = jnp.where(batch_mask(trace.mask, trace.score), reward * trace.score, 0.0)
    if cfg.batch_preact_norm:
        z_hat = trace.z_hat.astype(jnp.float32)
        projected = batch_norm_project(factor, z_hat, trace.std, trace.mask)
        bias = factor.sum(axis=tuple(range(factor.ndim - 1))) / jnp.maximum(trace.mask.sum(), 1)
        gradient = Params(contract(projected, trace.x, trace.mask, layer, ops,
                                   binary=binary).w, bias)
    else:
        gradient = contract(factor, trace.x, trace.mask, layer, ops, binary=binary)
        gradient = Params(gradient.w / trace.std, gradient.b)
    if not emit:
        return gradient, ()
    if cfg.method == "pure_reinforce":
        return gradient, ()
    raw_factor = jnp.where(batch_mask(trace.mask, factor), reward * trace.score, 0.0)
    if cfg.batch_preact_norm:
        raw_factor = batch_norm_project(raw_factor, trace.z_hat.astype(jnp.float32),
                                        trace.std, trace.mask)
    else:
        raw_factor = jnp.where(batch_mask(trace.mask, raw_factor), raw_factor / trace.std, 0.0)
    if cfg.post_linear_skip:
        return gradient, (raw_factor, jnp.where(batch_mask(trace.mask, reward),
                                                reward * trace.score, 0.0))
    return gradient, raw_factor


def activation_credit(incoming, layer, cfg, source=()):
    if cfg.method == "pure_reinforce":
        return incoming
    if cfg.post_linear_skip:
        direct, bus = incoming
        return stream_credit(direct, layer, cfg, source) + bus
    return stream_credit(incoming, layer, cfg, source)


def post_linear_credit(linear_factor, skip_factor, weight, alpha, downstream_bus,
                       layer, ops, pool_source=()):
    direct = relay(linear_factor, weight, layer, ops, pool_source)
    return direct, downstream_bus + alpha * skip_factor


def hidden_message(raw_factor, credit, weight, layer, cfg, ops, *, bus=None, pool_source=()):
    if cfg.method == "pure_reinforce":
        return credit
    if cfg.post_linear_skip:
        linear_factor, skip_factor = raw_factor
        if layer.skip_scale:
            return post_linear_credit(linear_factor, skip_factor, weight, layer.skip_scale,
                                      bus, layer, ops, pool_source)
        return relay(linear_factor, weight, layer, ops, pool_source), None
    branch = relay(raw_factor, weight, layer, ops, pool_source)
    return credit + branch if residual_layer(layer, cfg) else branch


def targets(labels, smoothing, classes=10):
    return (1 - smoothing) * jax.nn.one_hot(labels, classes) + smoothing / classes


def head_visit(params, images, labels, mask, layer, cfg, ops):
    presynaptic = flatten(images, layer, cfg.pool_mode)
    logits = linear(presynaptic, params.w, layer, ops) + params.b
    desired = targets(labels, cfg.label_smoothing, logits.shape[-1])
    factor = (desired - jax.nn.softmax(logits)) * mask[:, None]
    gradient = contract(factor, presynaptic, mask, layer, ops)
    if cfg.method == "pure_reinforce":
        reward = jnp.sum(desired * jax.nn.log_softmax(logits), axis=-1) * mask
        return gradient, reward
    source = images if layer.transform in ("gmp", "pool") and cfg.pool_mode == "max" else ()
    return gradient, relay(factor, params.w, layer, ops, source)


def schedule(cfg, progress):
    factor = (1 + jnp.cos(jnp.pi * progress)) / 2 if cfg.lr_schedule == "cosine" else 1 - progress
    return cfg.lr * factor


def target_variance(cfg, progress):
    fraction = jnp.clip((progress - cfg.homeo_start_frac) /
                        (cfg.homeo_end_frac - cfg.homeo_start_frac), 0, 1)
    return cfg.var_target_start + fraction * (cfg.var_target_end - cfg.var_target_start)


def adam_step(params, adam, gradient, lr, decay, clip):
    if clip > 0:
        norm = jnp.sqrt(jnp.sum(gradient.w ** 2) + jnp.sum(gradient.b ** 2))
        scale = jnp.minimum(1.0, clip / (norm + 1e-12))
        gradient = Params(gradient.w * scale, gradient.b * scale)
    count = adam.count + 1
    first = jax.tree_util.tree_map(lambda old, grad: 0.9 * old + 0.1 * grad, adam.m, gradient)
    second = jax.tree_util.tree_map(lambda old, grad: 0.999 * old + 0.001 * grad ** 2,
                                    adam.v, gradient)
    correction1, correction2 = 1 - 0.9 ** count, 1 - 0.999 ** count
    direction = jax.tree_util.tree_map(
        lambda moment, variance: (moment / correction1) /
        (jnp.sqrt(variance / correction2) + 1e-5), first, second,
    )
    updated = Params(params.w * (1 - lr * decay) + lr * direction.w,
                     params.b + lr * direction.b)
    return updated, Adam(first, second, count)


def wm_update(params, optimizer, gradient, lr, decay, cfg, last):
    def step(mean_gradient):
        return adam_step(params, optimizer.adam, mean_gradient, lr, decay, cfg.grad_clip)

    if cfg.grad_accum == 1:
        updated, adam = step(gradient)
        return updated, optimizer._replace(adam=adam)
    count = optimizer.count + 1
    total = jax.tree_util.tree_map(jnp.add, optimizer.total, gradient)

    def apply():
        mean = jax.tree_util.tree_map(lambda value: value / count, total)
        updated, adam = step(mean)
        return updated, Optimizer(adam, zeros(total), jnp.int32(0))

    return lax.cond((count == cfg.grad_accum) | last, apply,
                    lambda: (params, Optimizer(optimizer.adam, total, count)))


def readout_state(state):
    if isinstance(state, WMState):
        return (tuple(hidden.params for hidden in state.hidden) + (state.head,),
                tuple(hidden.stats for hidden in state.hidden),
                tuple(hidden.sigma for hidden in state.hidden))
    return state.params, state.stats, ()


def batch_stats_refresher(cfg, layers, train_count):
    """Calibrate inference statistics layer by layer on the training split."""
    ops = operators(cfg)
    chunk = min(cfg.batch_size, 64)
    chunks = math.ceil(train_count / chunk)

    @jax.jit
    def refresh(model, images, mean, std):
        params, _, sigmas = model
        calibrated = []
        for index, layer in enumerate(layers[:-1]):
            prefix_stats = tuple(calibrated)

            def visit(carry, chunk_index):
                count_before, mean_before, square_before = carry
                raw_indices = chunk_index * chunk + jnp.arange(chunk)
                mask = raw_indices < train_count
                indices = jnp.minimum(raw_indices, train_count - 1)
                features = datasets.normalize(images[indices], mean, std)
                stream = None
                for prefix_index, prefix_layer in enumerate(layers[:index]):
                    weight = binarize_weight(
                        params[prefix_index].w,
                        cfg.uses_binary_weights and prefix_index > 0,
                    )
                    raw = hidden_linear(flatten(features, prefix_layer, cfg.pool_mode),
                                        weight, prefix_index, prefix_layer, cfg, ops)
                    value, _ = preactivation(raw, params[prefix_index].b,
                                             prefix_stats[prefix_index], True, var_mode=True)
                    value = skip_preactivation(value, stream, prefix_layer)
                    hidden = (binary_activation(value, cfg.uses_unipolar)
                              if cfg.binary else jax.nn.relu(value))
                    stream = stage_stream(stream, hidden, prefix_layer, cfg)
                    features = next_stream(features, hidden, prefix_layer, cfg)

                weight = binarize_weight(params[index].w,
                                         cfg.uses_binary_weights and index > 0)
                raw = hidden_linear(flatten(features, layer, cfg.pool_mode), weight,
                                    index, layer, cfg, ops)
                mean_batch = channel_mean(raw, mask)
                square_batch = (((raw - mean_batch) ** 2) * batch_mask(mask, raw)).sum(
                    axis=tuple(range(raw.ndim - 1))
                )
                spatial_size = math.prod(raw.shape[1:-1])
                count_batch = mask.sum().astype(jnp.float32) * spatial_size
                count_after = count_before + count_batch
                delta = mean_batch - mean_before
                mean_after = jnp.where(
                    count_after > 0,
                    mean_before + delta * count_batch / jnp.maximum(count_after, 1.0),
                    0.0,
                )
                square_after = square_before + square_batch + delta ** 2 * (
                    count_before * count_batch / jnp.maximum(count_after, 1.0)
                )
                return (count_after, mean_after, square_after), None

            initial = (jnp.float32(0), jnp.zeros_like(params[index].b),
                       jnp.zeros_like(params[index].b))
            (count, center, squared_deviation), _ = lax.scan(
                visit, initial, jnp.arange(chunks),
            )
            calibrated.append(Stats(center, squared_deviation / jnp.maximum(count, 1.0)))
        return params, tuple(calibrated), sigmas

    return refresh


def bp_forward(params, stats, images, mask, key, layers, cfg, ops,
               *, training=False, stochastic=False):
    updated_stats = []
    stream = None
    for index, layer in enumerate(layers[:-1]):
        project = (bp_bf16_linear if training and cfg.matmul_precision == "bf16"
                   and not cfg.uses_binary_weights else linear)
        raw = project(flatten(images, layer, cfg.pool_mode), params[index].w, layer, ops)
        if training:
            value, _, next_stats = training_preactivation(raw, params[index].b,
                                                          stats[index], mask, cfg)
        else:
            value, _ = preactivation(raw, params[index].b, stats[index], cfg.norm)
            next_stats = stats[index]
        value = skip_preactivation(value, stream, layer)
        hidden = ste(value) if cfg.method == "ste" else jax.nn.relu(value)
        if training and cfg.method == "backprop" and cfg.dropout_rate > 0.0:
            keep = 1.0 - cfg.dropout_rate
            dropout_mask = random.bernoulli(random.fold_in(key, index), keep, hidden.shape)
            hidden = hidden * dropout_mask / keep
        stream = stage_stream(stream, hidden, layer, cfg)
        images = next_stream(images, hidden, layer, cfg)
        updated_stats.append(next_stats)
    images = head_input(images, stream, cfg)
    logits = linear(flatten(images, layers[-1], cfg.pool_mode), params[-1].w,
                    layers[-1], ops) + params[-1].b
    return logits, tuple(updated_stats), ()


def loss_per_sample(logits, labels):
    return jax.nn.logsumexp(logits, axis=-1) - logits[jnp.arange(labels.size), labels]


def epoch_function(cfg, layers, train_count, *, donate_state=True):
    """Build one shuffled epoch using the production local-credit delay queue."""
    ops = operators(cfg)
    depth = len(layers) - 1
    batch = cfg.batch_size
    count = math.ceil(train_count / batch)
    macro_count = math.ceil(count / cfg.grad_accum) if cfg.wm else count

    def progress(epoch, event):
        return (epoch * count + event) / max(cfg.epochs * count - 1, 1)

    def rate(epoch, event):
        group = event // cfg.grad_accum if cfg.wm else event
        return schedule(cfg, (epoch * macro_count + group) / max(cfg.epochs * macro_count - 1, 1))

    def rate_scale(index):
        return cfg.l1_lr_scale if layers[index].transform else 1.0

    def trace_for_layer(index):
        return jnp.zeros((batch, *layers[index].output_shape), jnp.float32)

    def visit(hidden, optimizer, trace, incoming, index, lr, last):
        layer = layers[index]
        credit = activation_credit(incoming, layer, cfg, trace.pool_source)
        gradient, factor = wm_gradient(
            trace, credit, layer, cfg, ops, emit=index > 0,
            binary=binary_contraction(index, layer, cfg),
        )
        message = ()
        if index:
            weight = binarize_weight(hidden.params.w, cfg.uses_binary_weights and index > 0)
            if cfg.post_linear_skip:
                direct, bus = hidden_message(factor, credit, weight, layer, cfg, ops,
                                             bus=incoming[1],
                                             pool_source=trace.pool_source)
                message = direct, trace_for_layer(index - 1) if bus is None else bus
            else:
                message = hidden_message(factor, credit, weight, layer, cfg, ops,
                                         pool_source=trace.pool_source)
        decay = 0.0 if cfg.method == "plain_wm" else cfg.weight_decay
        params, optimizer = wm_update(hidden.params, optimizer, gradient,
                                      rate_scale(index) * lr, decay, cfg, last)
        return params, optimizer, message

    def update_head(state, images, labels, mask, lr, last, stream=None):
        current = head_input(images, stream, cfg)
        gradient, message = head_visit(state.head, current, labels, mask, layers[-1], cfg, ops)
        if cfg.post_linear_skip:
            message = ((jnp.zeros_like(message), message / math.sqrt(3))
                       if cfg.dense_layers == 0 else (message, trace_for_layer(depth - 1)))
        params, optimizer = wm_update(
            state.head, state.optimizers[-1], gradient, cfg.head_lr_mult * lr,
            0.0 if cfg.method == "plain_wm" else cfg.head_weight_decay, cfg, last,
        )
        return params, optimizer, message

    def init_pipeline():
        rings, messages = [], []
        for index, layer in enumerate(layers[:-1]):
            slots = depth - index
            input_dtype = (jnp.bfloat16 if cfg.matmul_precision == "bf16"
                           and not cfg.uses_binary_weights else jnp.float32)
            if layer.stride and index:
                previous = layers[index - 1]
                if not previous.pool_output and not residual_layer(previous, cfg):
                    input_dtype = jnp.int8
            pool_shape = (
                layer.output_shape if layer.pool_output and cfg.pool_mode == "max" else
                layer.input_shape if layer.transform in ("gmp", "pool") and cfg.pool_mode == "max" else
                None
            )
            rings.append(Trace(
                jnp.zeros((slots, batch, *(layer.input_shape if layer.stride
                                           else (layer.weight_shape[0],))), input_dtype),
                jnp.zeros((slots, batch, *layer.output_shape), jnp.int8),
                jnp.zeros((slots, batch, *layer.output_shape), jnp.float32),
                jnp.ones((slots, layer.output_shape[-1]), jnp.float32),
                jnp.zeros((slots, batch), jnp.bool_),
                jnp.zeros((slots, batch, *layer.output_shape),
                          jnp.bfloat16 if cfg.matmul_precision == "bf16"
                          and not cfg.post_linear_skip else jnp.float32)
                if cfg.batch_preact_norm else (),
                jnp.zeros((slots, batch, *pool_shape), jnp.float32) if pool_shape else (),
            ))
            if cfg.method == "pure_reinforce":
                messages.append(jnp.zeros((batch,), jnp.float32))
            elif cfg.post_linear_skip:
                messages.append((jnp.zeros((batch, *layer.stream_shape), jnp.float32),
                                 trace_for_layer(index)))
            else:
                messages.append(jnp.zeros((batch, *layer.stream_shape), jnp.float32))
        return tuple(rings), tuple(messages)

    def delayed(carry, images, labels, mask, key, epoch, clock, phase):
        state, old_rings, incoming = carry
        hidden_state, opts, rings, outgoing = [], [], [], []
        stream = None
        goal = target_variance(cfg, progress(epoch, clock)) if phase != "drain" else None
        for index, layer in enumerate(layers[:-1]):
            slots = depth - index
            event = clock - slots
            slot = clock % slots
            ring = old_rings[index]
            old = state.hidden[index]
            trace = jax.tree_util.tree_map(lambda value: value[slot], ring)

            def consume(optimizer):
                params, next_optimizer, message = visit(
                    old, optimizer, trace, incoming[index], index,
                    rate(epoch, event), event == count - 1,
                )
                return params, next_optimizer, message

            optimizer = state.optimizers[index]
            if phase == "steady":
                params, optimizer, message = consume(optimizer)
            else:
                blank = jax.tree_util.tree_map(jnp.zeros_like, incoming[index - 1]) if index else ()
                valid = event < count if phase == "drain" else event >= 0
                if phase == "mixed":
                    valid = valid & (event < count)
                params, optimizer, message = lax.cond(
                    valid, consume,
                    lambda current: (old.params, current, blank), optimizer,
                )
            if index:
                outgoing.append(message)

            def enqueue():
                result, fresh, updated = wm_forward(
                    old._replace(params=params), images, mask, random.fold_in(key, index),
                    goal, layer, cfg, ops, index=index, stream=stream,
                )
                next_stage = stage_stream(stream, fresh.spin.astype(jnp.float32), layer, cfg)
                next_ring = jax.tree_util.tree_map(
                    lambda prior, value: prior.at[slot].set(value.astype(prior.dtype)), ring, fresh,
                )
                return result, next_stage, updated, next_ring

            if phase == "drain":
                updated = old._replace(params=params)
            elif phase == "mixed":
                def blank_forward():
                    output = jnp.zeros((batch, *layer.stream_shape), wm_stream_dtype(layer, cfg))
                    blank_stream = (
                        trace_for_layer(index)
                        if cfg.post_linear_skip and layer.stride and not layer.pool_output
                        else None
                    )
                    return output, blank_stream, old._replace(params=params), ring

                images, stream, updated, ring = lax.cond(clock < count, enqueue, blank_forward)
            else:
                images, stream, updated, ring = enqueue()
            hidden_state.append(updated)
            opts.append(optimizer)
            rings.append(ring)

        def train_head():
            return update_head(state, images, labels, mask, rate(epoch, clock), clock == count - 1,
                               stream)

        def skip_head():
            return state.head, state.optimizers[-1], jax.tree_util.tree_map(
                jnp.zeros_like, incoming[-1]
            )

        if phase == "drain":
            head, head_optimizer, message = skip_head()
        elif phase == "mixed":
            head, head_optimizer, message = lax.cond(clock < count, train_head, skip_head)
        else:
            head, head_optimizer, message = train_head()
        result = WMState(tuple(hidden_state), head, (*opts, head_optimizer))
        return result, tuple(rings), (*outgoing, message)

    def bp_step(state, images, labels, mask, key, epoch, event):
        def objective(params):
            logits, stats, _ = bp_forward(params, state.stats, images, mask, key,
                                          layers, cfg, ops, training=True, stochastic=True)
            log_probability = jax.nn.log_softmax(logits)
            loss = -(targets(labels, cfg.label_smoothing, logits.shape[-1]) * log_probability).sum(-1)
            return -(loss * mask).sum() / jnp.maximum(mask.sum(), 1), stats

        gradient, stats = jax.grad(objective, has_aux=True)(state.params)
        learning_rate = rate(epoch, event)
        updates = tuple(
            adam_step(params, optimizer.adam, grad, learning_rate,
                      cfg.weight_decay, 0.0)
            for params, optimizer, grad in zip(state.params, state.optimizers, gradient)
        )
        next_params = tuple(params for params, _ in updates)
        next_optimizers = tuple(optimizer._replace(adam=adam)
                                for optimizer, (_, adam) in zip(state.optimizers, updates))
        return BPState(next_params, stats, next_optimizers)

    @partial(jax.jit, donate_argnums=(0,) if donate_state else ())
    def run(state, images, labels, mean, std, key, epoch):
        shuffle_key, key = random.split(key)
        order = random.permutation(shuffle_key, train_count)
        order = jnp.pad(order, (0, count * batch - train_count)).reshape(count, batch)
        masks = (jnp.arange(count * batch) < train_count).reshape(count, batch)

        def load(event):
            event = jnp.minimum(event, count - 1)
            batch_key, augment_key = random.split(random.fold_in(key, event))
            batch_images = images[order[event]]
            if cfg.augment:
                batch_images = datasets.augment(batch_images, augment_key, cfg.augment_padding)
            return datasets.normalize(batch_images, mean, std), labels[order[event]], masks[event], batch_key

        def backprop_step(carry, event):
            batch_images, batch_labels, mask, batch_key = load(event)
            return bp_step(carry, batch_images, batch_labels, mask, batch_key, epoch, event), None

        if cfg.wm:
            rings, messages = init_pipeline()
            carry = (state, rings, messages)

            def pipeline_step(current, clock, phase):
                values = (None, None, None, None) if phase == "drain" else load(clock)
                return delayed(current, *values, epoch, clock, phase), None

            if count <= depth:
                phases = (("mixed", 0, count + depth),)
            else:
                phases = (("warmup", 0, depth), ("steady", depth, count),
                          ("drain", count, count + depth))
            for phase, start, stop in phases:
                carry, _ = lax.scan(partial(pipeline_step, phase=phase), carry,
                                    jnp.arange(start, stop))
            return carry[0]
        result, _ = lax.scan(backprop_step, state, jnp.arange(count))
        return result

    return run


def evaluator(cfg, layers, *, stochastic_eval=True):
    ops = operators(cfg)
    batch = cfg.eval_batch_size

    @jax.jit
    def evaluate(params, stats, sigmas, images, labels, mean, std, key):
        size = labels.size
        batches = math.ceil(size / batch)
        indices = jnp.arange(batches * batch).reshape(batches, batch)

        def step(total, event):
            index = indices[event]
            mask = index < size
            index = jnp.minimum(index, size - 1)
            batch_images = datasets.normalize(images[index], mean, std)
            batch_labels = labels[index]
            batch_key = random.fold_in(key, event)

            def predict(stochastic, subkey):
                if not cfg.wm:
                    return bp_forward(params, stats, batch_images, mask, subkey,
                                      layers, cfg, ops, stochastic=stochastic)[0]
                features, stream = batch_images, None
                for layer_index, layer in enumerate(layers[:-1]):
                    weight = binarize_weight(params[layer_index].w,
                                             cfg.uses_binary_weights and layer_index > 0)
                    raw = hidden_linear(flatten(features, layer, cfg.pool_mode), weight,
                                        layer_index, layer, cfg, ops)
                    value, _ = preactivation(
                        raw, params[layer_index].b, stats[layer_index], cfg.norm,
                        var_mode=cfg.batch_preact_norm,
                    )
                    value = skip_preactivation(value, stream, layer)
                    if stochastic:
                        hidden = noisy_sign(value, sigmas[layer_index],
                                            random.fold_in(subkey, layer_index), cfg.uses_unipolar)
                    else:
                        hidden = binary_activation(value, cfg.uses_unipolar)
                    stream = stage_stream(stream, hidden, layer, cfg)
                    features = next_stream(features, hidden, layer, cfg)
                features = head_input(features, stream, cfg)
                head = layers[-1]
                return linear(flatten(features, head, cfg.pool_mode), params[-1].w,
                              head, ops) + params[-1].b

            logits = predict(False, batch_key)
            correct = ((logits.argmax(axis=-1) == batch_labels) & mask).sum(dtype=jnp.float32)
            loss = jnp.where(mask, loss_per_sample(logits, batch_labels), 0).sum()
            if stochastic_eval and cfg.stochastic:
                def stochastic_correct(draw, total_correct):
                    draw_key = random.fold_in(batch_key, draw)
                    prediction = predict(True, draw_key).argmax(axis=-1)
                    return total_correct + ((prediction == batch_labels) & mask).sum(dtype=jnp.float32)

                sampled = lax.fori_loop(0, cfg.stoch_eval_draws, stochastic_correct,
                                        jnp.float32(0)) / cfg.stoch_eval_draws
            else:
                sampled = correct
            return total + jnp.stack((correct, sampled, loss)), None

        totals, _ = lax.scan(step, jnp.zeros(3, jnp.float32), jnp.arange(batches))
        return totals / size

    return evaluate


def run_benchmark(cfg, data, output_dir=None, *, verbose=True):
    validate_config(cfg)
    output_dir = Path(cfg.out if output_dir is None else output_dir)
    start_time = time.perf_counter()
    layers = architecture(cfg, data.train.images.shape[1:])
    init_key, epochs_key, eval_key, test_key = random.split(random.key(cfg.seed), 4)
    state = init(cfg, layers, init_key)
    fit = epoch_function(cfg, layers, len(data.train.labels))
    evaluate = evaluator(cfg, layers)
    refresh_stats = (batch_stats_refresher(cfg, layers, len(data.train.labels))
                     if cfg.batch_preact_norm else None)
    mean, std = jnp.asarray(data.mean), jnp.asarray(data.std)
    train = jax.device_put(data.train)
    validation = jax.device_put(data.val)
    history = []
    best_state, best_epoch = None, 0
    best_accuracy, best_loss = -math.inf, math.inf
    final_train_metrics = None

    def metrics(model, split, metric_key):
        values = np.asarray(evaluate(*model, *split, mean, std, metric_key))
        return tuple(float(value) for value in values)

    for epoch in range(1, cfg.epochs + 1):
        state = fit(state, *train, mean, std, random.fold_in(epochs_key, epoch),
                    jnp.int32(epoch - 1))
        final_window = epoch > cfg.epochs - cfg.eval_final_epochs
        evaluate_epoch = final_window or epoch == cfg.epochs or epoch % cfg.eval_every == 0
        if not evaluate_epoch:
            continue
        model = readout_state(state)
        if refresh_stats is not None:
            model = refresh_stats(model, train.images, mean, std)
        val_accuracy, val_stochastic_accuracy, val_loss = metrics(model, validation, eval_key)
        row = {
            "epoch": epoch,
            "val_acc_det": val_accuracy,
            "val_acc_stoch": val_stochastic_accuracy,
            "val_loss_det": val_loss,
        }
        if val_accuracy > best_accuracy:
            best_epoch, best_accuracy, best_loss = epoch, val_accuracy, val_loss
            best_state = jax.tree.map(jnp.copy, model) if epoch < cfg.epochs else model
        if epoch == cfg.epochs:
            final_train_metrics = metrics(model, train, eval_key)
        history.append(row)
        if verbose:
            print(json.dumps(row, allow_nan=False), flush=True)

    final_model = model
    final_test = None
    test = jax.device_put(data.test)
    best_test = metrics(best_state, test, test_key)
    if best_epoch == cfg.epochs:
        final_test = best_test
    else:
        final_test = metrics(final_model, test, test_key)

    final_train_det, final_train_stoch, final_train_loss = final_train_metrics
    result = {
        "config": asdict(cfg),
        "depth_actual": len(layers) - 1,
        "split_seed": 0,
        "split_sizes": {
            "train": len(train.labels),
            "val": len(validation.labels),
            "test": len(test.labels),
        },
        "normalization_mean": data.mean.tolist(),
        "normalization_std": data.std.tolist(),
        "jax_version": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "history": history,
        "best_val_epoch": best_epoch,
        "best_val_acc_det": best_accuracy,
        "best_val_loss_det": best_loss,
        "val_selected_test_acc_det": best_test[0],
        "val_selected_test_acc_stoch": best_test[1],
        "val_selected_test_loss_det": best_test[2],
        "final_test_acc_det": final_test[0],
        "final_test_acc_stoch": final_test[1],
        "final_test_loss_det": final_test[2],
        "final_train_acc": final_train_det,
        "final_train_acc_det": final_train_det,
        "final_train_acc_stoch": final_train_stoch,
        "final_train_loss_det": final_train_loss,
        "generalization_gap_det": final_train_det - best_test[0],
        "wall_seconds": time.perf_counter() - start_time,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=output_dir, delete=False) as handle:
        temporary_path = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            os.replace(temporary_path, output_dir / "result.json")
        finally:
            temporary_path.unlink(missing_ok=True)
    return result


def validate_config(cfg):
    if cfg.dataset not in datasets.DATASETS:
        raise ValueError(f"Unknown dataset {cfg.dataset!r}")
    if cfg.method not in METHODS:
        raise ValueError(f"Unknown method {cfg.method!r}")
    if cfg.arch not in ("conv8_gap", "conv_gap"):
        raise ValueError("arch must be conv8_gap or conv_gap")
    if cfg.arch == "conv8_gap" and cfg.depth != 8:
        raise ValueError("conv8_gap requires depth 8")
    conv_gap_stages(cfg.depth)
    for name in ("filters", "width", "epochs", "batch_size", "eval_batch_size",
                 "grad_accum", "stoch_eval_draws", "eval_every"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be positive")
    if cfg.dense_layers < 0:
        raise ValueError("dense_layers must be nonnegative")
    if cfg.eval_final_epochs < 0:
        raise ValueError("eval_final_epochs must be nonnegative")
    for name in ("lr", "grad_clip", "weight_decay", "head_weight_decay", "l1_lr_scale",
                 "head_lr_mult"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 0 <= cfg.label_smoothing < 1 or not 0 <= cfg.dropout_rate < 1:
        raise ValueError("label_smoothing and dropout_rate must be in [0, 1)")
    if not 0 < cfg.var_target_end <= cfg.var_target_start <= 1:
        raise ValueError("variance targets must satisfy 0 < end <= start <= 1")
    if not 0 < cfg.sigma_init <= cfg.sigma_max or not math.isfinite(cfg.sigma_max):
        raise ValueError("sigma_init must be positive and no greater than sigma_max")
    if not 0 <= cfg.homeo_start_frac < cfg.homeo_end_frac <= 1:
        raise ValueError("homeostasis fractions must increase within [0, 1]")
    if cfg.lr_schedule not in ("cosine", "linear"):
        raise ValueError("lr_schedule must be cosine or linear")
    if cfg.matmul_precision not in ("fp32", "bf16"):
        raise ValueError("matmul_precision must be fp32 or bf16")
    if cfg.pool_mode not in ("avg", "max"):
        raise ValueError("pool_mode must be avg or max")
    if cfg.augment_padding not in ("reflect", "constant"):
        raise ValueError("augment_padding must be reflect or constant")
    if cfg.unipolar and not cfg.wm:
        raise ValueError("unipolar activations are only supported by WM methods")
    if cfg.fixed_temp and not cfg.wm:
        raise ValueError("fixed_temp is only supported by WM methods")
    if cfg.post_linear_skip and (cfg.method != "wm_anc_binary" or cfg.depth != 8
                                 or not cfg.skip_connections):
        raise ValueError("post_linear_skip requires wm_anc_binary, depth 8, and skips enabled")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", choices=datasets.DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--arch", choices=("conv8_gap", "conv_gap"))
    parser.add_argument("--data-dir")
    parser.add_argument("--out")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--depth", type=int, choices=tuple(CONV_GAP_STAGES))
    parser.add_argument("--filters", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--matmul-precision", choices=("fp32", "bf16"))
    parser.add_argument("--no-skip", dest="skip_connections", action="store_const", const=False)
    parser.add_argument("--unipolar", action="store_const", const=True)
    parser.add_argument("--no-preact-norm", dest="preact_norm", action="store_const", const=False)
    parser.add_argument("--fixed-temp", action="store_const", const=True)
    parser.add_argument("--binary-weights", action="store_const", const=True)
    parser.add_argument("--post-linear-skip", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pool-mode", choices=("avg", "max"))
    parser.add_argument("--width", type=int)
    parser.add_argument("--dense-layers", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--lr-schedule", choices=("cosine", "linear"))
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--head-weight-decay", type=float)
    parser.add_argument("--l1-lr-scale", type=float)
    parser.add_argument("--head-lr-mult", type=float)
    parser.add_argument("--label-smoothing", type=float)
    parser.add_argument("--dropout-rate", type=float)
    parser.add_argument("--var-target-start", type=float)
    parser.add_argument("--var-target-end", type=float)
    parser.add_argument("--homeo-start-frac", type=float)
    parser.add_argument("--homeo-end-frac", type=float)
    parser.add_argument("--sigma-init", type=float)
    parser.add_argument("--sigma-max", type=float)
    parser.add_argument("--augment", dest="augment", action="store_const", const=True)
    parser.add_argument("--no-augment", dest="augment", action="store_const", const=False)
    parser.add_argument("--augment-padding", choices=("reflect", "constant"))
    parser.add_argument("--stoch-eval-draws", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-final-epochs", type=int)
    options = vars(parser.parse_args(argv))
    config_path = options.pop("config")
    config_values = {}
    if config_path is not None:
        config_values = json.loads(config_path.read_text(encoding="utf-8"))
        allowed = {field.name for field in fields(Config)}
        unexpected = sorted(set(config_values) - allowed)
        if unexpected:
            parser.error("unknown config field(s): " + ", ".join(unexpected))
    varying_depth = options["depth"] not in (None, 8)
    if varying_depth and options["arch"] is None and config_values.get("arch") == "conv8_gap":
        config_values["arch"] = "conv_gap"
    if options["post_linear_skip"] is None and (varying_depth or options["skip_connections"] is False):
        config_values["post_linear_skip"] = False
    config_values.update({key: value for key, value in options.items() if value is not None})
    return Config(**config_values)


def train(cfg):
    validate_config(cfg)
    data = datasets.load_dataset(cfg.dataset, cfg.data_dir)
    return run_benchmark(cfg, data, cfg.out)


def main(argv=None):
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.65")
    train(parse_args(argv))


if __name__ == "__main__":
    main()
