"""Production raw-pixel Atari PPO with ANC and matched baselines."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from functools import partial
import json
import math
import os
from pathlib import Path
import time
from typing import NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


DEPTH = 8
ALPHA = 0.5
VALUE_BINS = 65
STRIDES = ((4, 4), (2, 2), (1, 1))
CONV_DIMS = ("NHWC", "HWIO", "NHWC")
GAMES = ("asterix", "breakout", "freeway", "montezuma_revenge", "pong",
         "qbert", "seaquest", "space_invaders")
METHODS = ("wm_anc", "wm_anc_binary", "backprop", "ste", "plain_wm")
ANC_METHODS = ("wm_anc", "wm_anc_binary")


@dataclass
class Config:
    game: str = "breakout"
    method: str = "wm_anc"
    seed: int = 0
    out: Path = Path("runs/atari")
    depth: int = DEPTH
    width: int = 2048
    conv_filters: tuple[int, int, int] = (128, 256, 256)
    lr: float | None = None
    total_frames: int = 200_000_000
    rollout: int = 128
    envs: int = 32
    minibatches: int = 16
    epochs: int = 4
    threads: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    wm_ppo_clip: float = 0.2
    hidden_ratio_cap: float = 2.0
    head_ratio_cap: float = 2.0
    entropy_coef: float = 0.01
    vf_coef: float = 0.5
    sigma_init: float = 0.5
    var_target_start: float | None = None
    var_target_end: float = 0.012
    homeo_start_frac: float | None = None
    homeo_end_frac: float | None = None
    homeo_gain: float = 0.25
    preact_norm: bool | None = None
    layer_reward_rms: bool = True
    binary_weights: bool | None = None
    post_linear_skip: bool | None = None
    ste_norm: str | None = None
    weight_decay: float | None = None
    l1_lr_scale: float | None = None
    head_lr_mult: float | None = None
    actor_init_scale: float = 0.01
    bias_init_range: float | None = None
    grad_clip: float = 0.5
    matmul_precision: str = "bf16"
    calibrate: bool | None = None
    calibrate_rollouts: int = 4
    life_loss: bool = True
    pipeline: bool = True
    eval_every_frames: int = 10_000_000
    eval_games: int = 32
    eval_max_steps: int = 27_000

    def __post_init__(self):
        defaults = {
            "wm_anc": (5e-4, 0.12, 0.15, 0.85, True, 1.0, 0.15, 0.5, True),
            "wm_anc_binary": (5e-4, 0.24, 0.05, 0.65, True, 1.0, 0.15, 0.5, True),
            "backprop": (1e-4, 0.12, 0.15, 0.85, False, 0.3, 0.3, 0.0, False),
            "ste": (1e-4, 0.12, 0.15, 0.85, False, 1.0, 1.0, 0.0, False),
            "plain_wm": (2.5e-4, 0.12, 0.15, 0.85, False, 0.3, 0.3, 0.0, False),
        }
        if self.method not in defaults:
            return
        lr, variance, start, end, normalize, l1, head, bias, calibrate = defaults[self.method]
        if self.lr is None:
            self.lr = lr
        if self.var_target_start is None:
            self.var_target_start = variance
        if self.homeo_start_frac is None:
            self.homeo_start_frac = start
        if self.homeo_end_frac is None:
            self.homeo_end_frac = end
        if self.preact_norm is None:
            self.preact_norm = normalize
        if self.weight_decay is None:
            self.weight_decay = 0.0 if self.method == "plain_wm" else 1e-3
        if self.l1_lr_scale is None:
            self.l1_lr_scale = l1
        if self.head_lr_mult is None:
            self.head_lr_mult = head
        if self.bias_init_range is None:
            self.bias_init_range = bias
        if self.calibrate is None:
            self.calibrate = calibrate
        if self.binary_weights is None:
            self.binary_weights = self.method == "wm_anc_binary"
        if self.post_linear_skip is None:
            self.post_linear_skip = self.method == "wm_anc_binary"
        if self.ste_norm is None:
            self.ste_norm = "ln" if self.method == "ste" else "none"


class Layer(NamedTuple):
    kernel: jax.Array
    bias: jax.Array


class State(NamedTuple):
    params: tuple[Layer, ...]
    m: tuple[Layer, ...]
    v: tuple[Layer, ...]
    steps: jax.Array
    mean: tuple[jax.Array, ...]
    rms: tuple[jax.Array, ...]
    sigma: tuple[jax.Array, ...]
    variance: tuple[jax.Array, ...]


class Rollout(NamedTuple):
    obs: jax.Array
    action: jax.Array
    logprob: jax.Array
    value: jax.Array
    reward: jax.Array
    cut: jax.Array
    valid: jax.Array
    last_value: jax.Array
    budget_padding: jax.Array


Network = State


def validate_config(cfg: Config) -> Config:
    if cfg.game not in GAMES:
        raise ValueError(f"unknown Atari game {cfg.game!r}")
    if cfg.method not in METHODS:
        raise ValueError(f"unknown Atari method {cfg.method!r}")
    if cfg.depth != DEPTH:
        raise ValueError(f"the production Atari architecture has exactly {DEPTH} hidden layers")
    if len(cfg.conv_filters) != 3 or min(cfg.conv_filters, default=0) < 1:
        raise ValueError("conv_filters must contain three positive integers")
    if min(cfg.width, cfg.total_frames, cfg.rollout, cfg.envs, cfg.minibatches,
           cfg.epochs, cfg.threads, cfg.eval_max_steps, cfg.calibrate_rollouts) < 1:
        raise ValueError("width, frame budget, rollout, environment and training sizes must be positive")
    if cfg.total_frames % 4:
        raise ValueError("total_frames must be a multiple of the Atari frame skip")
    if cfg.lr is None or not math.isfinite(cfg.lr) or cfg.lr <= 0.0:
        raise ValueError("lr must be finite and positive")
    if cfg.weight_decay is None or cfg.weight_decay < 0.0:
        raise ValueError("weight_decay must be nonnegative")
    if not 0.0 <= cfg.homeo_start_frac < cfg.homeo_end_frac <= 1.0:
        raise ValueError("homeostasis fractions must increase within [0, 1]")
    if cfg.sigma_init <= 0.0:
        raise ValueError("sigma_init must be positive")
    if cfg.hidden_ratio_cap < 0.0 or cfg.head_ratio_cap < 0.0:
        raise ValueError("PPO ratio caps must be nonnegative")
    if cfg.matmul_precision not in ("bf16", "fp32"):
        raise ValueError("matmul_precision must be bf16 or fp32")
    if cfg.ste_norm not in ("none", "ln"):
        raise ValueError("ste_norm must be none or ln")
    if cfg.method == "ste" and cfg.ste_norm != "ln":
        raise ValueError("the Atari STE configuration requires LayerNorm")
    if cfg.method == "plain_wm" and (cfg.preact_norm or cfg.weight_decay != 0.0):
        raise ValueError("plain_wm requires no preactivation normalization and zero weight decay")
    if cfg.method == "wm_anc_binary" and not (cfg.binary_weights and cfg.post_linear_skip):
        raise ValueError("wm_anc_binary requires binary_weights and post_linear_skip")
    if cfg.grad_clip < 0.0 or cfg.l1_lr_scale <= 0.0 or cfg.head_lr_mult <= 0.0:
        raise ValueError("gradient clipping must be nonnegative and layer learning-rate scales positive")
    return cfg


def config_from_dict(values: dict) -> Config:
    normalized = dict(values)
    if "ratio_cap" in normalized:
        ratio_cap = normalized.pop("ratio_cap")
        normalized.setdefault("hidden_ratio_cap", ratio_cap)
        normalized.setdefault("head_ratio_cap", ratio_cap)
    if "no_baseline" in normalized:
        if not normalized.pop("no_baseline"):
            raise ValueError("Atari local updates require a zero reward baseline")
    if isinstance(normalized.get("conv_filters"), str):
        normalized["conv_filters"] = tuple(
            int(value) for value in normalized["conv_filters"].split(","))
    known = {field.name for field in fields(Config)}
    unknown = sorted(set(normalized) - known)
    if unknown:
        raise ValueError(f"unknown Atari config fields: {', '.join(unknown)}")
    if "conv_filters" in normalized:
        normalized["conv_filters"] = tuple(int(value) for value in normalized["conv_filters"])
    if "out" in normalized and isinstance(normalized["out"], str):
        normalized["out"] = Path(normalized["out"])
    return validate_config(Config(**normalized))


def config_from_json(path: Path) -> Config:
    values = json.loads(path.read_text())
    if not isinstance(values, dict):
        raise ValueError("Atari JSON config must be an object")
    return config_from_dict(values)


def normalize_obs(obs: jax.Array) -> jax.Array:
    if obs.ndim == 4 and obs.shape[1:] == (4, 84, 84):
        obs = obs.transpose(0, 2, 3, 1)
    return obs.astype(jnp.float32) / 255.0


def signed(value: jax.Array) -> jax.Array:
    return jnp.where(value >= 0.0, 1.0, -1.0)


@jax.custom_jvp
def clipped_ste(value: jax.Array) -> jax.Array:
    return signed(value)


@clipped_ste.defjvp
def _clipped_ste_jvp(primals, tangents):
    (value,), (tangent,) = primals, tangents
    return signed(value), jnp.where(jnp.abs(value) <= 1.0, tangent, 0.0)


def layer_shapes(cfg: Config, actions: int) -> tuple[tuple[int, ...], ...]:
    c1, c2, c3 = cfg.conv_filters
    width = cfg.width
    return ((8, 8, 4, c1), (4, 4, c1, c2), (3, 3, c2, c3), (49 * c3, width),
            *((width, width),) * 4, (width, actions + VALUE_BINS))


def hidden_layout(cfg: Config) -> tuple[tuple[int, ...], ...]:
    c1, c2, c3 = cfg.conv_filters
    return ((20, 20, c1), (9, 9, c2), (7, 7, c3), *((cfg.width,),) * 5)


def init_network(key: jax.Array, actions: int, cfg: Config,
                 input_shape: tuple[int, int, int] = (84, 84, 4)) -> Network:
    del input_shape
    validate_config(cfg)
    params = []
    bias_keys = jax.random.split(jax.random.fold_in(key, DEPTH + 1), DEPTH)
    for index, (layer_key, shape) in enumerate(zip(jax.random.split(key, DEPTH + 1),
                                                   layer_shapes(cfg, actions))):
        gain = 0.01 if index == DEPTH else (math.sqrt(2.0) if cfg.method == "backprop" else 1.0)
        fan_in = math.sqrt(math.prod(shape[:-1]))
        normal = jax.random.normal(layer_key, shape)
        kernel = (gain / fan_in) * normal
        if index == DEPTH and cfg.actor_init_scale != gain:
            actor = (cfg.actor_init_scale / fan_in) * normal[:, :actions]
            kernel = kernel.at[:, :actions].set(actor)
        bias = jnp.zeros((shape[-1],), jnp.float32)
        if index < DEPTH and cfg.bias_init_range > 0.0:
            bias = jax.random.uniform(bias_keys[index], bias.shape,
                                      minval=-cfg.bias_init_range,
                                      maxval=cfg.bias_init_range)
        params.append(Layer(kernel, bias))
    params = tuple(params)
    channel_zeros = tuple(jnp.zeros_like(layer.bias) for layer in params[:-1])
    mean = channel_zeros if cfg.preact_norm else ()
    rms = tuple(jnp.ones_like(value) for value in channel_zeros) if cfg.preact_norm else ()
    sigma = (tuple(jnp.full_like(value, cfg.sigma_init) for value in channel_zeros)
             if cfg.method in ANC_METHODS or cfg.method == "plain_wm" else ())
    variance = (tuple(jnp.full_like(value, cfg.var_target_start) for value in channel_zeros)
                if cfg.method in ANC_METHODS else ())
    # Each Adam moment tree needs its own buffers for state donation.
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    return State(params, m, v, jnp.zeros((DEPTH + 1,), jnp.int32),
                 mean, rms, sigma, variance)


def binarize_kernel(kernel: jax.Array, index: int, cfg: Config) -> jax.Array:
    binary = cfg.method == "wm_anc_binary" or bool(cfg.binary_weights)
    if not binary or index == 0 or index == DEPTH:
        return kernel
    axes = tuple(range(kernel.ndim - 1))
    scale = jnp.maximum(jnp.mean(jnp.abs(kernel), axis=axes, keepdims=True), 1e-8)
    return jnp.where(kernel >= 0.0, 1.0, -1.0).astype(kernel.dtype) * lax.stop_gradient(scale)


def effective_kernel(kernel: jax.Array, index: int, cfg: Config) -> jax.Array:
    quantized = binarize_kernel(kernel, index, cfg)
    binary = cfg.method == "wm_anc_binary" or bool(cfg.binary_weights)
    if binary and 0 < index < DEPTH and cfg.method == "ste":
        return kernel + lax.stop_gradient(quantized - kernel)
    return quantized


def operands(x: jax.Array, weight: jax.Array, cfg: Config):
    dtype = jnp.bfloat16 if cfg.matmul_precision == "bf16" else jnp.float32
    return x.astype(dtype), weight.astype(dtype)


def matmul(x: jax.Array, weight: jax.Array, cfg: Config) -> jax.Array:
    left, right = operands(x, weight, cfg)
    return jnp.matmul(left, right, preferred_element_type=jnp.float32)


def _linear(x: jax.Array, weight: jax.Array, index: int, cfg: Config) -> jax.Array:
    if index >= 3:
        return matmul(x, weight, cfg)
    left, right = operands(x, weight, cfg)
    return lax.conv_general_dilated(left, right, STRIDES[index], "VALID",
                                    dimension_numbers=CONV_DIMS,
                                    preferred_element_type=jnp.float32)


def kernel_grad(x: jax.Array, q: jax.Array, weight: jax.Array, index: int,
                cfg: Config) -> jax.Array:
    if index >= 3:
        return matmul(x.T, q, cfg)
    left, right = operands(x, q, cfg)
    remainder = tuple((size - kernel) % stride for size, kernel, stride
                      in zip(x.shape[1:3], weight.shape[:2], STRIDES[index]))
    left = left[:, :x.shape[1] - remainder[0], :x.shape[2] - remainder[1], :]
    result = lax.conv_general_dilated(
        left, right, (1, 1), "VALID", rhs_dilation=STRIDES[index],
        dimension_numbers=("CHWN", "IHWO", "NHWC"), preferred_element_type=jnp.float32)
    return result.transpose(1, 2, 0, 3)


def relay(q: jax.Array, weight: jax.Array, x: jax.Array, index: int,
          cfg: Config) -> jax.Array:
    if index >= 3:
        return matmul(q, weight.T, cfg).reshape(x.shape)
    left, right = operands(q, weight, cfg)
    pads = tuple((kernel - 1, kernel - 1 + (size - kernel) % stride)
                 for size, kernel, stride in zip(x.shape[1:3], weight.shape[:2], STRIDES[index]))
    return lax.conv_general_dilated(
        left, right[::-1, ::-1].transpose(0, 1, 3, 2), (1, 1), pads,
        lhs_dilation=STRIDES[index], dimension_numbers=CONV_DIMS,
        preferred_element_type=jnp.float32)


def linear(x: jax.Array, weight: jax.Array, index: int, cfg: Config) -> jax.Array:
    if cfg.matmul_precision == "fp32":
        return _linear(x, weight, index, cfg)

    @jax.custom_vjp
    def contract(left, right):
        return _linear(left, right, index, cfg)

    def forward_rule(left, right):
        return _linear(left, right, index, cfg), (left, right)

    def backward_rule(saved, q):
        left, right = saved
        return relay(q, right, left, index, cfg), kernel_grad(left, q, right, index, cfg)

    contract.defvjp(forward_rule, backward_rule)
    return contract(x, weight)


def norm_preact(raw: jax.Array, bias: jax.Array, state: State, index: int,
                cfg: Config) -> jax.Array:
    if cfg.method == "ste" and cfg.ste_norm == "ln":
        axes = (1, 2, 3) if index < 3 else (-1,)
        mean = jnp.mean(raw, axis=axes, keepdims=True)
        variance = jnp.mean(jnp.square(raw - mean), axis=axes, keepdims=True)
        return (raw - mean) * lax.rsqrt(variance + 1e-4) + bias
    if cfg.preact_norm:
        raw = (raw - state.mean[index]) / state.rms[index]
    return raw + bias


def sample_hidden(z: jax.Array, sigma: jax.Array, key: jax.Array, index: int,
                  cfg: Config, deterministic: bool = False) -> jax.Array:
    if not deterministic:
        noise = jax.random.logistic(jax.random.fold_in(key, index), z.shape)
        z = z + sigma * noise
    if cfg.method == "plain_wm":
        return (z >= 0.0).astype(jnp.float32)
    return signed(z)


def stream_input(obs: jax.Array, hidden: tuple[jax.Array, ...], index: int,
                 cfg: Config) -> jax.Array:
    if index == 0:
        return normalize_obs(obs)
    if cfg.post_linear_skip and index == DEPTH:
        return ALPHA * sum(value.astype(jnp.float32) for value in hidden[3:index])
    previous = hidden[index - 1].astype(jnp.float32)
    if index == 3:
        return previous.reshape(previous.shape[0], -1)
    if index <= 4:
        return previous
    return hidden[3].astype(jnp.float32) + ALPHA * sum(
        value.astype(jnp.float32) for value in hidden[4:index])


def forward_all(state: State, obs: jax.Array, key: jax.Array, cfg: Config,
                deterministic: bool = False):
    x = normalize_obs(obs)
    stream = None
    hidden, raw_layers, z_layers = [], [], []
    for index, layer in enumerate(state.params[:-1]):
        if index == 3:
            x = x.reshape(x.shape[0], -1)
        weight = effective_kernel(layer.kernel, index, cfg)
        raw = linear(x, weight, index, cfg)
        z = norm_preact(raw, layer.bias, state, index, cfg)
        if cfg.post_linear_skip and index > 3:
            z = z + ALPHA * stream
        if cfg.method == "backprop":
            h = jax.nn.relu(z)
        elif cfg.method == "ste":
            h = clipped_ste(z)
        else:
            h = sample_hidden(z, state.sigma[index], key, index, cfg, deterministic)
        hidden.append(h if cfg.method == "backprop" else h.astype(jnp.int8))
        raw_layers.append(raw)
        z_layers.append(z)
        if cfg.post_linear_skip:
            if index == 3:
                stream = h.astype(jnp.float32)
            elif index > 3:
                stream = stream + h.astype(jnp.float32)
            x = h
        else:
            x = x + ALPHA * h if index > 3 else h
    if cfg.post_linear_skip:
        x = ALPHA * stream
    head = state.params[-1]
    output = linear(x, head.kernel, DEPTH, cfg) + head.bias
    return output, tuple(hidden), tuple(raw_layers), tuple(z_layers)


def value_bins() -> jax.Array:
    return jnp.linspace(-12.0, 12.0, VALUE_BINS)


def symlog(value: jax.Array) -> jax.Array:
    return jnp.sign(value) * jnp.log1p(jnp.abs(value))


def two_hot(value: jax.Array) -> jax.Array:
    bins = value_bins()
    scaled = jnp.clip(symlog(value), bins[0], bins[-1])
    high = jnp.clip(jnp.searchsorted(bins, scaled, side="right"), 1, VALUE_BINS - 1)
    low = high - 1
    fraction = (scaled - bins[low]) / (bins[high] - bins[low])
    return ((1.0 - fraction[..., None]) * jax.nn.one_hot(low, VALUE_BINS)
            + fraction[..., None] * jax.nn.one_hot(high, VALUE_BINS))


def distributional_value(logits: jax.Array) -> jax.Array:
    scaled = jnp.sum(jax.nn.softmax(logits) * value_bins(), axis=-1)
    return jnp.sign(scaled) * jnp.expm1(jnp.abs(scaled))


def forward(state: State, observations: jax.Array, key: jax.Array, cfg: Config,
            *, deterministic: bool = False):
    output, hidden, _, z_layers = forward_all(state, observations, key, cfg, deterministic)
    logits = output[:, :-VALUE_BINS]
    value = distributional_value(output[:, -VALUE_BINS:])
    if cfg.method in ANC_METHODS or cfg.method == "plain_wm":
        scores = tuple(hidden_score(z, bit_signs(h, cfg), state.sigma[index], cfg)
                       for index, (z, h) in enumerate(zip(z_layers, hidden)))
    else:
        scores = ()
    return logits, value, hidden, scores


def readout(output: jax.Array, key: jax.Array):
    logits = output[:, :-VALUE_BINS]
    critic = output[:, -VALUE_BINS:]
    action = jax.random.categorical(jax.random.fold_in(key, DEPTH), logits)
    logprob = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], axis=1)[:, 0]
    return action, logprob, distributional_value(critic)


def act(state: State, obs: jax.Array, key: jax.Array, cfg: Config,
        deterministic: bool = False):
    output, hidden, _, _ = forward_all(state, obs, key, cfg, deterministic)
    return (*readout(output, key), hidden)


def gae(reward: jax.Array, value: jax.Array, terminated: jax.Array,
        valid: jax.Array, last_value: jax.Array, gamma: float = 0.99,
        gae_lambda: float = 0.95, budget_padding: jax.Array | None = None):
    if budget_padding is None:
        budget_padding = jnp.zeros_like(valid)

    def step(carry, transition):
        next_value, next_advantage = carry
        current_reward, current_value, cut, keep, padded = transition
        continuation = keep & ~cut
        advantage = jnp.where(
            keep,
            current_reward - current_value + gamma * jnp.where(
                continuation, next_value + gae_lambda * next_advantage, 0.0),
            0.0)
        return (jnp.where(padded, next_value, jnp.where(keep, current_value, 0.0)),
                jnp.where(padded, next_advantage, advantage)), advantage

    _, advantages = lax.scan(
        step, (last_value, jnp.zeros_like(last_value)),
        (reward, value, terminated, valid, budget_padding), reverse=True)
    return advantages, jnp.where(valid, advantages + value, 0.0)


def mask_lanes(value: jax.Array, valid: jax.Array) -> jax.Array:
    mask = valid.reshape((-1,) + (1,) * (value.ndim - 1))
    return jnp.where(mask, value, 0.0)


def masked_mean(value: jax.Array, valid: jax.Array) -> jax.Array:
    mask = valid.reshape(valid.shape + (1,) * (value.ndim - valid.ndim))
    expanded = jnp.broadcast_to(mask, value.shape)
    return jnp.sum(jnp.where(expanded, value, 0.0)) / jnp.maximum(expanded.sum(), 1)


def normalize_advantage(advantage: jax.Array, valid: jax.Array) -> jax.Array:
    centered = advantage - masked_mean(advantage, valid)
    return jnp.where(valid, centered * lax.rsqrt(masked_mean(centered ** 2, valid) + 1e-8), 0.0)


def outside_ppo_clip(ratio: jax.Array, reward: jax.Array, clip: float,
                     ratio_cap: float = 0.0) -> jax.Array:
    outside = ((reward > 0.0) & (ratio > 1.0 + clip)) | ((reward < 0.0) & (ratio < 1.0 - clip))
    if ratio_cap > 0.0:
        outside |= (reward < 0.0) & (ratio > ratio_cap)
    return outside


def clipped_factor(ratio: jax.Array, score: jax.Array, reward: jax.Array,
                   clip: float, ratio_cap: float = 0.0) -> jax.Array:
    return jnp.where(outside_ppo_clip(ratio, reward, clip, ratio_cap),
                     0.0, ratio * score * reward)


def logistic_score(z: jax.Array, signs: jax.Array, sigma: jax.Array) -> jax.Array:
    return signs * jax.nn.sigmoid(-signs * z / sigma) / sigma


def bit_signs(hidden: jax.Array, cfg: Config) -> jax.Array:
    values = hidden.astype(jnp.float32)
    return 2.0 * values - 1.0 if cfg.method == "plain_wm" else values


def hidden_score(z: jax.Array, signs: jax.Array, sigma: jax.Array,
                 cfg: Config) -> jax.Array:
    del cfg
    return logistic_score(z, signs, sigma)


def hidden_ratio(z: jax.Array, old_z: jax.Array, signs: jax.Array,
                 sigma: jax.Array) -> jax.Array:
    new_logp = -jax.nn.softplus(-signs * z / sigma)
    old_logp = -jax.nn.softplus(-signs * old_z / sigma)
    return jnp.exp(jnp.clip(new_logp - old_logp, -10.0, 10.0))


def local_reward(message: jax.Array, hidden: jax.Array | None, *,
                 unipolar: bool = False, residual: bool = False) -> jax.Array:
    reward = message
    if hidden is not None:
        bit = hidden.astype(jnp.float32)
        if unipolar:
            bit = bit - 0.5
        reward = bit * reward
    return (ALPHA if residual else 1.0) * reward


def local_reward_rms(message: jax.Array, hidden: jax.Array | None = None, *,
                     unipolar: bool = False, enabled: bool = True,
                     valid: jax.Array | None = None, residual: bool = False) -> jax.Array:
    reward = local_reward(message, hidden, unipolar=unipolar, residual=residual)
    if not enabled:
        return reward
    return layer_reward_rms(reward, valid)


def local_weight_gradient(inputs: jax.Array, message: jax.Array, hidden: jax.Array,
                          score: jax.Array, *, unipolar: bool = False,
                          normalize: bool = True) -> jax.Array:
    reward = local_reward_rms(message, hidden, unipolar=unipolar, enabled=normalize)
    return jnp.einsum("bo,bi->io", reward * score, inputs) / jnp.maximum(inputs.shape[0], 1)


def layer_reward_rms(reward: jax.Array, valid: jax.Array | None = None) -> jax.Array:
    square_mean = jnp.mean(reward ** 2) if valid is None else masked_mean(reward ** 2, valid)
    return reward * lax.rsqrt(square_mean + 1e-8)


def ppo_loss(output: jax.Array, batch, cfg: Config):
    action, old_logprob, advantage, target, valid = batch
    logits = output[:, :-VALUE_BINS]
    logprob = jax.nn.log_softmax(logits)
    chosen = jnp.take_along_axis(logprob, action[:, None], axis=1)[:, 0]
    gap = jnp.clip(chosen - old_logprob, -10.0, 10.0)
    ratio = jnp.exp(gap)
    bounded = jnp.clip(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip)
    actor = jnp.minimum(ratio * advantage, bounded * advantage)
    actor = jnp.where((advantage < 0.0) & (ratio > cfg.head_ratio_cap), 0.0, actor)
    value_loss = -jnp.sum(two_hot(target) * jax.nn.log_softmax(output[:, -VALUE_BINS:]), axis=-1)
    entropy = -jnp.sum(jnp.exp(logprob) * logprob, axis=-1)
    loss = -actor + cfg.vf_coef * value_loss - cfg.entropy_coef * entropy
    return masked_mean(loss, valid), (
        masked_mean(entropy, valid),
        masked_mean(jnp.abs(ratio - 1.0) > cfg.ppo_clip, valid),
        masked_mean(jnp.expm1(gap) - gap, valid))


def clip_gradient(gradient, limit: float):
    if limit == 0.0:
        return gradient
    norm = jnp.sqrt(sum(jnp.vdot(leaf, leaf) for leaf in jax.tree.leaves(gradient)))
    scale = limit / jnp.maximum(norm, limit)
    return jax.tree.map(lambda leaf: leaf * scale, gradient)


def layer_rate(index: int, rate: jax.Array | float, cfg: Config) -> jax.Array | float:
    scale = cfg.l1_lr_scale if index == 0 else cfg.head_lr_mult if index == DEPTH else 1.0
    return rate * scale


def adam(layer: Layer, first: Layer, second: Layer, count: jax.Array,
         gradient: Layer, rate: jax.Array | float, cfg: Config, active: jax.Array):
    count = count + active.astype(count.dtype)
    epsilon = 1e-5 if cfg.method in ANC_METHODS else 1e-8

    def update_leaf(parameter, m, v, grad, decay):
        next_m = 0.9 * m + 0.1 * grad
        next_v = 0.999 * v + 0.001 * grad * grad
        step = jnp.maximum(count, 1)
        corrected = (next_m / (1.0 - 0.9 ** step)) / (
            jnp.sqrt(next_v / (1.0 - 0.999 ** step)) + epsilon)
        next_parameter = parameter - rate * (corrected + decay * parameter)
        return (jnp.where(active, next_parameter, parameter),
                jnp.where(active, next_m, m), jnp.where(active, next_v, v))

    kernel = update_leaf(layer.kernel, first.kernel, second.kernel, gradient.kernel,
                         cfg.weight_decay)
    bias = update_leaf(layer.bias, first.bias, second.bias, gradient.bias, 0.0)
    return (Layer(kernel[0], bias[0]), Layer(kernel[1], bias[1]),
            Layer(kernel[2], bias[2]), count)


def shuffled_batches(key: jax.Array, total: int, minibatches: int) -> jax.Array:
    batch_size = math.ceil(total / minibatches)
    indices = jax.random.permutation(key, total)
    return jnp.pad(indices, (0, batch_size * minibatches - total),
                   constant_values=total).reshape(minibatches, batch_size)


def load_batch(flat, indices):
    obs, action, logprob, advantage, target, valid = flat
    batch_valid = valid[indices] & (indices < obs.shape[0])
    return obs[indices], (action[indices], logprob[indices], advantage[indices],
                          target[indices], batch_valid)


def flatten_rollout(rollout: Rollout, advantage: jax.Array, target: jax.Array):
    flatten = lambda value: value.reshape((-1,) + value.shape[2:])
    return tuple(flatten(value) for value in (
        rollout.obs, rollout.action, rollout.logprob, advantage, target, rollout.valid))


def global_update_minibatch(state: State, obs: jax.Array, data, key: jax.Array,
                            rate: jax.Array | float, cfg: Config):
    def objective(params):
        output, _, _, _ = forward_all(state._replace(params=params), obs, key, cfg)
        return ppo_loss(output, data, cfg)

    (loss, metrics), gradient = jax.value_and_grad(objective, has_aux=True)(state.params)
    del loss
    active = data[-1].any()
    gradient = clip_gradient(gradient, cfg.grad_clip)
    updates = tuple(adam(layer, first, second, state.steps[index], grad,
                         layer_rate(index, rate, cfg), cfg, active)
                    for index, (layer, first, second, grad) in enumerate(
                        zip(state.params, state.m, state.v, gradient)))
    params, first, second, counts = zip(*updates)
    next_state = state._replace(params=params, m=first, v=second,
                                steps=jnp.stack(counts))
    return next_state, metrics, active.astype(jnp.float32)


def global_update(state: State, flat, key: jax.Array, rate: jax.Array | float,
                  cfg: Config):
    total = flat[0].shape[0]
    batches = min(cfg.minibatches, total)

    def epoch(carry, epoch_index):
        current, metric_sum, active_count = carry
        order = shuffled_batches(jax.random.fold_in(key, epoch_index), total, batches)

        def minibatch(batch_carry, scan_values):
            current, metric_sum, active_count = batch_carry
            batch_index, indices = scan_values
            obs, data = load_batch(flat, indices)
            batch_key = jax.random.fold_in(key, epoch_index * batches + batch_index)
            current, metrics, active = global_update_minibatch(
                current, obs, data, batch_key, rate, cfg)
            return (current, metric_sum + jnp.stack(metrics) * active,
                    active_count + active), None

        (current, metric_sum, active_count), _ = lax.scan(
            minibatch, (current, metric_sum, active_count),
            (jnp.arange(batches), order))
        return (current, metric_sum, active_count), None

    (state, metric_sum, active_count), _ = lax.scan(
        epoch, (state, jnp.zeros((3,), jnp.float32), jnp.float32(0.0)),
        jnp.arange(cfg.epochs))
    return state, metric_sum / jnp.maximum(active_count, 1.0)


def head_credit(output: jax.Array, data, cfg: Config):
    action, old_logprob, advantage, target, valid = data
    logits = output[:, :-VALUE_BINS]
    logprob = jax.nn.log_softmax(logits)
    probabilities = jnp.exp(logprob)
    selected = jax.nn.one_hot(action, logits.shape[-1])
    gap = jnp.sum(logprob * selected, axis=-1) - old_logprob
    ratio = jnp.exp(jnp.clip(gap, -20.0, 20.0))
    clipped = outside_ppo_clip(ratio, advantage, cfg.wm_ppo_clip, cfg.head_ratio_cap)
    weight = jnp.where(clipped, 0.0, ratio * advantage)
    entropy_term = jnp.sum(probabilities * logprob, axis=-1, keepdims=True)
    actor = (weight[:, None] * (selected - probabilities)
             - cfg.entropy_coef * probabilities * (logprob - entropy_term))
    critic = cfg.vf_coef * (two_hot(target) - jax.nn.softmax(output[:, -VALUE_BINS:]))
    metrics = (masked_mean(-entropy_term[:, 0], valid),
               masked_mean(jnp.abs(ratio - 1.0) > cfg.wm_ppo_clip, valid),
               masked_mean(ratio - 1.0 - jnp.clip(gap, -20.0, 20.0), valid),
               jnp.max(mask_lanes(ratio, valid)))
    return mask_lanes(jnp.concatenate((actor, critic), axis=-1), valid), metrics


def skip_stream(hidden: tuple[jax.Array, ...], index: int) -> jax.Array:
    return ALPHA * sum(value.astype(jnp.float32) for value in hidden[3:index])


def post_skip_credit(incoming, index: int, cfg: Config):
    if cfg.post_linear_skip and index >= 3:
        direct, bus = incoming
        return direct + bus, bus
    return incoming, None


def wm_local_visit(index: int, layer: Layer, behavior: State, obs: jax.Array,
                   hidden: tuple[jax.Array, ...], data, incoming, cfg: Config):
    valid = data[-1]
    count = jnp.maximum(valid.sum(), 1)
    x = stream_input(obs, hidden, index, cfg)
    weight = effective_kernel(layer.kernel, index, cfg)
    h = hidden[index]
    signs = bit_signs(h, cfg)
    sigma = behavior.sigma[index]
    z = norm_preact(linear(x, weight, index, cfg), layer.bias, behavior, index, cfg)
    old_layer = behavior.params[index]
    old_weight = effective_kernel(old_layer.kernel, index, cfg)
    old_z = norm_preact(linear(x, old_weight, index, cfg), old_layer.bias,
                        behavior, index, cfg)
    if cfg.post_linear_skip and index > 3:
        skip = skip_stream(hidden, index)
        z = z + skip
        old_z = old_z + skip
    ratio = hidden_ratio(z, old_z, signs, sigma)
    score = hidden_score(z, signs, sigma, cfg)
    incoming, bus = post_skip_credit(incoming, index, cfg)
    residual = index > 3 and not cfg.post_linear_skip
    pre_gated = cfg.method in ANC_METHODS and index < 3
    utility = (incoming if pre_gated else
               local_reward(incoming, h, residual=residual))
    utility = local_reward_rms(utility, enabled=cfg.layer_reward_rms, valid=valid)
    factor = clipped_factor(ratio, score, utility, cfg.wm_ppo_clip,
                            cfg.hidden_ratio_cap)
    factor = mask_lanes(factor, valid)
    std = behavior.rms[index] if cfg.preact_norm else 1.0
    kernel_q = -factor / (count * std)
    bias_q = -factor / count
    gradient = Layer(kernel_grad(x, kernel_q, layer.kernel, index, cfg),
                     bias_q.sum(axis=tuple(range(bias_q.ndim - 1))))
    message = relay(factor / std, weight, x, index, cfg) if index else ()
    if index == 3:
        message = message.reshape(hidden[2].shape)
    if cfg.method in ANC_METHODS and 0 < index <= 3:
        message = local_reward(message, hidden[index - 1])
    if index > 3:
        if cfg.post_linear_skip:
            message = (message, bus + ALPHA * factor)
        else:
            message = incoming + message
    clipped = outside_ppo_clip(ratio, utility, cfg.wm_ppo_clip,
                               cfg.hidden_ratio_cap)
    hidden_clip_fraction = masked_mean(clipped, valid)
    hidden_ratio_max = jnp.max(mask_lanes(ratio, valid))
    return gradient, message, hidden_clip_fraction, hidden_ratio_max


def activate_layer(state: State, obs: jax.Array, hidden: tuple[jax.Array, ...],
                   key: jax.Array, index: int, cfg: Config):
    x = stream_input(obs, hidden, index, cfg)
    layer = state.params[index]
    weight = effective_kernel(layer.kernel, index, cfg)
    z = norm_preact(linear(x, weight, index, cfg), layer.bias, state, index, cfg)
    if cfg.post_linear_skip and index > 3:
        z = z + skip_stream(hidden, index)
    h = sample_hidden(z, state.sigma[index], key, index, cfg)
    return h, z


def local_update_minibatch(state: State, behavior: State, obs: jax.Array, data,
                           key: jax.Array, rate: jax.Array | float, cfg: Config,
                           received):
    sent = received
    hidden = ()
    hidden_clip_sum, hidden_ratio_max = jnp.float32(0.0), jnp.float32(0.0)
    active = data[-1].any()
    for index in range(DEPTH):
        layer = state.params[index]
        h, _ = activate_layer(state, obs, hidden, key, index, cfg)
        hidden = hidden + (h.astype(jnp.int8),)
        gradient, message, hidden_clip, ratio_max = wm_local_visit(
            index, layer, behavior, obs, hidden, data, received[index], cfg)
        gradient = clip_gradient(gradient, cfg.grad_clip)
        updated = adam(layer, state.m[index], state.v[index], state.steps[index],
                       gradient, layer_rate(index, rate, cfg), cfg, active)
        state = state._replace(
            params=state.params[:index] + (updated[0],) + state.params[index + 1:],
            m=state.m[:index] + (updated[1],) + state.m[index + 1:],
            v=state.v[:index] + (updated[2],) + state.v[index + 1:],
            steps=state.steps.at[index].set(updated[3]))
        hidden_clip_sum = hidden_clip_sum + hidden_clip
        hidden_ratio_max = jnp.maximum(hidden_ratio_max, ratio_max)
        if index:
            sent = sent[:index - 1] + (message,) + sent[index:]

    head_index = DEPTH
    head = state.params[head_index]
    x = stream_input(obs, hidden, head_index, cfg)
    output = linear(x, head.kernel, head_index, cfg) + head.bias
    credit, head_metrics = head_credit(output, data, cfg)
    count = jnp.maximum(data[-1].sum(), 1)
    loss_gradient = -credit / count
    gradient = Layer(kernel_grad(x, loss_gradient, head.kernel, head_index, cfg),
                     loss_gradient.sum(axis=0))
    branch = relay(credit, head.kernel, x, head_index, cfg)
    message = ((jnp.zeros_like(branch), ALPHA * branch)
               if cfg.post_linear_skip else branch)
    gradient = clip_gradient(gradient, cfg.grad_clip)
    updated = adam(head, state.m[head_index], state.v[head_index],
                   state.steps[head_index], gradient,
                   layer_rate(head_index, rate, cfg), cfg, active)
    state = state._replace(
        params=state.params[:head_index] + (updated[0],),
        m=state.m[:head_index] + (updated[1],),
        v=state.v[:head_index] + (updated[2],),
        steps=state.steps.at[head_index].set(updated[3]))
    sent = sent[:DEPTH - 1] + (message,)
    metrics = (head_metrics[0], head_metrics[1], head_metrics[2],
               hidden_clip_sum / DEPTH, hidden_ratio_max, head_metrics[3])
    return state, sent, metrics


def wm_update(state: State, behavior: State, flat, key: jax.Array,
              rate: jax.Array | float, cfg: Config):
    total = flat[0].shape[0]
    batches = min(cfg.minibatches, total)
    batch_size = math.ceil(total / batches)
    pending = tuple(jnp.zeros((batch_size, *shape), jnp.float32)
                    for shape in hidden_layout(cfg))
    if cfg.post_linear_skip:
        pending = pending[:3] + tuple((message, message) for message in pending[3:])

    def epoch(carry, epoch_index):
        current, metric_sum, active_count = carry
        order = shuffled_batches(jax.random.fold_in(key, epoch_index), total, batches)

        def minibatch(batch_carry, scan_values):
            current, received, metric_sum, active_count = batch_carry
            batch_index, indices = scan_values
            obs, data = load_batch(flat, indices)
            batch_key = jax.random.fold_in(key, epoch_index * batches + batch_index)
            current, received, metrics = local_update_minibatch(
                current, behavior, obs, data, batch_key, rate, cfg, received)
            active = data[-1].any().astype(jnp.float32)
            return (current, received, metric_sum + jnp.stack(metrics) * active,
                    active_count + active), None

        (current, _, metric_sum, active_count), _ = lax.scan(
            minibatch, (current, pending, metric_sum, active_count),
            (jnp.arange(batches), order))
        return (current, metric_sum, active_count), None

    (state, metric_sum, active_count), _ = lax.scan(
        epoch, (state, jnp.zeros((6,), jnp.float32), jnp.float32(0.0)),
        jnp.arange(cfg.epochs))
    values = metric_sum / jnp.maximum(active_count, 1.0)
    return state, (values[0], values[1], values[2], values[3],
                   jnp.maximum(values[4], 1.0), jnp.maximum(values[5], 1.0))


def update(state: State, rollout: Rollout, key: jax.Array, rate: jax.Array | float,
           cfg: Config):
    advantage, target = gae(rollout.reward, rollout.value, rollout.cut, rollout.valid,
                            rollout.last_value, cfg.gamma, cfg.gae_lambda,
                            rollout.budget_padding)
    centered_error = target - rollout.value
    ev = 1.0 - masked_mean((centered_error - masked_mean(centered_error, rollout.valid)) ** 2,
                           rollout.valid) / (
        masked_mean((target - masked_mean(target, rollout.valid)) ** 2, rollout.valid) + 1e-8)
    flat = flatten_rollout(rollout, normalize_advantage(advantage, rollout.valid), target)
    if cfg.method in ANC_METHODS or cfg.method == "plain_wm":
        state, metrics = wm_update(state, state, flat, key, rate, cfg)
    else:
        state, metrics = global_update(state, flat, key, rate, cfg)
        metrics = (*metrics, jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1.0))
    return state, (ev, *metrics)


def ppo_update(state: State, observations: jax.Array, actions: jax.Array,
               old_logprob: jax.Array, advantages: jax.Array,
               targets: jax.Array, valid: jax.Array, key: jax.Array,
               cfg: Config) -> State:
    """Apply PPO epochs to supplied rollout targets and behavior log probabilities."""
    if observations.ndim == 5:
        observations = observations.reshape((-1,) + observations.shape[2:])
    flat = tuple(value.reshape(-1) for value in
                 (actions, old_logprob, advantages, targets, valid))
    data = (observations, *flat)
    if cfg.method in ANC_METHODS or cfg.method == "plain_wm":
        state, _ = wm_update(state, state, data, key, cfg.lr, cfg)
    else:
        state, _ = global_update(state, data, key, cfg.lr, cfg)
    return state


def moment_sums(raw_layers: tuple[jax.Array, ...], z_layers: tuple[jax.Array, ...],
                active: jax.Array,
                state: State, cfg: Config):
    lane_count = active.sum().astype(jnp.float32)
    result = []
    for index, (raw, z) in enumerate(zip(raw_layers, z_layers)):
        axes = tuple(range(raw.ndim - 1))
        mask = active.reshape((-1,) + (1,) * (raw.ndim - 1))
        sites = math.prod(raw.shape[1:-1])
        denominator = jnp.maximum(lane_count * sites, 1.0)
        mean = jnp.sum(jnp.where(mask, raw, 0.0), axis=axes) / denominator
        square = jnp.sum(jnp.where(mask, raw * raw, 0.0), axis=axes) / denominator
        if cfg.method in ANC_METHODS:
            probability = jax.nn.sigmoid(z / state.sigma[index])
            conditional = 4.0 * probability * (1.0 - probability)
            variance = jnp.sum(jnp.where(mask, conditional, 0.0), axis=axes) / denominator
        else:
            variance = jnp.zeros_like(mean)
        result.append((mean * lane_count, square * lane_count, variance * lane_count))
    return tuple(result), lane_count


def record_action(state: State, obs: jax.Array, active: jax.Array,
                  key: jax.Array, cfg: Config):
    output, _, raw_layers, z_layers = forward_all(state, obs, key, cfg)
    action, logprob, value = readout(output, key)
    moments, count = moment_sums(raw_layers, z_layers, active, state, cfg)
    return action, logprob, value, moments, count


def adapt(state: State, moments, count: jax.Array, progress: float,
          cfg: Config) -> State:
    means, rms_values = [], []
    if cfg.preact_norm:
        for index, (total, square, _) in enumerate(moments):
            mean = total / jnp.maximum(count, 1.0)
            second = square / jnp.maximum(count, 1.0)
            std = jnp.sqrt(jnp.maximum(second - mean * mean, 1e-4))
            means.append(jnp.where(count > 0.0, 0.95 * state.mean[index] + 0.05 * mean,
                                   state.mean[index]))
            rms_values.append(jnp.where(
                count > 0.0,
                jnp.sqrt(0.95 * state.rms[index] ** 2 + 0.05 * std ** 2),
                state.rms[index]))
    if cfg.method not in ANC_METHODS:
        return state._replace(mean=tuple(means) if means else state.mean,
                              rms=tuple(rms_values) if rms_values else state.rms)
    fraction = jnp.clip((progress - cfg.homeo_start_frac) /
                        (cfg.homeo_end_frac - cfg.homeo_start_frac), 0.0, 1.0)
    target = cfg.var_target_start + fraction * (cfg.var_target_end - cfg.var_target_start)
    sigma, variance = [], []
    for index, (_, _, var_sum) in enumerate(moments):
        observed = var_sum / jnp.maximum(count, 1.0)
        measured = jnp.where(count > 0.0, 0.5 * state.variance[index] + 0.5 * observed,
                             state.variance[index])
        correction = jnp.clip(jnp.log((target + 2e-4) / (measured + 2e-4)), -1.0, 1.0)
        next_sigma = jnp.clip(state.sigma[index] * jnp.exp(cfg.homeo_gain * correction),
                              1e-4, 10.0)
        sigma.append(jnp.where(count > 0.0, next_sigma, state.sigma[index]))
        variance.append(measured)
    return state._replace(mean=tuple(means) if means else state.mean,
                          rms=tuple(rms_values) if rms_values else state.rms,
                          sigma=tuple(sigma), variance=tuple(variance))


def calibrate_preact(state: State, obs: jax.Array, key: jax.Array,
                     cfg: Config) -> State:
    del key
    x = normalize_obs(obs)
    stream = None
    means, rms_values = [], []
    for index, layer in enumerate(state.params[:-1]):
        if index == 3:
            x = x.reshape(x.shape[0], -1)
        raw = linear(x, effective_kernel(layer.kernel, index, cfg), index, cfg)
        axes = tuple(range(raw.ndim - 1))
        mean = jnp.mean(raw, axis=axes)
        rms = jnp.sqrt(jnp.maximum(jnp.mean(raw * raw, axis=axes) - mean * mean, 1e-4))
        means.append(mean)
        rms_values.append(rms)
        z = (raw - mean) / rms + layer.bias
        if cfg.post_linear_skip and index > 3:
            z = z + ALPHA * stream
        h = sample_hidden(z, state.sigma[index], jax.random.PRNGKey(index), index,
                          cfg, deterministic=True)
        if cfg.post_linear_skip:
            if index == 3:
                stream = h.astype(jnp.float32)
            elif index > 3:
                stream = stream + h.astype(jnp.float32)
            x = h
        else:
            x = x + ALPHA * h if index > 3 else h
    return state._replace(mean=tuple(means), rms=tuple(rms_values))


def learning_rate(cfg: Config, progress: float) -> float:
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _environment(game: str, n: int, *, threads: int, seed: int):
    from .atari_env import VecAtari
    return VecAtari(game, n, threads=threads, seed=seed)


def evaluate(state: State, cfg: Config, env_factory, eval_act, key: jax.Array,
             deterministic_hidden: bool):
    env = env_factory(cfg.game, cfg.eval_games, threads=min(cfg.eval_games, cfg.threads),
                      seed=cfg.seed + 19_997)
    running = np.zeros(cfg.eval_games, np.float64)
    complete = np.zeros(cfg.eval_games, bool)
    obs = env.obs
    try:
        for step in range(cfg.eval_max_steps):
            action = eval_act(state, obs, jax.random.fold_in(key, step),
                              deterministic_hidden)[0]
            obs, _, raw, done, _, valid = env.step(np.asarray(action))
            running += np.where(np.asarray(valid) & ~complete, raw, 0.0)
            complete |= np.asarray(done) & np.asarray(valid)
            if hasattr(env, "finished"):
                env.finished.clear()
            if complete.all():
                break
    finally:
        env.close()
    return running.tolist(), int(complete.sum()), int(cfg.eval_games - complete.sum())


def write_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _add_moments(left, right):
    return tuple(tuple(a + b for a, b in zip(one, two)) for one, two in zip(left, right))


def train(cfg: Config, env_factory=None) -> dict:
    validate_config(cfg)
    env_factory = env_factory or _environment
    cfg.out.mkdir(parents=True, exist_ok=True)
    result_path = cfg.out / "result.json"
    record = jax.jit(partial(record_action, cfg=cfg))
    eval_act = jax.jit(lambda state, obs, key, deterministic: act(
        state, obs, key, cfg, deterministic)[:3], static_argnums=(3,))
    learn = jax.jit(partial(update, cfg=cfg), donate_argnums=(0,))
    adapt_stats = jax.jit(partial(adapt, cfg=cfg), donate_argnums=(0,))
    key = jax.random.PRNGKey(cfg.seed)
    widths = ((cfg.envs + 1) // 2, cfg.envs // 2) if cfg.pipeline and cfg.envs > 1 else (cfg.envs,)
    widths = tuple(value for value in widths if value > 0)
    offsets = np.cumsum((0, *widths[:-1]))
    target_steps = cfg.total_frames // 4
    rollout_count = math.ceil(target_steps / (cfg.envs * cfg.rollout))
    steps = rollouts = episodes = valid_transitions = 0
    training_returns = deque(maxlen=100)
    start_time = time.monotonic()
    next_eval = cfg.eval_every_frames
    evaluations = []
    with ExitStack() as stack:
        envs = []
        for index, size in enumerate(widths):
            env = env_factory(cfg.game, size, threads=max(1, cfg.threads // len(widths)),
                              seed=cfg.seed + int(offsets[index]))
            stack.callback(env.close)
            envs.append(env)
        observations = [env.obs for env in envs]
        state = init_network(key, int(envs[0].actions), cfg)
        if cfg.calibrate and cfg.preact_norm:
            calibration_size = min(32, cfg.envs)
            calibration_env = env_factory(cfg.game, calibration_size,
                                          threads=max(1, cfg.threads),
                                          seed=cfg.seed + 1_000_003)
            try:
                calibration_obs = [np.asarray(calibration_env.obs)]
                rng = np.random.default_rng(cfg.seed + 1_000_003)
                for _ in range(cfg.calibrate_rollouts * 4):
                    actions = rng.integers(0, calibration_env.actions, calibration_size)
                    calibration_obs.append(np.asarray(calibration_env.step(actions)[0]))
                sample = np.concatenate(calibration_obs, axis=0)[:512]
                state = calibrate_preact(state, jnp.asarray(sample), key, cfg)
            finally:
                calibration_env.close()

        pending_reset = [np.zeros(size, bool) for size in widths]
        returns = [np.zeros(size, np.float64) for size in widths]
        asynchronous = [hasattr(env, "send") and hasattr(env, "recv") for env in envs]
        pool = (stack.enter_context(ThreadPoolExecutor(max_workers=len(widths)))
                if len(widths) > 1 and not all(asynchronous) else None)
        next_moments = tuple((jnp.zeros_like(layer.bias), jnp.zeros_like(layer.bias),
                              jnp.zeros_like(layer.bias)) for layer in state.params[:-1])
        next_count = jnp.float32(0.0)

        while steps < target_steps:
            round_start = time.monotonic()
            length = min(cfg.rollout, math.ceil((target_steps - steps) / cfg.envs))
            padding = (steps + np.arange(length * cfg.envs).reshape(length, cfg.envs)
                       >= target_steps)
            obs_buffer = np.zeros((length, cfg.envs, 84, 84, 4), np.uint8)
            action_buffer = np.zeros((length, cfg.envs), np.int32)
            logprob_buffer = np.zeros((length, cfg.envs), np.float32)
            value_buffer = np.zeros((length, cfg.envs), np.float32)
            reward_buffer = np.zeros((length, cfg.envs), np.float32)
            cut_buffer = np.zeros((length, cfg.envs), bool)
            valid_buffer = np.zeros((length, cfg.envs), bool)
            key, rollout_key = jax.random.split(key)

            def finish(index, transition_step, receive, counted):
                nonlocal episodes
                obs, _, raw, done, life_lost, usable = receive()
                observations[index] = obs
                usable = np.asarray(usable, bool)
                done = np.asarray(done, bool)
                pending_reset[index] = done & usable
                keep = usable & counted
                ended = keep & done
                lane_slice = slice(offsets[index], offsets[index] + widths[index])
                valid_buffer[transition_step, lane_slice] = keep
                cut_buffer[transition_step, lane_slice] = ended | (
                    keep & np.asarray(life_lost, bool) & cfg.life_loss)
                reward_buffer[transition_step, lane_slice] = np.where(keep, np.sign(raw), 0.0)
                returns[index] += np.where(keep, raw, 0.0)
                training_returns.extend(float(value) for value in returns[index][ended])
                episodes += int(ended.sum())
                returns[index][ended] = 0.0
                if hasattr(envs[index], "finished"):
                    envs[index].finished.clear()

            pending = [False] * len(envs)
            for time_index in range(length):
                for index, (env, size) in enumerate(zip(envs, widths)):
                    lane_slice = slice(offsets[index], offsets[index] + size)
                    if pending[index]:
                        lane_ids = np.arange(offsets[index], offsets[index] + size)
                        counted_previous = ~padding[time_index - 1, lane_ids]
                        if asynchronous[index]:
                            receive = env.recv
                        else:
                            receive = pending[index].result
                        finish(index, time_index - 1, receive, counted_previous)
                    active = ~padding[time_index, lane_slice] & ~pending_reset[index]
                    observations[index] = np.asarray(observations[index])
                    obs_buffer[time_index, lane_slice] = observations[index].transpose(0, 2, 3, 1)
                    step_key = jax.random.fold_in(rollout_key, time_index * len(envs) + index)
                    action, logprob, value, moments, count = record(
                        state, observations[index], active, step_key)
                    action = np.asarray(action)
                    action_buffer[time_index, lane_slice] = action
                    logprob_buffer[time_index, lane_slice] = np.asarray(logprob)
                    value_buffer[time_index, lane_slice] = np.asarray(value)
                    next_moments = _add_moments(next_moments, moments)
                    next_count = next_count + count
                    if asynchronous[index]:
                        env.send(action)
                        pending[index] = True
                    elif pool is not None:
                        pending[index] = pool.submit(env.step, action)
                    else:
                        transition = env.step(action)
                        finish(index, time_index, lambda transition=transition: transition,
                               ~padding[time_index, lane_slice])
            for index, job in enumerate(pending):
                if job:
                    lane_ids = np.arange(offsets[index], offsets[index] + widths[index])
                    counted = ~padding[length - 1, lane_ids]
                    if asynchronous[index]:
                        finish(index, length - 1, envs[index].recv, counted)
                    else:
                        finish(index, length - 1, job.result, counted)

            tail_values = []
            for index, obs in enumerate(observations):
                tail_key = jax.random.fold_in(rollout_key, length * len(envs) + index)
                tail_values.append(eval_act(state, obs, tail_key, False)[2])
            last_value = jnp.concatenate(tail_values)
            rollout = Rollout(
                jnp.asarray(obs_buffer), jnp.asarray(action_buffer), jnp.asarray(logprob_buffer),
                jnp.asarray(value_buffer), jnp.asarray(reward_buffer), jnp.asarray(cut_buffer),
                jnp.asarray(valid_buffer), last_value, jnp.asarray(padding))
            progress = rollouts / max(1, rollout_count - 1)
            rate = learning_rate(cfg, progress)
            trained = min(length * cfg.envs, target_steps - steps)
            frames = 4 * (steps + trained)
            final_rollout = steps + trained == target_steps
            should_eval = cfg.eval_games > 0 and cfg.eval_every_frames > 0 and (
                frames >= next_eval or final_rollout)
            state, metrics = learn(state, rollout,
                                   jax.random.fold_in(rollout_key, 42), rate)
            state = adapt_stats(state, next_moments, next_count, progress)
            next_moments = tuple((jnp.zeros_like(layer.bias), jnp.zeros_like(layer.bias),
                                  jnp.zeros_like(layer.bias)) for layer in state.params[:-1])
            next_count = jnp.float32(0.0)
            ev, entropy, clip_fraction, approximate_kl, hidden_clip, hidden_ratio, head_ratio = map(
                float, metrics)
            diagnostic = dict(ev=ev, policy_entropy=entropy, clip_fraction=clip_fraction,
                              approximate_kl=approximate_kl,
                              hidden_clip_fraction=hidden_clip,
                              hidden_ratio_max=hidden_ratio, head_ratio_max=head_ratio)
            rollouts += 1
            steps += trained
            valid_transitions += int(valid_buffer.sum())
            if should_eval:
                eval_key = jax.random.fold_in(jax.random.PRNGKey(cfg.seed + 20_001), rollouts)
                evaluation = dict(frames=frames, **diagnostic)
                for label, deterministic_hidden in (("deterministic_hidden", True),
                                                    ("stochastic_hidden", False)):
                    scores, completed, capped = evaluate(
                        state, cfg, env_factory, eval_act, eval_key, deterministic_hidden)
                    evaluation[f"{label}_returns"] = scores
                    evaluation[f"{label}_games"] = len(scores)
                    evaluation[f"{label}_completed_games"] = completed
                    evaluation[f"{label}_capped_games"] = capped
                evaluations.append(evaluation)
                next_eval = (frames // cfg.eval_every_frames + 1) * cfg.eval_every_frames
            elapsed = time.monotonic() - round_start
            recent = list(training_returns)
            result = dict(
                game=cfg.game, method=cfg.method, seed=cfg.seed,
                frames=frames, agent_steps=steps, rollouts=rollouts,
                training_episodes=episodes, valid_transitions=valid_transitions,
                budget_padding_steps=int(padding.sum()),
                training_return_mean=float(np.mean(recent)) if recent else None,
                training_return_median=float(np.median(recent)) if recent else None,
                **diagnostic, config={**asdict(cfg), "out": str(cfg.out)},
                jax_backend=jax.default_backend(), evaluations=evaluations,
                wall_seconds=time.monotonic() - start_time,
                fps=frames / max(time.monotonic() - start_time, 1e-9),
                rollout_seconds=elapsed, complete=steps == target_steps)
            write_result(result_path, result)
            if should_eval:
                print(json.dumps({"frames": frames, "episodes": episodes,
                                  "policy_entropy": entropy, "fps": result["fps"],
                                  "complete": result["complete"]}), flush=True)
    return result


def parse_args(argv=None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--game", choices=GAMES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", "--output-dir", dest="out", type=Path)
    parser.add_argument("--total-frames", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--conv-filters")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--minibatches", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--binary-weights", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--post-linear-skip", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ste-norm", choices=("none", "ln"))
    parser.add_argument("--preact-norm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--layer-reward-rms", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--l1-lr-scale", type=float)
    parser.add_argument("--head-lr-mult", type=float)
    parser.add_argument("--matmul-precision", choices=("bf16", "fp32"))
    parser.add_argument("--eval-every-frames", type=int)
    parser.add_argument("--eval-games", type=int)
    parser.add_argument("--eval-max-steps", type=int)
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--calibrate-rollouts", type=int)
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    values = {}
    if path is not None:
        loaded = json.loads(path.read_text())
        if not isinstance(loaded, dict):
            parser.error("--config must point to a JSON object")
        values.update(loaded)
    values.update({key: value for key, value in args.items() if value is not None})
    if isinstance(values.get("conv_filters"), str):
        values["conv_filters"] = tuple(int(value) for value in values["conv_filters"].split(","))
    try:
        return config_from_dict(values)
    except (TypeError, ValueError) as error:
        parser.error(str(error))


__all__ = ["Config", "METHODS", "Network", "Rollout", "State", "act", "adapt",
           "binarize_kernel", "calibrate_preact", "clipped_factor", "config_from_dict",
           "config_from_json", "effective_kernel", "forward", "forward_all", "gae",
           "init_network", "layer_reward_rms", "local_reward_rms", "local_weight_gradient",
           "outside_ppo_clip", "parse_args", "ppo_loss", "ppo_update", "train", "two_hot",
           "update", "validate_config"]
