"""MinAtar feature extraction, residual trunk and binary sampling.

The shared trunk follows the production trainer's im2col layout. The first
convolution and the readout retain floating-point weights in the binary model.
"""

from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

CONV_LAYERS = 2
POOL_SLOTS = 25


class NoiseState(NamedTuple):
    temperature: tuple
    variance: tuple
    normalization: tuple


@partial(jax.tree_util.register_dataclass, data_fields=["data"], meta_fields=["lane_shape", "encoding"])
@dataclass(frozen=True)
class PackedHidden:
    data: jax.Array
    lane_shape: tuple
    encoding: str

    @classmethod
    def pack(cls, hidden, encoding):
        lanes = hidden.reshape(hidden.shape[0], -1)
        if encoding == "ternary":
            codes = (lanes + 1).astype(jnp.uint8)
            codes = jnp.pad(codes, ((0, 0), (0, -codes.shape[-1] % 4)))
            shifts = jnp.arange(4, dtype=jnp.uint8) * 2
            data = (codes.reshape(codes.shape[0], -1, 4) << shifts).sum(-1, dtype=jnp.uint8)
        else:
            data = jnp.packbits(lanes > 0, axis=-1, bitorder="little")
        return cls(data, hidden.shape[1:], encoding)

    def unpack(self, data):
        size = math.prod(self.lane_shape)
        if self.encoding == "ternary":
            shifts = jnp.arange(4, dtype=jnp.uint8) * 2
            codes = ((data[..., None] >> shifts) & 3).reshape(*data.shape[:-1], data.shape[-1] * 4)
            bits = codes[..., :size].astype(jnp.int8) - 1
        else:
            shifts = jnp.arange(8, dtype=jnp.uint8)
            bits = ((data[..., :, None] >> shifts) & 1).reshape(
                *data.shape[:-1], data.shape[-1] * 8)[..., :size].astype(jnp.int8)
            if self.encoding == "signed":
                bits = 2 * bits - 1
        return bits.reshape(*data.shape[:-1], *self.lane_shape)

    def __getitem__(self, index):
        return self.unpack(self.data[index])


def pack_trunk(hidden, cfg):
    def encoding(j):
        if cfg.unipolar:
            return "unipolar"
        if j < CONV_LAYERS and not cfg.binary_weights and cfg.quiet_zero:
            return "ternary"
        return "signed"

    return tuple(PackedHidden.pack(h, encoding(j)) for j, h in enumerate(hidden))


def initialize(channels, actions, cfg):
    rng = np.random.default_rng(cfg.seed)
    shapes = [(cfg.filters, 9 * channels), (cfg.filters, 9 * cfg.filters),
              (cfg.width, 100 * cfg.filters)]
    shapes += [(cfg.width, cfg.width)] * (cfg.depth - len(shapes))
    shapes.append((actions + cfg.symlog_bins, cfg.width + POOL_SLOTS * cfg.filters))
    weights = []
    for j, (rows, fan_in) in enumerate(shapes):
        scale = .01 if j == cfg.depth else 1 / np.sqrt(fan_in)
        w = rng.normal(0, scale, (rows, fan_in + 1)).astype(np.float32)
        w[:, -1] = 0.
        w = jnp.asarray(w)
        if j < cfg.depth and cfg.bias_init_min != cfg.bias_init_max:
            order = np.random.default_rng([cfg.seed, j]).permutation(rows)
            values = jnp.linspace(cfg.bias_init_min, cfg.bias_init_max, rows, dtype=w.dtype)
            w = w.at[:, -1].set(values[order])
        weights.append(w)
    weights[-1] = weights[-1].at[:actions, :-1].multiply(cfg.actor_init_scale)
    return tuple(weights)


def patches(obs, *, bf16=False, pad_value=0):
    integral = not jnp.issubdtype(obs.dtype, jnp.floating)
    obs = obs.astype(jnp.bfloat16 if bf16 and integral else jnp.result_type(obs, jnp.float32))
    # The binary second convolution uses signed vertical padding. Its horizontal
    # border retains the production layout before the XNOR sign conversion.
    grid = jnp.pad(obs, ((0, 0), (1, 1), (0, 0), (0, 0)), constant_values=pad_value)
    grid = jnp.pad(grid, ((0, 0), (0, 0), (1, 1), (0, 0)))
    return jnp.concatenate(
        [grid[:, dy:dy + 10, dx:dx + 10, :] for dy in range(3) for dx in range(3)],
        axis=-1,
    ).reshape(obs.shape[0], 100, -1)


def spatial_means(conv, dtype):
    batch, _, filters = conv.shape
    grid = conv.astype(dtype).reshape(batch, 10, 10, filters)
    global_mean = grid.mean(axis=(1, 2))
    quadrants = grid.reshape(batch, 2, 5, 2, 5, filters).mean(axis=(2, 4)).reshape(batch, 4 * filters)
    row_means = grid.mean(axis=2).reshape(batch, 10 * filters)
    col_means = grid.mean(axis=1).reshape(batch, 10 * filters)
    return jnp.concatenate((global_mean, quadrants, row_means, col_means), axis=-1)


def features(obs, hidden, j, stream, cfg, *, bf16=False):
    if j == 0:
        x = patches(obs, bf16=bf16)
    elif j == 1:
        source = hidden[0].reshape(obs.shape[0], 10, 10, -1)
        x = patches(source, bf16=bf16, pad_value=-1 if cfg.binary_weights else 0)
    elif j == CONV_LAYERS:
        x = hidden[1].astype(jnp.float32).reshape(obs.shape[0], -1)
    elif cfg.binary_weights:
        x = cfg.residual_scale * stream if j == cfg.depth else hidden[j - 1].astype(jnp.float32)
    else:
        x = stream
    if j == cfg.depth:
        x = jnp.concatenate((x, spatial_means(hidden[CONV_LAYERS - 1], x.dtype)), axis=-1)
    return jnp.concatenate((x, jnp.ones_like(x[..., :1])), axis=-1)


def advance_stream(stream, h, j, cfg):
    if j < CONV_LAYERS:
        return None
    h = h.astype(jnp.result_type(h, jnp.float32))
    if j == CONV_LAYERS:
        return h
    return stream + h if cfg.binary_weights else stream + cfg.residual_scale * h


def replay_stream(hidden, stage, cfg):
    # Preserve the behavior pass's addition order when replaying stored bits.
    stream = None
    for j in range(CONV_LAYERS, stage):
        stream = advance_stream(stream, hidden[j], j, cfg)
    return stream


def quiet_patches(x, j, cfg):
    if j >= CONV_LAYERS or not (cfg.quiet_zero or cfg.unipolar):
        return None
    resting = -1 if j == 1 and cfg.binary_weights else 0
    return jnp.all(x[..., :-1] == resting, axis=-1, keepdims=True)


def xnor_linear(x, w):
    """Contract signed activations against scaled sign rows."""
    x_sign = jnp.where(x >= 0., 1, -1).astype(jnp.int8)
    w_sign = jnp.where(w >= 0., 1, -1).astype(jnp.int8)
    dots = lax.dot_general(
        x_sign, w_sign,
        (((x.ndim - 1,), (1,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    return dots.astype(w.dtype) * jnp.abs(w[:, 0])

def binarize_weight(w, j, depth, active):
    """XNOR-Net per-output scale on hidden synaptic columns."""
    if not active or j == 0 or j == depth:
        return w
    syn = w[:, :-1]
    alpha = jnp.maximum(jnp.mean(jnp.abs(syn), axis=-1, keepdims=True), 1e-8)
    syn_q = jnp.where(syn >= 0., 1., -1.).astype(syn.dtype) * lax.stop_gradient(alpha)
    return jnp.concatenate((syn_q, w[:, -1:]), axis=-1)


def _bf16_dot(a, b):
    return jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                      precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)


@jax.custom_vjp
def _ppo_bf16_dot(a, b):
    return _bf16_dot(a, b)


def _ppo_bf16_dot_fwd(a, b):
    return _bf16_dot(a, b), (a, b)


def _ppo_bf16_dot_bwd(saved, cotangent):
    a, b = saved
    # The default transpose of a bf16 cast can lower to an fp32 GEMM
    # and round the gradients back to bf16 before the optimizer sees them.
    da = _bf16_dot(cotangent, b.T)
    db = _bf16_dot(a.reshape(-1, a.shape[-1]).T,
                   cotangent.reshape(-1, cotangent.shape[-1]))
    return da.astype(a.dtype), db.astype(b.dtype)


_ppo_bf16_dot.defvjp(_ppo_bf16_dot_fwd, _ppo_bf16_dot_bwd)


def _matmul(a, b, bf16=False, *, ppo=False):
    if bf16:
        return _ppo_bf16_dot(a, b) if ppo else _bf16_dot(a, b)
    return a @ b


def neuron_mean(x, quiet=None):
    axes = tuple(range(x.ndim-1))
    if quiet is None:
        return x.mean(axis=axes)
    return jnp.where(quiet, 0., x).sum(axis=axes) / jnp.maximum((~quiet).sum(axis=axes), 1.)


def preact_moments(raw, quiet):
    mean = neuron_mean(raw, quiet)
    var = neuron_mean(jnp.square(raw - mean), quiet)
    active = True if quiet is None else (~quiet).any()
    return mean, var, active


def policy_entropy(logp):
    return -jnp.sum(jnp.exp(logp)*logp, axis=-1).mean()


def symlog(value):
    return jnp.sign(value) * jnp.log1p(jnp.abs(value))


def symexp(value):
    return jnp.sign(value) * jnp.expm1(jnp.abs(value))


def value_bins(count, dtype, bound=12.):
    return jnp.linspace(-bound, bound, count, dtype=dtype)


def two_hot(value, bins):
    value = jnp.clip(value, bins[0], bins[-1])
    hi = jnp.clip(jnp.searchsorted(bins, value, side="right"), 1, bins.size - 1)
    lo = hi - 1
    weight = (value - bins[lo]) / (bins[hi] - bins[lo])
    return (jax.nn.one_hot(lo, bins.size, dtype=bins.dtype) * (1. - weight[..., None])
            + jax.nn.one_hot(hi, bins.size, dtype=bins.dtype) * weight[..., None])


def distributional_value(logits, bound=12.):
    bins = value_bins(logits.shape[-1], logits.dtype, bound)
    return symexp(jnp.sum(jax.nn.softmax(logits) * bins, axis=-1))


def stage_preact(x, weight, j, stream, norm, cfg, *, ppo=False, raw_stats=False, fold=False, bf16=None):
    bf16 = cfg.bf16 if bf16 is None else bf16
    packed = cfg.binary_weights and 0 < j < cfg.depth
    w = binarize_weight(weight, j, cfg.depth, cfg.binary_weights)
    if packed:
        raw = xnor_linear(x[..., :-1], w[:, :-1])
    elif norm is not None or raw_stats:
        raw = _matmul(x[..., :-1], w[:, :-1].T, bf16, ppo=ppo)
    else:
        raw = None
    if norm is not None:
        mu, std = norm
        if fold and not cfg.binary_weights:
            z = raw - (mu - w[:, -1] * std)
        else:
            z = (raw - mu) / std + w[:, -1]
    elif raw is not None:
        z = raw + w[:, -1]
    else:
        z = _matmul(x, w.T, bf16, ppo=ppo)
    if cfg.binary_weights and j > CONV_LAYERS:
        z = z + cfg.residual_scale * stream
    return z, raw


def binary_threshold(z, unipolar):
    if unipolar:
        return (z > 0.).astype(jnp.int8)
    return jnp.where(z >= 0., jnp.int8(1), jnp.int8(-1))


def resting_bits(h, quiet, cfg):
    if quiet is None:
        return h
    return jnp.where(quiet, jnp.int8(-1 if cfg.binary_weights else 0), h)


def sample_bits(z, temperature, key, quiet, cfg):
    h = random.bernoulli(key, jax.nn.sigmoid(z / temperature)).astype(jnp.int8)
    return resting_bits(h if cfg.unipolar else 2 * h - 1, quiet, cfg)


def activation_derivative(z, quiet, cfg):
    factor = (z > 0.) if cfg.method == "backprop" else (jnp.abs(z) <= 1.)
    return (factor if quiet is None else factor & ~quiet).astype(z.dtype)


def ppo_activation(z, quiet, cfg, *, differentiate):
    if cfg.method == "backprop":
        h = jax.nn.relu(z)
        return h if quiet is None else jnp.where(quiet, 0., h)
    h = resting_bits(binary_threshold(z, False), quiet, cfg)
    if not differentiate:
        return h
    proxy = z * lax.stop_gradient(activation_derivative(z, quiet, cfg))
    return h.astype(z.dtype) + (proxy - lax.stop_gradient(proxy))


def readout(weights, obs, hidden, stream, cfg, *, evaluation=False):
    bf16 = not cfg.wm and cfg.bf16 and not evaluation
    x = features(obs, hidden, cfg.depth, stream, cfg, bf16=bf16)
    return _matmul(x, weights.T, bf16, ppo=True)


def forward(weights, obs, noise, cfg, key=None, *, differentiate=False,
            perturbations=None, raw_stats=False, evaluation=False):
    """Run the production trunk, optionally returning BP factors or ANC moments."""
    hidden, stream = (), None
    xs, derivatives, stats = (), (), ()
    variance = ()
    bf16 = cfg.bf16 and not evaluation
    for j, w in enumerate(weights[:-1]):
        norm = noise.normalization[j] if noise.normalization else None

        def block(w, obs, previous, stream, j=j, norm=norm):
            x = features(obs, previous, j, stream, cfg, bf16=bf16)
            quiet = quiet_patches(x, j, cfg)
            z, raw = stage_preact(x, w, j, stream, norm, cfg, ppo=not cfg.wm,
                                 raw_stats=raw_stats, fold=evaluation, bf16=bf16)
            if cfg.wm:
                if key is None:
                    h = resting_bits(binary_threshold(z, cfg.unipolar), quiet, cfg)
                else:
                    h = sample_bits(z, noise.temperature[j], random.fold_in(key, j), quiet, cfg)
                moment = ()
                if cfg.anc and key is not None:
                    p = jax.nn.sigmoid(z / noise.temperature[j])
                    moment = neuron_mean(4 * p * (1 - p), quiet)
            else:
                h = ppo_activation(z, quiet, cfg, differentiate=differentiate)
                moment = ()
            local = (x, activation_derivative(z, quiet, cfg)) if perturbations is not None else ()
            raw_moments = preact_moments(raw, quiet) if raw_stats else ()
            return h, moment, local, raw_moments

        # BP recreates convolution patches during transposition.
        if differentiate and cfg.method == "backprop" and perturbations is None:
            previous = hidden[-1:] if 0 < j <= CONV_LAYERS else ()
            h, moment, local, raw_moments = jax.checkpoint(block)(
                w, obs, (None,) * (j - len(previous)) + previous, stream)
        else:
            h, moment, local, raw_moments = block(w, obs, hidden, stream)
        if perturbations is not None:
            x, derivative = local
            xs += (x,)
            derivatives += (derivative,)
            h = h + perturbations[j]
        if raw_stats:
            stats += (raw_moments,)
        if cfg.anc and key is not None:
            variance += (moment,)
        hidden += (h,)
        stream = advance_stream(stream, h, j, cfg)
    output = readout(weights[-1], obs, hidden, stream, cfg, evaluation=evaluation)
    return output, hidden, (xs, derivatives) if perturbations is not None else (
        stats if raw_stats else variance)


def calibrate(weights, obs, key, cfg):
    if cfg.unipolar:
        # Match the unit noise variance of the original fixed-noise preset.
        scale = np.sqrt(3) / np.pi
        return NoiseState(tuple(jnp.full_like(w[:, -1], scale) for w in weights[:-1]), (), ())
    if not cfg.anc:
        return NoiseState((), (), ())
    hidden, stream = (), None
    temperature, variance, normalization = (), (), ()
    for j, w in enumerate(weights[:-1]):
        x = features(obs, hidden, j, stream, cfg)
        quiet = quiet_patches(x, j, cfg)
        if cfg.preact_norm:
            _, raw = stage_preact(x, w, j, stream, None, cfg, raw_stats=True, bf16=False)
            mu, var, active = preact_moments(raw, quiet)
            std = jnp.where(active & (var > 1e-6), jnp.maximum(jnp.sqrt(var + 1e-4), 1e-3), 1.)
            z = (raw - mu) / std + w[:, -1]
            if cfg.binary_weights and j > CONV_LAYERS:
                z = z + cfg.residual_scale * stream
            normalization += ((mu, std),)
        else:
            z, _ = stage_preact(x, w, j, stream, None, cfg, bf16=False)
        scale = .5 * (np.sqrt(3) / np.pi)
        sigma = jnp.clip(scale * jnp.sqrt(neuron_mean(z * z, quiet) + 1e-8), 1e-3, 10.)
        p = jax.nn.sigmoid(z / sigma)
        variance += (neuron_mean(4 * p * (1 - p), quiet),)
        temperature += (sigma,)
        h = sample_bits(z, sigma, random.fold_in(key, j), quiet, cfg)
        hidden += (h,)
        stream = advance_stream(stream, h, j, cfg)
    return NoiseState(temperature, variance, normalization)
