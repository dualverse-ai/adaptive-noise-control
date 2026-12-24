"""Production MinAtar PPO, local WM, chronological traces, and delayed BP."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from . import minatar_model as model

GAMES = ("asterix", "breakout", "freeway", "seaquest", "space_invaders")
METHODS = ("wm_anc", "wm_anc_binary", "backprop", "ste", "plain_wm")


@dataclass(frozen=True)
class Config:
    game: str = "breakout"
    method: str = "wm_anc"
    seed: int = 6311
    out: Path = Path("runs/minatar")
    depth: int = 8
    width: int = 2048
    filters: int = 128
    lr: float | None = None
    rollouts: int = 3125
    rollout: int | None = None
    envs: int | None = None
    eval_games: int = 128
    eval_every: int = 325
    eval_max_steps: int = 27000
    gamma: float = .99
    gae_lambda: float = .95
    ppo_clip: float = .2
    epochs: int | None = None
    minibatches: int | None = None
    grad_accum: int | None = None
    trace_lambda: float | None = None
    trace_dtype: str = "bf16"
    delayed_bp: bool = False
    binary_weights: bool | None = None
    preact_norm: bool | None = None
    var_target_start: float = .12
    var_target_end: float = .012
    homeo_start_frac: float = .15
    homeo_end_frac: float = .85
    homeo_gain: float = .25
    ent: float = .03
    ent_end: float = .001
    ent_start_frac: float = .2
    ent_end_frac: float = .8
    weight_decay: float | None = None
    head_weight_decay: float | None = None
    l1_lr_scale: float | None = None
    head_lr_mult: float | None = None
    grad_clip: float | None = None
    bias_init_min: float | None = None
    bias_init_max: float | None = None
    actor_init_scale: float | None = None
    symlog_bins: int = 65
    symlog_bound: float = 12.
    vf_coef: float = 2.
    quiet_zero: bool | None = None
    matmul_precision: str = "bf16"
    require_gpu: bool = False

    def __post_init__(self):
        if self.method not in METHODS or self.game not in GAMES:
            raise ValueError("Unknown MinAtar method or game")
        if isinstance(self.out, str):
            object.__setattr__(self, "out", Path(self.out))
        rates = {"wm_anc": .0012 if self.chronological else .0006,
                 "wm_anc_binary": .0003, "backprop": .00025, "ste": .0003,
                 "plain_wm": .001}
        defaults = dict(
            lr=rates[self.method], rollout=1000 if self.chronological else 125,
            envs=64 if self.chronological else 512,
            epochs=1 if self.chronological else 4,
            grad_accum=40 if self.chronological else 1,
            binary_weights=self.method == "wm_anc_binary", preact_norm=self.anc,
            weight_decay=0. if self.unipolar else .001, head_weight_decay=0. if self.unipolar else .001,
            l1_lr_scale=.3 if self.anc else 1., head_lr_mult=.3 if self.anc else 1.,
            bias_init_min=-.5 if self.anc else 0., bias_init_max=.5 if self.anc else 0.,
            actor_init_scale=.2 if self.anc else 1.,
            quiet_zero=self.anc,
            grad_clip=0. if self.unipolar else .5,
        )
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.depth < 4:
            raise ValueError("MinAtar requires two convolutional and at least two dense layers")
        for name in ("depth", "width", "filters", "rollouts", "rollout", "envs", "epochs",
                     "grad_accum", "eval_games", "eval_every", "eval_max_steps", "symlog_bins"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.minibatches is None:
            object.__setattr__(self, "minibatches", math.gcd(32, self.envs * self.rollout))
        elif type(self.minibatches) is not int or self.minibatches < 1:
            raise ValueError("minibatches must be a positive integer")
        if self.trace_lambda is not None and not 0 <= self.trace_lambda < 1:
            raise ValueError("trace_lambda must be in [0, 1)")
        if self.chronological and (self.epochs != 1 or self.delayed_bp):
            raise ValueError("Chronological updates require one epoch and disable delayed BP")
        if not self.chronological and self.envs * self.rollout % self.minibatches:
            raise ValueError("The rollout batch must divide evenly into minibatches")
        if self.trace_dtype not in ("bf16", "fp32") or self.matmul_precision not in ("bf16", "fp32"):
            raise ValueError("Precision must be bf16 or fp32")
        if (self.binary_weights and not self.anc) or (self.method == "wm_anc_binary" and not self.binary_weights):
            raise ValueError("Binary weights require WM+ANC and are mandatory for wm_anc_binary")
        if self.preact_norm and not self.anc:
            raise ValueError("Preactivation normalization is available for WM+ANC")
        if self.delayed_bp and self.method not in ("backprop", "ste"):
            raise ValueError("Delayed BP is available for backprop and ste")
        if not 0 <= self.ent_start_frac < self.ent_end_frac <= 1:
            raise ValueError("Invalid entropy annealing window")
        if not 0 <= self.homeo_start_frac < self.homeo_end_frac <= 1:
            raise ValueError("Invalid variance annealing window")
        if not 0 < self.var_target_end <= self.var_target_start <= 1:
            raise ValueError("Invalid variance targets")
        if self.symlog_bins < 2 or not self.symlog_bound > 0:
            raise ValueError("The distributional critic requires at least two bins and a positive bound")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(self.grad_clip) or self.grad_clip < 0:
            raise ValueError("grad_clip must be finite and nonnegative")

    @property
    def wm(self):
        return self.method in ("wm_anc", "wm_anc_binary", "plain_wm")

    @property
    def anc(self):
        return self.method in ("wm_anc", "wm_anc_binary")

    @property
    def unipolar(self):
        return self.method == "plain_wm"

    @property
    def bf16(self):
        return self.matmul_precision == "bf16" and not self.binary_weights

    @property
    def chronological(self):
        # An explicit zero selects the single-step control for the trace study.
        return self.trace_lambda is not None

    @property
    def residual_scale(self):
        return 1 / math.sqrt(self.depth - model.CONV_LAYERS - 1)


class Event(NamedTuple):
    observation: jax.Array
    hidden: tuple
    log_policy: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


class Adam(NamedTuple):
    weights: jax.Array
    first: jax.Array
    second: jax.Array
    count: jax.Array


def init_learner(observations, actions, key, cfg):
    weights = model.initialize(observations.shape[-1], actions, cfg)
    noise = jax.jit(lambda w, obs, k: model.calibrate(w, obs, k, cfg))(weights, observations, key)
    return tuple(Adam(w, jnp.zeros_like(w), jnp.zeros_like(w), jnp.int32(0)) for w in weights), noise


def weights_of(layers):
    return tuple(layer.weights for layer in layers)


def adam_update(state, grad, rate, j, cfg):
    w, m, v, count = state
    count += 1
    m = .9 * m + .1 * grad
    v = .999 * v + .001 * jnp.square(grad)
    step = (m / (1 - .9**count)) / (jnp.sqrt(v / (1 - .999**count)) + 1e-5)
    decay = cfg.weight_decay
    if j == cfg.depth:
        rate = rate * cfg.head_lr_mult
        decay = cfg.head_weight_decay
    elif j == model.CONV_LAYERS:
        rate = rate * cfg.l1_lr_scale
    if decay:
        w = w - rate * decay * w.at[:, -1].set(0.)
    return Adam(w + rate * step, m, v, count)


def clip_scale(norm, cap):
    return jnp.minimum(1., cap / (norm + 1e-12)) if cap else 1.


def update_bp(layers, grads, rate, cfg):
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in grads))
    scale = clip_scale(norm, cfg.grad_clip)
    return tuple(adam_update(layer, -scale * g, rate, j, cfg)
                 for j, (layer, g) in enumerate(zip(layers, grads)))


def gae(rewards, values, done, last_value, gamma=.99, lam=.95):
    def step(carry, sample):
        future, next_value = carry
        reward, done, value = sample
        advantage = reward + gamma * (~done) * (next_value + lam * future) - value
        return (advantage, value), advantage

    _, advantage = lax.scan(step, (jnp.zeros_like(last_value), last_value),
                            (rewards, done, values), reverse=True)
    return advantage, advantage + values


def normalize_advantage(advantage):
    return (advantage - advantage.mean()) / (advantage.std() + 1e-8)


def action_logp(logp, action):
    return jnp.take_along_axis(logp, action[..., None], axis=-1)[..., 0]


def value_target(logits, target, cfg):
    bins = model.value_bins(logits.shape[-1], logits.dtype, cfg.symlog_bound)
    return model.two_hot(model.symlog(target), bins)


class Batch(NamedTuple):
    observation: jax.Array
    action: jax.Array
    old_logp: jax.Array
    advantage: jax.Array
    target: jax.Array


def ppo_loss(output, batch, ent, cfg):
    actions = output.shape[-1] - cfg.symlog_bins
    logp = jax.nn.log_softmax(output[:, :actions])
    ratio = jnp.exp(action_logp(logp, batch.action) - batch.old_logp)
    clipped = jnp.clip(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
    policy = -jnp.minimum(ratio * batch.advantage, clipped * batch.advantage).mean()
    logits = output[:, actions:]
    value = -jnp.sum(value_target(logits, batch.target, cfg) * jax.nn.log_softmax(logits),
                     axis=-1).mean()
    return policy + cfg.vf_coef * value - ent * model.policy_entropy(logp)


def head_factor(output, action, old_logp, advantage, target, ent, cfg):
    """The local head's ascent factor, including PPO clipping and symlog CE."""
    actions = old_logp.shape[-1]
    logp = jax.nn.log_softmax(output[:, :actions])
    p = jnp.exp(logp)
    gap = action_logp(logp - old_logp, action)
    ratio = jnp.exp(jnp.clip(gap, -20, 20))
    clipped = ((advantage >= 0) & (gap > np.log(1 + cfg.ppo_clip))) | (
        (advantage < 0) & (gap < np.log(1 - cfg.ppo_clip)))
    actor = jnp.where(clipped, 0., ratio * advantage)
    entropy = -p * (logp - (p * logp).sum(-1, keepdims=True))
    policy = actor[:, None] * (jax.nn.one_hot(action, actions) - p) + ent * entropy
    logits = output[:, actions:]
    value = cfg.vf_coef * (value_target(logits, target, cfg) - jax.nn.softmax(logits))
    return jnp.concatenate((policy, value), axis=-1)


def contract(factor, x, *, bf16):
    q = factor.reshape(-1, factor.shape[-1])
    inputs = x.reshape(-1, x.shape[-1])
    return model._matmul(q.T, inputs, bf16) / x.shape[0]


def conv_head_unpool(pool_grad):
    batch, features = pool_grad.shape
    filters = features // model.POOL_SLOTS
    global_msg = pool_grad[:, None, None, :filters] / 100.
    q = pool_grad[:, filters:5 * filters].reshape(batch, 2, 2, filters)
    quadrant_msg = jnp.repeat(jnp.repeat(q, 5, axis=1), 5, axis=2) / 25.
    row_msg = pool_grad[:, 5 * filters:15 * filters].reshape(batch, 10, 1, filters) / 10.
    col_msg = pool_grad[:, 15 * filters:].reshape(batch, 1, 10, filters) / 10.
    return (global_msg + quadrant_msg + row_msg + col_msg).reshape(batch, 100, filters)


def wm_message(factor, w, j, previous, incoming, bus, pooled, norm, cfg):
    """Relay local credit across one boundary of the forward-order pipeline."""
    alpha = cfg.residual_scale
    if j == cfg.depth:
        branch = factor @ w[:, :cfg.width]
        pooled = factor @ w[:, cfg.width:-1]
        message = (jnp.zeros_like(branch), alpha * branch) if cfg.binary_weights else branch
        return message, pooled

    w = model.binarize_weight(w, j, cfg.depth, cfg.binary_weights)
    normalized = factor if norm is None else factor / norm[1]
    branch = model._matmul(normalized, w[:, :-1], cfg.bf16)
    if j > model.CONV_LAYERS:
        message = (branch, bus + alpha * factor) if cfg.binary_weights else incoming + branch
    else:
        batch = factor.shape[0]
        if j == model.CONV_LAYERS:
            branch = branch.reshape(batch, 100, -1) + conv_head_unpool(pooled)
        else:
            patches = branch.reshape(batch, 10, 10, 3, 3, -1)
            offsets = jnp.pad(patches, ((0, 0), (2, 2), (2, 2), (0, 0), (0, 0), (0, 0)))
            grid = sum(offsets[:, 3 - dy:13 - dy, 3 - dx:13 - dx, dy, dx, :]
                       for dy in range(3) for dx in range(3))
            branch = grid.reshape(batch, 100, -1)
        message = branch if cfg.binary_weights else previous.astype(branch.dtype) * branch
    return message, pooled


def keep_lanes(done):
    return jnp.concatenate((jnp.zeros_like(done[:1]), ~done[:-1]))


def trace_step(previous, keep, score, x, decay):
    mask = keep.reshape((-1,) + (1,) * (previous.ndim - 1))
    carried = jnp.where(mask, jnp.asarray(decay, previous.dtype) * previous, 0.)
    return carried + score.astype(previous.dtype)[..., None] * x.astype(previous.dtype)[..., None, :]


def update_trace_block(previous, keep_block, reward_block, score_block, features_block, decay, *,
                       average_lanes):
    """Contract a block of trace updates without materializing per-step outer products."""
    block_len, lanes = keep_block.shape
    # WM uses storage-precision decay, while BP accumulates temporal error in fp32.
    decay = jnp.asarray(decay, dtype=previous.dtype if average_lanes else jnp.float32)
    decay = decay.astype(jnp.float32)
    keep_after = jnp.concatenate((keep_block[1:], jnp.zeros_like(keep_block[:1])), axis=0)
    keep_multiplier = keep_after.astype(jnp.float32) * decay

    def reverse_reward(carry, step_values):
        reward_t, multiplier = step_values
        multiplier = multiplier.reshape((lanes,) + (1,) * (reward_t.ndim - 1))
        current = reward_t.astype(jnp.float32) + multiplier * carry
        return current, current

    _, reward_tilde = lax.scan(
        reverse_reward, jnp.zeros_like(reward_block[0], dtype=jnp.float32),
        (reward_block, keep_multiplier), reverse=True)
    keep0 = keep_block[0].astype(jnp.float32).reshape(
        (lanes,) + (1,) * (reward_tilde[0].ndim - 1))
    carry_reward = decay * keep0 * reward_tilde[0]
    grad_carry = jnp.einsum(
        "...o,...oi->oi", carry_reward.astype(previous.dtype), previous,
        preferred_element_type=jnp.float32)

    within = (reward_tilde * score_block.astype(jnp.float32)).astype(previous.dtype)
    within_x = features_block.astype(previous.dtype)
    if score_block.ndim == 3:
        grad_within = jnp.einsum(
            "tlo,tli->oi", within, within_x, preferred_element_type=jnp.float32)
    elif score_block.ndim == 4:
        grad_within = jnp.einsum(
            "tlso,tlsi->oi", within, within_x, preferred_element_type=jnp.float32)
    else:
        raise ValueError(f"Unexpected trace factor rank {score_block.ndim}")
    average_grad = (grad_carry + grad_within) / (block_len * (lanes if average_lanes else 1))

    def reverse_end(end_next, step_values):
        index, keep_next = step_values
        end_t = jnp.where(
            index == block_len - 1, jnp.ones_like(end_next),
            decay * keep_next.astype(jnp.float32) * end_next)
        return end_t, end_t

    _, end_weight = lax.scan(
        reverse_end, jnp.ones_like(keep_block[0], dtype=jnp.float32),
        (jnp.arange(block_len, dtype=jnp.int32), keep_after), reverse=True)
    carry_weight = decay * keep_block[0].astype(jnp.float32) * end_weight[0]
    end_broadcast = end_weight.reshape(
        (block_len, lanes) + (1,) * (score_block.ndim - 2))
    weighted_score = (end_broadcast * score_block.astype(jnp.float32)).astype(previous.dtype)
    if score_block.ndim == 3:
        block_trace = jnp.einsum(
            "tlo,tli->loi", weighted_score, within_x, preferred_element_type=jnp.float32)
    else:
        block_trace = jnp.einsum(
            "tlso,tlsi->lsoi", weighted_score, within_x, preferred_element_type=jnp.float32)
    carry_broadcast = carry_weight.reshape((lanes,) + (1,) * (previous.ndim - 1))
    next_trace = (carry_broadcast * previous.astype(jnp.float32)).astype(previous.dtype)
    return average_grad, next_trace + block_trace.astype(previous.dtype)



def trace_zeros(weights, lanes, cfg):
    dtype = jnp.bfloat16 if cfg.trace_dtype == "bf16" else jnp.float32
    return tuple(jnp.zeros((lanes, *((100,) if j < model.CONV_LAYERS else ()), *w.shape), dtype)
                 for j, w in enumerate(weights[:-1]))


def trace_block_buffer(trace, length):
    return (
        jnp.zeros((length, *trace.shape[:-1]), trace.dtype),
        jnp.zeros((length, *trace.shape[:-1]), trace.dtype),
        jnp.zeros((length, *trace.shape[:-2], trace.shape[-1]), trace.dtype),
        jnp.zeros((length, trace.shape[0]), dtype=bool),
    )


def wm_score(z, bits, temperature, quiet, cfg):
    signs = 2 * bits - 1 if cfg.unipolar else bits
    signed = signs * z / temperature
    score = signs * jax.nn.sigmoid(-signed) / temperature
    logp = -jax.nn.softplus(-signed)
    if quiet is not None:
        score = jnp.where(quiet, 0., score)
        logp = jnp.where(quiet, 0., logp)
    return score, logp


def wm_epoch(layers, behavior, events, noise, rate, ent, cfg, indices=None):
    """Visit each layer in forward order using credit from the preceding tick."""
    shuffled = indices is not None
    steps, lanes = (indices if shuffled else events.action).shape
    depth, block_len = cfg.depth, cfg.grad_accum
    decay = cfg.gamma * (cfg.trace_lambda or 0.)
    keep = keep_lanes(events.done) if decay else None
    zeros = tuple(jnp.zeros_like(w) for w in behavior)
    traces = trace_zeros(behavior, lanes, cfg) if decay else ()
    blocked = bool(decay and block_len > depth and steps % block_len == 0)

    def empty_accum(j):
        if blocked and j < depth:
            return trace_block_buffer(traces[j], block_len), jnp.int32(0)
        return zeros[j], jnp.int32(0)

    empty = tuple(empty_accum(j) for j in range(depth + 1))
    pooled = jnp.zeros((lanes, model.POOL_SLOTS * cfg.filters), dtype=jnp.float32)
    messages = []
    for j in range(depth):
        shape = (lanes, 100, cfg.filters) if j < model.CONV_LAYERS else (lanes, cfg.width)
        zero = jnp.zeros(shape, dtype=jnp.float32)
        message = (zero, zero) if cfg.binary_weights and j >= model.CONV_LAYERS else zero
        messages.append((message, pooled))

    def weights_gradient(grad, j):
        if noise.normalization and j < depth:
            return grad.at[:, :-1].divide(noise.normalization[j][1][:, None])
        return grad

    def step(layer, grad, j):
        grad = weights_gradient(grad, j)
        return adam_update(layer, grad * clip_scale(jnp.linalg.norm(grad), cfg.grad_clip), rate, j, cfg)

    def visit(carry, tick, *, all_active=False):
        layers, received, accums, active_traces = carry
        outgoing = []
        for j, layer in enumerate(layers):
            event_id = tick - (depth - j)

            def consume(state):
                layer, accumulator, trace = state
                idx = indices[event_id] if shuffled else event_id
                obs = events.observation[idx]
                old_lp, action = events.log_policy[idx], events.action[idx]
                adv, target = events.advantage[idx], events.target[idx]
                bits = tuple(h[idx] for h in events.hidden[:j + 1])
                stream = model.replay_stream(bits, j, cfg)
                x = model.features(obs, bits, j, stream, cfg, bf16=cfg.bf16 and j < depth)
                norm = noise.normalization[j] if noise.normalization and j < depth else None
                incoming = bus = pooled = None
                block_values, count = accumulator
                grad = None
                if j == depth:
                    output = x @ layer.weights.T
                    factor = head_factor(output, action, old_lp, adv, target, ent, cfg)
                    grad = contract(factor, x, bf16=False)
                else:
                    incoming, pooled = received[j]
                    if cfg.binary_weights and j >= model.CONV_LAYERS:
                        direct, bus = incoming
                        incoming = direct + bus
                    reward = incoming
                    if cfg.binary_weights or j >= model.CONV_LAYERS:
                        reward = reward * bits[j].astype(reward.dtype)
                    if not cfg.binary_weights and j > model.CONV_LAYERS:
                        reward = cfg.residual_scale * reward

                    score_w = layer.weights if shuffled else behavior[j]
                    quiet = model.quiet_patches(x, j, cfg)
                    z, _ = model.stage_preact(x, score_w, j, stream, norm, cfg)
                    temp = noise.temperature[j]
                    score, new_lp = wm_score(z, bits[j], temp, quiet, cfg)
                    factor = reward * score
                    if shuffled:
                        old_z, _ = model.stage_preact(x, behavior[j], j, stream, norm, cfg)
                        _, old_lp = wm_score(old_z, bits[j], temp, quiet, cfg)
                        ratio = jnp.exp(jnp.clip(new_lp - old_lp, -10., 10.))
                        clipped = ((reward > 0.) & (ratio > 1. + cfg.ppo_clip)) | (
                            (reward < 0.) & (ratio < 1. - cfg.ppo_clip))
                        factor = jnp.where(clipped, 0., ratio * score * reward)
                    if blocked:
                        scores, rewards, inputs, keeps = block_values
                        buffer = (
                            scores.at[count].set(score.astype(scores.dtype)),
                            rewards.at[count].set(reward.astype(rewards.dtype)),
                            inputs.at[count].set(x.astype(inputs.dtype)),
                            keeps.at[count].set(keep[event_id]),
                        )
                    elif decay:
                        trace = trace_step(trace, keep[event_id], score, x, decay)
                        grad = jnp.einsum("...o,...oi->oi", reward.astype(trace.dtype), trace,
                                          preferred_element_type=jnp.float32) / lanes
                    else:
                        grad = contract(factor, x, bf16=cfg.bf16)

                message = wm_message(factor, layer.weights, j, bits[j - 1], incoming,
                                     bus, pooled, norm, cfg) if j else ()
                count += 1
                if grad is None:
                    accumulator = buffer, count
                elif block_len == 1:
                    layer = step(layer, grad, j)
                else:
                    total = block_values + grad
                    layer, accumulator = lax.cond(
                        (count == block_len) | (event_id == steps - 1),
                        lambda: (step(layer, total / count, j), empty[j]),
                        lambda: (layer, (total, count)),
                    )
                return layer, accumulator, trace, message

            trace = active_traces[j] if active_traces and j < depth else ()
            state = layers[j], accums[j], trace
            if all_active:
                layer, accum, trace, message = consume(state)
            else:
                layer, accum, trace, message = lax.cond(
                    (event_id >= 0) & (event_id < steps), consume,
                    lambda s: (*s, received[j - 1] if j else ()), state,
                )
            layers = layers[:j] + (layer,) + layers[j + 1:]
            accums = accums[:j] + (accum,) + accums[j + 1:]
            if active_traces and j < depth:
                active_traces = active_traces[:j] + (trace,) + active_traces[j + 1:]
            if j:
                outgoing.append(message)
        return (layers, tuple(outgoing), accums, active_traces), None

    if not blocked:
        result, _ = lax.scan(visit, (layers, tuple(messages), empty, traces),
                             jnp.arange(steps + depth, dtype=jnp.int32))
        return result[0]

    # The synapse-sized traces stay outside the per-event scan. Each layer
    # commits its completed block on the same tick as the scalar recurrence.
    (layers, pending, accums, _), _ = lax.scan(
        visit, (layers, tuple(messages), empty, ()), jnp.arange(depth, dtype=jnp.int32))

    def block(carry, block_index):
        layers, pending, accums, traces = carry
        start = depth + block_index * block_len

        def middle(carry, offset):
            return visit(carry, start + offset, all_active=True)

        (layers, pending, accums, _), _ = lax.scan(
            middle, (layers, pending, accums, ()), jnp.arange(block_len - depth))
        for offset in range(depth):
            tick = (block_index + 1) * block_len + offset
            (layers, pending, accums, _), _ = visit((layers, pending, accums, ()), tick)
            j = depth - 1 - offset
            (scores, rewards, inputs, keep), _ = accums[j]
            grad, trace = update_trace_block(traces[j], keep, rewards, scores, inputs,
                                             decay, average_lanes=True)
            layers = layers[:j] + (step(layers[j], grad, j),) + layers[j + 1:]
            accums = accums[:j] + (empty[j],) + accums[j + 1:]
            traces = traces[:j] + (trace,) + traces[j + 1:]
        return (layers, pending, accums, traces), None

    result, _ = lax.scan(block, (layers, pending, accums, traces), jnp.arange(steps // block_len))
    return result[0]


class WMReplay(NamedTuple):
    observation: jax.Array
    hidden: tuple
    log_policy: jax.Array
    action: jax.Array
    done: jax.Array
    advantage: jax.Array
    target: jax.Array


def wm_learn(layers, events, noise, adv, target, rate, ent, key, cfg):
    frozen = weights_of(layers)
    replay = WMReplay(events.observation, events.hidden, events.log_policy, events.action,
                      events.done, normalize_advantage(adv), target)
    if cfg.chronological:
        return wm_epoch(layers, frozen, replay, noise, rate, ent, cfg)

    size = events.action.size
    flat = jax.tree.map(lambda x: x.reshape(size, *x.shape[2:]), replay)

    def epoch(layers, epoch_id):
        ids = random.permutation(random.fold_in(key, epoch_id), size).reshape(cfg.minibatches, -1)
        return wm_epoch(layers, frozen, flat, noise, rate, ent, cfg, ids), None

    return lax.scan(epoch, layers, jnp.arange(cfg.epochs))[0]


def ppo_batch(events, adv, target):
    return Batch(events.observation, events.action, action_logp(events.log_policy, events.action),
                 adv, target)


def bp_trace_learn(layers, batch, done, noise, rate, ent, cfg):
    """Collect exact BP error at activation probes and apply local trace contractions."""
    steps, lanes = batch.action.shape
    weights = weights_of(layers)
    decay = cfg.gamma * cfg.trace_lambda
    traces = trace_zeros(weights, lanes, cfg) if decay else ()
    perturbations = tuple(jnp.zeros((lanes, *((100,) if j < model.CONV_LAYERS else ()), w.shape[0]),
                                    dtype=w.dtype) for j, w in enumerate(weights[:-1]))
    keep = keep_lanes(done)
    batch = batch._replace(advantage=normalize_advantage(batch.advantage))

    def block(carry, samples):
        layers, traces = carry
        block_batch, block_keep = samples
        length = block_batch.action.shape[0]
        weights = weights_of(layers)

        if not decay:
            # This control uses exact single-step gradients with the same
            # chronological grouping and optimizer boundary as the trace run.
            def accumulate(total, sample):
                def loss(w):
                    output, _, _ = model.forward(w, sample.observation, noise, cfg, differentiate=True)
                    return ppo_loss(output, sample, ent, cfg)

                grad = jax.grad(loss)(weights)
                return jax.tree.map(jnp.add, total, grad), None

            sums, _ = lax.scan(accumulate, tuple(jnp.zeros_like(w) for w in weights), block_batch)
            grads = tuple(g / length for g in sums)
            return (update_bp(layers, grads, rate, cfg), traces), None

        def collect(total, sample):
            def loss(head, perturbations):
                output, _, factors = model.forward(weights[:-1] + (head,), sample.observation,
                                                    noise, cfg, differentiate=True,
                                                    perturbations=perturbations)
                return ppo_loss(output, sample, ent, cfg), factors

            (grad, deltas), (xs, derivatives) = jax.grad(loss, argnums=(0, 1), has_aux=True)(
                weights[-1], perturbations)
            # BP loss already averages over lanes, including in its activation errors.
            if cfg.trace_dtype == "bf16":
                xs = tuple(x.astype(jnp.bfloat16) for x in xs)
                derivatives = tuple(d.astype(jnp.bfloat16) for d in derivatives)
            return total + grad, (deltas, derivatives, xs)

        head_grad, (deltas, derivatives, xs) = lax.scan(
            collect, jnp.zeros_like(weights[-1]), block_batch)
        gradients, next_traces = zip(*(update_trace_block(
            trace, block_keep, delta, derivative, x, decay, average_lanes=False
        ) for trace, delta, derivative, x in zip(traces, deltas, derivatives, xs)))
        grads = gradients + (head_grad / length,)
        return (update_bp(layers, grads, rate, cfg), next_traces), None

    blocks, tail = divmod(steps, cfg.grad_accum)
    full = blocks * cfg.grad_accum
    carry = layers, traces
    if blocks:
        def blockify(x):
            return x[:full].reshape(blocks, cfg.grad_accum, *x.shape[1:])

        carry, _ = lax.scan(block, carry, (jax.tree.map(blockify, batch), blockify(keep)))
    if tail:
        carry, _ = block(carry, (jax.tree.map(lambda x: x[full:], batch), keep[full:]))
    return carry[0]


def delayed_bp_epoch(layers, indices, batch, rate, ent, cfg):
    """Production no-stashing schedule with a D-slot activation ring."""
    depth, minibatches = cfg.depth, indices.shape[0]
    stream_key = -1
    last_conv = model.CONV_LAYERS - 1
    boundaries = [()]
    for j in range(1, depth + 1):
        sources = [j - 1 if j <= model.CONV_LAYERS else stream_key]
        if j > model.CONV_LAYERS:
            sources.append(last_conv)
        boundaries.append(tuple(sources))

    def advance(w, prefix, obs, j):
        hidden = tuple(prefix.get(k) for k in range(j))
        stream = prefix.get(stream_key)
        x = model.features(obs, hidden, j, stream, cfg, bf16=cfg.bf16)
        z, _ = model.stage_preact(x, w, j, stream, None, cfg, ppo=True)
        quiet = model.quiet_patches(x, j, cfg)
        h = model.ppo_activation(z, quiet, cfg, differentiate=True)
        updated = {**prefix, j: h, stream_key: model.advance_stream(stream, h, j, cfg)}
        saved = h.astype(jnp.int8) if cfg.method == "ste" else h
        return {k: updated[k] for k in boundaries[j + 1]}, saved

    def head_loss(w, prefix, sample):
        hidden = tuple(prefix.get(k) for k in range(depth))
        output = model.readout(w, sample.observation, hidden, prefix[stream_key], cfg)
        return ppo_loss(output, sample, ent, cfg)

    def replay_prefix(saved, j):
        prefix = {k: saved[k].astype(jnp.float32) for k in boundaries[j] if k != stream_key}
        if stream_key in boundaries[j]:
            prefix[stream_key] = model.replay_stream(saved, j, cfg)
        return prefix

    dtype = jnp.int8 if cfg.method == "ste" else (jnp.bfloat16 if cfg.bf16 else jnp.float32)
    activations = tuple(jnp.zeros((indices.shape[1], *((100,) if j <= last_conv else ()),
                                  layer.weights.shape[0]), dtype)
                        for j, layer in enumerate(layers[:-1]))
    ring = tuple(jnp.zeros((depth, *h.shape), h.dtype) for h in activations)
    pending = tuple(replay_prefix(activations, j) for j in range(1, depth + 1))
    zeros = tuple(jnp.zeros_like(layer.weights) for layer in layers)

    def tick(carry, t):
        current, received, ring, totals = carry
        outgoing = []
        for j, layer in enumerate(current):
            s = t - (depth - j)

            def visit(state):
                ring, total = state
                sample = jax.tree.map(lambda x: x[indices[s]], batch)
                sample = sample._replace(advantage=normalize_advantage(sample.advantage))
                slot = s % depth
                if j == depth:
                    prefix, saved = {}, []
                    for k, hidden_layer in enumerate(current[:depth]):
                        prefix, h = advance(hidden_layer.weights, prefix, sample.observation, k)
                        saved.append(h)
                    ring = tuple(a.at[slot].set(h.astype(a.dtype)) for a, h in zip(ring, saved))
                    grad, message = jax.grad(head_loss, argnums=(0, 1))(layer.weights, prefix, sample)
                else:
                    prefix = replay_prefix(tuple(a[slot] for a in ring), j)

                    def local(w, inputs):
                        return advance(w, inputs, sample.observation, j)

                    _, pullback, _ = jax.vjp(local, layer.weights, prefix, has_aux=True)
                    grad, message = pullback(received[j])
                grad = -grad * clip_scale(jnp.linalg.norm(grad), cfg.grad_clip)
                if cfg.grad_accum == 1:
                    updated = adam_update(layer, grad, rate, j, cfg)
                else:
                    total += grad
                    count = s % cfg.grad_accum + 1
                    updated, total = lax.cond(
                        (count == cfg.grad_accum) | (s == minibatches - 1),
                        lambda: (adam_update(layer, total / count, rate, j, cfg), zeros[j]),
                        lambda: (layer, total),
                    )
                return updated, message, ring, total

            updated, message, ring, total = lax.cond(
                (s >= 0) & (s < minibatches), visit,
                lambda state: (layer, received[j - 1] if j else {}, *state),
                (ring, totals[j]),
            )
            current = current[:j] + (updated,) + current[j + 1:]
            totals = totals[:j] + (total,) + totals[j + 1:]
            if j:
                outgoing.append(message)
        return (current, tuple(outgoing), ring, totals), None

    # Read a slot with layer 0 before the head reuses it on the same tick.
    result, _ = lax.scan(tick, (layers, pending, ring, zeros),
                         jnp.arange(minibatches + depth, dtype=jnp.int32))
    return result[0]


def bp_learn(layers, events, noise, adv, target, rate, ent, key, cfg):
    batch = ppo_batch(events, adv, target)
    if cfg.chronological:
        return bp_trace_learn(layers, batch, events.done, noise, rate, ent, cfg)

    size = events.action.size
    flat = jax.tree.map(lambda x: x.reshape(size, *x.shape[2:]), batch)

    def minibatch(layers, ids):
        sample = jax.tree.map(lambda x: x[ids], flat)
        sample = sample._replace(advantage=normalize_advantage(sample.advantage))

        def loss(w):
            output, _, _ = model.forward(w, sample.observation, noise, cfg, differentiate=True)
            return ppo_loss(output, sample, ent, cfg)

        grads = jax.grad(loss)(weights_of(layers))
        return update_bp(layers, grads, rate, cfg), None

    def epoch(layers, key):
        indices = random.permutation(key, size).reshape(cfg.minibatches, -1)
        if cfg.delayed_bp:
            return delayed_bp_epoch(layers, indices, flat, rate, ent, cfg), None
        return lax.scan(minibatch, layers, indices)

    return lax.scan(epoch, layers, random.split(key, cfg.epochs))[0]


def learn(layers, events, noise, last_value, rate, ent, key, cfg):
    adv, target = gae(events.reward, events.value, events.done, last_value, cfg.gamma, cfg.gae_lambda)
    learner = wm_learn if cfg.wm else bp_learn
    return learner(layers, events, noise, adv, target, rate, ent, key, cfg)


def collect(step, state, weights, noise, key, cfg):
    actions = state.legal_action_mask.shape[-1]

    def one(carry, _):
        state, key = carry
        key, hidden_key, action_key, step_key = random.split(key, 4)
        output, hidden, variance = model.forward(weights, state.observation, noise, cfg, hidden_key)
        logits = output[:, :actions]
        value = model.distributional_value(output[:, actions:], cfg.symlog_bound)
        action = jnp.argmax(logits + random.gumbel(action_key, logits.shape), axis=-1).astype(jnp.int32)
        next_state = step(state, action, random.split(step_key, cfg.envs))
        event = Event(
            state.observation, model.pack_trunk(hidden, cfg) if cfg.wm else (),
            jax.nn.log_softmax(logits), action, value, next_state.rewards[:, 0],
            next_state.terminated | next_state.truncated,
        )
        return (next_state, key), (event, variance)

    (state, key), (events, variance) = lax.scan(one, (state, key), None, length=cfg.rollout)
    key, bootstrap, shuffle = random.split(key, 3)
    output, _, _ = model.forward(weights, state.observation, noise, cfg, bootstrap)
    last_value = model.distributional_value(output[:, actions:], cfg.symlog_bound)
    return state, key, shuffle, events, last_value, tuple(v.mean(axis=0) for v in variance)


def annealed(start, end, start_frac, end_frac, progress):
    scale = jnp.clip((progress - start_frac) / (end_frac - start_frac), 0., 1.)
    return start + (end - start) * scale


def advance_noise(weights, noise, observations, variance, key, index, cfg):
    if not cfg.anc:
        return noise
    target = annealed(cfg.var_target_start, cfg.var_target_end, cfg.homeo_start_frac,
                      cfg.homeo_end_frac, index / max(1, cfg.rollouts - 1))
    variance = tuple(.5 * old + .5 * observed for old, observed in zip(noise.variance, variance))
    temperature = tuple(
        jnp.clip(t * jnp.exp(cfg.homeo_gain * jnp.clip(jnp.log((target + 2e-4) / (v + 2e-4)), -1., 1.)),
                 1e-4, 10.)
        for t, v in zip(noise.temperature, variance)
    )
    normalization = noise.normalization
    if cfg.preact_norm:
        sampled = observations[::8].reshape(-1, *observations.shape[2:])
        _, _, stats = model.forward(weights, sampled, noise, cfg, key, raw_stats=True)
        normalization = tuple((
            jnp.where(active, .95 * mu + .05 * mean, mu),
            jnp.where(active, jnp.maximum(jnp.sqrt(.95 * std**2 + .05 * jnp.maximum(var, 1e-4)),
                                          1e-3), std),
        ) for (mu, std), (mean, var, active) in zip(normalization, stats))
    return model.NoiseState(temperature, variance, normalization)


def evaluate(env, weights, noise, key, cfg):
    key, init_key = random.split(key)
    state = jax.vmap(env.init)(random.split(init_key, cfg.eval_games))
    actions = state.legal_action_mask.shape[-1]
    step = jax.vmap(env.step)

    def cond(carry):
        _, _, _, done, length = carry
        return (~done).any() & (length < cfg.eval_max_steps)

    def body(carry):
        state, key, returns, done, length = carry
        key, _, action_key, step_key = random.split(key, 4)
        output, _, _ = model.forward(weights, state.observation, noise, cfg, evaluation=True)
        action = random.categorical(action_key, output[:, :actions]).astype(jnp.int32)
        state = step(state, action, random.split(step_key, cfg.eval_games))
        returns += jnp.where(done, 0., state.rewards[:, 0])
        done |= state.terminated | state.truncated
        return state, key, returns, done, length + 1

    initial = (state, key, jnp.zeros(cfg.eval_games), jnp.zeros(cfg.eval_games, bool), jnp.int32(0))
    _, _, returns, done, length = lax.while_loop(cond, body, initial)
    return returns, done, length


def train(cfg):
    import pgx
    from pgx.experimental import auto_reset

    if cfg.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("This configuration requires a GPU")
    env = pgx.make("minatar-" + cfg.game)
    step = jax.vmap(auto_reset(env.step, env.init))
    init_key, key, calibration, eval_key, _ = random.split(random.PRNGKey(cfg.seed), 5)
    state = jax.jit(jax.vmap(env.init))(random.split(init_key, cfg.envs))
    layers, noise = init_learner(state.observation, state.legal_action_mask.shape[-1], calibration, cfg)

    def rollout(carry, i):
        layers, noise, state, key = carry
        state, key, shuffle, events, bootstrap, variance = collect(
            step, state, weights_of(layers), noise, key, cfg)
        progress = i / max(cfg.rollouts - 1, 1)
        rate = cfg.lr * (1 - progress)
        ent = annealed(cfg.ent, cfg.ent_end, cfg.ent_start_frac, cfg.ent_end_frac, progress)
        layers = learn(layers, events, noise, bootstrap, rate, ent, shuffle, cfg)
        noise = advance_noise(weights_of(layers), noise, events.observation, variance,
                              random.fold_in(shuffle, 1), i + 1, cfg)
        return (layers, noise, state, key), None

    run_chunk = jax.jit(lambda carry, ids: lax.scan(rollout, carry, ids)[0], donate_argnums=(0,))
    run_eval = jax.jit(lambda w, n, k: evaluate(env, w, n, k, cfg))

    cfg.out.mkdir(parents=True, exist_ok=True)
    path = cfg.out / "result.json"
    temporary = path.with_suffix(".json.tmp")
    result = {"config": {**asdict(cfg), "out": str(cfg.out)}, "complete": False,
              "rollouts": 0, "steps": 0, "evaluations": []}

    def record(layers, noise, end):
        weights = weights_of(layers)
        finite = jnp.stack([jnp.isfinite(w).all() for w in weights]).all()
        if not bool(finite):
            raise FloatingPointError(f"Nonfinite MinAtar weights after rollout {end}")
        returns, done, length = run_eval(weights, noise, random.fold_in(eval_key, end))
        frames = end * cfg.rollout * cfg.envs
        metrics = {"mean": float(returns.mean()), "sd": float(returns.std()),
                   "completed": int(done.sum()), "capped_games": int((~done).sum()),
                   "max_length": int(length)}
        checkpoint = {"rollout": end, "steps": frames, "det_eval": metrics}
        result["evaluations"].append(checkpoint)
        result.update(rollouts=end, steps=frames, complete=end == cfg.rollouts)
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
        print(json.dumps(checkpoint), flush=True)

    carry = layers, noise, state, key
    record(layers, noise, 0)
    for start in range(0, cfg.rollouts, cfg.eval_every):
        end = min(start + cfg.eval_every, cfg.rollouts)
        carry = run_chunk(carry, jnp.arange(start, end, dtype=jnp.int32))
        record(*carry[:2], end)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--game", choices=GAMES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--out", type=Path)
    for name in ("seed", "depth", "width", "filters", "rollouts", "rollout", "envs", "epochs",
                 "minibatches", "grad-accum", "eval-games", "eval-every", "eval-max-steps"):
        parser.add_argument("--" + name, type=int)
    for name in ("lr", "trace-lambda"):
        parser.add_argument("--" + name, type=float)
    for name in ("delayed-bp", "binary-weights", "require-gpu"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    parser.add_argument("--trace-dtype", choices=("bf16", "fp32"))
    overrides = vars(parser.parse_args(argv))
    path = overrides.pop("config", None)
    try:
        values = {} if path is None else json.loads(path.read_text())
        if not isinstance(values, dict):
            raise ValueError("MinAtar config must be a JSON object")
        unknown = values.keys() - {field.name for field in fields(Config)}
        if unknown:
            raise ValueError("Unknown MinAtar config fields: " + ", ".join(sorted(unknown)))
        return Config(**{**values, **overrides})
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


def main():
    train(parse_args())
