from functools import partial
import json
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from anc.atari import (METHODS, Config, Rollout, adapt, binarize_kernel, calibrate_preact,
                       clipped_factor, config_from_json, forward, init_network,
                       outside_ppo_clip, parse_args, record_action, update)


CONFIG_DIR = Path(__file__).parents[1] / "configs"
CONFIG_NAMES = (
    "atari_wm_anc.json",
    "atari_wm_anc_binary.json",
    "atari_backprop.json",
    "atari_ste.json",
    "atari_plain_wm.json",
)


class AtariProductionTests(unittest.TestCase):
    def tiny_config(self, method):
        return Config(method=method, width=16, conv_filters=(4, 4, 4),
                      matmul_precision="fp32", total_frames=64, envs=2,
                      rollout=2, minibatches=2, epochs=1, eval_games=0)

    def test_all_methods_run_forward_and_one_rollout_update(self):
        observations = jnp.asarray(
            np.random.default_rng(71).integers(0, 256, (4, 84, 84, 4), dtype=np.uint8))
        for method in METHODS:
            with self.subTest(method=method):
                cfg = self.tiny_config(method)
                state = init_network(jax.random.PRNGKey(10), 4, cfg)
                self.assertEqual(len(state.params), 9)
                self.assertEqual(tuple(layer.kernel.shape[-1] for layer in state.params[:3]),
                                 (4, 4, 4))
                self.assertEqual(tuple(layer.kernel.shape for layer in state.params[3:8]),
                                 ((196, 16), (16, 16), (16, 16), (16, 16), (16, 16)))
                self.assertEqual(state.params[-1].bias.shape, (69,))
                logits, values, hidden, _ = forward(
                    state, observations, jax.random.PRNGKey(11), cfg)
                deterministic_logits, deterministic_values, deterministic_hidden, _ = forward(
                    state, observations, jax.random.PRNGKey(12), cfg, deterministic=True)
                self.assertEqual(logits.shape, (4, 4))
                self.assertEqual(values.shape, (4,))
                self.assertEqual(len(hidden), 8)
                self.assertEqual(len(deterministic_hidden), 8)
                self.assertTrue(np.isfinite(np.asarray(logits)).all())
                self.assertTrue(np.isfinite(np.asarray(deterministic_logits)).all())
                self.assertTrue(np.isfinite(np.asarray(values)).all())
                self.assertTrue(np.isfinite(np.asarray(deterministic_values)).all())

                rollout_logits = logits.reshape(2, 2, 4)
                rollout_values = values.reshape(2, 2)
                chosen = jnp.zeros((2, 2), jnp.int32)
                old_logprob = jax.nn.log_softmax(rollout_logits)[..., 0]
                rollout = Rollout(
                    obs=observations.reshape(2, 2, 84, 84, 4),
                    action=chosen,
                    logprob=old_logprob,
                    value=rollout_values,
                    reward=jnp.asarray([[1.0, 0.0], [0.0, 1.0]], jnp.float32),
                    cut=jnp.zeros((2, 2), bool),
                    valid=jnp.ones((2, 2), bool),
                    last_value=jnp.zeros((2,), jnp.float32),
                    budget_padding=jnp.zeros((2, 2), bool),
                )
                updated, metrics = update(
                    state, rollout, jax.random.PRNGKey(13), cfg.lr, cfg)
                self.assertEqual(len(metrics), 7)
                self.assertTrue(all(np.isfinite(np.asarray(metric)).all() for metric in metrics))
                self.assertTrue(all(np.isfinite(np.asarray(leaf)).all()
                                    for leaf in jax.tree.leaves(updated)))

    def test_donated_update_and_adapt_accept_fresh_and_calibrated_state(self):
        cfg = self.tiny_config("wm_anc_binary")
        key = jax.random.PRNGKey(30)
        state = init_network(key, 4, cfg)
        observations = jnp.asarray(np.random.default_rng(30).integers(
            0, 256, (cfg.envs, 84, 84, 4), dtype=np.uint8))
        active = jnp.ones((cfg.envs,), bool)
        action, logprob, value, moments, count = record_action(
            state, observations, active, key, cfg)
        rollout = Rollout(
            obs=observations[None], action=action[None], logprob=logprob[None],
            value=value[None], reward=jnp.ones_like(value)[None],
            cut=jnp.zeros((1, cfg.envs), bool), valid=active[None],
            last_value=jnp.zeros_like(value), budget_padding=jnp.zeros((1, cfg.envs), bool),
        )
        learn = jax.jit(partial(update, cfg=cfg), donate_argnums=(0,))
        adapt_stats = jax.jit(partial(adapt, cfg=cfg), donate_argnums=(0,))

        updated, _ = learn(state, rollout, key, cfg.lr)
        adapted = adapt_stats(updated, moments, count, 0.5)
        np.testing.assert_array_equal(adapted.steps, cfg.minibatches)

        fresh = init_network(key, 4, cfg)
        adapted = adapt_stats(fresh, moments, count, 0.5)
        np.testing.assert_array_equal(adapted.steps, 0)
        calibrated = calibrate_preact(adapted, observations, key, cfg)
        updated, _ = learn(calibrated, rollout, key, cfg.lr)
        np.testing.assert_array_equal(updated.steps, cfg.minibatches)

    def test_cli_overrides_evaluation_and_calibration_limits(self):
        cfg = parse_args([
            "--config", str(CONFIG_DIR / "atari_wm_anc.json"),
            "--eval-max-steps", "100", "--calibrate-rollouts", "1",
        ])
        self.assertEqual(cfg.eval_max_steps, 100)
        self.assertEqual(cfg.calibrate_rollouts, 1)

    def test_dual_clip_caps_large_negative_advantage_ratio(self):
        ratio = jnp.asarray([2.1], jnp.float32)
        advantage = jnp.asarray([-1.0], jnp.float32)
        score = jnp.asarray([3.0], jnp.float32)
        self.assertTrue(bool(outside_ppo_clip(ratio, advantage, 0.2, 2.0)[0]))
        self.assertEqual(float(clipped_factor(ratio, score, advantage, 0.2, 2.0)[0]), 0.0)

    def test_xnor_quantizes_hidden_kernels_only(self):
        cfg = Config(method="wm_anc_binary", width=16, conv_filters=(4, 4, 4),
                     matmul_precision="fp32", total_frames=64)
        state = init_network(jax.random.PRNGKey(20), 4, cfg)
        for index, layer in enumerate(state.params):
            quantized = binarize_kernel(layer.kernel, index, cfg)
            if index in (0, 8):
                np.testing.assert_array_equal(np.asarray(quantized), np.asarray(layer.kernel))
            else:
                scale = np.mean(np.abs(np.asarray(layer.kernel)), axis=tuple(
                    range(layer.kernel.ndim - 1)), keepdims=True)
                expected = np.where(np.asarray(layer.kernel) >= 0.0, 1.0, -1.0) * scale
                np.testing.assert_allclose(np.asarray(quantized), expected, rtol=1e-6, atol=1e-7)

    def test_all_production_json_configs_match_config_schema(self):
        known = set(Config.__dataclass_fields__)
        for name in CONFIG_NAMES:
            with self.subTest(config=name):
                raw = json.loads((CONFIG_DIR / name).read_text())
                self.assertFalse(set(raw) - known)
                cfg = config_from_json(CONFIG_DIR / name)
                self.assertEqual(cfg.depth, 8)
                self.assertEqual(cfg.width, 2048)
                self.assertEqual(cfg.conv_filters, (128, 256, 256))
                self.assertEqual(cfg.total_frames, 200_000_000)
                self.assertEqual(cfg.epochs, 4)
                self.assertEqual(cfg.minibatches, 16)
                self.assertEqual(cfg.eval_games, 32)


if __name__ == "__main__":
    unittest.main()
