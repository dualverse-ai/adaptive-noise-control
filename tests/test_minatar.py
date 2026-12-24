import json
from dataclasses import fields, replace
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from anc import minatar_model as model
from anc.minatar import (Config, Event, METHODS, init_learner, learn, parse_args,
                         trace_step, update_trace_block)


class MinAtarLearnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = jax.random.PRNGKey(7)
        rng = np.random.default_rng(7)
        cls.observation = jnp.asarray(rng.random((4, 2, 10, 10, 4)) < .25)
        cls.action = jnp.asarray([[0, 1], [2, 0], [1, 2], [0, 1]], dtype=jnp.int32)
        cls.reward = jnp.asarray([[1., 0.], [-1., 1.], [2., 0.], [1., -1.]])
        cls.done = jnp.asarray([[False, False], [True, False], [False, False], [False, True]])

    def fixture(self, method, **overrides):
        options = dict(depth=4, width=16, filters=8, envs=2, rollout=4, epochs=1,
                       minibatches=2, matmul_precision="fp32", rollouts=1)
        cfg = Config(method=method, **{**options, **overrides})
        layers, noise = init_learner(self.observation[0], 3, self.key, cfg)
        weights = tuple(layer.weights for layer in layers)
        indices = jnp.arange(cfg.rollout) % self.action.shape[0]
        observations = self.observation[indices]

        def behavior(obs, key):
            output, hidden, _ = model.forward(weights, obs, noise, cfg, key)
            return (jax.nn.log_softmax(output[:, :3]), model.distributional_value(output[:, 3:]),
                    model.pack_trunk(hidden, cfg) if cfg.wm else ())

        logp, values, hidden = jax.vmap(behavior)(
            observations, jax.random.split(self.key, cfg.rollout))
        events = Event(observations, hidden, logp, self.action[indices], values,
                       self.reward[indices], self.done[indices])
        return cfg, layers, noise, events

    def update(self, cfg, layers, noise, events):
        last_value = jnp.zeros(cfg.envs, dtype=jnp.float32)
        return learn(layers, events, noise, last_value, cfg.lr, cfg.ent, self.key, cfg)

    def assert_update(self, before, after, count):
        self.assertEqual(len(before), len(after))
        for new in after:
            self.assertEqual(int(new.count), count)
            self.assertTrue(np.isfinite(new.weights).all())
            self.assertTrue(np.isfinite(new.first).all())
            self.assertTrue(np.isfinite(new.second).all())
            self.assertTrue(np.any(np.asarray(new.first) != 0.))

    def test_all_five_methods(self):
        with jax.disable_jit():
            for method in METHODS:
                with self.subTest(method=method):
                    cfg, layers, noise, events = self.fixture(method)
                    self.assertEqual(layers[0].weights.shape, (8, 3 * 3 * 4 + 1))
                    self.assertEqual(layers[1].weights.shape, (8, 3 * 3 * 8 + 1))
                    self.assertEqual(layers[2].weights.shape, (16, 100 * 8 + 1))
                    self.assertEqual(layers[-1].weights.shape, (3 + 65, 16 + 25 * 8 + 1))
                    updated = self.update(cfg, layers, noise, events)
                    self.assert_update(layers, updated, count=2)

    def test_traces_change_hidden_credit(self):
        with jax.disable_jit():
            for method in ("wm_anc", "backprop", "ste"):
                with self.subTest(method=method):
                    cfg, layers, noise, events = self.fixture(method, trace_lambda=.75, grad_accum=2)
                    traced = self.update(cfg, layers, noise, events)
                    single = self.update(replace(cfg, trace_lambda=0.), layers, noise, events)
                    self.assert_update(layers, traced, count=2)
                    self.assert_update(layers, single, count=2)
                    self.assertGreater(float(jnp.linalg.norm(traced[0].first - single[0].first)), 1e-7)

    def test_trace_block_matches_scalar_recurrence_and_zero_matches_single_step(self):
        rng = np.random.default_rng(13)
        scores = jnp.asarray(rng.normal(size=(4, 2, 3, 4)), dtype=jnp.float32)
        rewards = jnp.asarray(rng.normal(size=scores.shape), dtype=jnp.float32)
        inputs = jnp.asarray(rng.normal(size=(4, 2, 3, 5)), dtype=jnp.float32)
        keep = jnp.asarray([[True, False], [True, True], [False, True], [True, True]])
        initial = jnp.ones((2, 3, 4, 5))
        with jax.disable_jit():
            for average_lanes in (True, False):
                for lam in (0., .75):
                    with self.subTest(lam=lam, average_lanes=average_lanes):
                        decay = .99 * lam
                        grad, last = update_trace_block(
                            initial, keep, rewards, scores, inputs, decay, average_lanes=average_lanes)
                        naive = initial
                        total = jnp.zeros_like(grad)
                        for k in range(4):
                            naive = trace_step(naive, keep[k], scores[k], inputs[k], decay)
                            total += jnp.einsum("...o,...oi->oi", rewards[k], naive)
                        scale = 4 * (2 if average_lanes else 1)
                        np.testing.assert_allclose(last, naive, atol=2e-6)
                        np.testing.assert_allclose(grad, total / scale, atol=2e-6)
                        if lam == 0.:
                            single = jnp.einsum("tlso,tlsi->oi", rewards * scores, inputs) / scale
                            np.testing.assert_allclose(grad, single, atol=2e-6)

    def test_wm_trace_pipeline_flushes_complete_block(self):
        with jax.disable_jit():
            cfg, layers, noise, events = self.fixture("wm_anc", trace_lambda=.75, rollout=5,
                                                      grad_accum=5)
            updated = self.update(cfg, layers, noise, events)
            self.assert_update(layers, updated, count=1)

    def test_delayed_updates_at_both_depths(self):
        with jax.disable_jit():
            for method in ("backprop", "ste"):
                for depth in (4, 8):
                    with self.subTest(method=method, depth=depth):
                        cfg, layers, noise, events = self.fixture(method, depth=depth, delayed_bp=True)
                        updated = self.update(cfg, layers, noise, events)
                        self.assert_update(layers, updated, count=2)


class MinAtarConfigTest(unittest.TestCase):
    def test_json_presets(self):
        directory = Path(__file__).resolve().parents[1] / "configs"
        paths = sorted(directory.glob("minatar_*.json"))
        self.assertEqual(len(paths), 11)
        valid_fields = {field.name for field in fields(Config)}
        for path in paths:
            with self.subTest(config=path.name):
                raw = json.loads(path.read_text())
                self.assertLessEqual(raw.keys(), valid_fields)
                cfg = parse_args(["--config", str(path)])
                self.assertEqual(cfg.envs * cfg.rollout * cfg.rollouts, 200_000_000)
                self.assertEqual(cfg.symlog_bins, 65)
                self.assertEqual((cfg.width, cfg.filters), (2048, 128))
                self.assertEqual((cfg.eval_games, cfg.eval_max_steps), (128, 27000))
                self.assertEqual(cfg.chronological, "traces" in path.stem)
                self.assertEqual(cfg.epochs, 1 if cfg.chronological else 4)
                self.assertEqual(cfg.grad_accum, 40 if cfg.chronological else 1)
                if "pipelined" in path.stem:
                    self.assertEqual(cfg.delayed_bp, cfg.method in ("backprop", "ste"))

    def test_cli_overrides(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "minatar_pipelined_ste.json"
        cfg = parse_args(["--config", str(path), "--game", "seaquest", "--depth=32",
                          "--seed", "6313", "--no-delayed-bp"])
        self.assertEqual((cfg.game, cfg.depth, cfg.seed), ("seaquest", 32, 6313))
        self.assertFalse(cfg.delayed_bp)


if __name__ == "__main__":
    unittest.main()
