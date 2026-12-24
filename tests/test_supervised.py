import json
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from anc.supervised import (
    Config,
    METHODS,
    architecture,
    bp_forward,
    epoch_function,
    evaluator,
    init,
    operators,
    parse_args,
    readout_state,
    validate_config,
    wm_forward,
)


CONFIG_DIRECTORY = Path(__file__).resolve().parents[1] / "configs"
SUPERVISED_CONFIGS = (
    "mnist_wm_anc.json",
    "fmnist_wm_anc.json",
    "cifar10_wm_anc.json",
    "cifar10_wm_anc_binary.json",
    "cifar10_backprop.json",
    "cifar10_ste.json",
    "cifar10_plain_wm.json",
    "cifar10_pure_reinforce.json",
)


class SupervisedTrainerTests(unittest.TestCase):
    def tiny_config(self, method, **overrides):
        values = {
            "dataset": "cifar10",
            "method": method,
            "depth": 4,
            "filters": 4,
            "width": 8,
            "dense_layers": 0,
            "epochs": 1,
            "batch_size": 3,
            "eval_batch_size": 3,
            "grad_accum": 1,
            "dropout_rate": 0.0,
            "stoch_eval_draws": 1,
            "var_target_start": 0.38,
            "var_target_end": 0.06,
            "weight_decay": 0.0 if method == "plain_wm" else 0.001,
        }
        values.update(overrides)
        return Config(**values)

    def synthetic_data(self):
        images = np.arange(9 * 8 * 8 * 3, dtype=np.uint8).reshape(9, 8, 8, 3)
        labels = np.asarray([0, 1, 2] * 3, dtype=np.int32)
        return images, labels, jnp.zeros((3,), jnp.float32), jnp.ones((3,), jnp.float32)

    def test_all_methods_train_three_batches_with_finite_updates_and_losses(self):
        images, labels, mean, std = self.synthetic_data()
        for method in METHODS:
            with self.subTest(method=method):
                overrides = {}
                if method == "wm_anc_binary":
                    overrides.update(depth=8, binary_weights=True, post_linear_skip=True,
                                     pool_mode="max")
                cfg = self.tiny_config(method, **overrides)
                layers = architecture(cfg, images.shape[1:])
                initial = init(cfg, layers, jax.random.PRNGKey(10))
                initial_hidden = tuple(
                    np.asarray(item.params.w if cfg.wm else item.w).copy()
                    for item in (initial.hidden if cfg.wm else initial.params[:-1])
                )
                fit = epoch_function(cfg, layers, train_count=len(labels))
                if cfg.wm:
                    gradient_patch = mock.patch(
                        "jax.grad",
                        side_effect=AssertionError("WM hidden weights must use local credit"),
                    )
                else:
                    gradient_patch = mock.patch("jax.grad", wraps=jax.grad)
                with gradient_patch:
                    updated = fit(initial, images, labels, mean, std,
                                  jax.random.PRNGKey(11), jnp.int32(0))

                updated_hidden = tuple(
                    np.asarray(item.params.w if cfg.wm else item.w).copy()
                    for item in (updated.hidden if cfg.wm else updated.params[:-1])
                )
                self.assertTrue(any(not np.array_equal(before, after)
                                    for before, after in zip(initial_hidden, updated_hidden)))
                for leaf in jax.tree_util.tree_leaves(updated):
                    self.assertTrue(np.isfinite(np.asarray(leaf)).all())

                metrics = np.asarray(evaluator(cfg, layers)(
                    *readout_state(updated), images, labels, mean, std, jax.random.PRNGKey(12),
                ))
                self.assertTrue(np.isfinite(metrics).all())
                self.assertGreaterEqual(metrics[2], 0.0)

    def test_depths_and_single_factor_controls_execute(self):
        images, _, _, _ = self.synthetic_data()
        variants = [
            self.tiny_config("wm_anc", depth=depth)
            for depth in (2, 4, 8)
        ]
        variants.extend((
            self.tiny_config("wm_anc", skip_connections=False),
            self.tiny_config("wm_anc", unipolar=True),
            self.tiny_config("wm_anc", preact_norm=False),
            self.tiny_config("wm_anc", fixed_temp=True),
        ))
        for index, cfg in enumerate(variants):
            with self.subTest(depth=cfg.depth, skip=cfg.skip_connections,
                              unipolar=cfg.unipolar, norm=cfg.preact_norm,
                              fixed_temp=cfg.fixed_temp):
                layers = architecture(cfg, images.shape[1:])
                stage_counts = {2: (1, 1), 4: (1, 1, 2), 8: (2, 3, 3)}[cfg.depth]
                expected_filters = [
                    cfg.filters * 2 ** stage
                    for stage, count in enumerate(stage_counts)
                    for _ in range(count)
                ]
                self.assertEqual([layer.output_shape[-1] for layer in layers[:cfg.depth]],
                                 expected_filters)
                expected_pooling = {
                    sum(stage_counts[:stage]) - 1 for stage in range(1, len(stage_counts))
                }
                self.assertEqual({layer_index for layer_index, layer in
                                  enumerate(layers[:cfg.depth]) if layer.pool_output},
                                 expected_pooling)
                state = init(cfg, layers, jax.random.PRNGKey(index))
                features = jnp.asarray(images, dtype=jnp.float32) / 255
                mask = jnp.ones((len(images),), dtype=jnp.bool_)
                stream = None
                updated_hidden = []
                for layer_index, layer in enumerate(layers[:-1]):
                    features, _, hidden = wm_forward(
                        state.hidden[layer_index], features, mask,
                        jax.random.fold_in(jax.random.PRNGKey(index + 20), layer_index),
                        jnp.float32(0.24), layer, cfg, operators(cfg),
                        index=layer_index, stream=stream,
                    )
                    updated_hidden.append(hidden)
                self.assertEqual(len(updated_hidden), cfg.depth)
                self.assertTrue(np.isfinite(np.asarray(features)).all())

    def test_cli_overrides_config_values(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "supervised.json"
            config_path.write_text(json.dumps({
                "dataset": "mnist", "method": "wm_anc", "arch": "conv8_gap",
                "depth": 8, "filters": 32,
            }), encoding="utf-8")
            cfg = parse_args([
                "--config", str(config_path), "--dataset", "cifar10", "--depth", "4",
                "--filters", "4", "--no-skip", "--unipolar", "--no-preact-norm",
                "--fixed-temp", "--pool-mode", "max",
            ])
        validate_config(cfg)
        self.assertEqual(cfg.dataset, "cifar10")
        self.assertEqual(cfg.arch, "conv_gap")
        self.assertEqual(cfg.depth, 4)
        self.assertEqual(cfg.filters, 4)
        self.assertFalse(cfg.skip_connections)
        self.assertTrue(cfg.unipolar)
        self.assertFalse(cfg.preact_norm)
        self.assertTrue(cfg.fixed_temp)
        self.assertEqual(cfg.pool_mode, "max")

    def test_cli_overrides_shipped_configs(self):
        cases = (
            ("cifar10_wm_anc.json", ["--depth", "32", "--filters", "96"],
             {"arch": "conv_gap", "depth": 32, "filters": 96}),
            ("cifar10_wm_anc.json", ["--no-skip", "--unipolar", "--no-preact-norm", "--fixed-temp"],
             {"skip_connections": False, "unipolar": True, "preact_norm": False, "fixed_temp": True}),
            ("cifar10_wm_anc_binary.json", ["--no-skip"],
             {"skip_connections": False, "post_linear_skip": False}),
            ("cifar10_wm_anc_binary.json", ["--depth", "16"],
             {"depth": 16, "post_linear_skip": False}),
            ("cifar10_wm_anc_binary.json", ["--no-post-linear-skip"],
             {"skip_connections": True, "post_linear_skip": False}),
        )
        for filename, overrides, expected in cases:
            with self.subTest(config=filename, overrides=overrides):
                cfg = parse_args(["--config", str(CONFIG_DIRECTORY / filename), *overrides])
                validate_config(cfg)
                for name, value in expected.items():
                    self.assertEqual(getattr(cfg, name), value)

    def test_cli_validates_explicit_incompatible_overrides(self):
        config_args = ["--config", str(CONFIG_DIRECTORY / "cifar10_wm_anc_binary.json")]
        cases = (
            (["--no-skip", "--post-linear-skip"], "post_linear_skip requires"),
            (["--depth", "4", "--arch", "conv8_gap"], "conv8_gap requires depth 8"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                validate_config(parse_args([*config_args, *overrides]))

    def test_backprop_dropout_only_changes_training_predictions(self):
        cfg = self.tiny_config("backprop", dropout_rate=0.5, matmul_precision="fp32")
        without_dropout = replace(cfg, dropout_rate=0.0)
        images, _, _, _ = self.synthetic_data()
        images = jnp.asarray(images, dtype=jnp.float32) / 255.0
        mask = jnp.ones((len(images),), bool)
        layers = architecture(cfg, images.shape[1:])
        ops = operators(cfg)
        key_a, key_b = jax.random.split(jax.random.PRNGKey(32))
        state = init(cfg, layers, key_a)

        def predict(config, key, *, training):
            logits, _, _ = bp_forward(state.params, state.stats, images, mask, key,
                                      layers, config, ops, training=training)
            return np.asarray(logits)

        self.assertFalse(cfg.stochastic)
        np.testing.assert_array_equal(predict(cfg, key_a, training=False),
                                      predict(cfg, key_b, training=False))
        np.testing.assert_array_equal(predict(cfg, key_a, training=False),
                                      predict(without_dropout, key_a, training=False))
        np.testing.assert_array_equal(predict(without_dropout, key_a, training=True),
                                      predict(without_dropout, key_b, training=True))
        self.assertFalse(np.allclose(predict(cfg, key_a, training=True),
                                     predict(cfg, key_b, training=True)))

    def test_all_supervised_json_keys_match_config_fields(self):
        allowed = {field.name for field in fields(Config)}
        for filename in SUPERVISED_CONFIGS:
            with self.subTest(config=filename):
                values = json.loads((CONFIG_DIRECTORY / filename).read_text(encoding="utf-8"))
                self.assertEqual(set(values) - allowed, set())
                self.assertIn(values["method"], METHODS)
                validate_config(Config(**values))
        targets = {
            "mnist_wm_anc.json": 0.24,
            "fmnist_wm_anc.json": 0.50,
            "cifar10_wm_anc.json": 0.38,
            "cifar10_wm_anc_binary.json": 0.38,
        }
        for filename, expected_start in targets.items():
            values = json.loads((CONFIG_DIRECTORY / filename).read_text(encoding="utf-8"))
            self.assertEqual(values["var_target_start"], expected_start)
            self.assertEqual(values["var_target_end"], 0.06)


if __name__ == "__main__":
    unittest.main()
