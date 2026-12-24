import unittest

import jax
import jax.numpy as jnp

from anc.core import (conditional_variance, homeostatic_temperature,
                      quantize_xnor, sample_binary, score_function)


class AncCoreTests(unittest.TestCase):
    def test_variance_convention(self):
        z = jnp.zeros((8,))
        self.assertTrue(jnp.allclose(conditional_variance(z, 1.0), 1.0))

    def test_sampling_and_score_shapes(self):
        z = jnp.ones((3, 4))
        h = sample_binary(z, 0.5, jax.random.PRNGKey(0))
        self.assertEqual(h.shape, z.shape)
        self.assertEqual(score_function(z, h, 0.5).shape, z.shape)

    def test_xnor_scale_and_homeostasis(self):
        q, scale = quantize_xnor(jnp.arange(12.0).reshape(3, 4))
        self.assertEqual(q.shape, (3, 4))
        self.assertEqual(scale.shape, (1, 4))
        self.assertTrue(jnp.all(homeostatic_temperature(jnp.ones(4), jnp.ones(4), 0.5) < 1))
