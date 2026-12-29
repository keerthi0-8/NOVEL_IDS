from __future__ import annotations

import unittest

import numpy as np
import torch

from novel_ids.transformer.stage10 import Stage10Transformer
from novel_ids_experimental.stage10_ple.ple_tokenizer import (
    PiecewiseLinearFeatureEncoder,
    Stage10PLETransformer,
    compute_stage5_numeric_contribution,
)


class TestPLETokenizer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        np.random.seed(17)

    def test_quantile_edges_are_training_only_and_encoding_is_bounded(self):
        train = np.arange(20, dtype=np.float32).reshape(10, 2)
        mask = np.ones_like(train, dtype=bool)
        enc = PiecewiseLinearFeatureEncoder(2)
        enc.fit(train, mask)
        # An extreme hypothetical validation value is deliberately not passed to fit.
        self.assertAlmostEqual(float(enc.edges[0, int(enc.active_bins[0])]), 18.0, places=5)
        values = torch.tensor([[0.0, 1.0], [9.0, 10.0], [19.0, 20.0]])
        observed = torch.ones_like(values, dtype=torch.bool)
        out = enc.encode(values, observed)
        self.assertEqual(tuple(out.shape), (3, 2, 16))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertTrue(torch.all(out[1:] >= out[:-1]))

    def test_constant_and_few_unique_features(self):
        values = np.column_stack([
            np.full(12, 4.0, dtype=np.float32),
            np.tile(np.array([0.0, 1.0, 2.0], dtype=np.float32), 4),
        ])
        mask = np.ones_like(values, dtype=bool)
        enc = PiecewiseLinearFeatureEncoder(2).fit(values, mask)
        self.assertEqual(int(enc.active_bins[0]), 0)
        self.assertEqual(int(enc.active_bins[1]), 2)
        out = enc.encode(torch.as_tensor(values), torch.as_tensor(mask))
        self.assertTrue(torch.equal(out[:, 0], torch.zeros_like(out[:, 0])))
        self.assertTrue(torch.isfinite(out).all())

    def test_missing_values_are_zeroed(self):
        values = np.arange(30, dtype=np.float32).reshape(10, 3)
        mask = np.ones_like(values, dtype=bool)
        enc = PiecewiseLinearFeatureEncoder(3).fit(values, mask)
        x = torch.tensor([[1.0, 2.0, 3.0]])
        observed = torch.tensor([[True, False, True]])
        identities = torch.randn(3, 128)
        out = enc(x, observed, identities)
        self.assertTrue(torch.equal(out[:, 1], torch.zeros_like(out[:, 1])))

    def test_78_and_92_feature_shapes(self):
        for feature_count in (78, 92):
            values = np.random.randn(40, feature_count).astype(np.float32)
            mask = np.ones_like(values, dtype=bool)
            enc = PiecewiseLinearFeatureEncoder(feature_count).fit(values, mask)
            x = torch.as_tensor(values[:4])
            obs = torch.ones_like(x, dtype=torch.bool)
            ids = torch.randn(feature_count, 128)
            out = enc(x, obs, ids)
            self.assertEqual(tuple(out.shape), (4, feature_count, 128))

    def test_projection_and_film_receive_gradients(self):
        values = np.random.randn(64, 4).astype(np.float32)
        mask = np.ones_like(values, dtype=bool)
        enc = PiecewiseLinearFeatureEncoder(4).fit(values, mask)
        x = torch.as_tensor(values[:8])
        obs = torch.ones_like(x, dtype=torch.bool)
        identities = torch.randn(4, 128)
        loss = enc(x, obs, identities).square().mean()
        loss.backward()
        self.assertIsNotNone(enc.projection.weight.grad)
        self.assertGreater(float(enc.projection.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(enc.film.weight.grad)
        self.assertGreater(float(enc.film.weight.grad.abs().sum()), 0.0)

    def test_variant_a_is_exact_baseline_passthrough(self):
        base = Stage10Transformer().eval()
        wrapped = Stage10PLETransformer("A", transformer=base).eval()
        tokens = torch.randn(3, 78, 128)
        z_u = torch.randn(3, 128)
        avail = torch.ones(3, 78, dtype=torch.bool)
        with torch.no_grad():
            expected = base(tokens, z_u, avail)
            actual = wrapped(tokens, z_u, avail)
        self.assertLessEqual(float((expected["Z_t"] - actual["Z_t"]).abs().max()), 1e-5)
        self.assertLessEqual(float((expected["token_outputs"] - actual["token_outputs"]).abs().max()), 1e-5)

    def test_stage5_numeric_term_isolated_and_masked(self):
        from types import SimpleNamespace
        stage5 = SimpleNamespace(numeric_projection=torch.nn.Linear(129, 128))
        values = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        available = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        missing = torch.tensor([[0, 1, 0], [0, 0, 0]], dtype=torch.bool)
        numeric_mask = torch.tensor([1, 1, 0], dtype=torch.bool)
        identities = torch.randn(3, 128)
        contribution, observed = compute_stage5_numeric_contribution(
            stage5, values, available, missing, numeric_mask, identities
        )
        self.assertEqual(tuple(contribution.shape), (2, 3, 128))
        self.assertTrue(torch.equal(observed, torch.tensor([[1, 0, 0], [1, 1, 0]], dtype=torch.bool)))
        self.assertTrue(torch.equal(contribution[~observed], torch.zeros_like(contribution[~observed])))

    def test_b_and_c_stage10_forward_and_gradients(self):
        values_np = np.random.randn(32, 3).astype(np.float32)
        mask_np = np.ones_like(values_np, dtype=bool)
        for variant in ("B", "C"):
            model = Stage10PLETransformer(variant, num_features=3).train()
            model.ple.fit(values_np, mask_np)
            tokens = torch.randn(4, 3, 128)
            z_u = torch.randn(4, 128)
            available = torch.ones(4, 3, dtype=torch.bool)
            values = torch.as_tensor(values_np[:4])
            observed = torch.ones(4, 3, dtype=torch.bool)
            identities = torch.randn(3, 128)
            numeric_term = torch.randn(4, 3, 128)
            output = model(tokens, z_u, available, numeric_values=values,
                           observed_numeric=observed, feature_identities=identities,
                           numeric_contribution=numeric_term)
            self.assertTrue(torch.isfinite(output["Z_t"]).all())
            output["Z_t"].square().mean().backward()
            self.assertIsNotNone(model.ple.projection.weight.grad)
            self.assertGreater(float(model.ple.projection.weight.grad.abs().sum()), 0.0)

    def test_b_requires_numeric_contribution(self):
        model = Stage10PLETransformer("B", num_features=3)
        with self.assertRaisesRegex(ValueError, "numeric_contribution"):
            model(torch.zeros(2, 3, 128), torch.zeros(2, 128), torch.ones(2, 3),
                  numeric_values=torch.zeros(2, 3),
                  observed_numeric=torch.ones(2, 3, dtype=torch.bool),
                  feature_identities=torch.zeros(3, 128))


if __name__ == "__main__":
    unittest.main(verbosity=2)
