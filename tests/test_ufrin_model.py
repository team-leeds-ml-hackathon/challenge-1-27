"""Tests for the U-FRIN Fourier block, coarse fill, model, and loss."""

from __future__ import annotations

import unittest

import pytest

torch = pytest.importorskip("torch")

from experiments.ufrin.losses import masked_beta_nll
from experiments.ufrin.model import FFC, UFRIN, UFRINConfig, coarse_fill


class FFCBlockTests(unittest.TestCase):
    def test_output_shape_and_finite_gradients(self) -> None:
        torch.manual_seed(0)
        layer = FFC(8, ratio=0.5)
        x = torch.randn(2, 8, 16, 16, requires_grad=True)

        y = layer(x)
        loss = y.square().mean()
        loss.backward()

        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


class CoarseFillTests(unittest.TestCase):
    def test_observed_pixels_are_restored_and_output_is_finite(self) -> None:
        observation = torch.randn(1, 1, 32, 32)
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
        mask[:, :, 0:4, 0:4] = True

        filled = coarse_fill(observation, mask)

        self.assertEqual(filled.shape, observation.shape)
        self.assertTrue(torch.isfinite(filled).all())
        self.assertTrue(torch.allclose(filled[~mask], observation[~mask]))

    def test_missing_values_are_not_used_as_input(self) -> None:
        observation = torch.ones(1, 1, 32, 32)
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.bool)
        mask[:, :, :, :8] = True
        poisoned = observation.clone()
        poisoned[mask] = 999.0

        first = coarse_fill(observation, mask)
        second = coarse_fill(poisoned, mask)

        self.assertTrue(torch.allclose(first, second))


class ModelTests(unittest.TestCase):
    def _run(self, config: UFRINConfig) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        model = UFRIN(config)
        observation = torch.randn(2, 32, 32)
        mask = torch.zeros(2, 32, 32, dtype=torch.bool)
        mask[:, 4:10, :] = True
        kind = torch.tensor([0, 2], dtype=torch.long)
        mean, logvar = model(observation, mask, kind=kind)
        return mean, logvar

    def test_default_model_outputs_finite_mean_and_bounded_logvar(self) -> None:
        mean, logvar = self._run(UFRINConfig(base_channels=8))

        self.assertEqual(mean.shape, (2, 32, 32))
        self.assertEqual(logvar.shape, (2, 32, 32))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(torch.isfinite(logvar).all())
        self.assertGreaterEqual(float(logvar.detach().min()), -8.0 - 1e-6)
        self.assertLessEqual(float(logvar.detach().max()), 6.0 + 1e-6)

    def test_observed_pixels_are_preserved(self) -> None:
        config = UFRINConfig(base_channels=8)
        model = UFRIN(config)
        observation = torch.randn(1, 32, 32)
        mask = torch.zeros(1, 32, 32, dtype=torch.bool)
        mask[:, 4:10, :] = True
        mean, _ = model(observation, mask, kind=torch.tensor([0]))

        self.assertTrue(torch.allclose(mean[~mask], observation[~mask]))

    def test_ablation_configs_are_runnable(self) -> None:
        for config in (
            UFRINConfig(base_channels=8, use_ffc=False),
            UFRINConfig(base_channels=8, use_prefill=False),
            UFRINConfig(base_channels=8, use_kind=False),
            UFRINConfig(base_channels=8, use_ffc=False, use_prefill=False, use_kind=False),
        ):
            with self.subTest(config=config):
                mean, logvar = self._run(config)
                self.assertTrue(torch.isfinite(mean).all())
                self.assertTrue(torch.isfinite(logvar).all())

    def test_unknown_mask_kind_is_allowed(self) -> None:
        model = UFRIN(UFRINConfig(base_channels=8))
        observation = torch.randn(1, 32, 32)
        mask = torch.zeros(1, 32, 32, dtype=torch.bool)
        mean, logvar = model(observation, mask, kind=torch.tensor([-1]))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(torch.isfinite(logvar).all())


class LossTests(unittest.TestCase):
    def test_plain_gaussian_nll_matches_manual_value(self) -> None:
        mean = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        logvar = torch.zeros_like(mean)
        target = torch.tensor([[1.0, 1.0], [0.0, 3.0]])
        mask = torch.tensor([[True, False], [True, False]])

        loss = masked_beta_nll(mean, logvar, target, mask, beta=0.0, l1_weight=0.0)

        expected = 0.5 * (((target - mean) ** 2) * mask).sum() / mask.sum()
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_loss_is_finite_and_backpropagates(self) -> None:
        torch.manual_seed(0)
        mean = torch.randn(2, 16, 16, requires_grad=True)
        logvar = torch.randn(2, 16, 16, requires_grad=True)
        target = torch.randn(2, 16, 16)
        mask = torch.zeros(2, 16, 16, dtype=torch.bool)
        mask[:, :, :8] = True

        loss = masked_beta_nll(mean, logvar, target, mask)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(mean.grad)
        self.assertIsNotNone(logvar.grad)
        self.assertTrue(torch.isfinite(mean.grad).all())
        self.assertTrue(torch.isfinite(logvar.grad).all())


if __name__ == "__main__":
    unittest.main()
