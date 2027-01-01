"""GPU kernels against plain references."""

import math
import unittest

import torch

from contrags.harmonics import Harmonics
from contrags.kernels import HARMONICS, SCALE_ROTATION, UNIFORM, adam, diffuse
from contrags.tables import Table

FIRST = math.sqrt(0.001) / 0.1  # Bias correction of the first step.


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Kernels(unittest.TestCase):
    def test_harmonics(self):
        from gsplat.cuda._torch_impl import _spherical_harmonics

        torch.manual_seed(123)
        step = 2**-12
        center = torch.rand(3, device="cuda")
        xyz = torch.randn(301, 3, device="cuda", requires_grad=True)
        ids = torch.arange(301, dtype=torch.int32, device="cuda") % 17
        stored = (torch.randn(17, 16, 3, device="cuda") / step).round().short()
        sh = (stored * step).requires_grad_()
        leaf = torch.zeros_like(sh, requires_grad=True)
        weight = torch.randn_like(xyz)
        for degree in range(4):
            color = Harmonics.apply(xyz, center, ids, leaf, stored, step, degree)
            expected = _spherical_harmonics(degree, xyz - center, sh[ids]) + 0.5 + xyz * 0
            torch.testing.assert_close(color, expected, atol=3e-6, rtol=1e-5)
            grads = torch.autograd.grad(color, (xyz, leaf), weight)
            reference = torch.autograd.grad(expected, (xyz, sh), weight)
            torch.testing.assert_close(grads, reference, atol=2e-5, rtol=2e-5)

    def test_adam_rates(self):
        # The first step moves every value by its learning rate.
        rows = torch.zeros(53, 7, device="cuda")
        table = Table(rows, 60)
        grad = torch.randn_like(rows)
        adam(table, grad, SCALE_ROTATION, 0.0, FIRST, 0)
        rates = rows.new_tensor([0.005] * 3 + [0.001] * 4)
        torch.testing.assert_close(table.read(), -rates * grad.sign())
        table = Table(torch.zeros(20, 16, 3, device="cuda"), 20)
        adam(table, torch.ones(20, 16, 3, device="cuda"), HARMONICS, 0.0, FIRST, 0)
        expected = torch.full_like(table.read(), -0.000125)
        expected[:, 0] = -0.0025
        torch.testing.assert_close(table.read(), expected)

    def test_int16_rounding_is_unbiased(self):
        step = 2**-11
        table = Table(torch.zeros(200_000, device="cuda"), 200_000, compact=True, step=step)
        adam(table, torch.ones(200_000, device="cuda"), UNIFORM, step / 4, FIRST, 5)
        self.assertEqual(table.data.unique().tolist(), [-1, 0])
        self.assertAlmostEqual(table.data.float().mean().item(), -0.25, delta=0.01)

    def test_compact_second_moment(self):
        n = 100_000
        g = torch.randn(n, device="cuda")
        table = Table(torch.zeros(n, device="cuda"), n, compact=True)
        # Gradients stop after 500 steps, so the rest is decay alone.
        for t in range(1, 1501):
            adam(table, g * (t <= 500), UNIFORM, 1e-3, 1.0, 16 * t)
        ratio = table.v.float() / (0.999**1000 * (1 - 0.999**500) * g * g)
        self.assertAlmostEqual(ratio.mean().item(), 1, delta=0.005)
        self.assertLess(ratio.std().item(), 0.1)

    def test_noise_follows_the_axes(self):
        n = 8192
        logits = torch.full((n,), -20.0, device="cuda")
        # The longest axis is turned from y to x.
        sr = torch.tensor([[0.0, math.log(2.0), 0.0, 1, 0, 0, 1]], device="cuda").repeat(n, 1)
        for power, long in ((1, 2.0), (2, 4.0)):
            xyz = torch.zeros(n, 3, device="cuda")
            diffuse(xyz, logits, sr, 1.0, power, 42)
            std = xyz.std(dim=0) / torch.sigmoid(xyz.new_tensor(0.5))
            torch.testing.assert_close(std, xyz.new_tensor([long, 1.0, 1.0]), rtol=0.04, atol=0)
        # Opaque Gaussians stay in place.
        xyz.zero_()
        diffuse(xyz, -logits, sr, 1.0, 1, 42)
        self.assertLess(xyz.abs().max().item(), 1e-20)
