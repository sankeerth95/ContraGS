"""The toy example. Runs on the CPU."""

import unittest

import torch

from examples.growing_units import METHODS, Method, Units, fit, make_target, psnr, units_for


class GrowingUnits(unittest.TestCase):
    def test_growth_and_splits_keep_the_picture(self):
        target = make_target(0)
        model = fit(METHODS["shared, growing"], 128, target, steps=300)
        self.assertGreater(psnr(model.picture(), target), 13)
        # Free most of the codebook, so that there is room to split.
        model.spectra.ids[: model.xy.size] %= 3
        model.spectra.prune(model.xy.size)
        before, rows = model.picture(), model.spectra.size
        model.spectra.split(model.xy.active()[:, 0])
        self.assertGreater(model.spectra.size, rows)
        torch.testing.assert_close(model.picture(), before)

        # Copies share the strength of the original.
        units = model.xy.size
        model.strength.active().clamp_(min=-3)
        model.nudge = 0
        before = model.picture()
        model.grow(target, axis=0)
        self.assertGreater(model.xy.size, units)
        torch.testing.assert_close(model.picture(), before, atol=1e-4, rtol=1e-4)

    def test_sizes(self):
        target = make_target(0)
        for name, numbers in (("separate, all at once", 37 * 40), ("shared, all at once", None)):
            model = fit(METHODS[name], 40, target, steps=2)
            self.assertEqual(model.xy.size, 40)
            self.assertEqual(model.numbers(), numbers or 6 * 40 + 32 * model.spectra.size)

    def test_equal_memory(self):
        for shared in (False, True):
            units = units_for(4736, shared)
            numbers = Units(Method(shared=shared), units, 0).numbers()
            self.assertLessEqual(numbers, 4736)
            self.assertGreater(numbers, 4650)
