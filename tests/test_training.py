"""Growth, optimization and reloading on a tiny scene."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from contrags.data import SCENES, Scene, split
from contrags.evaluate import load_model
from contrags.model import Model, Settings, initial_cloud
from contrags.render import render
from contrags.train import Average, update

METHODS = ("contrags", "contrags+", "mcmc")


class Setup(unittest.TestCase):
    def test_split(self):
        names = [f"{i:03}.png" for i in range(20)]
        train, test = split(names, "my_scene")
        self.assertEqual(test, [0, 8, 16])
        self.assertEqual(sorted(train + test), list(range(20)))
        everything = list(range(20))
        self.assertEqual(split(names, "my_scene", True), (everything, everything))
        self.assertEqual(len(SCENES), 13)
        with self.assertRaises(ValueError):
            split(names, "garden")

    def test_initial_cloud(self):
        near, log_scale = initial_cloud(2000, 2.0, 42)
        self.assertLessEqual(near.abs().max().item(), 6)
        distances = torch.cdist(near.double(), near.double()).sort().values[:, 1:4]
        expected = 0.1 * distances.square().mean(1).sqrt()
        torch.testing.assert_close(log_scale.exp(), expected.float())
        far, _ = initial_cloud(2000, 2.0, 42, far=0.2)
        torch.testing.assert_close(far[:1600], near[:1600])
        radius = far[1600:].norm(dim=1)
        self.assertGreaterEqual(radius.min().item(), 6 * 0.999)
        self.assertLessEqual(radius.max().item(), 300 * 1.001)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Training(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        pose = torch.eye(4, device="cuda")[None]
        k = pose.new_tensor([[[40, 0, 32], [0, 40, 32], [0, 0, 1]]])
        images = torch.full((1, 64, 64, 3), 96, dtype=torch.uint8).pin_memory()
        self.data = Scene(["a.png"], images, pose, k, pose.new_zeros(1, 3), [0], [], 1.0)

    def settings(self, method, **options):
        rows = {"contrags": dict(sh_rows=1100, sr_rows=1200), "contrags+": dict(sh_rows=1100)}
        return Settings(method=method, start=1024, cap=1400, **rows.get(method, {}), **options)

    def test_methods_start_equal(self):
        losses = [update(Model(self.settings(m)), self.data, 0, 3000) for m in METHODS]
        for loss in losses[:-1]:
            torch.testing.assert_close(loss, losses[-1], atol=1e-4, rtol=1e-3)

    def test_growth_and_sharing(self):
        for method in METHODS:
            model = Model(self.settings(method, noise_sigma=3.0))
            for i in range(12):
                model.opacity.write(slice(8), model.xyz.data.new_tensor(-20.0))
                loss = update(model, self.data, 0, 600 + 100 * i)
                self.assertTrue(loss.isfinite())
                update(model, self.data, 0, 601 + 100 * i)
            n = model.xyz.size
            self.assertEqual(n, 1400)
            self.assertTrue(all(t.read().isfinite().all() for t in model.tables.values()))
            for book in model.codebooks.values():
                counts = book.counts(n)
                self.assertEqual(counts.sum().item(), n)
                self.assertTrue((counts > 0).all())
                self.assertLessEqual(book.size, len(book.data))
            size = {
                "contrags": 24 * n + 96 * model.sh.size + 14 * model.sr.size,
                "contrags+": 34 * n + 96 * model.sh.size,
                "mcmc": 236 * n,
            }
            self.assertEqual(model.bytes(), size[method])

    def test_shared_scale_and_rotation(self):
        """Sharing rows gives the same image, and each row sums the gradients of its Gaussians."""
        shared, own = (Model(self.settings(m)) for m in ("contrags", "contrags+"))
        shared.sr.ids[:1024] %= 100
        shared.sr.size = 100
        own.sr.data[:1024] = shared.sr.data[shared.sr.ids[:1024]]
        grads = []
        for model in (shared, own):
            leaves = model.leaves()
            image, _, scales = render(model, leaves, self.data, 0, 3)
            (image.square().mean() + scales.mean()).backward()
            grads.append((image.detach(), leaves["sr"].grad))
        torch.testing.assert_close(grads[0][0], grads[1][0])
        expected = torch.zeros(100, 7, device="cuda").index_add_(
            0, shared.sr.ids[:1024], grads[1][1]
        )
        torch.testing.assert_close(grads[0][1], expected, atol=1e-6, rtol=1e-3)

    def test_shared_row_moves_by_the_mean_correction(self):
        model = Model(Settings(method="contrags", start=20, cap=21, sh_rows=20, sr_rows=20))
        model.sr.ids[:20] = torch.arange(20, device="cuda") // 2
        model.sr.size = 10
        before = model.sr.read().clone()
        with patch("torch.multinomial", return_value=torch.tensor([4], device="cuda")):
            self.assertTrue(model.grow())
        alone = Model(Settings(method="mcmc", start=20, cap=21))
        alone.sr.data[:20] = before[model.sr.ids[:20]]
        with patch("torch.multinomial", return_value=torch.tensor([4], device="cuda")):
            alone.grow()
        change = model.sr.read() - before
        expected = (alone.sr.data[4] - before[2]) / 2
        torch.testing.assert_close(change[2], expected, atol=5e-4, rtol=0)
        self.assertLess(expected[:3].max().item(), 0)
        change[2] = 0
        self.assertEqual(change.abs().max().item(), 0)
        self.assertEqual(model.sr.ids[20].item(), 2)

    def test_new_gaussians_copy_moved_ones(self):
        model = Model(Settings(method="mcmc", start=20, cap=21))
        model.opacity.data[0] = -20
        # Row 0 is dead and moves onto row 1. The new row 20 then copies row 0.
        with patch("torch.multinomial", return_value=torch.tensor([0], device="cuda")):
            self.assertTrue(model.grow())
        torch.testing.assert_close(model.xyz.data[20], model.xyz.data[1])
        self.assertLess(model.opacity.data[20].item(), model.opacity.data[1].item())
        self.assertFalse(model.grow())

    def test_average(self):
        for method in METHODS:
            model = Model(self.settings(method))
            first = [t.read().clone() for t in model.tables.values()]
            average = Average(model)
            for shift in (0.0, 0.1, 0.5):
                for table, value in zip(model.tables.values(), first, strict=True):
                    table.write(slice(table.size), value + shift)
                average.add()
            average.apply()
            for table, value in zip(model.tables.values(), first, strict=True):
                step = table.step or 1e-5
                torch.testing.assert_close(table.read(), value + 0.2, rtol=1e-5, atol=2 * step)

    def test_reload(self):
        for method in METHODS:
            settings = self.settings(method)
            model = Model(settings)
            for step in (600, 700, 701):
                update(model, self.data, 0, step)
            with tempfile.TemporaryDirectory() as folder:
                torch.save(model.state(), Path(folder) / "model.pt")
                config = json.dumps(dict(settings=asdict(settings)))
                (Path(folder) / "config.json").write_text(config)
                copy, _ = load_model(folder)
            torch.testing.assert_close(copy.state(), model.state())
