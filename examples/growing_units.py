"""Grow a model with shared parameters on a problem that has nothing to do with 3D.

The target is a mostly empty picture with 32 color channels. A few small objects at
unknown places are made of five materials, and each material has its own spectrum.
The model is a sum of units. Each unit has a private position, size and strength
(5 numbers) and a spectrum (32 numbers) that it can share through a codebook.

A unit gets no gradient towards an object that it does not touch. If all units start
at once, those that land in empty space are lost. Here the model starts small and

  1. grows by copying units where the error is large. The copies share the strength of
     the original, and a small random nudge lets them move apart,
  2. splits crowded codebook rows by position, which does not change the picture.

ContraGS makes the same moves on Gaussians, with other settings and two differences. It
copies Gaussians in proportion to their opacity, not the error, and it also moves nearly
invisible Gaussians at random. That did not help here, so it is left out.

All methods get the same memory, so sharing pays for more units.

    python -m examples.growing_units     # Fit one picture in four ways, on a CPU.
"""

import argparse
import math
from dataclasses import dataclass

import torch

from contrags.tables import Codebook, Table

SIZE, CHANNELS = 48, 32
START = 32  # Units at the beginning when the model grows.
DEAD = 0.005  # Strength below which a unit is reused.
EVERY = 50  # Steps between growth events.


@dataclass(frozen=True)
class Method:
    shared: bool = False  # Share spectra through a codebook.
    grow: bool = False  # Start small and copy units where the error is large.
    spread: float = 1.0  # Share of the width where units start. Below 1 they start in a corner.
    split: bool = True  # Split codebook rows by position.
    rate: float = 2.0  # Multiplies all learning rates.


# The rates were tuned on other pictures.
METHODS = {
    "separate, all at once": Method(rate=4.0),
    "separate, growing": Method(grow=True),
    "shared, all at once": Method(shared=True, rate=4.0),
    "shared, growing": Method(shared=True, grow=True),
}


def make_target(seed, objects=5, materials=5):
    g = torch.Generator().manual_seed(seed)
    # The materials follow smooth random fields. The largest field wins.
    f = torch.fft.fftfreq(SIZE)
    keep = torch.exp(-44.4 * (f[:, None] ** 2 + f[None] ** 2))
    noise = torch.randn(materials, SIZE, SIZE, generator=g)
    material = torch.fft.ifft2(torch.fft.fft2(noise) * keep).real.argmax(0)
    channel = torch.linspace(0, 1, CHANNELS)
    middle, height = torch.rand(2, materials, 3, 1, generator=g)
    spectra = 0.1 + (height * torch.exp(-0.5 * ((channel - middle) / 0.12) ** 2)).sum(1)
    # Only round objects that do not touch each other are visible.
    grid = torch.arange(SIZE) + 0.5
    pixels = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1)
    visible = torch.zeros(SIZE, SIZE, dtype=torch.bool)
    centers = []
    while len(centers) < objects:
        center = 6 + torch.rand(2, generator=g) * (SIZE - 12)
        if all((center - other).norm() > 11 for other in centers):
            centers.append(center)
            visible |= (pixels - center).norm(dim=-1) < 4.5
    return spectra[material] * visible[..., None]


def units_for(numbers, shared):
    """How many units fit in a memory of so many numbers."""
    units = numbers // (6 if shared else 5 + CHANNELS)
    while shared and 6 * units + CHANNELS * codebook_rows(units) > numbers:
        units -= 1
    return units


def codebook_rows(units):
    return max(8, round(0.12 * units))


class Units:
    def __init__(self, method, cap, seed):
        self.method, self.cap = method, cap
        self.rng = g = torch.Generator().manual_seed(seed)
        n = min(cap, START) if method.grow else cap
        size = max(1.0, 0.4 * SIZE / math.sqrt(n))
        self.xy = Table(torch.rand(n, 2, generator=g) * SIZE * method.spread, cap)
        self.strength = Table(torch.zeros(n, 1), cap)  # Before the sigmoid.
        self.size = Table(torch.full((n, 2), math.log(size)), cap)
        spectra = 0.4 + 0.02 * torch.randn(n, CHANNELS, generator=g)
        if method.shared:
            rows = codebook_rows(cap)
            self.spectra = Codebook(spectra[:rows], rows, cap)
            if n > rows:
                self.spectra.ids[:n] = torch.randint(rows, (n,), generator=g).int()
                self.spectra.prune(n)
        else:
            self.spectra = Table(spectra, cap)
        self.tables = self.xy, self.strength, self.size, self.spectra
        self.updates = 0
        # Reach the final size well before the end. That takes 22 events or fewer.
        self.growth = max(1.1, (cap / n) ** (1 / 22))
        self.nudge = 0.5  # Shift of new copies, in unit sizes.

    def footprints(self, leaves):
        """How much each unit adds to each pixel."""
        xy, strength, size, _ = leaves
        offset = torch.arange(SIZE) + 0.5 - xy[:, :, None]
        x, y = torch.exp(-0.5 * (offset * torch.exp(-size[:, :, None])) ** 2).unbind(1)
        return (strength.sigmoid()[:, :, None] * y[:, :, None] * x[:, None]).flatten(1)

    def draw(self, leaves):
        spectra = leaves[3]
        if self.method.shared:
            spectra = spectra[self.spectra.ids[: self.xy.size].long()]
        return (self.footprints(leaves).T @ spectra).view(SIZE, SIZE, CHANNELS)

    def picture(self):
        return self.draw([table.read() for table in self.tables])

    def numbers(self):
        """How many numbers the model stores, counting a codebook index as one."""
        n = self.xy.size
        return 5 * n + self.spectra.size * CHANNELS + (n if self.method.shared else 0)

    def adam(self, leaves, slow):
        self.updates += 1
        t = self.updates
        correction = math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        for table, leaf, rate in zip(self.tables, leaves, (0.15, 0.05, 0.02, 0.01), strict=True):
            m, v = table.m[: table.size], table.v[: table.size]
            m.mul_(0.9).add_(0.1 * leaf.grad)
            v.mul_(0.999).add_(0.001 * leaf.grad**2)
            rate *= self.method.rate * slow * correction
            table.active().sub_(rate * m / (v.sqrt() + 1e-12))

    def grow(self, target, axis):
        """Reuse dead units and add new ones, as copies of units drawn by the error they touch."""
        n, end = self.xy.size, min(self.cap, math.ceil(self.xy.size * self.growth))
        strength = self.strength.active()[:, 0].sigmoid()
        strength = torch.where(strength <= DEAD, 0, strength)
        slots = torch.cat([(strength == 0).nonzero().flatten(), torch.arange(n, end)])
        if not len(slots) or not strength.any():
            return
        leaves = [table.read() for table in self.tables]
        error = (self.draw(leaves) - target).square().sum(-1).flatten()
        # The small second term decides if no unit touches any error.
        chance = self.footprints(leaves) @ error * (strength > 0) + 1e-9 * strength
        source = torch.multinomial(chance, len(slots), replacement=True, generator=self.rng)
        parents, copies = source.unique(return_counts=True)
        divided = torch.logit(strength[parents] / (copies + 1), 1e-6)
        self.strength.active()[parents, 0] = divided
        for table in self.tables:
            if isinstance(table, Codebook):
                table.ids[slots] = table.ids[source]
                table.prune(end)
            else:
                table.data[slots] = table.data[source]
                table.reset(parents)
                table.reset(slots)
                table.size = end
        nudge = self.nudge * self.size.data[slots].exp()
        self.xy.data[slots] += nudge * torch.randn(len(slots), 2, generator=self.rng)
        if self.method.shared and self.method.split:
            self.spectra.split(self.xy.active()[:, axis])


def psnr(picture, target):
    return -10 * math.log10((picture - target).square().mean().item())


def fit(method, cap, target, seed=0, steps=2000, watch=None):
    model = Units(method, cap, seed)
    for step in range(1, steps + 1):
        leaves = [table.read().clone().requires_grad_() for table in model.tables]
        error = (model.draw(leaves) - target).square().mean()
        # A small penalty lets units that are not needed fade out.
        (error + 2e-5 * leaves[1].sigmoid().mean()).backward()
        slow = 0.5 * (1 + math.cos(math.pi * step / steps))
        with torch.no_grad():
            model.adam(leaves, slow)
            if method.grow and step % EVERY == 0 and step < 0.75 * steps:
                model.grow(target, axis=step // EVERY % 2)
            if watch:
                watch(step, model)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare four ways to fit one picture.")
    parser.add_argument("--numbers", type=int, default=4736, help="Memory of each model")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    goal = make_target(args.seed)
    print("method                   units  numbers stored  PSNR")
    for label, choice in METHODS.items():
        result = fit(choice, units_for(args.numbers, choice.shared), goal, args.seed)
        score = psnr(result.picture(), goal)
        print(f"{label:24} {result.xy.size:5}  {result.numbers():14}  {score:.1f} dB")
