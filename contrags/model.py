"""Gaussian parameters and their update, for ContraGS, ContraGS+ and the 3DGS-MCMC baseline."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from gsplat.relocation import compute_relocation
from scipy.spatial import cKDTree

from .kernels import HARMONICS, SCALE_ROTATION, UNIFORM, adam, diffuse
from .tables import Codebook, Table

SH_C0 = 0.28209479177387814
DEAD = 0.005  # Gaussians with a lower opacity are moved.
GROWTH_END = 25_000
FAR_REACH = 50  # Farthest starting point, in half-widths of the starting box.

# Int16 steps. They cover +-16 for opacity, scale and rotation, +-4 for
# brightness and +-8 for color.
OPACITY_STEP = SR_STEP = 2**-11
LUMA_STEP = 2**-13
SH_STEP = 2**-12


@dataclass(frozen=True)
class Settings:
    method: str = "contrags+"
    steps: int = 30_000
    start: int = 100_000
    cap: int = 2_000_000
    sh_rows: int = 0
    sr_rows: int = 0  # 0 gives every Gaussian its own scale and rotation.
    noise_sigma: float = 0.0
    far: float = 0.0
    average: int = 0
    opacity_reg: float = 0.01
    seed: int = 42


def decay(iteration):
    """Schedule of the position learning rate and noise, from 1 to 0.01."""
    return 0.01 ** (iteration / 30_000)


def growth_due(iteration):
    return 500 < iteration < GROWTH_END and iteration % 100 == 0


def initial_cloud(count, extent, seed, far=0.0):
    """Random points in a box, with log scales from the distance to three neighbors.

    A `far` fraction starts outside the box, uniform in inverse distance.
    """
    rng = np.random.RandomState(seed)
    bound = 3 * extent
    xyz = rng.uniform(-bound, bound, (count, 3)).astype(np.float32)
    outside = int(far * count)
    if outside:
        direction = rng.normal(size=(outside, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        xyz[-outside:] = direction * bound / rng.uniform(1 / FAR_REACH, 1, (outside, 1))
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    mean_square = np.square(distances[:, 1:]).mean(axis=1)
    scale = np.sqrt(mean_square.clip(min=1e-7)) * 0.1
    return torch.from_numpy(xyz), torch.from_numpy(np.log(scale).astype(np.float32))


class Model:
    """Position, opacity, scale and rotation (sr), and color (sh) of every Gaussian.

    ContraGS shares color rows and scale and rotation rows through two codebooks.
    ContraGS+ shares color only. Both add one brightness value (luma) per
    Gaussian and store everything but positions in 16 bits.
    """

    def __init__(self, settings, extent=1.0, device="cuda"):
        self.settings, self.extent = settings, extent
        self.compressed = settings.method != "mcmc"
        self.adam_steps = 0
        start, cap = settings.start, settings.cap
        xyz, log_scale = initial_cloud(start, extent, settings.seed, settings.far)
        xyz = xyz.to(device)
        sr = xyz.new_zeros(start, 7)
        sr[:, :3] = log_scale.to(device)[:, None]
        sr[:, 3] = 1.0
        sh = xyz.new_zeros(start, 16, 3)
        sh[:, 0] = (127 / 255 - 0.5) / SH_C0
        logits = xyz.new_zeros(start)
        if self.compressed:
            self.xyz = Table(xyz, cap, compact=True)
            self.opacity = Table(logits, cap, compact=True, step=OPACITY_STEP)
            if settings.sr_rows:
                self.sr = Codebook(sr, settings.sr_rows, cap, compact=True, step=SR_STEP)
            else:
                self.sr = Table(sr, cap, compact=True, step=SR_STEP)
            self.sh = Codebook(sh, settings.sh_rows, cap, compact=True, step=SH_STEP)
            self.luma = Table(xyz.new_zeros(start, 1), cap, compact=True, step=LUMA_STEP)
        else:
            self.xyz = Table(xyz, cap)
            self.opacity = Table(logits, cap)
            self.sr = Table(sr, cap)
            self.sh = Table(sh, cap)
        self.binoms = xyz.new_tensor([[math.comb(i, j) for j in range(51)] for i in range(51)])

    @property
    def tables(self):
        names = ("xyz", "opacity", "sr", "sh", "luma")
        return {name: getattr(self, name) for name in names if hasattr(self, name)}

    @property
    def codebooks(self):
        return {name: t for name, t in self.tables.items() if isinstance(t, Codebook)}

    def leaves(self):
        """Tensors that collect the gradient of each table."""
        return {name: table.leaf() for name, table in self.tables.items()}

    @torch.no_grad()
    def step(self, leaves, iteration):
        """Finish one iteration after the backward pass."""
        # As in 3DGS-MCMC, the last iteration does not update the model and
        # Adam skips an iteration that adds or moves Gaussians.
        if iteration == self.settings.steps:
            return
        if not (growth_due(iteration) and self.grow()):
            self.optimize(leaves, iteration)
        self.add_noise(iteration)
        if growth_due(iteration):
            for book in self.codebooks.values():
                book.split(self.xyz.active()[:, iteration // 100 % 3])

    def optimize(self, leaves, iteration):
        self.adam_steps += 1
        t = self.adam_steps
        correction = math.sqrt(1 - 0.999**t) / (1 - 0.9**t)
        rates = dict(xyz=0.00016 * self.extent * decay(iteration), opacity=0.05, luma=0.0015)
        kinds = dict(sr=SCALE_ROTATION, sh=HARMONICS)
        for i, (name, table) in enumerate(self.tables.items()):
            kind, rate = kinds.get(name, UNIFORM), rates.get(name, 0.0)
            adam(table, leaves[name].grad, kind, rate, correction, 16 * t + i)

    def add_noise(self, iteration):
        if self.settings.noise_sigma:
            amount, power = self.settings.noise_sigma * decay(iteration), 1
        else:
            amount, power = 5e5 * 0.00016 * self.extent * decay(iteration), 2
        seed = self.settings.seed + iteration
        sr = (
            self.sr.read(self.sr.ids[: self.xyz.size]) if "sr" in self.codebooks else self.sr.read()
        )
        diffuse(self.xyz.active(), self.opacity.read(), sr, amount, power, seed)

    def grow(self):
        """Move dead Gaussians onto live ones, then add 5% more. Returns whether any changed."""
        n = self.xyz.size
        end = min(self.settings.cap, int(n * 1.05))
        alpha = self.opacity.read().sigmoid()
        dead = (alpha <= DEAD).nonzero().flatten()
        moved = 0 < len(dead) < n
        if moved:
            self.clone(dead, alpha, n, (alpha > DEAD).nonzero().flatten())
        if end > n:
            new = torch.arange(n, end, device=alpha.device)
            self.clone(new, self.opacity.read().sigmoid(), end)
        return moved or end > n

    def clone(self, slots, alpha, end, candidates=None):
        """Fill slots with copies of Gaussians drawn in proportion to their opacity."""
        weights = alpha if candidates is None else alpha[candidates]
        weights = weights / (weights.sum() + torch.finfo(weights.dtype).eps)
        source = torch.multinomial(weights, len(slots), replacement=True)
        if candidates is not None:
            source = candidates[source]

        # Every Gaussian has its own row of a codebook until the codebook is full.
        shared = {name for name, book in self.codebooks.items() if end > len(book.data)}

        # Correct opacity and scale so that the copies together look like the original.
        parents, copies = torch.unique(source, return_counts=True)
        rows = self.sr.ids[parents] if "sr" in shared else parents
        sr = self.sr.read(rows)
        opacity, scale = compute_relocation(
            alpha[parents], sr[:, :3].exp(), copies + 1, self.binoms
        )
        self.opacity.write(parents, torch.logit(opacity.clamp(DEAD, 1 - 1e-7)))
        if "sr" in shared:
            # A shared row moves by the mean correction of its Gaussians.
            change = scale.log() - sr[:, :3]
            sr = self.sr.read()
            total = sr.new_zeros(len(sr), 3).index_add_(0, rows, change)
            sr[:, :3] += total / self.sr.counts(self.xyz.size)[:, None]
            self.sr.write(slice(self.sr.size), sr)
        else:
            sr[:, :3] = scale.log()
            self.sr.write(parents, sr)

        for name, table in self.tables.items():
            if name in shared:
                table.ids[slots] = table.ids[source]
                table.prune(end)
            else:
                table.data[slots] = table.data[source]
                table.reset(parents)
                table.size = end

    def state(self):
        result = {name: table.active() for name, table in self.tables.items()}
        for name, book in self.codebooks.items():
            result[f"{name}_ids"] = book.ids[: self.xyz.size]
        return result

    def load_state(self, state):
        for name, table in self.tables.items():
            table.size = len(state[name])
            table.active().copy_(state[name])
        for name, book in self.codebooks.items():
            book.ids[: self.xyz.size].copy_(state[f"{name}_ids"])

    def bytes(self):
        return sum(t.nbytes for t in self.state().values())
