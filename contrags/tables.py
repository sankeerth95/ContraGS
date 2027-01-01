"""Fixed-size parameter storage and codebooks."""

import math

import torch


class Table:
    """One parameter per row, with its Adam moments. Only the first `size` rows are live.

    With a step, values are stored as int16 multiples of it and the optimizer
    rounds them at random, so updates smaller than one step still add up.
    Compact tables keep both moments in BF16.
    """

    def __init__(self, initial, capacity, *, compact=False, step=None):
        self.size = len(initial)
        self.step = step
        shape = (capacity, *initial.shape[1:])
        moments = torch.bfloat16 if compact else torch.float32
        self.data = initial.new_empty(shape, dtype=torch.int16 if step else torch.float32)
        self.m = initial.new_zeros(shape, dtype=moments)
        self.v = initial.new_zeros(shape, dtype=moments)
        self.write(slice(self.size), initial)

    def active(self):
        """Stored values of the live rows."""
        return self.data[: self.size]

    def read(self, ids=slice(None)):
        """FP32 values. This is a view of the storage when no step is set."""
        rows = self.active()[ids]
        return rows * self.step if self.step else rows

    def write(self, ids, values):
        if self.step:
            values = (values / self.step).round().clamp(-32768, 32767).short()
        self.data[ids] = values

    def leaf(self):
        """A tensor that collects gradients. For int16 rows it carries no values."""
        if not self.step:
            return self.read().requires_grad_()
        blank = torch.zeros((), device=self.data.device)
        return blank.expand(self.active().shape).requires_grad_()

    def reset(self, ids):
        self.m[ids] = 0
        self.v[ids] = 0


class Codebook(Table):
    """A table whose rows are shared. `ids` maps every Gaussian to its row."""

    def __init__(self, initial, capacity, gaussians, **storage):
        super().__init__(initial, capacity, **storage)
        self.ids = torch.arange(gaussians, dtype=torch.int32, device=initial.device)

    def counts(self, n):
        """Number of Gaussians that use each row."""
        ids = self.ids[:n]
        return ids.new_zeros(self.size).scatter_add_(0, ids.long(), torch.ones_like(ids))

    def prune(self, n):
        """Drop unused rows and close the gaps."""
        live = self.counts(n) > 0
        keep = live.nonzero().flatten()
        if len(keep) == self.size:
            return
        remap = live.cumsum(0, dtype=torch.int32) - 1
        self.ids[:n] = remap[self.ids[:n]]
        for buffer in (self.data, self.m, self.v):
            buffer[: len(keep)] = buffer[keep]
        self.size = len(keep)

    def split(self, position):
        """Split crowded rows at the median position of their Gaussians along one axis.

        Both halves start with the same values, so the rendered image does not change.
        """
        n, slots = len(position), len(self.data) - self.size
        if not slots or self.size == n:
            return
        counts = self.counts(n)
        # Keep some rows free for later growth.
        crowded = max(4, math.ceil(2 * n / len(self.data)))
        rows = (counts >= crowded).nonzero().flatten()
        if len(rows) > slots:
            rows = rows[counts[rows].topk(slots).indices]
        if not len(rows):
            return

        ids = self.ids[:n]
        new = slice(self.size, self.size + len(rows))
        child = ids.new_full((self.size,), -1)
        child[rows] = torch.arange(new.start, new.stop, device=ids.device, dtype=ids.dtype)
        # Sort the affected Gaussians by row, then by position within each row.
        points = (child[ids] >= 0).nonzero().flatten()
        points = points[position[points].argsort()]
        labels, order = ids[points].sort(stable=True)
        widths = torch.where(child >= 0, counts, 0)
        middle = widths.cumsum(0) - widths // 2
        upper = torch.arange(len(points), device=ids.device) >= middle[labels]

        for buffer in (self.data, self.m, self.v):
            buffer[new] = buffer[rows]
        self.size = new.stop
        ids[points[order[upper]]] = child[labels[upper]]
