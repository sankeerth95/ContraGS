"""Codebook bookkeeping. Runs on the CPU."""

import unittest

import torch

from contrags.tables import Codebook, Table


class Codebooks(unittest.TestCase):
    def test_prune_closes_gaps(self):
        book = Codebook(torch.arange(4.0).view(-1, 1), 4, 10)
        book.m.copy_(book.data)
        book.ids[:4] = torch.tensor([2, 1, 3, 2])
        book.prune(4)
        self.assertEqual(book.size, 3)
        for buffer in (book.data, book.m):
            self.assertEqual(buffer[book.ids[:4], 0].tolist(), [2.0, 1.0, 3.0, 2.0])

    def test_split_at_the_median(self):
        book = Codebook(torch.tensor([[1.0], [2.0]]), 4, 8, compact=True)
        book.ids[:] %= 2
        book.m[:2] = book.active() + 1
        book.v[:2] = book.active() + 2
        buffers = (book.data, book.m, book.v)
        before = [buffer[book.ids] for buffer in buffers]
        book.split(torch.tensor([3.0, 8, 2, 6, 1, 9, 4, 7]))
        self.assertEqual(book.ids.tolist(), [2, 3, 0, 1, 0, 3, 2, 1])
        for buffer, expected in zip(buffers, before, strict=True):
            torch.testing.assert_close(buffer[book.ids], expected)

    def test_split_respects_capacity(self):
        # Two crowded rows but one free slot. The larger row is split, even
        # though its Gaussians coincide and their number is odd.
        book = Codebook(torch.zeros(5, 7), 6, 15)
        book.ids[:] = torch.tensor([0] * 5 + [1] * 7 + [2, 3, 4])
        book.split(torch.zeros(15))
        self.assertEqual(book.counts(15).tolist(), [5, 4, 1, 1, 1, 3])
        book.split(torch.zeros(15))
        self.assertEqual(book.size, 6)

    def test_int16_storage(self):
        table = Table(torch.tensor([[0.3], [-100.0]]), 2, compact=True, step=2**-11)
        self.assertEqual(table.data.dtype, torch.int16)
        torch.testing.assert_close(table.read(), torch.tensor([[0.3], [-16.0]]), atol=3e-4, rtol=0)
