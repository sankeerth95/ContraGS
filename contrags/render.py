"""Differentiable rendering of a model."""

import gsplat
import torch
from gsplat.cuda._wrapper import spherical_harmonics

from .harmonics import Harmonics


class Decode(torch.autograd.Function):
    """FP32 values of an int16 table. The gradient goes to its leaf."""

    @staticmethod
    def forward(ctx, leaf, stored, step):
        return stored * step

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


class DecodeScaleRotation(torch.autograd.Function):
    """Scales and quaternions of an int16 table, without an FP32 copy of its rows.

    With ids, Gaussians share rows and the gradient of a row is the sum over its Gaussians.
    """

    @staticmethod
    def forward(ctx, leaf, stored, step, ids):
        ctx.ids, ctx.rows = ids, len(stored)
        if ids is not None:
            stored = stored[ids]
        scales = (stored[:, :3] * step).exp_()
        ctx.save_for_backward(scales)
        return scales, stored[:, 3:] * step

    @staticmethod
    def backward(ctx, scale_grad, quat_grad):
        (scales,) = ctx.saved_tensors
        out = scales.new_empty(len(scales), 7)
        torch.mul(scale_grad, scales, out=out[:, :3])
        out[:, 3:] = quat_grad
        if ctx.ids is not None:
            out = out.new_zeros(ctx.rows, 7).index_add_(0, ctx.ids, out)
        return out, None, None, None


def render(model, leaves, data, i, degree):
    """Render view i. Returns the image as 1 x 3 x H x W, the opacities and the scales."""
    xyz, center = leaves["xyz"], data.centers[i]
    if model.compressed:

        def decode(name):
            table = getattr(model, name)
            return Decode.apply(leaves[name], table.active(), table.step)

        logits, luma = decode("opacity"), decode("luma")
        sr, sh = model.sr, model.sh
        ids = sr.ids[: len(xyz)] if "sr" in model.codebooks else None
        scales, quats = DecodeScaleRotation.apply(leaves["sr"], sr.active(), sr.step, ids)
        ids = sh.ids[: len(xyz)]
        color = Harmonics.apply(xyz, center, ids, leaves["sh"], sh.active(), sh.step, degree)
        color = color + luma
    else:
        logits, sr = leaves["opacity"], leaves["sr"]
        scales, quats = sr[:, :3].exp(), sr[:, 3:].contiguous()
        color = spherical_harmonics(degree, xyz - center, leaves["sh"]) + 0.5
    alpha = logits.sigmoid()
    height, width = data.images.shape[1:3]
    image, _, _ = gsplat.rasterization(
        xyz,
        quats,
        scales,
        alpha,
        color.clamp_min(0),
        data.matrices[i][None],
        data.intrinsics[i][None],
        width,
        height,
        packed=False,
        near_plane=0.01,
    )
    return image.permute(0, 3, 1, 2).contiguous(), alpha, scales
