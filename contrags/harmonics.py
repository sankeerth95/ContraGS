"""View-dependent color read directly from the shared int16 codebook rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _harmonics(
    X,
    C,
    IDS,
    SH,
    RGB,
    GRAD,
    DX,
    DS,
    N,
    STEP,
    DEG: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    row = tl.load(IDS + i, valid, 0)
    x = tl.load(X + 3 * i, valid, 0.0) - tl.load(C)
    y = tl.load(X + 3 * i + 1, valid, 0.0) - tl.load(C + 1)
    z = tl.load(X + 3 * i + 2, valid, 0.0) - tl.load(C + 2)
    inv = tl.rsqrt(tl.maximum(x * x + y * y + z * z, 1.0e-16))
    x, y, z = x * inv, y * inv, z * inv
    a = 0.4886025119
    b = 1.0925484306
    c = 0.3153915653
    d = 0.5462742153
    e = -0.5900435899
    f = 2.8906114426
    g = -0.4570457995
    h = 0.3731763326
    j = 1.4453057213
    # On the unit sphere, 4zz-xx-yy=5zz-1. Project derivatives
    # onto the tangent plane below before differentiating normalization.
    xx, yy, zz = x * x, y * y, z * z
    basis = (
        0.2820947918,
        -a * y,
        a * z,
        -a * x,
        b * x * y,
        -b * y * z,
        c * (3 * zz - 1),
        -b * x * z,
        d * (xx - yy),
        e * y * (3 * xx - yy),
        f * x * y * z,
        g * y * (5 * zz - 1),
        h * z * (5 * zz - 3),
        g * x * (5 * zz - 1),
        j * z * (xx - yy),
        e * x * (xx - 3 * yy),
    )
    if BACKWARD:
        dx = (
            0.0,
            0.0,
            0.0,
            -a,
            b * y,
            0.0,
            0.0,
            -b * z,
            2 * d * x,
            6 * e * x * y,
            f * y * z,
            0.0,
            0.0,
            g * (5 * zz - 1),
            2 * j * x * z,
            3 * e * (xx - yy),
        )
        dy = (
            0.0,
            -a,
            0.0,
            0.0,
            b * x,
            -b * z,
            0.0,
            0.0,
            -2 * d * y,
            3 * e * (xx - yy),
            f * x * z,
            g * (5 * zz - 1),
            0.0,
            0.0,
            -2 * j * y * z,
            -6 * e * x * y,
        )
        dz = (
            0.0,
            0.0,
            a,
            0.0,
            0.0,
            -b * y,
            6 * c * z,
            -b * x,
            0.0,
            0.0,
            f * x * y,
            10 * g * y * z,
            h * (15 * zz - 3),
            10 * g * x * z,
            j * (xx - yy),
            0.0,
        )
        gx = tl.full((BLOCK,), 0.0, tl.float32)
        gy = tl.full((BLOCK,), 0.0, tl.float32)
        gz = tl.full((BLOCK,), 0.0, tl.float32)
    for channel in tl.static_range(3):
        ptr = 3 * i + channel
        if BACKWARD:
            grad = tl.load(GRAD + ptr, valid, 0.0)
            active = valid & (grad != 0.0)
        else:
            value = tl.full((BLOCK,), 0.5, tl.float32)
        for k in tl.static_range((DEG + 1) * (DEG + 1)):
            offset = row * 48 + k * 3 + channel
            if BACKWARD:
                tl.atomic_add(DS + offset, basis[k] * grad, active, sem="relaxed")
                if k > 0:
                    weight = grad * tl.load(SH + offset, active, 0).to(tl.float32) * STEP
                    gx += weight * dx[k]
                    gy += weight * dy[k]
                    gz += weight * dz[k]
            else:
                value += tl.load(SH + offset, valid, 0).to(tl.float32) * STEP * basis[k]
        if not BACKWARD:
            tl.store(RGB + ptr, value, valid)
    if BACKWARD:
        dot = gx * x + gy * y + gz * z
        tl.store(DX + 3 * i, inv * (gx - x * dot), valid)
        tl.store(DX + 3 * i + 1, inv * (gy - y * dot), valid)
        tl.store(DX + 3 * i + 2, inv * (gz - z * dot), valid)


class Harmonics(torch.autograd.Function):
    """RGB from the codebook row of each Gaussian. The row gradient goes to `leaf`."""

    @staticmethod
    def forward(ctx, xyz, center, ids, leaf, stored, step, degree):
        assert all(t.is_contiguous() for t in (xyz, center, ids, stored))
        assert stored.shape[1:] == (16, 3) and 0 <= degree <= 3
        out = torch.empty_like(xyz)
        _harmonics[(triton.cdiv(len(xyz), 128),)](
            xyz, center, ids, stored, out, None, None, None, len(xyz), step, degree, False, 128
        )
        ctx.save_for_backward(xyz, center, ids, stored)
        ctx.step, ctx.degree = step, degree
        return out

    @staticmethod
    def backward(ctx, grad):
        xyz, center, ids, stored = ctx.saved_tensors
        dx, ds = torch.empty_like(xyz), torch.zeros_like(stored, dtype=xyz.dtype)
        _harmonics[(triton.cdiv(len(xyz), 128),)](
            xyz,
            center,
            ids,
            stored,
            None,
            grad.contiguous(),
            dx,
            ds,
            len(xyz),
            ctx.step,
            ctx.degree,
            True,
            128,
        )
        return dx, None, None, ds, None, None, None
