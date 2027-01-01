"""GPU kernels for the Adam update and the position noise."""

import torch
import triton
import triton.language as tl

# How the learning rate varies within a row.
UNIFORM, SCALE_ROTATION, HARMONICS = range(3)


@triton.jit
def _adam(
    P,
    G,
    M,
    V,
    N,
    RATE,
    CORRECTION,
    STEP,
    INV_STEP,
    SEED,
    KIND: tl.constexpr,
    COMPACT: tl.constexpr,
    QUANTIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    p = tl.load(P + i, mask, 0).to(tl.float32) * STEP
    g = tl.load(G + i, mask, 0.0)
    m = 0.9 * tl.load(M + i, mask, 0.0).to(tl.float32) + 0.1 * g
    if COMPACT:  # The high half of an FP32 value is its BF16 form.
        v = (tl.load(V + i, mask, 0).to(tl.int32) << 16).to(tl.float32, bitcast=True)
    else:
        v = tl.load(V + i, mask, 0.0)
    v = 0.999 * v + 0.001 * g * g
    if KIND == 1:  # Three log scales, then a quaternion.
        rate = tl.where(i % 7 < 3, 0.005, 0.001)
    elif KIND == 2:  # The constant color, then the higher bands.
        rate = tl.where(i % 48 < 3, 0.0025, 0.000125)
    else:
        rate = RATE
    p -= rate * CORRECTION * m / (tl.sqrt(v) + 1.0e-15)
    tl.store(M + i, m, mask)
    if COMPACT:
        # Plain rounding would undo the 0.1% decay. Random carries keep its mean.
        carry = tl.randint(SEED + 8, i.to(tl.uint32)).to(tl.int32) & 0xFFFF
        tl.store(V + i, ((v.to(tl.int32, bitcast=True) + carry) >> 16).to(tl.int16), mask)
    else:
        tl.store(V + i, v, mask)
    if QUANTIZE:
        q = tl.floor(p * INV_STEP + tl.rand(SEED, i.to(tl.uint32)))
        tl.store(P + i, tl.minimum(tl.maximum(q, -32768.0), 32767.0).to(tl.int16), mask)
    else:
        tl.store(P + i, p, mask)


def adam(table, grad, kind, rate, correction, seed):
    """Update the live rows of a table in place."""
    values = table.active()
    assert grad.shape == values.shape and grad.is_contiguous()
    compact = table.v.dtype == torch.bfloat16
    _adam[(triton.cdiv(values.numel(), 512),)](
        values,
        grad,
        table.m,
        table.v.view(torch.int16) if compact else table.v,
        values.numel(),
        rate,
        correction,
        table.step or 1.0,
        1 / (table.step or 1.0),
        seed,
        kind,
        compact,
        bool(table.step),
        512,
    )


@triton.jit
def _rotate(w, x, y, z, a, b, c):
    u = 2 * (y * c - z * b)
    v = 2 * (z * a - x * c)
    t = 2 * (x * b - y * a)
    return a + w * u + y * t - z * v, b + w * v + z * u - x * t, c + w * t + x * v - y * u


@triton.jit
def _diffuse(X, LOGITS, SR, N, AMOUNT, SEED, POWER: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    base = SR + i * 7
    w = tl.load(base + 3, mask, 1.0)
    x = tl.load(base + 4, mask, 0.0)
    y = tl.load(base + 5, mask, 0.0)
    z = tl.load(base + 6, mask, 0.0)
    inv = tl.rsqrt(tl.maximum(w * w + x * x + y * y + z * z, 1.0e-16))
    w, x, y, z = w * inv, x * inv, y * inv, z * inv
    a, b, c, _ = tl.randn4x(SEED, i.to(tl.uint32))
    a, b, c = _rotate(w, -x, -y, -z, a, b, c)
    a *= AMOUNT * tl.exp(POWER * tl.load(base, mask, 0.0))
    b *= AMOUNT * tl.exp(POWER * tl.load(base + 1, mask, 0.0))
    c *= AMOUNT * tl.exp(POWER * tl.load(base + 2, mask, 0.0))
    a, b, c = _rotate(w, x, y, z, a, b, c)
    alpha = tl.sigmoid(tl.load(LOGITS + i, mask, 0.0))
    gate = tl.sigmoid(100 * (0.005 - alpha))
    out = X + 3 * i
    tl.store(out, tl.load(out, mask, 0.0) + gate * a, mask)
    tl.store(out + 1, tl.load(out + 1, mask, 0.0) + gate * b, mask)
    tl.store(out + 2, tl.load(out + 2, mask, 0.0) + gate * c, mask)


def diffuse(xyz, logits, sr, amount, power, seed):
    """Add noise with standard deviation amount * scale**power to nearly transparent Gaussians.

    The noise follows each Gaussian's axes. Power 2 is the covariance-shaped
    noise of 3DGS-MCMC. Power 1 is proportional to the size of the Gaussian.
    """
    assert all(t.is_contiguous() for t in (xyz, logits, sr))
    _diffuse[(triton.cdiv(len(xyz), 256),)](xyz, logits, sr, len(xyz), amount, seed, power, 256)
