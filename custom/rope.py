"""Rotate-half rotary positional embedding with autograd support."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_fwd(X, C, S, Y, N, HALF, ANGLE_ROWS, SEQ, BROADCAST: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    row, d = i // (2 * HALF), i % HALF
    angle_row = row % SEQ if BROADCAST else row
    c = tl.load(C + angle_row * HALF + d, m, other=0).to(tl.float32)
    s = tl.load(S + angle_row * HALF + d, m, other=0).to(tl.float32)
    first = tl.load(X + row * 2 * HALF + d, m, other=0).to(tl.float32)
    second = tl.load(X + row * 2 * HALF + HALF + d, m, other=0).to(tl.float32)
    y = tl.where(i % (2 * HALF) < HALF, first * c - second * s, second * c + first * s)
    tl.store(Y + i, y, m)


@triton.jit
def _rope_bwd(DY, C, S, DX, N, HALF, SEQ, BROADCAST: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    row, d = i // (2 * HALF), i % HALF
    angle_row = row % SEQ if BROADCAST else row
    c = tl.load(C + angle_row * HALF + d, m, other=0).to(tl.float32)
    s = tl.load(S + angle_row * HALF + d, m, other=0).to(tl.float32)
    dfirst = tl.load(DY + row * 2 * HALF + d, m, other=0).to(tl.float32)
    dsecond = tl.load(DY + row * 2 * HALF + HALF + d, m, other=0).to(tl.float32)
    dx = tl.where(i % (2 * HALF) < HALF, dfirst * c + dsecond * s, -dfirst * s + dsecond * c)
    tl.store(DX + i, dx, m)


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        if x.ndim < 2 or not x.is_cuda or not x.is_floating_point() or not x.is_contiguous():
            raise ValueError("rope expects a contiguous floating-point CUDA tensor with a feature dimension")
        d = x.shape[-1]
        if d == 0 or d % 2:
            raise ValueError("the final RoPE dimension must be positive and even")
        half = d // 2
        per_row_shape = (*x.shape[:-1], half)
        seq_shape = (x.shape[-2], half)
        if cos.shape != sin.shape or tuple(cos.shape) not in (per_row_shape, seq_shape):
            raise ValueError("cos/sin must match each input row or have shape (sequence, head_dim/2)")
        if cos.device != x.device or sin.device != x.device or not cos.is_floating_point() or not sin.is_floating_point():
            raise ValueError("x, cos, and sin must be floating-point tensors on the same device")
        if not cos.is_contiguous() or not sin.is_contiguous():
            raise ValueError("cos and sin must be contiguous")
        broadcast = tuple(cos.shape) == seq_shape and len(x.shape) > 2 and tuple(cos.shape) != per_row_shape
        seq = x.shape[-2] if broadcast else x.numel() // d
        y = torch.empty_like(x)
        n = x.numel()
        if n:
            _rope_fwd[(triton.cdiv(n, 512),)](x, cos, sin, y, n, half,
                                                cos.numel() // half, seq, broadcast, BLOCK=512)
        ctx.save_for_backward(cos, sin)
        ctx.shape, ctx.broadcast, ctx.seq = x.shape, broadcast, seq
        return y

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        dx = torch.empty(ctx.shape, device=dy.device, dtype=dy.dtype)
        n, half = dy.numel(), ctx.shape[-1] // 2
        if n:
            _rope_bwd[(triton.cdiv(n, 512),)](dy.contiguous(), cos, sin, dx, n, half,
                                                ctx.seq, ctx.broadcast, BLOCK=512)
        return dx, None, None


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotate-half RoPE using per-row or sequence-by-half-dimension tables."""
    return _RoPE.apply(x, cos, sin)

