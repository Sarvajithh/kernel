"""Fused RMSNorm with a two-pass Triton backward reduction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_fwd(X, W, Y, RSTD, N, EPS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, m, other=0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
    w = tl.load(W + c, m, other=0).to(tl.float32)
    tl.store(Y + row * N + c, x * rstd * w, m)
    tl.store(RSTD + row, rstd)


@triton.jit
def _rms_bwd_rows(X, W, DY, RSTD, DX, PART, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, m, other=0).to(tl.float32)
    dy = tl.load(DY + row * N + c, m, other=0).to(tl.float32)
    w = tl.load(W + c, m, other=0).to(tl.float32)
    rstd = tl.load(RSTD + row)
    xhat = x * rstd
    dyw = dy * w
    dx = (dyw - xhat * (tl.sum(dyw * xhat, 0) / N)) * rstd
    tl.store(DX + row * N + c, dx, m)
    tl.store(PART + row * N + c, dy * xhat, m)


@triton.jit
def _reduce_rows(PART, DW, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    c = pid * BN + tl.arange(0, BN)
    rr = tl.arange(0, BM)
    total = tl.zeros((BN,), tl.float32)
    for start in range(tl.cdiv(M, BM)):
        rows = start * BM + rr
        vals = tl.load(PART + rows[:, None] * N + c[None, :],
                       (rows[:, None] < M) & (c[None, :] < N), other=0).to(tl.float32)
        total += tl.sum(vals, 0)
    tl.store(DW + c, total, c < N)


def _rms_norm_backward(x, weight, rstd, dy):
    n = x.shape[-1]
    rows = x.numel() // n
    dx = torch.empty_like(x)
    partial = torch.empty((rows, n), device=x.device, dtype=torch.float32)
    dw = torch.empty_like(weight)
    _rms_bwd_rows[(rows,)](x, weight, dy.contiguous(), rstd, dx, partial, n,
                           BLOCK=triton.next_power_of_2(n), num_warps=4)
    _reduce_rows[(triton.cdiv(n, 128),)](partial, dw, rows, n, BM=32, BN=128, num_warps=4)
    return dx, dw


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        if (x.ndim < 1 or any(size == 0 for size in x.shape) or not x.is_cuda
                or not x.is_floating_point() or not x.is_contiguous()):
            raise ValueError("RMSNorm expects a contiguous floating-point CUDA tensor")
        n = x.shape[-1]
        if (n == 0 or n > 32768 or weight.shape != (n,) or weight.device != x.device
                or weight.dtype != x.dtype or not weight.is_contiguous()):
            raise ValueError("weight must match the input's final dimension, device, and dtype")
        rows = x.numel() // n
        y = torch.empty_like(x)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _rms_fwd[(rows,)](x, weight, y, rstd, n, eps,
                          BLOCK=triton.next_power_of_2(n), num_warps=4)
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _rms_norm_backward(x, weight, rstd, dy)
        return dx, dw, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Normalize the last dimension by its root mean square; supports autograd."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    return _RMSNorm.apply(x, weight, eps)

