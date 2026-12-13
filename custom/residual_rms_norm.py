"""Fused residual addition and RMSNorm with autograd support."""

import torch
import triton
import triton.language as tl

from custom.rms_norm import _rms_norm_backward


@triton.jit
def _residual_rms_fwd(X, R, W, SUM, Y, RSTD, N, EPS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, m, other=0).to(tl.float32)
    residual = tl.load(R + row * N + c, m, other=0).to(tl.float32)
    total = (x + residual).to(X.dtype.element_ty).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(total * total, 0) / N + EPS)
    w = tl.load(W + c, m, other=0).to(tl.float32)
    tl.store(SUM + row * N + c, total, m)
    tl.store(Y + row * N + c, total * rstd * w, m)
    tl.store(RSTD + row, rstd)


class _ResidualRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        if x.ndim < 1:
            raise ValueError("residual_rms_norm expects at least one dimension")
        if x.shape != residual.shape or x.device != residual.device or x.dtype != residual.dtype:
            raise ValueError("x and residual must have matching shape, device, and dtype")
        if (any(size == 0 for size in x.shape) or not x.is_cuda or not x.is_floating_point()
                or not x.is_contiguous() or not residual.is_contiguous()):
            raise ValueError("residual_rms_norm expects contiguous floating-point CUDA tensors")
        if (weight.device != x.device or weight.dtype != x.dtype or weight.shape != (x.shape[-1],)
                or not weight.is_contiguous()):
            raise ValueError("weight must match the final input dimension, device, and dtype")
        n = x.shape[-1]
        if n == 0 or n > 32768:
            raise ValueError("normalized dimension must be between 1 and 32768")
        rows = x.numel() // n
        total, y = torch.empty_like(x), torch.empty_like(x)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _residual_rms_fwd[(rows,)](x, residual, weight, total, y, rstd, n, eps,
                                   BLOCK=triton.next_power_of_2(n), num_warps=4)
        ctx.save_for_backward(total, weight, rstd)
        ctx.eps = eps
        return total, y

    @staticmethod
    def backward(ctx, dsum, dy):
        total, weight, rstd = ctx.saved_tensors
        if dy is None:
            dtotal_norm = torch.zeros_like(total)
            dw = torch.zeros_like(weight)
        else:
            dtotal_norm, dw = _rms_norm_backward(total, weight, rstd, dy)
        if dsum is not None:
            dtotal_norm = dtotal_norm + dsum.contiguous()
        dtotal = dtotal_norm
        return dtotal, dtotal, dw, None


def residual_rms_norm(x: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, eps: float = 1e-5):
    """Return ``(x + residual, rms_norm(x + residual, weight))`` with autograd."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    return _ResidualRMSNorm.apply(x, residual, weight, eps)

