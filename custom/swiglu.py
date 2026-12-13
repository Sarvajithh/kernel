"""Fused SwiGLU forward and backward kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_fwd(X, G, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X + i, m, other=0).to(tl.float32)
    g = tl.load(G + i, m, other=0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-g))
    tl.store(Y + i, x * g * sigmoid, m)


@triton.jit
def _swiglu_bwd(DY, X, G, DX, DG, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    dy = tl.load(DY + i, m, other=0).to(tl.float32)
    x = tl.load(X + i, m, other=0).to(tl.float32)
    g = tl.load(G + i, m, other=0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-g))
    tl.store(DX + i, dy * g * sigmoid, m)
    tl.store(DG + i, dy * x * sigmoid * (1.0 + g * (1.0 - sigmoid)), m)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, gate):
        if value.shape != gate.shape or value.device != gate.device or value.dtype != gate.dtype:
            raise ValueError("value and gate must have matching shape, device, and dtype")
        if not value.is_cuda or not value.is_floating_point() or not value.is_contiguous() or not gate.is_contiguous():
            raise ValueError("SwiGLU expects contiguous floating-point CUDA tensors")
        y = torch.empty_like(value)
        n = value.numel()
        if n:
            _swiglu_fwd[(triton.cdiv(n, 1024),)](value, gate, y, n, BLOCK=1024)
        ctx.save_for_backward(value, gate)
        return y

    @staticmethod
    def backward(ctx, dy):
        value, gate = ctx.saved_tensors
        dx, dg = torch.empty_like(value), torch.empty_like(gate)
        n = value.numel()
        if n:
            _swiglu_bwd[(triton.cdiv(n, 1024),)](dy.contiguous(), value, gate, dx, dg, n, BLOCK=1024)
        return dx, dg


def swiglu(value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``value * silu(gate)`` with autograd support."""
    return _SwiGLU.apply(value, gate)

