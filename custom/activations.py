"""Fused CUDA activations with Triton forward and backward kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _activation_fwd(X, Y, N, KIND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X + i, m, other=0).to(tl.float32)
    if KIND == 0:  # ReLU
        y = tl.maximum(x, 0.0)
    elif KIND == 1:  # exact GELU
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
    elif KIND == 2:  # SiLU
        y = x / (1.0 + tl.exp(-x))
    else:  # tanh, stable sigmoid identity
        e = tl.exp(-2.0 * tl.abs(x))
        y = tl.where(x >= 0, (1.0 - e) / (1.0 + e), (e - 1.0) / (e + 1.0))
    tl.store(Y + i, y, m)


@triton.jit
def _activation_bwd(DY, X, DX, N, KIND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    x = tl.load(X + i, m, other=0).to(tl.float32)
    dy = tl.load(DY + i, m, other=0).to(tl.float32)
    if KIND == 0:
        grad = tl.where(x > 0, 1.0, 0.0)
    elif KIND == 1:
        cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
        grad = cdf + x * tl.exp(-0.5 * x * x) * 0.3989422804014327
    elif KIND == 2:
        sigmoid = 1.0 / (1.0 + tl.exp(-x))
        grad = sigmoid * (1.0 + x * (1.0 - sigmoid))
    else:
        e = tl.exp(-2.0 * tl.abs(x))
        t = tl.where(x >= 0, (1.0 - e) / (1.0 + e), (e - 1.0) / (e + 1.0))
        grad = 1.0 - t * t
    tl.store(DX + i, dy * grad, m)


class _Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        if not x.is_cuda or not x.is_floating_point() or not x.is_contiguous():
            raise ValueError("activation expects a contiguous floating-point CUDA tensor")
        y = torch.empty_like(x)
        n = x.numel()
        if n:
            _activation_fwd[(triton.cdiv(n, 1024),)](x, y, n, kind, BLOCK=1024)
        ctx.save_for_backward(x)
        ctx.kind = kind
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        n = x.numel()
        if n:
            _activation_bwd[(triton.cdiv(n, 1024),)](dy.contiguous(), x, dx, n, ctx.kind, BLOCK=1024)
        return dx, None


def relu(x: torch.Tensor) -> torch.Tensor:
    """Elementwise ReLU with autograd support."""
    return _Activation.apply(x, 0)


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU matching ``torch.nn.functional.gelu``'s default mode."""
    return _Activation.apply(x, 1)


def silu(x: torch.Tensor) -> torch.Tensor:
    """Elementwise SiLU/Swish with autograd support."""
    return _Activation.apply(x, 2)


def tanh(x: torch.Tensor) -> torch.Tensor:
    """Elementwise hyperbolic tangent with autograd support."""
    return _Activation.apply(x, 3)

