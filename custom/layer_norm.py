"""Inference-mode LayerNorm kernel and wrapper."""

import torch
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_fused(X, Y, W, B, stride, N, eps,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask, other=0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    centered = tl.where(mask, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / N
    rstd = tl.rsqrt(variance + eps)
    w = tl.load(W + cols, mask, other=0).to(tl.float32)
    b = tl.load(B + cols, mask, other=0).to(tl.float32)
    y = (x - mean) * rstd * w + b
    tl.store(Y + row * stride + cols, y, mask)


def layer_norm(x: torch.Tensor, weight: torch.Tensor | None = None,
               bias: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    """Normalize the last dimension of ``x`` (inference only).

    Parameters follow ``torch.nn.functional.layer_norm`` for a normalized
    shape consisting of the final dimension. The input must be contiguous.
    """
    if x.ndim < 1 or not x.is_cuda or not x.is_floating_point():
        raise ValueError("layer_norm expects a non-scalar floating-point CUDA tensor")
    if not x.is_contiguous():
        raise ValueError("layer_norm currently requires contiguous input")
    n = x.shape[-1]
    if n == 0:
        raise ValueError("layer_norm does not support an empty normalized dimension")
    if weight is None:
        weight = torch.ones((n,), device=x.device, dtype=x.dtype)
    if bias is None:
        bias = torch.zeros((n,), device=x.device, dtype=x.dtype)
    if weight.shape != (n,) or bias.shape != (n,):
        raise ValueError("weight and bias must match the final input dimension")
    if weight.device != x.device or bias.device != x.device:
        raise ValueError("input, weight, and bias must be on the same device")

    y = torch.empty_like(x)
    rows = x.numel() // n
    _layer_norm_fwd_fused[(rows,)](
        x, y, weight, bias, n, n, eps,
        BLOCK_SIZE=triton.next_power_of_2(n), num_warps=4,
    )
    return y

