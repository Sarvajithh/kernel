"""Stable row-wise softmax implemented with one Triton program per row."""

import torch
import triton
import triton.language as tl


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """Simple PyTorch reference implementation."""
    return torch.softmax(x, dim=-1)


@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride,
                   n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(input_ptr + row * input_row_stride + cols, mask, other=-float("inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(output_ptr + row * output_row_stride + cols, y, mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute softmax over the last dimension of a 2-D CUDA tensor."""
    if x.ndim != 2:
        raise ValueError(f"softmax expects a 2-D tensor, got {x.ndim}-D")
    if not x.is_cuda or not x.is_floating_point():
        raise ValueError("softmax expects a floating-point CUDA tensor")
    if not x.is_contiguous():
        raise ValueError("softmax currently requires contiguous input")
    n_rows, n_cols = x.shape
    if n_rows == 0 or n_cols == 0:
        raise ValueError("softmax does not support empty dimensions")
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        y, x, x.stride(0), y.stride(0), n_rows, n_cols,
        BLOCK_SIZE=triton.next_power_of_2(n_cols), num_warps=4,
    )
    return y

