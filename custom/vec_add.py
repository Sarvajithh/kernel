"""Elementwise vector addition using Triton."""

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """Return ``x + y`` for same-shaped, same-dtype CUDA tensors."""
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    if x.device != y.device or not x.is_cuda:
        raise ValueError("x and y must be on the same CUDA device")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("x and y must be contiguous")
    if x.dtype != y.dtype or not x.is_floating_point():
        raise TypeError("x and y must have the same floating-point dtype")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")

    output = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements:
        add_kernel[(triton.cdiv(n_elements, block_size),)](
            x, y, output, n_elements, BLOCK_SIZE=block_size
        )
    return output


vector_add = add

