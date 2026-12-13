"""Tiled Triton matrix multiplication for CUDA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, B, C, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn,
                   stride_cm, stride_cn,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
                   ACTIVATION: tl.constexpr, INPUT_PRECISION: tl.constexpr,
                   FP16_ACCUMULATE: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    # Group neighboring M tiles to improve reuse of B tiles.
    group_size = GROUP_SIZE_M
    tiles_per_group = group_size * num_n
    group = pid // tiles_per_group
    first_m = group * group_size
    actual_group_size = tl.minimum(num_m - first_m, group_size)
    pid_m = first_m + (pid % tiles_per_group) % actual_group_size
    pid_n = (pid % tiles_per_group) // actual_group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    ap = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    bp = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    if FP16_ACCUMULATE:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_tile in range(tl.cdiv(K, BLOCK_K)):
        a = tl.load(ap, (rm[:, None] < M) & (rk[None, :] < K - k_tile * BLOCK_K), other=0)
        b = tl.load(bp, (rk[:, None] < K - k_tile * BLOCK_K) & (rn[None, :] < N), other=0)
        if FP16_ACCUMULATE:
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        else:
            acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)
        ap += BLOCK_K * stride_ak
        bp += BLOCK_K * stride_bk
    if ACTIVATION == "relu":
        acc = tl.maximum(acc, 0.0)
    elif ACTIVATION == "leaky_relu":
        acc = tl.where(acc >= 0.0, acc, 0.01 * acc)
    out = acc.to(C.dtype.element_ty)
    rr = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cc = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(C + rr[:, None] * stride_cm + cc[None, :] * stride_cn,
             out, (rr[:, None] < M) & (cc[None, :] < N))


def matmul(a: torch.Tensor, b: torch.Tensor, activation: str = "",
           block_m: int = 32, block_n: int = 64, block_k: int = 32,
           num_warps: int = 4, *, num_stages: int | None = None,
           group_size_m: int = 8, input_precision: str = "ieee",
           fp16_accumulate: bool = False) -> torch.Tensor:
    """Compute ``a @ b``; supports FP32, FP16, and BF16 CUDA matrices."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"expected compatible 2-D matrices, got {a.shape} and {b.shape}")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("a and b must be on the same CUDA device")
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("a and b must have the same dtype: float32, float16, or bfloat16")
    if input_precision not in ("ieee", "tf32", "tf32x3"):
        raise ValueError("input_precision must be 'ieee', 'tf32', or 'tf32x3'")
    if a.dtype != torch.float32 and input_precision != "ieee":
        raise ValueError("TF32 precision modes apply only to FP32 inputs")
    if num_stages is not None and num_stages not in (2, 3, 4):
        raise ValueError("num_stages must be 2, 3, or 4")
    if group_size_m not in (4, 8):
        raise ValueError("group_size_m must be 4 or 8")
    if activation not in ("", "relu", "leaky_relu"):
        raise ValueError("activation must be '', 'relu', or 'leaky_relu'")
    if fp16_accumulate and a.dtype != torch.float16:
        raise TypeError("FP16 accumulation is supported only for FP16 input matrices")
    if min(block_m, block_n, block_k) <= 0:
        raise ValueError("tile dimensions must be positive")
    m, k = a.shape
    _, n = b.shape
    if min(m, n, k) == 0:
        raise ValueError("matmul does not support empty dimensions")
    if any(v & (v - 1) for v in (block_m, block_n, block_k)) or block_k < 16:
        raise ValueError("tile dimensions must be powers of two and block_k must be at least 16")
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    launch_options = {
        "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k,
        "GROUP_SIZE_M": group_size_m, "ACTIVATION": activation,
        "INPUT_PRECISION": input_precision, "FP16_ACCUMULATE": fp16_accumulate,
        "num_warps": num_warps,
    }
    if num_stages is not None:
        launch_options["num_stages"] = num_stages
    _matmul_kernel[grid](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        **launch_options,
    )
    return c


def matmul_fp32acc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix multiply with FP32 accumulation (the default mode)."""
    return matmul(a, b)


def matmul_fp16acc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """FP16-input matrix multiply with FP16 accumulation for Ada Tensor Cores."""
    return matmul(a, b, fp16_accumulate=True)
