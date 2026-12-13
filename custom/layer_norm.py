"""Fused LayerNorm with deterministic two-pass parameter-gradient reduction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd(X, Y, W, B, MEAN, RSTD, N, EPS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, m, other=0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    centered = tl.where(m, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(centered * centered, 0) / N + EPS)
    w = tl.load(W + c, m, other=0).to(tl.float32)
    b = tl.load(B + c, m, other=0).to(tl.float32)
    tl.store(Y + row * N + c, (x - mean) * rstd * w + b, m)
    tl.store(MEAN + row, mean)
    tl.store(RSTD + row, rstd)


@triton.jit
def _layer_norm_bwd_rows(X, DY, W, MEAN, RSTD, DX, PDW, PDB, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, m, other=0).to(tl.float32)
    dy = tl.load(DY + row * N + c, m, other=0).to(tl.float32)
    w = tl.load(W + c, m, other=0).to(tl.float32)
    mean, rstd = tl.load(MEAN + row), tl.load(RSTD + row)
    xhat = tl.where(m, (x - mean) * rstd, 0.0)
    wdy = tl.where(m, w * dy, 0.0)
    c1 = tl.sum(xhat * wdy, 0) / N
    c2 = tl.sum(wdy, 0) / N
    tl.store(DX + row * N + c, (wdy - (xhat * c1 + c2)) * rstd, m)
    tl.store(PDW + row * N + c, dy * xhat, m)
    tl.store(PDB + row * N + c, dy, m)


@triton.jit
def _layer_norm_reduce(PDW, PDB, DW, DB, M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    c = pid * BN + tl.arange(0, BN)
    rr = tl.arange(0, BM)
    dw, db = tl.zeros((BM, BN), tl.float32), tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(M, BM)):
        rows = start * BM + rr
        mask = (rows[:, None] < M) & (c[None, :] < N)
        offsets = rows[:, None] * N + c[None, :]
        dw += tl.load(PDW + offsets, mask, other=0).to(tl.float32)
        db += tl.load(PDB + offsets, mask, other=0).to(tl.float32)
    tl.store(DW + c, tl.sum(dw, 0), c < N)
    tl.store(DB + c, tl.sum(db, 0), c < N)


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        if (x.ndim < 1 or any(size == 0 for size in x.shape) or not x.is_cuda
                or not x.is_floating_point() or not x.is_contiguous()):
            raise ValueError("layer_norm expects a contiguous floating-point CUDA tensor")
        n = x.shape[-1]
        if n == 0 or n > 32768 or weight.shape != (n,) or bias.shape != (n,):
            raise ValueError("weight and bias must match the nonempty final input dimension")
        if (weight.device != x.device or bias.device != x.device or weight.dtype != x.dtype
                or bias.dtype != x.dtype or not weight.is_contiguous() or not bias.is_contiguous()):
            raise ValueError("input, weight, and bias must share device and dtype")
        rows = x.numel() // n
        y = torch.empty_like(x)
        mean = torch.empty((rows,), device=x.device, dtype=torch.float32)
        rstd = torch.empty_like(mean)
        _layer_norm_fwd[(rows,)](x, y, weight, bias, mean, rstd, n, eps,
                                 BLOCK=triton.next_power_of_2(n), num_warps=4)
        ctx.save_for_backward(x, weight, mean, rstd)
        ctx.n = n
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, mean, rstd = ctx.saved_tensors
        n = ctx.n
        rows = x.numel() // n
        dx = torch.empty_like(x)
        pdw = torch.empty((rows, n), device=x.device, dtype=torch.float32)
        pdb = torch.empty_like(pdw)
        dw, db = torch.empty_like(weight), torch.empty_like(weight)
        _layer_norm_bwd_rows[(rows,)](x, dy.contiguous(), weight, mean, rstd, dx, pdw, pdb,
                                      n, BLOCK=triton.next_power_of_2(n), num_warps=4)
        _layer_norm_reduce[(triton.cdiv(n, 128),)](pdw, pdb, dw, db, rows, n,
                                                   BM=32, BN=128, num_warps=4)
        return dx, dw, db, None


def layer_norm(x: torch.Tensor, weight: torch.Tensor | None = None,
               bias: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    """Normalize the last dimension with FP32 statistics and autograd support."""
    if x.ndim < 1:
        raise ValueError("layer_norm expects a non-scalar tensor")
    n = x.shape[-1]
    if weight is None:
        weight = torch.ones((n,), device=x.device, dtype=x.dtype)
    if bias is None:
        bias = torch.zeros((n,), device=x.device, dtype=x.dtype)
    if eps <= 0:
        raise ValueError("eps must be positive")
    return _LayerNorm.apply(x, weight, bias, eps)

