"""Tiled FlashAttention forward and recompute-based backward for CUDA."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_inner(acc, row_sum, row_max, q, K, V,
                 k_base, v_base, stride_ks, stride_kd, stride_vs, stride_vd,
                 start_m, n_ctx, scale_log2,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
                 STAGE: tl.constexpr):
    rows = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    if STAGE == 1:
        low, high = 0, start_m * BLOCK_M
    elif STAGE == 2:
        low, high = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
    else:
        low, high = 0, n_ctx
    for start_n in tl.range(low, high, BLOCK_N):
        key_cols = start_n + cols
        key_mask = key_cols < n_ctx
        k = tl.load(K + k_base + key_cols[:, None] * stride_ks + dims[None, :] * stride_kd,
                    key_mask[:, None] & (dims[None, :] < HEAD_DIM), other=0)
        v = tl.load(V + v_base + key_cols[:, None] * stride_vs + dims[None, :] * stride_vd,
                    key_mask[:, None] & (dims[None, :] < HEAD_DIM), other=0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_log2
        if STAGE == 2:
            valid = key_mask[None, :] & (rows[:, None] >= key_cols[None, :])
        else:
            valid = key_mask[None, :]
        scores = tl.where(valid, scores, -float("inf"))
        next_max = tl.maximum(row_max, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - next_max[:, None])
        alpha = tl.math.exp2(row_max - next_max)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        row_sum = row_sum * alpha + tl.sum(p, axis=1)
        row_max = next_max
    return acc, row_sum, row_max


@triton.jit
def _flash_fwd(Q, K, V, O, LSE, S, D,
               stride_qb, stride_qh, stride_qs, stride_qd,
               stride_kb, stride_kh, stride_ks, stride_kd,
               stride_vb, stride_vh, stride_vs, stride_vd,
               stride_ob, stride_oh, stride_os, stride_od,
               scale, H: tl.constexpr, CAUSAL: tl.constexpr,
               STORE_LSE: tl.constexpr, HEAD_DIM: tl.constexpr,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    head_batch = tl.program_id(1)
    batch, head = head_batch // H, head_batch % H
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    query_mask = rows < S
    q_base = batch * stride_qb + head * stride_qh
    k_base = batch * stride_kb + head * stride_kh
    v_base = batch * stride_vb + head * stride_vh
    o_base = batch * stride_ob + head * stride_oh
    q = tl.load(Q + q_base + rows[:, None] * stride_qs + dims[None, :] * stride_qd,
                query_mask[:, None] & (dims[None, :] < HEAD_DIM), other=0)
    row_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    scale_log2 = scale * 1.4426950408889634
    if CAUSAL:
        acc, row_sum, row_max = _flash_inner(
            acc, row_sum, row_max, q, K, V, k_base, v_base,
            stride_ks, stride_kd, stride_vs, stride_vd, pid_m, S, scale_log2,
            BLOCK_M, BLOCK_N, HEAD_DIM, BLOCK_D, STAGE=1)
        acc, row_sum, row_max = _flash_inner(
            acc, row_sum, row_max, q, K, V, k_base, v_base,
            stride_ks, stride_kd, stride_vs, stride_vd, pid_m, S, scale_log2,
            BLOCK_M, BLOCK_N, HEAD_DIM, BLOCK_D, STAGE=2)
    else:
        acc, row_sum, row_max = _flash_inner(
            acc, row_sum, row_max, q, K, V, k_base, v_base,
            stride_ks, stride_kd, stride_vs, stride_vd, pid_m, S, scale_log2,
            BLOCK_M, BLOCK_N, HEAD_DIM, BLOCK_D, STAGE=3)
    out = acc / row_sum[:, None]
    tl.store(O + o_base + rows[:, None] * stride_os + dims[None, :] * stride_od,
             out, query_mask[:, None] & (dims[None, :] < HEAD_DIM))
    if STORE_LSE:
        lse = row_max + tl.math.log2(row_sum)
        tl.store(LSE + head_batch * S + rows, lse, query_mask)


@triton.jit
def _flash_bwd_preprocess(O, DO, DELTA,
                          stride_ob, stride_oh, stride_os, stride_od,
                          H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                          BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    hb = tl.program_id(1)
    b, h = hb // H, hb % H
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    base = b * stride_ob + h * stride_oh
    ptr = base + rows[:, None] * stride_os + dims[None, :] * stride_od
    o = tl.load(O + ptr, (rows[:, None] < S) & (dims[None, :] < D), other=0).to(tl.float32)
    do = tl.load(DO + ptr, (rows[:, None] < S) & (dims[None, :] < D), other=0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(DELTA + hb * S + rows, delta, rows < S)


@triton.jit
def _flash_bwd_dkdv(Q, K, V, DO, DK, DV, LSE, DELTA,
                    stride_b, stride_h, stride_s, stride_d,
                    H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                    SCALE_LOG2, SCALE, CAUSAL: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_n = tl.program_id(0)
    hb = tl.program_id(1)
    b, h = hb // H, hb % H
    base = b * stride_b + h * stride_h
    ns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    nmask = ns < S
    kvptr = base + ns[:, None] * stride_s + dims[None, :] * stride_d
    k = tl.load(K + kvptr, nmask[:, None] & (dims[None, :] < D), other=0)
    v = tl.load(V + kvptr, nmask[:, None] & (dims[None, :] < D), other=0)
    dk = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    low = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M if CAUSAL else 0
    for start_m in tl.range(low, S, BLOCK_M):
        ms = start_m + tl.arange(0, BLOCK_M)
        mmask = ms < S
        qptr = base + ms[:, None] * stride_s + dims[None, :] * stride_d
        q = tl.load(Q + qptr, mmask[:, None] & (dims[None, :] < D), other=0)
        do = tl.load(DO + qptr, mmask[:, None] & (dims[None, :] < D), other=0)
        lse = tl.load(LSE + hb * S + ms, mmask, other=0)
        delta = tl.load(DELTA + hb * S + ms, mmask, other=0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE_LOG2
        p = tl.math.exp2(scores - lse[:, None])
        valid = mmask[:, None] & nmask[None, :]
        if CAUSAL:
            valid = valid & (ms[:, None] >= ns[None, :])
        p = tl.where(valid, p, 0.0)
        dv += tl.dot(tl.trans(p).to(q.dtype), do, input_precision="ieee")
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(q.dtype), q, input_precision="ieee")
    dk *= SCALE
    tl.store(DK + kvptr, dk, nmask[:, None] & (dims[None, :] < D))
    tl.store(DV + kvptr, dv, nmask[:, None] & (dims[None, :] < D))


@triton.jit
def _flash_bwd_dq(Q, K, V, DO, DQ, LSE, DELTA,
                  stride_b, stride_h, stride_s, stride_d,
                  H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                  SCALE_LOG2, SCALE, CAUSAL: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    hb = tl.program_id(1)
    b, h = hb // H, hb % H
    base = b * stride_b + h * stride_h
    ms = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    mmask = ms < S
    qptr = base + ms[:, None] * stride_s + dims[None, :] * stride_d
    q = tl.load(Q + qptr, mmask[:, None] & (dims[None, :] < D), other=0)
    do = tl.load(DO + qptr, mmask[:, None] & (dims[None, :] < D), other=0)
    lse = tl.load(LSE + hb * S + ms, mmask, other=0)
    delta = tl.load(DELTA + hb * S + ms, mmask, other=0)
    dq = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    high = (pid_m + 1) * BLOCK_M if CAUSAL else S
    for start_n in tl.range(0, high, BLOCK_N):
        ns = start_n + tl.arange(0, BLOCK_N)
        nmask = ns < S
        kvptr = base + ns[:, None] * stride_s + dims[None, :] * stride_d
        k = tl.load(K + kvptr, nmask[:, None] & (dims[None, :] < D), other=0)
        v = tl.load(V + kvptr, nmask[:, None] & (dims[None, :] < D), other=0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE_LOG2
        p = tl.math.exp2(scores - lse[:, None])
        valid = mmask[:, None] & nmask[None, :]
        if CAUSAL:
            valid = valid & (ms[:, None] >= ns[None, :])
        p = tl.where(valid, p, 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(q.dtype), k, input_precision="ieee")
    dq *= SCALE
    tl.store(DQ + qptr, dq, mmask[:, None] & (dims[None, :] < D))


def _validate(q, k, v):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have identical [batch, heads, seq, head_dim] shapes")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("q, k, and v must share float32, float16, or bfloat16 dtype")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, and v must be contiguous")
    if any(size == 0 for size in q.shape) or not 1 <= q.shape[-1] <= 128:
        raise ValueError("all dimensions must be nonempty and head_dim must be at most 128")


def _launch_fwd(q, k, v, output, lse, causal, scale, store_lse,
                block_m=64, block_n=32, num_warps=4, num_stages=2):
    batch, heads, seq, head_dim = q.shape
    block_d = triton.next_power_of_2(head_dim)
    _flash_fwd[(triton.cdiv(seq, block_m), batch * heads)](
        q, k, v, output, lse, seq, head_dim,
        *q.stride(), *k.stride(), *v.stride(), *output.stride(),
        scale, heads, causal, store_lse, head_dim, block_m, block_n, block_d,
        num_warps=num_warps, num_stages=num_stages,
    )


def _launch_bwd(q, k, v, out, lse, do, causal, scale):
    batch, heads, seq, d = q.shape
    block_m, block_n = 32, 32
    block_d = triton.next_power_of_2(d)
    delta = torch.empty((batch, heads, seq), device=q.device, dtype=torch.float32)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_bwd_preprocess[(triton.cdiv(seq, block_m), batch * heads)](
        out, do, delta, *out.stride(), heads, seq, d, block_m, block_d, num_warps=4)
    sm_scale_log2 = scale * 1.4426950408889634
    _flash_bwd_dkdv[(triton.cdiv(seq, block_n), batch * heads)](
        q, k, v, do, dk, dv, lse, delta, q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        heads, seq, d, sm_scale_log2, scale, causal, block_m, block_n, block_d, num_warps=4)
    _flash_bwd_dq[(triton.cdiv(seq, block_m), batch * heads)](
        q, k, v, do, dq, lse, delta, q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        heads, seq, d, sm_scale_log2, scale, causal, block_m, block_n, block_d, num_warps=4)
    return dq, dk, dv


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, scale, block_m, block_n, num_warps):
        _validate(q, k, v)
        batch, heads, seq, _ = q.shape
        output = torch.empty_like(q)
        lse = torch.empty((batch, heads, seq), device=q.device, dtype=torch.float32)
        _launch_fwd(q, k, v, output, lse, causal, scale, True, block_m, block_n, num_warps)
        ctx.save_for_backward(q, k, v, output, lse)
        ctx.causal, ctx.scale = causal, scale
        ctx.block_m, ctx.block_n, ctx.num_warps = block_m, block_n, num_warps
        return output

    @staticmethod
    def backward(ctx, do):
        q, k, v, output, lse = ctx.saved_tensors
        dq, dk, dv = _launch_bwd(q, k, v, output, lse, do.contiguous(), ctx.causal, ctx.scale)
        return dq, dk, dv, None, None, None, None, None


def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    causal: bool = False, scale: float | None = None,
                    block_m: int = 64, block_n: int = 32,
                    num_warps: int = 4) -> torch.Tensor:
    """Compute FlashAttention over contiguous ``[B,H,S,D]`` inputs.

    Attention scores stay in on-chip tiles and are normalized with online
    log-sum-exp; the full ``S x S`` score/probability matrix is never stored.
    The implementation supports FP32/FP16/BF16, causal masking, and autograd.
    Tile sizes are currently fixed for Ada-friendly execution; the keyword
    arguments remain accepted for API compatibility and future tuning.
    """
    _validate(q, k, v)
    if (block_m < 16 or block_n < 16 or block_m < block_n or block_m % block_n
            or block_m & (block_m - 1)
            or block_n & (block_n - 1) or block_m > 128 or block_n > 128):
        raise ValueError("attention tiles must be powers of two with block_m >= block_n and block_m <= 128")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    scale = float(scale) if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return _FlashAttention.apply(q, k, v, bool(causal), scale, block_m, block_n, num_warps)
    output = torch.empty_like(q)
    _launch_fwd(q, k, v, output, output, bool(causal), scale, False, block_m, block_n, num_warps)
    return output


def attention_noncausal(q, k, v):
    """Noncausal FlashAttention, with autograd support."""
    return fused_attention(q, k, v, causal=False)


def attention_causal(q, k, v):
    """Causal FlashAttention, with autograd support."""
    return fused_attention(q, k, v, causal=True)


flash_attention = fused_attention
attention = fused_attention
