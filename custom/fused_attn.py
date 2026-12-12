"""Forward-only online-softmax attention kernel for CUDA tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention_kernel(Q, K, V, O, S, D,
                      stride_qb, stride_qh, stride_qs, stride_qd,
                      stride_kb, stride_kh, stride_ks, stride_kd,
                      stride_vb, stride_vh, stride_vs, stride_vd,
                      stride_ob, stride_oh, stride_os, stride_od,
                      scale, H: tl.constexpr, CAUSAL: tl.constexpr,
                      HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    head_batch = tl.program_id(1)
    # The grid's second axis flattens batch and head.
    batch = head_batch // H
    head = head_batch % H

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    q_ptrs = Q + batch * stride_qb + head * stride_qh + rows[:, None] * stride_qs + dims[None, :] * stride_qd
    q = tl.load(q_ptrs, (rows[:, None] < S) & (dims[None, :] < HEAD_DIM), other=0)
    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    for start_n in range(tl.cdiv(S, BLOCK_N)):
        key_cols = start_n * BLOCK_N + cols
        k_ptrs = K + batch * stride_kb + head * stride_kh + key_cols[:, None] * stride_ks + dims[None, :] * stride_kd
        v_ptrs = V + batch * stride_vb + head * stride_vh + key_cols[:, None] * stride_vs + dims[None, :] * stride_vd
        k = tl.load(k_ptrs, (key_cols[:, None] < S) & (dims[None, :] < HEAD_DIM), other=0)
        v = tl.load(v_ptrs, (key_cols[:, None] < S) & (dims[None, :] < HEAD_DIM), other=0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        valid = key_cols[None, :] < S
        if CAUSAL:
            valid = valid & (key_cols[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(scores - m_ij[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]
    out_ptrs = O + batch * stride_ob + head * stride_oh + rows[:, None] * stride_os + dims[None, :] * stride_od
    tl.store(out_ptrs, out, (rows[:, None] < S) & (dims[None, :] < HEAD_DIM))


def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    causal: bool = False, scale: float | None = None,
                    block_m: int = 16, block_n: int = 32,
                    num_warps: int = 4) -> torch.Tensor:
    """Compute attention for contiguous ``[batch, heads, seq, head_dim]`` tensors.

    This implementation computes the forward pass only; it does not provide
    autograd/backward support. Inputs may be FP32, FP16, or BF16.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have identical [batch, heads, seq, dim] shapes")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("q, k, and v must share dtype float32, float16, or bfloat16")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, and v must be contiguous")
    batch, heads, seq, head_dim = q.shape
    if seq == 0 or head_dim == 0 or head_dim > 128:
        raise ValueError("sequence and head dimensions must be positive; head_dim must be <= 128")
    scale = float(scale) if scale is not None else head_dim ** -0.5
    out = torch.empty_like(q)
    block_d = triton.next_power_of_2(head_dim)
    grid = (triton.cdiv(seq, block_m), batch * heads)
    _attention_kernel[grid](
        q, k, v, out, seq, head_dim,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        scale, heads, causal, head_dim, block_m, block_n, block_d,
        num_warps=num_warps,
    )
    return out


attention = fused_attention

