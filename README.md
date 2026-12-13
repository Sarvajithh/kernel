# Triton kernel experiments

Small Triton CUDA kernels for learning and performance experiments on Ada GPUs,
including an RTX 4070 Laptop GPU. Reference implementations, benchmark helpers,
and third-party attribution are included in this repository.

## Kernels

| Module | Public operations | Notes |
|---|---|---|
| `custom/vec_add.py` | `add`, `vector_add` | vector addition |
| `custom/activations.py` | `relu`, `gelu`, `silu`, `tanh` | forward and autograd backward |
| `custom/fused_softmax.py` | `softmax` | stable row-wise softmax |
| `custom/mat_mul.py` | `matmul`, `matmul_fp32acc`, `matmul_fp16acc` | FP32 accumulate or optional FP16 accumulate for FP16 inputs |
| `custom/layer_norm.py` | `layer_norm` | FP32 statistics, custom two-pass backward |
| `custom/rms_norm.py` | `rms_norm` | FP32 statistics, custom two-pass backward |
| `custom/residual_rms_norm.py` | `residual_rms_norm` | fused residual add and RMSNorm; returns `(sum, normalized)` |
| `custom/rope.py` | `rope` | rotate-half RoPE; supports per-row or sequence angle tables |
| `custom/swiglu.py` | `swiglu` | fused `value * silu(gate)` |
| `custom/fused_attn.py` | `flash_attention`, `attention_causal`, `attention_noncausal` | tiled FlashAttention with online softmax and recompute backward |

The fused-attention kernel streams K/V tiles and maintains per-row online
log-sum-exp state. It never materializes the full sequence-by-sequence score
matrix. It accepts contiguous self-attention tensors shaped `[batch, heads,
sequence, head_dim]`, supports FP32/FP16/BF16, head dimensions up to 128, and
causal or noncausal attention. Grouped-query attention and different query/key
sequence lengths are not implemented.

All kernels require CUDA tensors. Most row kernels currently expect contiguous
inputs and normalize the final dimension. They are compact optimization
starting points rather than drop-in replacements for all PyTorch layouts.

## Setup

Install a CUDA-enabled PyTorch build and a compatible Triton version for your
Python/CUDA environment, then install the packages listed in
`requirements.txt`. Native GPU execution is required for the Triton kernels.

## Benchmark

Open `kernel_pytorch_benchmark.ipynb` from the repository root. It compares
each forward kernel with PyTorch, reports latency and numerical errors across
FP32/FP16/BF16 where supported, checks the implemented backward paths, and
plots speedup, error, estimated bandwidth, and MatMul throughput. Start with
`QUICK = True`; switch it off for larger shapes.

Benchmark results depend on GPU power mode, clocks, drivers, CUDA, PyTorch, and
Triton versions. The notebook benchmarks allocating public wrappers and uses
CUDA Graph timing to reduce launch overhead.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and the
MIT license notice for the referenced Triton Kernel Lab project.

