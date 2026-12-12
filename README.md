# Triton kernel experiments

This repository contains forward CUDA kernels for vector addition, row-wise
softmax, tiled matrix multiplication, LayerNorm, and online-softmax attention.
The LayerNorm and attention wrappers are inference-only and do not implement
autograd backward kernels.

## Setup

Install a CUDA-enabled PyTorch build and Triton version compatible with your
PyTorch/Python/CUDA environment. Then install the remaining packages from
`requirements.txt`. The notebook expects an NVIDIA GPU and is intended to be
run on an RTX 4070 Laptop GPU.

## Benchmark

Open `outputs/kernel_pytorch_benchmark.ipynb` from the project workspace. It
compares each kernel with a matching PyTorch operation, reports numerical
errors and CUDA Graph latency, and plots speedups. The notebook includes quick
default shapes; set `QUICK = False` for additional sizes.

The kernels are learning and optimization starting points. Results depend on
GPU power mode, clocks, driver, CUDA, PyTorch, and Triton versions. The
benchmark records end-to-end wrapper latency, including output allocation.

