# Qwen3-0.6B NVIDIA RTX 4070 Laptop megakernel

This directory is the hardware-specific implementation target for a CUDA
decoder megakernel intended to be callable from vLLM and SGLang.

## Target

- GPU: NVIDIA GeForce RTX 4070 Laptop GPU (SM 8.9, 8 GiB)
- CUDA: 12.x
- Model: `Qwen/Qwen3-0.6B`
- Decode mode: single-token decode first; paged KV cache and continuous
  batching are integration milestones.

## Current status

The WSL environment has `nvcc` and the NVIDIA driver, but PyTorch, vLLM, and
SGLang are not installed yet. The first implementation milestone is therefore
the standalone CUDA correctness harness. Framework adapters should only be
enabled after the standalone kernel matches a reference decode step.

## Planned integration boundary

The kernel will expose a small C ABI accepting model weights, token position,
and paged KV-cache metadata. A thin Python/C++ wrapper can then be used by
either vLLM custom ops or an SGLang custom attention/backend op without making
the model-specific CUDA code depend on either framework.
