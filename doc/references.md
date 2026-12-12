# References

## GPU kernel agents and benchmarks

1. [KernelBench: Can LLMs Write Efficient GPU Kernels?](https://arxiv.org/abs/2502.10517) — public benchmark and `fast_p` metric.
2. [Astra: A Multi-Agent System for GPU Kernel Performance Optimization](https://arxiv.org/abs/2509.07506) — profiling/test/refinement loop over serving kernels.
3. [CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation](https://arxiv.org/abs/2602.24286) — agentic reinforcement learning for CUDA kernel generation.
4. [KernelPro: Optimizing CUDA like a Human](https://arxiv.org/abs/2606.26453) — micro-profiling tools and search for CUDA/CuTe kernels.
5. [Kernel Forge](https://arxiv.org/abs/2607.24762) — end-to-end agent harness evaluated on real PyTorch workloads.
6. [Agentic Kernel Optimization](https://arxiv.org/abs/2608.14560) — multi-agent optimization on FlashInfer-Bench workloads.

## Decoder and attention references

- [FlashAttention-2](https://arxiv.org/abs/2307.08691) — IO-aware attention scheduling.
- [FlashInfer](https://arxiv.org/abs/2407.08608) — kernel library and runtime for LLM serving.
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — paged KV-cache design.
- [Qwen3 technical report / model announcement](https://qwenlm.github.io/blog/qwen3/) — model family and Qwen3-0.6B configuration source.

## Local research questions

- Can a single persistent launch reduce per-token launch overhead on SM 8.9 without exceeding 8 GiB VRAM?
- Which portions should remain framework-owned: sampling, scheduler, and KV-cache allocation, or only the decoder math?
- Does fused RMSNorm + QKV + RoPE + attention + gated MLP improve end-to-end decode after vLLM/SGLang scheduling overhead is included?
- How should the implementation fall back when batch size, sequence length, dtype, or KV-cache layout is unsupported?
