# Megakernel-related libraries

## Runtime and integration

- [PyTorch custom C++/CUDA operators](https://pytorch.org/tutorials/advanced/cpp_custom_ops.html) — reference ABI for loading the `.cu` implementation.
- [vLLM](https://github.com/vllm-project/vllm) — production LLM serving runtime; the first adapter target for a custom decode op.
- [SGLang](https://github.com/sgl-project/sglang) — serving/runtime system with its own attention and KV-cache abstractions.
- [Transformers](https://github.com/huggingface/transformers) — model/config reference for Qwen3-0.6B and a correctness baseline.

## GPU kernel building blocks

- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) — compiler, runtime, Nsight tools, and SM 8.9 support.
- [CUTLASS](https://github.com/NVIDIA/cutlass) — NVIDIA CUDA templates for GEMM and fused matrix operations.
- [CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute) — layout and tensor abstraction used by newer CUTLASS kernels.
- [Triton](https://github.com/triton-lang/triton) — useful for fast iteration and a possible portable fallback, but not the primary `.cu` implementation.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) — optimized attention and serving kernels; useful as a baseline for paged attention and KV-cache operations.
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) — reference for production fused decoder patterns and low-level scheduling.

## Agent skills and evaluation

- [Hugging Face CUDA kernel agent skill](https://github.com/huggingface/kernels) — CUDA architecture guidance, bindings, templates, profiling, and benchmarks. A local copy is kept under `skills/cuda-kernels/`.
- [KernelBench](https://github.com/ScalingIntelligence/KernelBench) — correctness and performance benchmark for generated GPU kernels.
- [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute) — kernel-level counters and roofline analysis.
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems) — end-to-end launch, stream, and CPU/GPU timeline analysis.

## Planned dependency order

1. Transformers reference decode.
2. PyTorch custom op and standalone CUDA correctness harness.
3. FlashInfer/vLLM/SGLang KV-cache and attention integration.
4. CUTLASS/CuTe or hand-written SM 8.9 kernels for the bottlenecked GEMMs.
5. Nsight-guided fusion and benchmark regression checks.
