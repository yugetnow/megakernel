# Local environment

Detected on 2026-12-12:

- NVIDIA GeForce RTX 4070 Laptop GPU, compute capability 8.9, 8 GiB VRAM
- NVIDIA driver 616.56
- CUDA Toolkit 12.0 (`nvcc`)
- Ubuntu 24.04 under WSL2
- Python 3.12.3

The project uses a repository-local `.venv` so that PyTorch, vLLM, and SGLang
do not modify the system Python installation.
