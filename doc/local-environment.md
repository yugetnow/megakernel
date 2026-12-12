# Local environment

Detected on 2026-12-12:

- NVIDIA GeForce RTX 4070 Laptop GPU, compute capability 8.9, 8 GiB VRAM
- NVIDIA driver 616.56
- CUDA Toolkit 12.0 (`nvcc`)
- Ubuntu 24.04 under WSL2
- Python 3.12.3

The usable WSL runtime environment is `/root/megakernel-venv` so that large
CUDA wheels stay on the native Linux filesystem instead of the slower `/mnt/c`
mount. Activate it with:

```bash
source /root/megakernel-venv/bin/activate
```

Verified packages:

- PyTorch 2.14.1+cu130
- vLLM 0.35.0
- SGLang 1.0.0

All three import successfully and `torch.cuda.is_available()` is true for the
RTX 4070 Laptop GPU. The repository-local `.venv` remains a lightweight build
environment; use `/root/megakernel-venv` for framework experiments.
