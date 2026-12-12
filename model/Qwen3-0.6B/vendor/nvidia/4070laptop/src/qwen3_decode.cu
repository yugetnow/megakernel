#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Qwen3-0.6B architectural constants. Keep these explicit until the loader
// is wired to read config.json and validate every tensor shape at runtime.
namespace qwen3_06b {
constexpr int kNumLayers = 28;
constexpr int kHidden = 1024;
constexpr int kIntermediate = 3072;
constexpr int kQHeads = 16;
constexpr int kKVHeads = 8;
constexpr int kHeadDim = 128;
}

extern "C" {

struct Qwen3DecodeParams {
  const void* hidden_in;
  void* hidden_out;
  const void* rope_cos;
  const void* rope_sin;
  int32_t position;
  int32_t batch;
  int32_t dtype; // 0 = fp16, 1 = bf16
};

// Phase-1 smoke-test entry point. It intentionally copies the input so the
// ABI, launch configuration, and framework integration can be validated before
// adding attention, KV-cache, RMSNorm, and gated MLP fusion.
__global__ void qwen3_decode_identity_kernel(const void* in, void* out,
                                             int elements, int dtype) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  if (dtype == 0) {
    static_cast<__half*>(out)[i] = static_cast<const __half*>(in)[i];
  } else {
    static_cast<__nv_bfloat16*>(out)[i] =
        static_cast<const __nv_bfloat16*>(in)[i];
  }
}

cudaError_t qwen3_decode_smoke(const Qwen3DecodeParams* p) {
  if (!p || !p->hidden_in || !p->hidden_out || p->batch <= 0) {
    return cudaErrorInvalidValue;
  }
  const int elements = p->batch * qwen3_06b::kHidden;
  const int threads = 256;
  const int blocks = (elements + threads - 1) / threads;
  qwen3_decode_identity_kernel<<<blocks, threads>>>(
      p->hidden_in, p->hidden_out, elements, p->dtype);
  return cudaGetLastError();
}

}
