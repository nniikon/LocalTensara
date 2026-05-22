#include "tensara/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace {

__global__ void matvec_kernel(const float* a, const float* b, float* c, std::size_t m,
                              std::size_t k) {
  const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m) {
    return;
  }

  float acc = 0.0f;
  const std::size_t offset = row * k;
  for (std::size_t col = 0; col < k; ++col) {
    acc += a[offset + col] * b[col];
  }
  c[row] = acc;
}

}  // namespace

extern "C" void solution(const float* input_a, const float* input_b, float* output_c,
                         std::size_t m, std::size_t k) {
  if (m == 0 || k == 0) {
    return;
  }
  constexpr int block_size = 128;
  const auto grid_size = static_cast<int>((m + block_size - 1) / block_size);
  matvec_kernel<<<grid_size, block_size>>>(input_a, input_b, output_c, m, k);
  CUDA_CHECK_LAST();
}
