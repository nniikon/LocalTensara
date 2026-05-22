#include "tensara/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace {

__global__ void conv1d_kernel(const float* a, const float* b, float* c, std::size_t n,
                              std::size_t k) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }

  const std::size_t radius = (k - 1) / 2;
  const std::size_t j_begin = i < radius ? radius - i : 0;
  const std::size_t j_end = (n + radius - i) < k ? (n + radius - i) : k;
  float acc = 0.0f;
  for (std::size_t j = j_begin; j < j_end; ++j) {
    acc += a[i + j - radius] * b[j];
  }
  c[i] = acc;
}

}  // namespace

extern "C" void solution(const float* a, const float* b, float* c, std::size_t n, std::size_t k) {
  if (n == 0 || k == 0) {
    return;
  }
  constexpr int block_size = 128;
  const auto grid_size = static_cast<int>((n + block_size - 1) / block_size);
  conv1d_kernel<<<grid_size, block_size>>>(a, b, c, n, k);
  CUDA_CHECK_LAST();
}
