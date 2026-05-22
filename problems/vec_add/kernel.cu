#include "tensara/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace {

__global__ void vec_add_kernel(const float* a, const float* b, float* c, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

}  // namespace

extern "C" void solution(const float* d_input1, const float* d_input2, float* d_output,
                         std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr int block_size = 256;
  const auto grid_size = static_cast<int>((n + block_size - 1) / block_size);
  vec_add_kernel<<<grid_size, block_size>>>(d_input1, d_input2, d_output, n);
  CUDA_CHECK_LAST();
}
