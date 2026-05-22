#pragma once

#include "tensara/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace tensara {

class CudaEvent {
 public:
  CudaEvent() {
    CUDA_CHECK(cudaEventCreate(&event_));
  }

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  ~CudaEvent() {
    if (event_ != nullptr) {
      CUDA_CHECK_NOEXCEPT(cudaEventDestroy(event_));
    }
  }

  cudaEvent_t get() const {
    return event_;
  }

 private:
  cudaEvent_t event_ = nullptr;
};

template <typename Fn>
double benchmark_cuda_events(Fn&& fn, int warmup, int runs) {
  if (runs <= 0) {
    throw std::runtime_error("runs must be greater than zero");
  }

  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CudaEvent start;
  CudaEvent stop;
  CUDA_CHECK(cudaEventRecord(start.get()));
  for (int i = 0; i < runs; ++i) {
    fn();
  }
  CUDA_CHECK(cudaEventRecord(stop.get()));
  CUDA_CHECK(cudaEventSynchronize(stop.get()));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()));
  return static_cast<double>(elapsed_ms) / static_cast<double>(runs);
}

inline double geometric_mean(const std::vector<double>& values) {
  if (values.empty()) {
    throw std::runtime_error("cannot compute geometric mean of an empty set");
  }

  double log_sum = 0.0;
  for (double value : values) {
    if (!(value > 0.0) || !std::isfinite(value)) {
      throw std::runtime_error("geometric mean requires positive finite values");
    }
    log_sum += std::log(value);
  }
  return std::exp(log_sum / static_cast<double>(values.size()));
}

}  // namespace tensara
