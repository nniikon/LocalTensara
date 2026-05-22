#pragma once

#include "tensara/cuda_check.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace tensara {

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count) {
    reset(count);
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept : data_(other.data_), count_(other.count_) {
    other.data_ = nullptr;
    other.count_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = other.data_;
      count_ = other.count_;
      other.data_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  ~DeviceBuffer() {
    release();
  }

  void reset(std::size_t count) {
    release();
    count_ = count;
    if (count_ > 0) {
      CUDA_CHECK(cudaMalloc(&data_, count_ * sizeof(T)));
    }
  }

  void copy_from_host(const T* src, std::size_t count) {
    if (count != count_) {
      throw std::runtime_error("DeviceBuffer::copy_from_host count mismatch");
    }
    if (count_ > 0) {
      CUDA_CHECK(cudaMemcpy(data_, src, count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  void copy_from_host(const std::vector<T>& src) {
    copy_from_host(src.data(), src.size());
  }

  void copy_to_host(T* dst, std::size_t count) const {
    if (count != count_) {
      throw std::runtime_error("DeviceBuffer::copy_to_host count mismatch");
    }
    if (count_ > 0) {
      CUDA_CHECK(cudaMemcpy(dst, data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }
  }

  void copy_to_host(std::vector<T>& dst) const {
    if (dst.size() != count_) {
      dst.resize(count_);
    }
    copy_to_host(dst.data(), dst.size());
  }

  T* get() {
    return data_;
  }

  const T* get() const {
    return data_;
  }

  std::size_t size() const {
    return count_;
  }

 private:
  void release() noexcept {
    if (data_ != nullptr) {
      CUDA_CHECK_NOEXCEPT(cudaFree(data_));
      data_ = nullptr;
    }
    count_ = 0;
  }

  T* data_ = nullptr;
  std::size_t count_ = 0;
};

}  // namespace tensara
