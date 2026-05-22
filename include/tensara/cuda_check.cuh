#pragma once

#include <cuda_runtime.h>

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tensara {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err == cudaSuccess) {
    return;
  }

  std::ostringstream os;
  os << "CUDA error at " << file << ':' << line << " while calling " << expr << ": "
     << cudaGetErrorString(err);
  throw std::runtime_error(os.str());
}

inline void cuda_check_noexcept(cudaError_t err, const char* expr, const char* file, int line) noexcept {
  if (err == cudaSuccess) {
    return;
  }

  std::cerr << "CUDA cleanup error at " << file << ':' << line << " while calling " << expr << ": "
            << cudaGetErrorString(err) << '\n';
}

}  // namespace tensara

#define CUDA_CHECK(expr) ::tensara::cuda_check((expr), #expr, __FILE__, __LINE__)
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
#define CUDA_CHECK_NOEXCEPT(expr) ::tensara::cuda_check_noexcept((expr), #expr, __FILE__, __LINE__)
