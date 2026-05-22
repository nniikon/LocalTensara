#include "tensara/cases.hpp"
#include "tensara/cli.hpp"
#include "tensara/compare.hpp"
#include "tensara/cuda_check.cuh"
#include "tensara/device_buffer.cuh"
#include "tensara/timing.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

extern "C" void solution(const float* a, const float* b, float* c, std::size_t n, std::size_t k);

namespace {

struct Conv1DCase {
  std::size_t n;
  std::size_t k;
  std::string id;
  std::string label;
};

float value_from_index(std::size_t i, std::uint32_t salt) {
  std::uint32_t x = static_cast<std::uint32_t>(i);
  x ^= salt + 0x7f4a7c15u + (x << 5) + (x >> 3);
  return static_cast<float>(static_cast<int>(x % 401u) - 200) * 0.001f;
}

std::vector<Conv1DCase> make_cases() {
  std::vector<Conv1DCase> cases;
  for (std::size_t n : {65536, 32768, 131072, 524288}) {
    Conv1DCase test_case;
    test_case.n = n;
    test_case.k = 8191;
    test_case.label = "n=" + std::to_string(test_case.n) + " k=" + std::to_string(test_case.k);
    test_case.id = tensara::case_hash("1d_conv:" + test_case.label);
    cases.push_back(test_case);
  }
  return cases;
}

float reference_at(const std::vector<float>& a, const std::vector<float>& b, std::size_t i,
                   std::size_t n, std::size_t k) {
  const std::size_t radius = (k - 1) / 2;
  const std::size_t j_begin = i < radius ? radius - i : 0;
  const std::size_t j_end = (n + radius - i) < k ? (n + radius - i) : k;
  float acc = 0.0f;
  for (std::size_t j = j_begin; j < j_end; ++j) {
    acc += a[i + j - radius] * b[j];
  }
  return acc;
}

bool run_case(const Conv1DCase& test_case, const tensara::Options& opts,
              std::vector<double>& timings) {
  std::vector<float> a(test_case.n);
  std::vector<float> b(test_case.k);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = value_from_index(i, 29u);
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = value_from_index(i, 71u);
  }

  tensara::DeviceBuffer<float> d_a(a.size());
  tensara::DeviceBuffer<float> d_b(b.size());
  tensara::DeviceBuffer<float> d_c(test_case.n);
  d_a.copy_from_host(a);
  d_b.copy_from_host(b);

  if (opts.verify) {
    std::vector<float> actual(test_case.n);
    solution(d_a.get(), d_b.get(), d_c.get(), test_case.n, test_case.k);
    CUDA_CHECK(cudaDeviceSynchronize());
    d_c.copy_to_host(actual);
    const auto stats = tensara::compare_float_outputs(
        test_case.n,
        [&](std::size_t i) { return reference_at(a, b, i, test_case.n, test_case.k); },
        [&](std::size_t i) { return actual[i]; }, 1.0e-3, 1.0e-4);
    tensara::print_verify_result(test_case.id, test_case.label, stats);
    if (!stats.pass) {
      return false;
    }
  }
  std::vector<float>().swap(a);
  std::vector<float>().swap(b);

  const double avg_ms = tensara::benchmark_cuda_events(
      [&]() { solution(d_a.get(), d_b.get(), d_c.get(), test_case.n, test_case.k); }, opts.warmup,
      opts.runs);
  timings.push_back(avg_ms);
  std::cout << "[bench]  [" << test_case.id << "] " << test_case.label << "  avg_ms=" << avg_ms
            << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto opts = tensara::parse_args(argc, argv);
    const auto cases = make_cases();

    if (opts.list_cases) {
      tensara::print_cases(cases);
      return 0;
    }

    bool matched_case = false;
    bool all_passed = true;
    std::vector<double> timings;
    for (const auto& test_case : cases) {
      if (!tensara::matches_case(test_case.id, opts.case_filter)) {
        continue;
      }
      matched_case = true;
      all_passed = run_case(test_case, opts, timings) && all_passed;
    }

    if (!matched_case) {
      std::cerr << "[error] no case matched --case " << opts.case_filter << '\n';
      return 2;
    }
    if (!timings.empty()) {
      std::cout << "[bench]  geomean_ms=" << tensara::geometric_mean(timings) << '\n';
    }
    return all_passed ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "[error] " << ex.what() << '\n';
    return 1;
  }
}
