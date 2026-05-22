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

extern "C" void solution(const float* d_input1, const float* d_input2, float* d_output,
                         std::size_t n);

namespace {

struct VecAddCase {
  std::size_t n;
  std::string id;
  std::string label;
};

float input_value(std::size_t i, std::uint32_t salt) {
  std::uint32_t x = static_cast<std::uint32_t>(i);
  x ^= salt + 0x9e3779b9u + (x << 6) + (x >> 2);
  return static_cast<float>(static_cast<int>(x % 2001u) - 1000) * 0.001f;
}

std::vector<VecAddCase> make_cases() {
  std::vector<VecAddCase> cases;
  for (int exponent : {20, 22, 23, 25, 26, 29}) {
    VecAddCase test_case;
    test_case.n = std::size_t{1} << exponent;
    test_case.label = "n=2^" + std::to_string(exponent) + " (" + std::to_string(test_case.n) + ")";
    test_case.id = tensara::case_hash("vec_add:" + test_case.label);
    cases.push_back(test_case);
  }
  return cases;
}

bool run_case(const VecAddCase& test_case, const tensara::Options& opts,
              std::vector<double>& timings) {
  std::vector<float> a(test_case.n);
  std::vector<float> b(test_case.n);
  for (std::size_t i = 0; i < test_case.n; ++i) {
    a[i] = input_value(i, 17u);
    b[i] = input_value(i, 97u);
  }

  tensara::DeviceBuffer<float> d_a(test_case.n);
  tensara::DeviceBuffer<float> d_b(test_case.n);
  tensara::DeviceBuffer<float> d_c(test_case.n);
  d_a.copy_from_host(a);
  d_b.copy_from_host(b);

  if (opts.verify) {
    std::vector<float> actual(test_case.n);
    solution(d_a.get(), d_b.get(), d_c.get(), test_case.n);
    CUDA_CHECK(cudaDeviceSynchronize());
    d_c.copy_to_host(actual);

    const auto stats = tensara::compare_float_outputs(
        test_case.n, [&](std::size_t i) { return a[i] + b[i]; },
        [&](std::size_t i) { return actual[i]; }, 1.0e-6, 1.0e-6);
    tensara::print_verify_result(test_case.id, test_case.label, stats);
    if (!stats.pass) {
      return false;
    }
  }
  std::vector<float>().swap(a);
  std::vector<float>().swap(b);

  const double avg_ms = tensara::benchmark_cuda_events(
      [&]() { solution(d_a.get(), d_b.get(), d_c.get(), test_case.n); }, opts.warmup, opts.runs);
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
