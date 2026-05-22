#pragma once

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>

namespace tensara {

struct CompareStats {
  bool pass = true;
  std::size_t first_mismatch = 0;
  double expected_at_first_mismatch = 0.0;
  double actual_at_first_mismatch = 0.0;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
};

template <typename ExpectedFn, typename ActualFn>
CompareStats compare_float_outputs(std::size_t count, ExpectedFn expected_fn, ActualFn actual_fn,
                                   double atol, double rtol) {
  CompareStats stats;
  for (std::size_t i = 0; i < count; ++i) {
    const double expected = static_cast<double>(expected_fn(i));
    const double actual = static_cast<double>(actual_fn(i));
    const double abs_error = std::abs(actual - expected);
    const double rel_error = abs_error / std::max(std::abs(expected), 1.0e-12);
    stats.max_abs_error = std::max(stats.max_abs_error, abs_error);
    stats.max_rel_error = std::max(stats.max_rel_error, rel_error);

    const bool finite_match = std::isfinite(expected) && std::isfinite(actual);
    const bool within_tolerance = abs_error <= (atol + rtol * std::abs(expected));
    if (stats.pass && (!finite_match || !within_tolerance)) {
      stats.pass = false;
      stats.first_mismatch = i;
      stats.expected_at_first_mismatch = expected;
      stats.actual_at_first_mismatch = actual;
    }
  }
  return stats;
}

inline void print_verify_result(const std::string& id, const std::string& label,
                                const CompareStats& stats) {
  std::cout << "[verify] [" << id << "] " << label << ": " << (stats.pass ? "PASS" : "FAIL")
            << '\n';
  if (!stats.pass) {
    std::cout << "  first_mismatch=" << stats.first_mismatch
              << " expected=" << stats.expected_at_first_mismatch
              << " actual=" << stats.actual_at_first_mismatch << '\n';
    std::cout << "  max_abs_error=" << stats.max_abs_error
              << " max_rel_error=" << stats.max_rel_error << '\n';
  }
}

}  // namespace tensara
