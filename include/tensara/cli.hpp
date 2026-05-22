#pragma once

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace tensara {

struct Options {
  bool verify = false;
  bool list_cases = false;
  int warmup = 10;
  int runs = 50;
  std::string case_filter;
};

inline int parse_non_negative_int(const char* value, const char* option) {
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || parsed < 0 || parsed > 1000000000L) {
    throw std::runtime_error(std::string("invalid value for ") + option + ": " + value);
  }
  return static_cast<int>(parsed);
}

inline void print_usage(const char* argv0) {
  std::cout << "Usage: " << argv0
            << " [--verify] [--warmup N] [--runs N] [--case HASH] [--list-cases]\n";
}

inline Options parse_args(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--verify") {
      opts.verify = true;
    } else if (arg == "--list-cases") {
      opts.list_cases = true;
    } else if (arg == "--warmup") {
      if (++i >= argc) {
        throw std::runtime_error("--warmup requires a value");
      }
      opts.warmup = parse_non_negative_int(argv[i], "--warmup");
    } else if (arg == "--runs") {
      if (++i >= argc) {
        throw std::runtime_error("--runs requires a value");
      }
      opts.runs = parse_non_negative_int(argv[i], "--runs");
      if (opts.runs == 0) {
        throw std::runtime_error("--runs must be greater than zero");
      }
    } else if (arg == "--case") {
      if (++i >= argc) {
        throw std::runtime_error("--case requires a hash");
      }
      opts.case_filter = argv[i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return opts;
}

}  // namespace tensara
