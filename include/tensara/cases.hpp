#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace tensara {

inline std::uint32_t fnv1a32(const std::string& text) {
  std::uint32_t hash = 2166136261u;
  for (unsigned char c : text) {
    hash ^= c;
    hash *= 16777619u;
  }
  return hash;
}

inline std::string case_hash(const std::string& label) {
  std::ostringstream os;
  os << std::uppercase << std::hex << std::setw(4) << std::setfill('0')
     << (fnv1a32(label) & 0xffffu);
  return os.str();
}

inline std::string uppercase(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

inline bool matches_case(const std::string& id, const std::string& filter) {
  if (filter.empty()) {
    return true;
  }
  return uppercase(id) == uppercase(filter);
}

template <typename Case>
void print_cases(const std::vector<Case>& cases) {
  for (const auto& test_case : cases) {
    std::cout << '[' << test_case.id << "] " << test_case.label << '\n';
  }
}

}  // namespace tensara
