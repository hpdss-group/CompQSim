// CLI/bench 共用的严格数值解析与 fidelity profile 映射(唯一实现):
// 整数须完整消费、拒绝负号与溢出;浮点须完整消费且有限(业务区间由
// 调用方在解析后校验)。profile 名与 (strategy, layout) 的对应关系只
// 在此定义一次,CLI 与 bench 不得再各自推导。
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>

#include "compqsim/options.hpp"

namespace compqsim::cli_parse {

inline bool try_parse_finite_number(const std::string& value, double& out) {
  if (value.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(value.c_str(), &end);
  if (errno == ERANGE || end != value.c_str() + value.size() ||
      !std::isfinite(parsed)) {
    return false;
  }
  out = parsed;
  return true;
}

inline bool try_parse_unsigned(const std::string& value, unsigned long long& out) {
  if (value.empty() || value[0] == '-') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
  if (errno == ERANGE || end != value.c_str() + value.size()) return false;
  out = parsed;
  return true;
}

template <typename T>
inline bool try_parse_unsigned_as(const std::string& value, T& out) {
  static_assert(std::is_unsigned<T>::value, "unsigned target required");
  unsigned long long parsed = 0;
  if (!try_parse_unsigned(value, parsed)) return false;
  if (parsed > static_cast<unsigned long long>(std::numeric_limits<T>::max())) {
    return false;
  }
  out = static_cast<T>(parsed);
  return true;
}

inline bool try_parse_signed(const std::string& value, long long& out) {
  if (value.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  if (errno == ERANGE || end != value.c_str() + value.size()) return false;
  out = parsed;
  return true;
}

// 四种固定 profile 与枚举对的双向映射(唯一定义)。
inline bool fidelity_profile_from_name(const std::string& name,
                                       FidelityStrategy& strategy,
                                       FidelityLayout& layout) {
  if (name == "triangle-aos") {
    strategy = FidelityStrategy::kTriangle;
    layout = FidelityLayout::kInterleaved;
  } else if (name == "triangle-soa") {
    strategy = FidelityStrategy::kTriangle;
    layout = FidelityLayout::kPlanar;
  } else if (name == "rss-aos") {
    strategy = FidelityStrategy::kRss;
    layout = FidelityLayout::kInterleaved;
  } else if (name == "rss-soa") {
    strategy = FidelityStrategy::kRss;
    layout = FidelityLayout::kPlanar;
  } else {
    return false;
  }
  return true;
}

inline const char* fidelity_profile_name(FidelityStrategy strategy,
                                         FidelityLayout layout) {
  if (strategy == FidelityStrategy::kRss) {
    return layout == FidelityLayout::kPlanar ? "rss-soa" : "rss-aos";
  }
  return layout == FidelityLayout::kPlanar ? "triangle-soa" : "triangle-aos";
}

// 已退役的压缩选项共用核心名单(CLI 与 bench 共用;各端另有少量独有
// 退役名在本端继续判定)。命中后调用方以统一诊断拒绝。
inline bool is_retired_compression_option(const std::string& flag) {
  return flag == "--mode" || flag == "--error-control" || flag == "--hipsz-layout" ||
         flag == "--abs-error-bound" || flag == "--epsilon" || flag == "--rms-tolerance" ||
         flag == "--fidelity-target" || flag == "--h-min" || flag == "--fidelity-proposal" ||
         flag == "--fidelity-layout" || flag == "--fidelity-predictor" ||
         flag == "--fidelity-abs-bound";
}

}  // namespace compqsim::cli_parse
