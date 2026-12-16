#pragma once

#include <cmath>

namespace compqsim::compression {

struct CompensatedSum {
  double sum = 0.0;
  double correction = 0.0;
  void add(double value) {
    const double next = sum + value;
    correction += std::abs(sum) >= std::abs(value)
                      ? (sum - next) + value
                      : (value - next) + sum;
    sum = next;
  }
  double value() const { return sum + correction; }
};

}  // namespace compqsim::compression
