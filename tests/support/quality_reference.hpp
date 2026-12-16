// CPU reference measurements used by controller and HIP regression tests.
#pragma once

#include "compression/error_control.hpp"
#include "support/compensated_sum.hpp"
#include "compression/numeric_bound.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace compqsim::compression {
namespace test_detail {

inline NumericBound test_bound() { return numeric_bound(16, 64, 1); }

inline bool finite(std::complex<double> value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

inline bool valid_moments(const QualityMoments& m) {
  return m.nonfinite == 0 && std::isfinite(m.n) && m.n >= 0.0 &&
         std::isfinite(m.o) && m.o >= 0.0 && std::isfinite(m.d_re) &&
         std::isfinite(m.d_im) && std::isfinite(m.e) && m.e >= 0.0;
}

template <class Scalar>
BlockQuality measure(const std::complex<Scalar>* input,
                     const std::complex<Scalar>* output, std::size_t count) {
  if (count != 0 && (input == nullptr || output == nullptr)) {
    throw std::invalid_argument("compqsim: null quality measurement input");
  }
  BlockQuality block;
  CompensatedSum n, o, dr, di, e;
  for (std::size_t i = 0; i < count; ++i) {
    const std::complex<double> u(input[i]), v(output[i]);
    if (!finite(u) || !finite(v)) {
      ++block.moments.nonfinite;
      continue;
    }
    n.add(std::norm(u));
    o.add(std::norm(v));
    const auto d = std::conj(u) * v;
    dr.add(d.real());
    di.add(d.imag());
    e.add(std::norm(v - u));
  }
  block.moments.n = n.value();
  block.moments.o = o.value();
  block.moments.d_re = dr.value();
  block.moments.d_im = di.value();
  block.moments.e = e.value();
  if (!valid_moments(block.moments)) {
    if (block.moments.nonfinite == 0) {
      ++block.moments.nonfinite;
    }
    return block;
  }
  if (block.moments.n > 0.0) {
    block.projection = std::complex<double>(block.moments.d_re, block.moments.d_im) /
                       block.moments.n;
  }
  CompensatedSum residual, zr, zi;
  for (std::size_t i = 0; i < count; ++i) {
    const std::complex<double> u(input[i]), v(output[i]);
    const auto r = v - block.projection * u;
    const auto z = std::conj(u) * r;
    residual.add(std::norm(r));
    zr.add(z.real());
    zi.add(z.imag());
  }
  block.residual = residual.value();
  block.residual_overlap = {zr.value(), zi.value()};
  if (!finite(block.projection) || !std::isfinite(block.residual) ||
      !finite(block.residual_overlap)) {
    ++block.moments.nonfinite;
  }
  return block;
}

}  // namespace test_detail

inline BlockQuality measure_block_quality(const std::complex<float>* input,
                                   const std::complex<float>* output,
                                   std::size_t count) {
  return test_detail::measure(input, output, count);
}

inline BlockQuality measure_block_quality(const std::complex<double>* input,
                                   const std::complex<double>* output,
                                   std::size_t count) {
  return test_detail::measure(input, output, count);
}

inline StageQuality summarize_quality(const std::vector<BlockQuality>& blocks,
                                      const NumericBound& bound) {
  QualityMoments total;
  CompensatedSum n, o, dr, di, e;
  for (const auto& block : blocks) {
    n.add(block.moments.n);
    o.add(block.moments.o);
    dr.add(block.moments.d_re);
    di.add(block.moments.d_im);
    e.add(block.moments.e);
    const auto room = std::numeric_limits<std::uint64_t>::max() - total.nonfinite;
    total.nonfinite += std::min(room, block.moments.nonfinite);
    if (!test_detail::valid_moments(block.moments)) {
      total.nonfinite = std::max<std::uint64_t>(total.nonfinite, 1);
    }
  }
  total.n = n.value();
  total.o = o.value();
  total.d_re = dr.value();
  total.d_im = di.value();
  total.e = e.value();
  if (!test_detail::valid_moments(total) || total.n <= 0.0) {
    return finish_quality(total, 0.0, bound);
  }
  const std::complex<double> global_projection =
      std::complex<double>(total.d_re, total.d_im) / total.n;
  CompensatedSum residual;
  for (const auto& block : blocks) {
    residual.add(corrected_residual(block, global_projection, bound));
  }
  return finish_quality(total, residual.value(), bound);
}

}  // namespace compqsim::compression
