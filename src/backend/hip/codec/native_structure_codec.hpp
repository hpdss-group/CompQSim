#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/native_codec_types.hpp"
#include "compression/compression_env.hpp"
#include "compression/numeric_bound.hpp"
#include "core/layout.hpp"

namespace compqsim::backend::hip {

class NativeStructureCodec {
 public:
  struct Offer {
    double direction, norm_lo, norm_hi;
    long double residual_cap=-1.L, credit=0.L;
    compression::NumericBound bound;
  };

  NativeStructureCodec(std::size_t capacity, hipStream_t stream,
                       std::vector<compression::TemplateHintRecipe> template_hints = {});
  ~NativeStructureCodec();
  NativeStructureCodec(const NativeStructureCodec&) = delete;
  NativeStructureCodec& operator=(const NativeStructureCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity);
  static std::uint64_t host_bytes(std::size_t capacity);
  void configure(Offer offer, std::size_t stage);
  // A zero byte count means a forecast screened the stock comparison.
  // A zero candidate size asks for a complete same-window quote.
  using BudgetStockQuote = std::uint64_t (*)(void*, std::uint64_t);
  bool encode_batch(const std::vector<ConstComplexView>& views, const BlockId* ids,
                    BudgetStockQuote stock_quote, void* stock_quote_user);
  const PlanarEncodeResult& at(std::size_t index) const;
  void decode(const NativeDecodeItem* items, std::size_t count);
  void configure_budget_route_stage(double energy,std::uint64_t amplitudes);
  void configure_budget_route_window(long double direction);
  void configure_real_residual(long double cap, long double credit);
  void report_trial();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
