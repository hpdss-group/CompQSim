#pragma once

#include "backend/hip/planar_codec.hpp"

namespace compqsim::backend::hip {

class NativeStructureCodec {
 public:
  struct Offer {
    double direction, norm_lo, norm_hi;
    long double residual_cap=-1.L, credit=0.L;
  };

  NativeStructureCodec(std::size_t capacity, hipStream_t stream);
  ~NativeStructureCodec();
  NativeStructureCodec(const NativeStructureCodec&) = delete;
  NativeStructureCodec& operator=(const NativeStructureCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity);
  static std::uint64_t host_bytes(std::size_t capacity);
  void configure(Offer offer, std::size_t stage);
  // A zero byte count means a forecast screened the stock comparison.
  // A zero candidate size asks for a complete same-window quote.
  using BudgetStockQuote = std::uint64_t (*)(void*, std::uint64_t);
  bool encode_batch(const std::vector<ConstComplexView>& views, double stock_bound,
                    const BlockId* ids=nullptr, BudgetStockQuote stock_quote=nullptr,
                    void* stock_quote_user=nullptr);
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
