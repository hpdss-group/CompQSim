#pragma once

#include "backend/hip/planar_codec.hpp"

namespace compqsim::backend::hip {

class NativePairCodec {
 public:
  struct Offer { double direction, norm_lo, norm_hi; };

  NativePairCodec(std::size_t capacity, hipStream_t stream);
  ~NativePairCodec();
  NativePairCodec(const NativePairCodec&) = delete;
  NativePairCodec& operator=(const NativePairCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity);
  static std::uint64_t host_bytes(std::size_t capacity);
  void configure(Offer offer, std::size_t stage);
  // A zero byte count means a forecast screened the stock comparison.
  // A zero candidate size asks for a complete same-window quote.
  using BudgetStockQuote = std::uint64_t (*)(void*, std::uint64_t);
  using LiveRealStockWins = bool (*)(void*, std::uint64_t);
  bool encode_batch(const std::vector<ConstComplexView>& views, double stock_bound,
                    const BlockId* ids=nullptr, BudgetStockQuote stock_quote=nullptr,
                    void* stock_quote_user=nullptr, bool defer_real_stock=false,
                    LiveRealStockWins live_real_stock_wins=nullptr);
  const PlanarEncodeResult& at(std::size_t index) const;
  void decode(const NativeDecodeItem* items, std::size_t count);
  void start_parallel_real_reload(const NativeDecodeItem* items, std::size_t count);
  void finish_parallel_real_reload();
  void configure_budget_baseline(double energy, std::uint64_t amplitudes);
  std::uint64_t real_comparison_quote() const;
  bool real_comparison_was_raw() const;
  void configure_budget_route_stage(double energy,std::uint64_t amplitudes);
  void configure_budget_route_window(long double direction, long double credit);
  int live_budget_real_route() const;
  bool real_comparison_deferred() const;
  bool prefer_safe_stock() const;
  void report_trial();
  // Quote uniform PFPLRaw from the source labels without emitting it.
  void quote_lowrank_stock(const std::vector<ConstComplexView>& views,
                           const unsigned char* eligible,double stock_bound,std::size_t* prices);


 private:
  bool encode_direction_batch(const std::vector<ConstComplexView>& views, double stock_bound, const BlockId* ids);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
