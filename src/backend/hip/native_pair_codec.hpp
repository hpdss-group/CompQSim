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
  bool encode_batch(const std::vector<ConstComplexView>& views, double stock_bound, const BlockId* ids=nullptr);
  const PlanarEncodeResult& at(std::size_t index) const;
  void decode(const NativeDecodeItem* items, std::size_t count);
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
