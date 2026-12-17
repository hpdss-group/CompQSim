#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
                       std::vector<compression::TemplateHintRecipe> template_hints,
                       bool dither_key_replay);
  ~NativeStructureCodec();
  NativeStructureCodec(const NativeStructureCodec&) = delete;
  NativeStructureCodec& operator=(const NativeStructureCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity);
  static std::uint64_t host_bytes(std::size_t capacity);
  void configure(Offer offer, std::size_t stage);
  // After the preceding group has consumed its last screen, enqueue the
  // next group's immutable input statistics. No offer credit or keys are spent.
  void prefetch_screen(const float2* source, std::size_t blocks);
  // 两步编排(替代旧报价回调):generate 只筛选并生成模板候选(不打包);
  // 上层据候选字节报价 generic 后调 finish,比价、real 选择与统计在 codec
  // 内部完成。Context 仍负责 generic 报价、组预算复核与包处置。
  struct TemplateCandidate {
    std::uint64_t structure_bytes = 0;
  };
  // consecutive counts contiguous immutable blocks from views.front()
  // through the group boundary. Zero disables lookahead for standalone use.
  std::optional<TemplateCandidate> generate_candidate(
      const std::vector<ConstComplexView>& views, const BlockId* ids,
      std::size_t consecutive = 0);
  // Valid for the current generate/finish cycle, null on an unscreened path.
  const NativeInputStats* scanned_inputs() const;
  bool finish_candidate(std::uint64_t quoted_bytes);
  const PlanarEncodeResult& at(std::size_t index) const;
  void decode(const NativeDecodeItem* items, std::size_t count);
  // The caller owns the zeroed failure counter and consumes it before gates.
  static void enqueue_real(const NativeDecodeItem* items, std::size_t count,
                           unsigned* failures, hipStream_t queue);
  void configure_budget_route_stage(double energy,std::uint64_t amplitudes);
  void configure_budget_route_window(long double direction);
  void configure_real_residual(long double cap, long double credit);

 private:
  void screen(const std::vector<ConstComplexView>& views, std::size_t consecutive);
  std::optional<std::uint64_t> propose_templates(const BlockId* ids);
  void pack_templates();
  bool encode_real_tail();

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
