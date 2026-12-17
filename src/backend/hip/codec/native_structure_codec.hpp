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

// Structure (template/real) geometry support is bounded by the wire
// formats and subchunk staging: at least one 4096-scalar Real subchunk
// and at most 2^28 amplitudes (u32 amplitude counts, 28 phase factors).
// The block width itself is otherwise a runtime parameter everywhere.
inline constexpr std::uint32_t kStructureMinAmplitudes = 4096;
inline constexpr std::uint32_t kStructureMaxAmplitudes = 1u << 28;
inline bool structure_geometry_supported(std::uint64_t amplitudes) noexcept {
  return amplitudes >= kStructureMinAmplitudes &&
         amplitudes <= kStructureMaxAmplitudes &&
         (amplitudes & (amplitudes - 1)) == 0;
}

class NativeStructureCodec {
 public:
  struct Offer {
    double direction, norm_lo, norm_hi;
    long double residual_cap=-1.L, credit=0.L;
    compression::NumericBound bound;
  };

  NativeStructureCodec(std::size_t capacity, hipStream_t stream,
                       std::vector<compression::TemplateHintRecipe> template_hints,
                       bool dither_key_replay, unsigned amplitudes,
                       WorkspaceLayout layout);
  ~NativeStructureCodec();
  NativeStructureCodec(const NativeStructureCodec&) = delete;
  NativeStructureCodec& operator=(const NativeStructureCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity, unsigned amplitudes);
  static std::uint64_t host_bytes(std::size_t capacity, unsigned amplitudes);
  void configure(Offer offer, std::size_t stage);
  // 两步编排(替代旧报价回调,按块选择):generate 只筛选并逐块生成模板
  // 候选(不打包);上层据候选覆盖报价 generic 后调 finish,逐块比价
  // (模板/Real/generic)、按类型合批与统计在 codec 内部完成,返回逐块
  // 结构路由掩码。Context 负责 generic 报价、组预算复核与包处置。
  struct TemplateCandidate {
    std::uint64_t structure_bytes = 0;  // envelope-inclusive, candidate blocks only
    std::size_t candidate_blocks = 0;
    std::size_t blocks = 0;
  };
  std::optional<TemplateCandidate> generate_candidate(
      const std::vector<ConstComplexView>& views, const BlockId* ids);
  // generic_sizes[i] is the envelope-inclusive generic quote for block i
  // (empty when generic preparation was screened away). Returns the
  // per-block structure mask: 1 = consume at(i) (template/real/zero),
  // 0 = consume the generic prepared packet for that slot.
  std::vector<char> finish_candidate(const std::vector<std::size_t>& generic_sizes);
  const PlanarEncodeResult& at(std::size_t index) const;
  void decode(const NativeDecodeItem* items, std::size_t count);
  void configure_budget_route_stage(double energy,std::uint64_t amplitudes);
  void configure_budget_route_window(long double direction);
  void configure_real_residual(long double cap, long double credit);

 private:
  void screen(const std::vector<ConstComplexView>& views);
  std::optional<std::uint64_t> propose_templates(const BlockId* ids);
  void pack_templates();

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
