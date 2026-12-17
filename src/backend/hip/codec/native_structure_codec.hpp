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
  // 后端只提供候选事实并执行选中编码(选择/剪枝/阶梯在 HIP-free 的
  // compression/quality/window_encoder):generate 只筛选并逐块生成模板
  // 候选(不打包);pack_candidates 打包模板候选并编码 Real 提名运行,
  // 返回逐槽结构候选可用性(at(i) 为该槽精确报价与预览质量的来源)。
  struct TemplateCandidate {
    std::uint64_t structure_bytes = 0;  // envelope-inclusive, candidate blocks only
    std::size_t candidate_blocks = 0;
    std::size_t blocks = 0;
  };
  std::optional<TemplateCandidate> generate_candidate(
      const std::vector<ConstComplexView>& views, const BlockId* ids);
  // 打包全部结构候选(模板候选槽 + Real 提名运行中编码成功槽),不作
  // generic 比价;返回逐槽可用性掩码。选择由上层选择器完成。
  std::vector<char> pack_candidates();
  // 兼容入口(测试直接使用):在 pack_candidates 之上按 generic 精确报价
  // 逐槽比价,返回结构掩码。生产路径不经此入口(选择器统一决策)。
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
