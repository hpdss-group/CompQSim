#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/hip/codec/native_codec_types.hpp"
#include "planner/product_prior.hpp"
#include "compression/numeric_bound.hpp"
#include "core/layout.hpp"

namespace compqsim::backend::hip {

// Structure (template/real) geometry support is bounded by the wire
// formats and subchunk staging: at least one 4096-scalar Real subchunk
// and at most 2^28 amplitudes (u32 amplitude counts, 28 product factors).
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

  // Only the session's consecutive AoS slots may omit the packing buffer.
  // Standalone callers can still pass disjoint views by default.
  NativeStructureCodec(std::size_t capacity, hipStream_t stream,
                       std::vector<StageProductPrior> stage_priors,
                       bool dither_key_replay, unsigned amplitudes,
                       WorkspaceLayout layout, bool contiguous_aos = false);
  ~NativeStructureCodec();
  NativeStructureCodec(const NativeStructureCodec&) = delete;
  NativeStructureCodec& operator=(const NativeStructureCodec&) = delete;
  static std::uint64_t device_bytes(std::size_t capacity, unsigned amplitudes,
                                    bool contiguous_aos = false);
  static std::uint64_t host_bytes(std::size_t capacity, unsigned amplitudes);
  void configure(Offer offer, std::size_t stage);
  void reset_for_run(std::vector<StageProductPrior> stage_priors);
  // 后端只提供候选事实并执行选中编码(选择/阶梯在 HIP-free 的
  // compression/quality/window_encoder):generate 只筛选并逐块生成模板
  // 候选(不打包、不探 Real);template_fact 给出候选槽的精确报价与预览
  // 质量矩;选中后 pack_templates 按掩码打包。Real 提名在模板提名之后
  // 只对未命中模板的非零纯实槽运行(nominate_real),pack_real_candidates
  // 编码提名运行并返回逐槽可用性(at(i) 为已编码结构结果)。
  struct TemplateCandidate {
    std::uint64_t structure_bytes = 0;  // envelope-inclusive, candidate blocks only
    std::size_t candidate_blocks = 0;
  };
  std::optional<TemplateCandidate> generate_candidate(
      const std::vector<ConstComplexView>& views, const BlockId* ids,
      std::size_t consecutive = 0);
  // 未打包的模板候选事实(最终 meta + 精确字节 + 预览质量);无候选为 nullopt。
  std::optional<PlanarEncodeResult> template_fact(std::size_t index) const;
  // Real 提名(模板提名之后):仅未命中模板的非零纯实槽有资格,按模板
  // 引擎的已发布候选位与共享扫描行判定,返回逐槽提名掩码。
  std::vector<char> nominate_real();
  // 按掩码打包已选模板候选(零候选不启动打包核,不改动未选槽结果)。
  void pack_templates(const std::vector<char>& mask);
  // 按掩码编码 Real 提名运行,返回逐槽可用性(编码不可行槽为 0)。
  std::vector<char> pack_real_candidates(const std::vector<char>& mask);
  const PlanarEncodeResult& at(std::size_t index) const;
  // Shared per-block input summaries produced by screen() for the current
  // contiguous AoS window; PlanarCodec reuses these to skip redundant scans.
  const NativeInputStats* scanned_inputs() const;
  // Launch feature_scan asynchronously for an upcoming contiguous AoS window.
  void prefetch_screen(const float2* input, std::size_t blocks);
  // Queue a validated AoS resident Real decode batch on a caller stream.
  void enqueue_real(const NativeDecodeItem* items, std::size_t count,
                    unsigned* failures, hipStream_t queue);
  // Queue a validated template reload batch on a caller stream; failures
  // land in the caller's reported segment (one slot per submitted item).
  void enqueue_template(const NativeDecodeItem* items, std::size_t count,
                        unsigned* reported, hipStream_t queue);
  void decode(const NativeDecodeItem* items, std::size_t count);
  void configure_budget_route_stage(double energy,std::uint64_t amplitudes);
  // One window-budget installation (before generate_candidate): the
  // affine route direction, the stage gain cap and the currently
  // available ledger credit. The stage-configured dynamic NumericBound
  // in the Offer is retained, not overwritten here.
  void configure_window_budget(long double direction, long double stage_gain_cap,
                               long double credit);

 private:
  void screen(const std::vector<ConstComplexView>& views, std::size_t consecutive);
  std::optional<std::uint64_t> propose_templates(const BlockId* ids);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip
