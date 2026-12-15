// 跨卡别名取包与候选测量(自 window_driver.cpp 抽离,行为逐字保持):
// 定向取包、单块别名质量测量、候选提案与 stage 起始别名表收集。
#include "runtime/window_driver_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compression/envelope_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/errors.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "state/orbit_alias_owner.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim {
namespace window_detail {

// Targeted owner fetch: each (owner, requester) pair transfers one copy
// directly from holder to requester through BlockExchange. Every rank derives
// the same request list from the window schedule / alias table, so the
// collective begin() is always matched. Local owners are read in place by the
// caller and never enter this transfer.
std::vector<compression::CompressedBlock> fetch_owner_blocks(
    CompressedState& source_state, const StageDistribution& distribution, int me,
    communication::BlockExchange& exchange,
    const std::vector<std::pair<BlockId, int>>& requests) {
  std::map<int, communication::OutboundBlocks> by_dst;
  std::set<std::pair<BlockId, int>> seen;
  std::uint64_t expected = 0;
  for (const auto& [owner, requester] : requests) {
    if (!seen.insert({owner, requester}).second) continue;
    const int holder = distribution.holder(owner);
    if (holder == me && requester != me) {
      if (!source_state.is_held(owner))
        throw_protocol("alias owner packet is not held by its holder: " +
                       std::to_string(owner));
      if (source_state.read_held(owner).payload.tier == MemoryTier::kDevice)
        source_state.host_materialize(owner);
      by_dst[requester].blocks.push_back(&source_state.read_held(owner));
    } else if (requester == me && holder != me) {
      ++expected;
    }
  }
  std::vector<communication::OutboundBlocks> outbound;
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    outbound.push_back(std::move(out));
  }
  auto operation = exchange.begin(std::move(outbound));
  auto arrived = operation.complete();
  if (arrived.size() != expected)
    throw_protocol("alias owner fetch: arrived " + std::to_string(arrived.size()) +
                   " blocks, expected " + std::to_string(expected));
  return arrived;
}

// Measure the reconstructed alias block D against the current alias working
// set A, using the same moment convention as the native encoder.
compression::BlockQuality alias_block_quality(const StateAmplitude* input,
                                              const StateAmplitude* output,
                                              std::size_t count) {
  compression::BlockQuality quality;
  // Long-double accumulation: strong cancellation in the signed sums and
  // near-zero residuals must not be decided by binary64 rounding here.
  long double n = 0.0L, o = 0.0L, d_re = 0.0L, d_im = 0.0L, e = 0.0L;
  std::uint64_t nonfinite = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const long double ar = input[i].real(), ai = input[i].imag();
    const long double br = output[i].real(), bi = output[i].imag();
    if (!std::isfinite(ar) || !std::isfinite(ai) || !std::isfinite(br) || !std::isfinite(bi)) {
      ++nonfinite;
      continue;
    }
    n += ar * ar + ai * ai;
    o += br * br + bi * bi;
    d_re += ar * br + ai * bi;
    d_im += ar * bi - ai * br;
    const long double re = br - ar, im = bi - ai;
    e += re * re + im * im;
  }
  quality.moments = {double(n), double(o), double(d_re), double(d_im), double(e), nonfinite};
  if (nonfinite) return quality;
  const std::complex<long double> projection = n > 0.0L
      ? std::complex<long double>(d_re, d_im) / n : std::complex<long double>{};
  quality.projection = {double(projection.real()), double(projection.imag())};
  long double residual = 0.0L, overlap_re = 0.0L, overlap_im = 0.0L;
  for (std::size_t i = 0; i < count; ++i) {
    const long double ar = input[i].real(), ai = input[i].imag();
    const long double br = output[i].real(), bi = output[i].imag();
    const long double rr = br - (projection.real() * ar - projection.imag() * ai);
    const long double ri = bi - (projection.real() * ai + projection.imag() * ar);
    residual += rr * rr + ri * ri;
    overlap_re += ar * rr + ai * ri;
    overlap_im += ar * ri - ai * rr;
  }
  quality.residual = double(residual);
  quality.residual_overlap = {double(overlap_re), double(overlap_im)};
  if (!std::isfinite(residual) || !std::isfinite(overlap_re) ||
      !std::isfinite(overlap_im))
    ++quality.moments.nonfinite;
  return quality;
}

// 跨卡 Alias 候选测量(自窗口流水线抽离,行为逐字保持):owner 组来自
// 较早窗口时,逐槽解析 owner(本地取 destination、远端取 window_owners),
// 在单块三数组中旋转并测量质量,产出升序提案;不满足配对返回空。
// 槽 0 先读取再复用仍成立:候选先收集(input 在解码 owner 前读入)。
std::vector<compression::AliasProposal> measure_cross_card_candidates(
    const std::vector<compression::CompressedBlock>& outputs,
    const CompressedState& destination,
    const std::vector<compression::CompressedBlock>& window_owners,
    const CrossCardAliasPlan& cross_card, const BlockGroupIterator& it,
    const CompressedState& state, ExecutionContext& context, int me,
    std::uint64_t bpg, std::uint64_t group, std::uint64_t window_first_group) {
  std::vector<compression::AliasProposal> proposals;
  if (!owner_from_earlier_window(&cross_card, group, window_first_group)) return proposals;
  if (outputs.size() != bpg)
    throw_protocol("cross-card alias group output count mismatch");
  // 本窗 owner 包按 id 建局部索引(首次出现优先,与此前逐槽线性首匹配
  // 一致);window_owners 本函数期间不变,指针稳定。
  std::unordered_map<BlockId, const compression::CompressedBlock*> window_owner_by_id;
  window_owner_by_id.reserve(window_owners.size());
  for (const auto& packet : window_owners)
    window_owner_by_id.emplace(packet.id, &packet);
  const std::uint64_t amps = it.layout().block_amplitudes();
  struct Candidate {
    std::size_t slot;
    BlockId owner_id;
    const compression::CompressedBlock* owner;
    std::uint64_t saved_bytes;
  };
  std::vector<Candidate> candidates;
  for (std::uint64_t slot = 0; slot < bpg; ++slot) {
    const auto& block = outputs[slot];
    if (block.meta.codec == compression::kCodecOrbitAlias) continue;
    const auto previous = compression::envelope_header_size(block.meta) +
                          block.meta.payload_len;
    constexpr auto alias_size = compression::kEnvelopePrefixSize +
                                compression::kOrbitAliasParamsBytes;
    if (previous <= alias_size) continue;
    const BlockId owner_id = it.block_id(group, slot) ^ cross_card.block_xor;
    const compression::CompressedBlock* owner = nullptr;
    if (cross_card.distribution->holder(owner_id) == me) {
      if (!destination.is_held(owner_id))
        throw_protocol("alias owner packet is not yet published: " +
                       std::to_string(owner_id));
      owner = &destination.read_held(owner_id);
    } else {
      const auto found = window_owner_by_id.find(owner_id);
      if (found == window_owner_by_id.end())
        throw_protocol("cross-card alias owner packet missing for block " +
                       std::to_string(owner_id));
      owner = found->second;
    }
    if (owner->meta.codec == compression::kCodecOrbitAlias) continue;
    if (owner->meta.amplitude_count != amps) continue;
    candidates.push_back({static_cast<std::size_t>(slot), owner_id, owner,
                          previous - alias_size});
  }
  if (!candidates.empty()) {
    std::vector<StateAmplitude> input(amps), owner_amps(amps), reconstructed(amps);
    context.synchronize();
    auto& manager = memory::MemoryManager::instance();
    for (const auto& candidate : candidates) {
      context.read_workspace_range(
          candidate.slot * amps, reinterpret_cast<std::byte*>(input.data()),
          amps * sizeof(StateAmplitude));
      const auto& owner = *candidate.owner;
      if (owner.payload.tier == MemoryTier::kDevice && owner.meta.payload_len) {
        context.upload_block_device(0, owner.meta, manager.device_read(owner.payload),
                                    owner.meta.payload_len);
      } else {
        context.upload_block(0, owner.meta,
                             reinterpret_cast<const std::byte*>(
                                 memory::block_payload_read(owner)),
                             owner.meta.payload_len);
      }
      context.decode_block(0, owner.meta);
      context.read_workspace_range(
          0, reinterpret_cast<std::byte*>(owner_amps.data()),
          amps * sizeof(StateAmplitude));
      for (std::uint64_t j = 0; j < amps; ++j) {
        const std::uint64_t source = j ^ cross_card.local_xor;
        reconstructed[j] = orbit_alias_table::rotate_alias_value(
            owner_amps[source],
            (candidate.owner_id << state.layout().block_qubits) | source,
            cross_card.mask.parity, cross_card.mask.phase);
      }
      auto quality = alias_block_quality(input.data(), reconstructed.data(), amps);
      if (quality.moments.nonfinite != 0) continue;
      compression::AliasProposal proposal;
      proposal.slot = static_cast<std::uint32_t>(candidate.slot);
      proposal.quality = quality;
      proposal.replacement = compression::OrbitAliasParams{
          candidate.owner_id, cross_card.mask.parity,
          static_cast<std::uint32_t>(cross_card.local_xor),
          static_cast<std::uint8_t>(cross_card.mask.phase)};
      proposal.saved_bytes = candidate.saved_bytes;
      proposals.push_back(std::move(proposal));
    }
  }
  return proposals;
}

// Stage-start global alias table: every Native R>1 stage gathers all
// (alias, owner, transform) records. The collective also runs for an empty
// table so all ranks follow the same protocol.
std::vector<orbit_alias_table::Record> build_alias_table(CompressedState& state) {
  return gather_orbit_alias_records(orbit_alias_table::records_of(state));
}

}  // namespace window_detail
}  // namespace compqsim
