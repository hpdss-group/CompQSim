#include "runtime/window_driver.hpp"
#include "runtime/window_driver_internal.hpp"
#include "runtime/window_costs.hpp"
#include "state/orbit_alias_owner.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/native_orbit_schedule.hpp"
#include "runtime/source_retirement.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compression/envelope_format.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/compression_env.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "compression/stage_fidelity.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"


namespace compqsim {
namespace {

bool supports_certified_compression(const Options& options) {
  return options.codec == compression::kCodecNative;
}

// Stage 完成不变量(契约构建):本地集合 == 该 Stage 分布描述的期望集合。
void verify_stage_distribution(const BlockGroupIterator& it,
                               const StageDistribution& distribution,
                               const CompressedState& state, std::uint64_t bpg,
                               int me) {
  std::set<BlockId> expected;
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (distribution.holder(id) == me) {
        expected.insert(id);
      }
    }
  }
  std::set<BlockId> held;
  state.for_each_held([&held](BlockId id, const compression::CompressedBlock&) {
    held.insert(id);
  });
  if (held != expected) {
    // 数量一致但集合不符 = "重复一个、遗漏一个"级别的破坏:必须逐集合核对。
    std::string detail;
    for (const BlockId id : held) {
      if (expected.find(id) == expected.end()) {
        detail += " unexpected " + std::to_string(id);
      }
    }
    for (const BlockId id : expected) {
      if (held.find(id) == held.end()) {
        detail += " missing " + std::to_string(id);
      }
    }
    throw_protocol("stage distribution invariant violated:" + detail);
  }
}


// ---- Window admission: independent width and prefetch reductions ----

compression::StageQuality reduce_quality(const std::vector<compression::BlockQuality>& blocks, std::uint64_t expected_blocks,
                                         const compression::NumericBound& bound) {
  // Five quality moments, followed by nonfinite and total block counts.
  std::array<double, 7> sums{};
  sums[6] = double(blocks.size());
  for (const auto& b : blocks) {
    sums[0] += b.moments.n;
    sums[1] += b.moments.o;
    sums[2] += b.moments.d_re;
    sums[3] += b.moments.d_im;
    sums[4] += b.moments.e;
    sums[5] += double(b.moments.nonfinite != 0);
  }
  communication::allreduce_sum_f64_span(sums.data(), sums.size());
  if (sums[6] != double(expected_blocks)) throw_protocol("incomplete stage quality summaries");
  const std::complex<double> projection = sums[0] > 0
      ? std::complex<double>(sums[2], sums[3]) / sums[0] : std::complex<double>{};
  double residual = 0.0;
  for (const auto& b : blocks) residual += compression::corrected_residual(b, projection, bound);
  residual = communication::allreduce_sum_f64(residual);
  compression::QualityMoments moments;
  moments.n = sums[0]; moments.o = sums[1];
  moments.d_re = sums[2]; moments.d_im = sums[3]; moments.e = sums[4];
  moments.nonfinite = sums[5] != 0;
  return compression::finish_quality(moments, residual, bound);
}

// Batch C: the natural group order is unchanged. A block is replaced by an
// owner reference only after the owner's encoded packet has been published
// and its reconstructed alias amplitudes have been measured against the

}  // namespace

using window_detail::StageMode;
using window_detail::build_alias_table;
using window_detail::fetch_owner_blocks;
using window_detail::run_window_pipeline;

StageOwnerPricing price_stage_owners(
    const std::vector<orbit_alias_table::Record>& alias_table,
    const StageDistribution& current, const StageDistribution& next, const CompressedState& state,
    const Options& options, const StateLayout& layout, std::uint32_t b, int me) {
  StageOwnerPricing pricing;
  // 请求在构造端按首次出现顺序去重一次:计价与后续定向传输读同一份
  // 序列,不再各自二次去重(传输端对窗内新 owner 请求仍保留防御去重)。
  std::set<std::pair<BlockId, int>> seen_requests;
  for (const auto& entry : alias_table) {
    const int executor = next.holder(entry.alias);
    if (current.holder(entry.owner) == executor) {
      // Locally served read: the executor reloads the owner from the
      // owner holder's source state, so retirement must gate on it.
      pricing.local_refs.emplace_back(entry.alias, entry.owner);
    } else {
      // Remote read: discharged by the targeted transfer below.
      if (seen_requests.insert({entry.owner, executor}).second)
        pricing.requests.emplace_back(entry.owner, executor);
    }
  }
  if (options.host_memory_budget_mb != 0 && !pricing.requests.empty()) {
    const std::uint64_t envelope = communication::kAliasEnvelopeBytes;
    const std::uint64_t cap =
        std::max(compression::max_encoded_bytes(options.codec, b),
                 layout.block_bytes());
    std::uint64_t increment = 0;
    for (const auto& [owner, requester] : pricing.requests) {
      const int holder = current.holder(owner);
      if (requester == me && holder != me) {
        increment += cross_card_transfer_charge(cap, envelope, true, false);
      } else if (holder == me && requester != me && state.is_held(owner)) {
        const auto& owner_block = state.read_held(owner);
        increment += cross_card_transfer_charge(
            owner_block.meta.payload_len, envelope, false,
            owner_block.payload.tier == MemoryTier::kDevice);
      }
    }
    pricing.increment = increment;
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    const std::uint64_t occupied =
        memory::MemoryManager::instance().host_usage().occupied_bytes();
    const std::uint64_t room = budget > occupied ? budget - occupied : 0;
    if (increment > room)
      pricing.error = "cross-card alias owner fetch exceeds the host budget";
  }
  return pricing;
}

namespace {

// 单 stage 准备结果(纯本地计算):模式、数值界、报价、别名调度与计价。
// 集体(阶段预订的 allreduce_and、取包交换)仍由驱动在原时点发起;
// cross_card.distribution 由驱动指回 next_distribution。
struct StagePreparation {
  compression::TrialProposal proposal;
  bool exact_fallback = false;
  std::optional<stage_fidelity::StageOffers> stage_offers;
  std::string offers_error;
  std::string stage_bound_error;
  std::uint64_t stage_bmax = 0;
  compression::NumericBound stage_numeric_bound;
  StageMode mode = StageMode::kRaw;
  std::optional<pauli_orbit::GroupSchedule> group_order;
  CrossCardAliasPlan cross_card;
  std::vector<std::pair<BlockId, BlockId>> alias_table_refs;
  std::vector<std::pair<BlockId, int>> stage_owner_requests;
  std::string stage_owner_error;
  std::uint64_t stage_owner_increment = 0;
};

StagePreparation prepare_stage(
    const ExecutionPlan& plan, const Stage& stage, std::size_t si, std::uint32_t b, int R,
    int me, bool native_codec, const compression::ErrorController& controller,
    const Options& options, CompressedState& state, const StageDistribution& current,
    const StageDistribution& next_distribution, const BlockGroupIterator& it,
    const pauli_orbit::Mask& orbit_mask,
    std::chrono::steady_clock::time_point& stage_start) {
  StagePreparation prepared;
  auto& proposal = prepared.proposal;
  proposal = native_codec ? controller.proposal() : compression::TrialProposal{};
  // Probe the certified stage quote before mode selection. When the
  // envelope cannot be constructed at this budget, run the exact stage
  // instead: delta (the cumulative loss limit) is retained and only tau is
  // zeroed. This is a pure function of the plan, options and the globally
  // reduced controller state, so every rank decides identically without a
  // new collective. Domain violations are deferred into the reservation
  // error path below, preserving the coordinated failure.
  // 阶段块上界与数值界只计算一次,供探针报价与阶段准入共用。计算
  // 失败记入 stage_bound_error:探针点转入 offers_error、准入点转入
  // reservation_error,原有协同报错时点与全体一致失败语义不变。
  try {
    prepared.stage_bmax = stage_block_bound(plan.layout, stage.inner, R);
    prepared.stage_numeric_bound =
        compression::numeric_bound(b, prepared.stage_bmax, R);
  } catch (const std::exception& error) {
    prepared.stage_bound_error = error.what();
  }
  if (native_codec && !proposal.exact) {
    try {
      if (!prepared.stage_bound_error.empty())
        throw std::logic_error(prepared.stage_bound_error);
      prepared.stage_offers = stage_fidelity::make_stage_offers(
          options.fidelity_error_budget, controller, proposal, plan.stages.size(),
          prepared.stage_numeric_bound);
      if (!prepared.stage_offers) {
        prepared.exact_fallback = true;
        proposal.exact = true;
        proposal.tau = 0.0;
        if (me == 0)
          std::fprintf(stderr,
                       "STAGE_EXACT_FALLBACK stage=%zu budget=%.17g delta=%.17g: "
                       "certified envelope not constructible\n",
                       si, options.fidelity_error_budget, proposal.delta);
      }
    } catch (const std::exception& error) {
      prepared.offers_error = error.what();
    }
  }
  prepared.mode = !native_codec ? StageMode::kRaw
                                : (proposal.exact ? StageMode::kNativeExact
                                                  : StageMode::kNativeLossy);
  auto& cross_card = prepared.cross_card;
  if (prepared.mode != StageMode::kRaw && orbit_mask.known && orbit_mask.flip) {
    const bool last_stage = si + 1 == plan.stages.size();
    pauli_orbit::GroupSchedule candidate(it, orbit_mask.flip);
    const std::uint32_t block_bits = it.layout().block_qubits;
    if ((R == 1 && block_bits == 16) ||
        (R > 1 && last_stage && candidate.group_xor() == 0)) {
      prepared.group_order.emplace(candidate);
    } else if (block_bits <= 16 && candidate.group_xor() != 0 &&
               options.fidelity_layout == FidelityLayout::kInterleaved &&
               (R > 1 || block_bits < 16)) {
      cross_card.active = true;
      cross_card.mask = orbit_mask;
      cross_card.group_xor = candidate.group_xor();
      cross_card.local_xor = candidate.local_xor();
      cross_card.block_xor = orbit_mask.flip >> b;
    }
  }
  // 阶段计时起点保持原位:探针不计入、计价计入(与拆分前一致)。
  stage_start = std::chrono::steady_clock::now();
  if (prepared.mode != StageMode::kRaw && R > 1) {
    const auto alias_table = build_alias_table(state);
    // The executor of the alias block's group this stage is the rank that
    // will reload it; fetch each remote owner only to that rank. The fetch
    // itself happens after the stage reservation below succeeds: the
    // cross-card host increment (new receive leases + frames coexist with
    // the still-held previous owners until replacement) is charged
    // against the host room first and folded into the existing collective
    // reservation instead of adding a new collective.
    StageOwnerPricing pricing = price_stage_owners(
        alias_table, current, next_distribution, state, options, plan.layout, b, me);
    prepared.alias_table_refs = std::move(pricing.local_refs);
    prepared.stage_owner_requests = std::move(pricing.requests);
    prepared.stage_owner_increment = pricing.increment;
    prepared.stage_owner_error = std::move(pricing.error);
  }
  return prepared;
}

// 阶段提交参数包(驱动在原时点组装;本函数内的集体仍按原序发起:
// 质量归约 -> 审计归约 -> 计数/时间归约 -> swap -> controller.commit
// -> session_barrier,顺序与拆分前一致)。
struct StageCommitParams {
  ExecutionContext& context;
  compression::ErrorController& controller;
  CompressedState& state;
  CompressedState& candidate;
  const compression::TrialProposal& proposal;
  bool exact_fallback;
  compression::NumericBound stage_bound;
  const ExecutionPlan& plan;
  RunStats& stats;
  std::size_t si;
  std::uint64_t block_bytes;
  float input_reconstruction_gain;
  bool norm_audit;
  const window_detail::StagePacketTotals& packet_totals;
  std::uint64_t native_before;
  std::uint64_t native_planes_before;
  double comp_before;
  double validation_before;
  std::chrono::steady_clock::time_point stage_start;
};

void commit_stage(const StageCommitParams& params) {
  auto& context = params.context;
  auto& controller = params.controller;
  auto& state = params.state;
  auto& candidate = params.candidate;
  const auto& proposal = params.proposal;
  const auto& plan = params.plan;
  auto& stats = params.stats;
  const std::size_t si = params.si;
  context.synchronize();

  auto quality_blocks = context.take_trial_quality();
  auto& manager = memory::MemoryManager::instance();
  const std::string quality_key = "trial-quality:" + std::to_string(candidate.storage_set());
  manager.note_external_host_usage(quality_key, quality_blocks.capacity() * sizeof(compression::BlockQuality));
  const auto raw_quality = reduce_quality(quality_blocks, plan.layout.num_blocks(), params.stage_bound);
  std::vector<compression::BlockQuality>().swap(quality_blocks);
  manager.note_external_host_usage(quality_key, 0);

  const auto limits = context.certified_stage_limits();
  const auto assessment = stage_fidelity::assess_stage(
      limits.value_or(stage_fidelity::CertifiedStageLimits{}), controller, proposal, raw_quality,
      plan.layout.num_blocks() * plan.layout.block_amplitudes(), proposal.exact || limits.has_value(),
      true);
  double audit_gate_log_ratio = 0.0;
  if (params.norm_audit) {
    double energies[2] = {0.0, 0.0};
    context.audit_take_gate_energies(energies[0], energies[1]);
    communication::allreduce_sum_f64_span(energies, 2);
    if (energies[0] > 0.0 && energies[1] > 0.0)
      audit_gate_log_ratio = std::log(energies[1] / energies[0]);
  }
  const auto& quality = assessment.quality;
  const auto gain = assessment.gain;
  if (assessment.use_gain) candidate.set_reconstruction_gain(gain);
  if (!assessment.accepted())
    throw_protocol("certified stage proof or final audit failed");

  CompressionTrialStats trial;
  trial.stage = si;
  trial.exact = proposal.exact;
  trial.exact_fallback = params.exact_fallback;
  trial.tau = proposal.tau;
  trial.relative_l2 = quality.relative_l2;
  trial.angle = quality.alpha;
  trial.log_norm = quality.log_norm;
  trial.unscaled_angle = raw_quality.alpha;
  trial.unscaled_log_norm = raw_quality.log_norm;
  trial.unscaled_relative_l2 = raw_quality.relative_l2;
  trial.input_reconstruction_gain = params.input_reconstruction_gain;
  trial.reconstruction_gain = gain;
  trial.norm_gain_active = assessment.use_gain;
  if (assessment.use_gain) {
    trial.norm_gain_alpha_roundoff = assessment.gain_quality.alpha_roundoff;
    trial.norm_gain_log_norm_lower = assessment.gain_quality.log_norm_lower;
    trial.norm_gain_log_norm_upper = assessment.gain_quality.log_norm_upper;
    trial.norm_gain_relative_l2_upper = assessment.gain_quality.relative_l2_upper;
  }
  trial.raw_bytes = plan.layout.num_blocks() * params.block_bytes;
  std::uint64_t counts[4] = {params.packet_totals.bytes, stats.native_compress_calls - params.native_before,
      stats.native_planes - params.native_planes_before, params.packet_totals.retained_streams};
  communication::allreduce_sum_u64_span(counts, 4);
  trial.state_metadata_bytes = candidate.state_metadata_bytes();
  trial.stored_bytes = counts[0] + trial.state_metadata_bytes;
  trial.native_compress_calls = counts[1];
  trial.native_encode_streams = counts[2];
  trial.native_planes = counts[3];
  if (params.norm_audit) {
    trial.gate_log_norm_ratio = audit_gate_log_ratio;
    trial.codec_log_norm_ratio = trial.log_norm;
  }
  double times[4] = {std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - params.stage_start).count(),
      stats.codec_compress_ms - params.comp_before, stats.codec_validation_ms - params.validation_before,
      params.packet_totals.max_bound};
  communication::allreduce_max_f64_span(times, 4);
  trial.wall_ms = times[0];
  trial.compression_ms = times[1];
  trial.validation_ms = times[2];

  std::swap(state, candidate);
  controller.commit(quality);
  communication::session_barrier();
  trial.cumulative_log_norm_lower = controller.used_log_norm_lower();
  trial.cumulative_log_norm_upper = controller.used_log_norm_upper();
  trial.certificate_lower = std::exp(controller.used_log_norm_lower()) *
                            std::pow(std::cos(controller.used_angle()), 2);
  trial.certificate_upper = std::exp(controller.used_log_norm_upper());
  stats.compression_trials.push_back(trial);
  stats.stage_storage.push_back({si, trial.raw_bytes, trial.stored_bytes});
  stats.encode_round_error_bounds.push_back(times[3]);
}

}  // namespace

StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                                      const Options& options, ExecutionContext& context,
                                      communication::BlockExchange& exchange,
                                      const WindowScheduler& scheduler,
                                      const compression::RuntimeSwitches& switches,
                                      const std::vector<pauli_orbit::Mask>* orbit_masks,
                                      std::complex<double>* common_phase, StageCaptureFn stage_capture,
                                       void* stage_capture_user) {
  validate_plan_for_execute(plan, state.layout(), options);
  // 运行时开关由 simulate 启动时从单一 env 捕获派生并透传:trace 路径在
  // 整个执行期间固定,各事件不再逐次 getenv(进程外修改 env 不影响在途
  // simulate),直调路径同样必须显式传入。
  const char* trace_path = switches.trace_path ? switches.trace_path->c_str() : nullptr;
  const bool norm_audit = switches.norm_audit;
  // Native capability matrix is validated once at simulate startup
  // (distributed_simulator); execute_distributed is only reached through it.

  [[maybe_unused]] const auto t0 = profile_now();
  const std::uint32_t b = plan.layout.block_qubits;
  const int R = state.shard_size();
  const int me = state.shard_rank();
  // scheduler 的 rank 域必须与状态分片一致(装配层保证;调度与分布描述
  // 共用 executor 公式,此处核对域大小)。
  if (scheduler.rank_count() != R) {
    throw std::invalid_argument("compqsim: execute_distributed: scheduler rank count (" +
                                std::to_string(scheduler.rank_count()) +
                                ") != state shard size (" + std::to_string(R) + ")");
  }
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  RunStats& stats = context.stats();

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  // Stage 内组不相交 ⇒ 窗口 N+1 的输入源仍是上一 Stage 的分布(未被本
  // Stage 更早窗口触碰),源推导因此静态可靠。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  // codec 合约由 Options::validate 保证仅 native/raw,故 native 与"受控"恒等;
  // 循环内每 stage 的确切语义由 StageMode 表达,不再层层派生布尔。
  const bool native_codec = supports_certified_compression(options);
  const auto strategy = options.fidelity_strategy;
  compression::ErrorController controller(native_codec ? options.fidelity_error_budget : 0.,
                                          plan.stages.size(), strategy);

  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const float input_reconstruction_gain = state.reconstruction_gain();
    const Stage& stage = plan.stages[si];
    const PreparedGateGroup prep(stage, b, common_phase);
    BlockGroupIterator it(plan.layout, stage.inner);
    const auto orbit_mask = orbit_masks ? orbit_masks->at(si) : pauli_orbit::Mask{};
    const std::uint64_t bpg = it.blocks_per_group();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);
    auto next_distribution = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
    std::chrono::steady_clock::time_point stage_start;
    // 阶段准备(纯本地):模式/数值界/报价/别名调度与计价;集体仍在下方
    // 预订与取包时点由驱动发起,stage_start 在计价前打点(见 prepare_stage)。
    StagePreparation prepared = prepare_stage(
        plan, stage, si, b, R, me, native_codec, controller, options, state, current,
        next_distribution, it, orbit_mask, stage_start);
    auto& proposal = prepared.proposal;
    const bool exact_fallback = prepared.exact_fallback;
    auto& stage_offers = prepared.stage_offers;
    auto& offers_error = prepared.offers_error;
    auto& stage_bound_error = prepared.stage_bound_error;
    const std::uint64_t stage_bmax = prepared.stage_bmax;
    const auto& stage_numeric_bound = prepared.stage_numeric_bound;
    const StageMode mode = prepared.mode;
    auto& group_order = prepared.group_order;
    auto& cross_card = prepared.cross_card;
    cross_card.distribution = &next_distribution;
    auto& alias_table_refs = prepared.alias_table_refs;
    auto& stage_owner_requests = prepared.stage_owner_requests;
    auto& stage_owner_error = prepared.stage_owner_error;
    const std::uint64_t stage_owner_increment = prepared.stage_owner_increment;
    compression::NumericBound stage_bound;
    std::unique_ptr<CompressedState> candidate;
    if (mode != StageMode::kRaw) {
      candidate = std::make_unique<CompressedState>(plan.layout, me, R,
                                                    communication::allocate_run_id());
      std::string reservation_error;
      try {
        if (!stage_owner_error.empty())
          throw std::logic_error(stage_owner_error);
        if (!stage_bound_error.empty())
          throw std::logic_error(stage_bound_error);
        std::uint64_t max_held = 0;
        for (int rank = 0; rank < R; ++rank)
          max_held = std::max(max_held, next_distribution.held_count(rank));
        if (stage_bmax < max_held)
          throw std::logic_error("stage block bound is below the distribution held_count");
        CompressionStageConfig stage_config;
        stage_config.stage = si;
        stage_config.held_blocks = next_distribution.held_count(me);
        stage_config.blocks_per_group = bpg;
        stage_config.rank_count = R;
        stage_config.exact = proposal.exact;
        stage_config.numeric_bound = stage_numeric_bound;
        stage_config.norm_audit = norm_audit;
        stage_bound = stage_config.numeric_bound;
        if (!offers_error.empty())
          throw std::logic_error(offers_error);
        if (!proposal.exact) {
          stage_config.offer = stage_offers->window;
          stage_config.affine = stage_offers->affine;
          stage_config.energy_lower_bound = std::exp(controller.used_log_norm_lower());
          stage_config.amplitudes = plan.layout.num_blocks() * plan.layout.block_amplitudes();
        }
        context.begin_compression_stage(stage_config);
        if (!stage_owner_fetch_admissible(stage_owner_increment, options))
          throw std::logic_error("cross-card alias owner fetch exceeds the host budget");
        if (!proposal.exact && !context.certified_stage_limits())
          throw std::logic_error("guarded stage was not initialized before window publication");
      } catch (const std::exception& error) {
        reservation_error = error.what();
      }
      if (!communication::allreduce_and(reservation_error.empty())) {
        throw UniformConfigError("stage quality reservation failed: " +
            (reservation_error.empty() ? std::string("peer rank resource limit") : reservation_error));
      }
    }
    CompressedState& destination = mode != StageMode::kRaw ? *candidate : state;
    if (mode != StageMode::kRaw && R > 1) {
      std::vector<compression::CompressedBlock> owners;
      if (!stage_owner_requests.empty())
        owners = fetch_owner_blocks(state, current, me, exchange, stage_owner_requests);
      context.replace_remote_alias_owners(std::move(owners));
    }
    const auto native_before = stats.native_compress_calls;
    const auto native_planes_before = stats.native_planes;
    const auto comp_before = stats.codec_compress_ms;
    const auto validation_before = stats.codec_validation_ms;
    const auto* attempt_order =
        group_order && mode == StageMode::kNativeLossy ? &*group_order : nullptr;
    if (orbit_masks) {
      context.configure_orbit_group_order(
          attempt_order ? orbit_mask : pauli_orbit::Mask{},
          attempt_order ? attempt_order->group_xor() : 0,
          attempt_order ? attempt_order->slot_xor() : 0,
          attempt_order ? attempt_order->local_xor() : 0);
    }
    context.configure_cross_card_alias(cross_card.active && mode == StageMode::kNativeLossy);
    const auto packet_totals = run_window_pipeline(
        it, prep, current, state, destination, options, context, exchange, scheduler,
        si, mode, attempt_order,
        cross_card.active && mode == StageMode::kNativeLossy ? &cross_card : nullptr,
        mode != StageMode::kRaw && R > 1 ? &alias_table_refs : nullptr, trace_path);

    if constexpr (kContractChecks) {
      verify_stage_distribution(it, next_distribution, destination, bpg, me);
    }
    if (mode != StageMode::kRaw) {
      StageCommitParams commit_params{context, controller, state, *candidate, proposal,
                                      exact_fallback, stage_bound, plan, stats, si, block_bytes,
                                      input_reconstruction_gain, norm_audit, packet_totals,
                                      native_before, native_planes_before, comp_before,
                                      validation_before, stage_start};
      commit_stage(commit_params);
    } else {
      stats.stage_storage.push_back({si, plan.layout.num_blocks() * block_bytes,
          plan.layout.num_blocks() * (block_bytes + compression::kEnvelopePrefixSize) +
              state.state_metadata_bytes()});
      stats.encode_round_error_bounds.push_back(0.0);
    }
    if (stage_capture) stage_capture(stage_capture_user, si, state);
    current = std::move(next_distribution);
    if constexpr (kProfiling) stats.stages++;
  }

  if constexpr (kProfiling) {
    stats.execute_wall_ms = ms_since(t0);
    // 池统计(本地值;口径见 RunStats 字段注释):执行尾采集,驱动级
    // 组合与 simulate 装配同源。
    auto& manager = memory::MemoryManager::instance();
    const memory::Accounting set_acc = manager.set_accounting(state.storage_set());
    stats.persistent_payload_bytes = set_acc.payload_bytes;
    stats.persistent_reserved_bytes = set_acc.reserved_in_use;
    const memory::Accounting host_all = manager.global_accounting(MemoryTier::kHost);
    stats.pool_idle_retained_bytes = host_all.reserved_idle_retained;
    const memory::Accounting device_all = manager.global_accounting(MemoryTier::kDevice);
    stats.device_resident_bytes = device_all.reserved_in_use;
    stats.device_spill_count = manager.device_spill_count();
    // OOM 恢复计量(进程累计;跨 rank 求和见 reduce_global_stats)。
    const memory::DeviceMeters meters = manager.device_meters(-1);
    stats.oom_events = meters.oom_events;
    stats.oom_recovered = meters.oom_recovered;
    stats.oom_spilled = meters.oom_spilled;
    stats.device_reuse_hits = meters.device_reuse_hits;
    stats.device_pool_peak_bytes = meters.device_retained_peak_bytes;
  }

  // 最终分布(空电路 = 初始轮转分布):交给结果构造,查询按持有者路由。
  return current;
}

}  // namespace compqsim
