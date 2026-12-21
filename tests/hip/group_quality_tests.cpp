// 组质量直索引契约测试:绑定配对、写入标记、空分片、零跳过偏移。
// 覆盖"预分配零值掩盖漏写"与"重复写"两类错误实现。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include <vector>
#include <stdexcept>
#include <unistd.h>

#include "backend/execution_context.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"
#include "compression/stage_fidelity.hpp"
#include "hip/support/group_harness.hpp"
#include "support/block_fixture.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"

namespace {

// Releases a process-global external-usage registration even when the
// enclosing REQUIRE throws; without this a failed case would leak phantom
// host usage into every later case in this binary.
struct ExternalUsageGuard {
  std::string key;
  ~ExternalUsageGuard() {
    compqsim::memory::MemoryManager::instance().note_external_host_usage(key, 0);
  }
};

struct ContextAndPlan {
  std::unique_ptr<compqsim::ExecutionContext> context;
  compqsim::ExecutionPlan plan;
  compqsim::Options options;
};

ContextAndPlan make_context_and_plan(std::uint64_t host_budget_mb = 0) {
  compqsim::Options options;
  options.device_id = 0;
  options.host_memory_budget_mb = host_budget_mb;
  options.codec = "native";
  options.block_qubits = 3;
  options.group_qubits = 4;
  const auto circuit = compqsim::CircuitBuilder(5).h(0).cnot(0, 4).build();
  auto planned = compqsim::plan(circuit, options, 1);
  return {compqsim::create_execution_context(options, planned, {}, compqsim::compression::RuntimeSwitches{}), std::move(planned), options};
}

std::unique_ptr<compqsim::ExecutionContext> make_context(
    std::uint64_t host_budget_mb = 0) {
  return make_context_and_plan(host_budget_mb).context;
}

compqsim::CompressionStageConfig exact_config(std::size_t held, std::uint64_t bpg, int ranks) {
  compqsim::CompressionStageConfig config;
  config.exact = true;
  config.held_blocks = held;
  config.blocks_per_group = bpg;
  config.rank_count = ranks;
  return config;
}

compqsim::CompressionStageConfig lossy_config(std::uint64_t block_qubits, std::size_t held,
                                              std::uint64_t bpg, int ranks,
                                              std::uint64_t amplitudes) {
  compqsim::CompressionStageConfig config;
  compqsim::compression::ErrorController controller(0.001, 1,
                                                    compqsim::FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE(!proposal.exact);
  config.exact = false;
  config.held_blocks = held;
  config.blocks_per_group = bpg;
  config.rank_count = ranks;
  config.numeric_bound = compqsim::compression::numeric_bound(
      static_cast<std::uint32_t>(block_qubits), held, ranks);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(
      0.001, controller, proposal, 1, config.numeric_bound);
  REQUIRE(offers.has_value());
  config.offer = offers->window;
  config.affine = offers->affine;
  config.energy_lower_bound = std::exp(controller.used_log_norm_lower());
  config.amplitudes = amplitudes;
  return config;
}

}  // namespace

TEST_CASE("exact stage: end_group catches an unwritten slice slot", "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(exact_config(4, 2, 1));
  context->begin_group(0);
  // 两槽均未写:直接结束必须抛错(漏写不能被预分配零值掩盖)。
  CHECK_THROWS_AS(context->end_group(), std::logic_error);
}

TEST_CASE("empty held rank: stage begins and takes empty quality", "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(exact_config(0, 2, 2));
  const auto quality = context->take_trial_quality();
  CHECK(quality.empty());
}

TEST_CASE("lossy zero-skip: duplicate writes throw and offsets are group-local",
          "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(lossy_config(3, 4, 2, 1, 32));
  context->write_zero_quality(1, 2);  // 组 1 的两槽(物理下标 2,3)
  // 同一组同一槽重复写被标记拒绝。
  CHECK_THROWS_AS(context->write_zero_quality(1, 1), std::logic_error);
  // 组 0 两槽仍未写:绑定后结束必须检出缺口(证明零写落在组 1 切片而非组 0)。
  context->begin_group(0);
  CHECK_THROWS_AS(context->end_group(), std::logic_error);
}

TEST_CASE("lossy groups without alias: begin/end pairing across consecutive groups",
          "[group-quality]") {
  // 未配置 orbit 掩码(alias 关闭)时每组仍须建账并配对结束:
  // 第二组 begin 不得被第一组的悬挂绑定或快照卡住。
  auto context = make_context();
  context->begin_compression_stage(lossy_config(3, 4, 2, 1, 32));
  context->begin_group(0);
  context->write_zero_quality(0, 2);
  context->end_group();
  context->begin_group(1);
  // 第二组直接编码路径须读到活跃快照(无快照回退已删除),此处以零写完成组。
  context->write_zero_quality(1, 2);
  context->end_group();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 4);
  for (const auto& block : quality) CHECK(block.moments.n == 0.0);
}

TEST_CASE("lossy begin_group failure preserves an existing group binding",
          "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(lossy_config(3, 4, 2, 1, 32));
  context->begin_group(0);
  // A second begin while group 0 is bound must fail without clearing group 0.
  CHECK_THROWS_AS(context->begin_group(1), std::logic_error);
  context->write_zero_quality(0, 2);
  context->end_group();
  context->begin_group(1);
  context->write_zero_quality(1, 2);
  context->end_group();
  CHECK(context->take_trial_quality().size() == 4);
}

TEST_CASE("lossy encode without begin_group throws instead of reading stage balance",
          "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(lossy_config(3, 4, 2, 1, 32));
  // planar_window_budget 在编码准备时读组快照:缺快照为契约错误,不得静默回退。
  CHECK_THROWS_AS(context->encode_block(0, 3), std::logic_error);
}

TEST_CASE("encode slot outside the bound group fails immediately, next group still writes",
          "[group-quality]") {
  auto context = make_context();
  context->begin_compression_stage(lossy_config(3, 4, 2, 1, 32));
  context->begin_group(0);
  // 槽 2 在组 0(bpg=2)之外:提交编码前即拒,不得串入组 1 槽 0。
  CHECK_THROWS_AS(context->encode_block(2, 3), std::logic_error);
  context->write_zero_quality(0, 2);
  context->end_group();
  // 合法的下一组仍可写入并完整收尾。
  context->begin_group(1);
  context->write_zero_quality(1, 2);
  context->end_group();
  CHECK(context->take_trial_quality().size() == 4);
}

TEST_CASE("lossy actual encodes across two groups without alias", "[group-quality]") {
  // 走真实编码与逐批结算:两组经 GroupOperation 实际编码(非零写代笔),
  // 每组 end_group 提交后下一组 begin 须读到已提交余额且不卡绑定。
  auto made = make_context_and_plan();
  auto& context = *made.context;
  const auto& layout = made.plan.layout;
  const auto& stage = made.plan.stages.front();
  std::vector<compqsim::StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = {0.1f * float(int(i % 3) - 1), 0.05f * float(i % 2)};
  compqsim::CompressedState state(layout, 0, 1);
  const auto meta = compqsim::test::raw_meta(layout);
  for (std::uint64_t k = 0; k < state.initial_block_count(); ++k) {
    const auto id = state.initial_block_id(k);
    state.publish(compqsim::memory::make_block(
        id, meta, values.data() + id * layout.block_amplitudes(), meta.payload_len));
  }
  const compqsim::BlockGroupIterator it(layout, stage.inner);
  const compqsim::PreparedGateGroup prep(stage, layout.block_qubits);
  context.begin_compression_stage(
      lossy_config(layout.block_qubits, layout.num_blocks(), it.blocks_per_group(), 1,
                   layout.num_blocks() * layout.block_amplitudes()));
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    auto outputs = compqsim::test::run_group_to_completion(prep, it, g, made.options, context,
                                                           state);
    REQUIRE(outputs.size() == it.blocks_per_group());
    for (const auto& block : outputs)
      CHECK(block.meta.representation != compqsim::compression::Representation::kRaw);
  }
  CHECK(context.take_trial_quality().size() == layout.num_blocks());
}

TEST_CASE("second same-size stage reuses retained written-marker capacity at critical budget",
          "[group-quality]") {
  constexpr std::uint64_t kBudgetMb = 64;
  constexpr std::size_t kHeld = 128;
  auto context = make_context(kBudgetMb);
  const auto config = lossy_config(3, kHeld, 2, 1, 32);
  context->begin_compression_stage(config);
  for (std::uint64_t g = 0; g < kHeld / 2; ++g) context->write_zero_quality(g, 2);
  REQUIRE(context->take_trial_quality().size() == kHeld);
  // take 后:质量向量已移出(容量 0),标记向量保留容量 128 且计入已占用。
  // 用外部填充把剩余额度精确压到只够质量数组:按缺口计费须通过,
  // 按两数组全尺寸计费(多收 128 B)必被拒。
  auto& manager = compqsim::memory::MemoryManager::instance();
  const std::uint64_t budget = kBudgetMb << 20;
  const std::uint64_t occupied = manager.host_usage().occupied_bytes();
  const std::uint64_t quality_bytes =
      std::uint64_t(kHeld) * sizeof(compqsim::compression::BlockQuality);
  REQUIRE(occupied + quality_bytes <= budget);
  const std::string filler_key = "group-quality-budget-inflator";
  const ExternalUsageGuard guard{filler_key};
  manager.note_external_host_usage(filler_key, budget - occupied - quality_bytes);
  REQUIRE_NOTHROW(context->begin_compression_stage(config));
  manager.note_external_host_usage(filler_key, 0);
  for (std::uint64_t g = 0; g < kHeld / 2; ++g) context->write_zero_quality(g, 2);
  CHECK(context->take_trial_quality().size() == kHeld);
}

TEST_CASE("growing stage charges the full new buffer at critical budget", "[group-quality]") {
  // 标记数组 128→256 扩容:assign 峰值期新旧缓冲同时存活,须按完整新缓冲
  // (256B)计费而非缺口(128B)。剩余额度只够缺口口径时必须被拒,够全额时通过。
  constexpr std::uint64_t kBudgetMb = 64;
  auto context = make_context(kBudgetMb);
  auto& manager = compqsim::memory::MemoryManager::instance();
  const std::uint64_t budget = kBudgetMb << 20;
  const std::string filler_key = "group-quality-growth-inflator";
  context->begin_compression_stage(lossy_config(3, 128, 2, 1, 32));
  for (std::uint64_t g = 0; g < 64; ++g) context->write_zero_quality(g, 2);
  REQUIRE(context->take_trial_quality().size() == 128);
  const std::uint64_t quality_full =
      std::uint64_t(256) * sizeof(compqsim::compression::BlockQuality);
  {
    manager.reclaim_idle(false);  // 先排空空闲池,避免准入重试回收掩盖临界量
    const std::uint64_t occupied = manager.host_usage().occupied_bytes();
    const std::uint64_t delta_total = quality_full + 128;  // 旧缺口口径(低估)
    REQUIRE(occupied + delta_total <= budget);
    manager.note_external_host_usage(filler_key, budget - occupied - delta_total);
    CHECK_THROWS_AS(context->begin_compression_stage(lossy_config(3, 256, 2, 1, 32)),
                    std::invalid_argument);
  }
  {
    manager.note_external_host_usage(filler_key, 0);
    manager.reclaim_idle(false);
    const std::uint64_t occupied = manager.host_usage().occupied_bytes();
    const std::uint64_t full_total = quality_full + 256;  // 新全额口径
    REQUIRE(occupied + full_total <= budget);
    manager.note_external_host_usage(filler_key, budget - occupied - full_total);
    REQUIRE_NOTHROW(context->begin_compression_stage(lossy_config(3, 256, 2, 1, 32)));
  }
  manager.note_external_host_usage(filler_key, 0);
  for (std::uint64_t g = 0; g < 128; ++g) context->write_zero_quality(g, 2);
  CHECK(context->take_trial_quality().size() == 256);
}

TEST_CASE("nine-nonzero block is rejected at nomination and falls back exact",
          "[group-quality]") {
  // 复现输入(远程 quote_probe):b=16、预算 1e-8、8 个稀疏主项 + 1 个微小尾项。
  // 方案 B:第九个非零使精确稀疏在提名期即被拒(不再有近似模板被
  // 账本拒绝的路径);已报价 generic 包恰准备一次,最终零误差 Raw 包。
  constexpr std::size_t n = 65536;
  compqsim::Options options;
  options.device_id = 0;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = 16;
  options.fidelity_error_budget = 1e-8;
  const auto planned =
      compqsim::plan(compqsim::CircuitBuilder(16).h(0).build(), options, 1);
  auto context = compqsim::create_execution_context(options, planned, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::compression::ErrorController controller(1e-8, 1,
                                                    compqsim::FidelityStrategy::kTriangle);
  const auto trial = controller.proposal();
  compqsim::CompressionStageConfig config;
  config.stage = 0;
  config.exact = false;
  config.held_blocks = 1;
  config.blocks_per_group = 1;
  config.rank_count = 1;
  config.numeric_bound = compqsim::compression::numeric_bound(16, 1, 1);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(
      1e-8, controller, trial, 1, config.numeric_bound);
  REQUIRE(offers.has_value());
  config.offer = offers->window;
  config.affine = offers->affine;
  config.amplitudes = n;
  config.energy_lower_bound = 1.0;

  std::vector<compqsim::StateAmplitude> values(n);
  std::mt19937 rng(7);
  for (int i = 0; i < 8; ++i) {
    const auto at = rng() % n;
    values[at] = {float(int(rng() % 129) - 64) / 64.f, float(int(rng() % 129) - 64) / 64.f};
  }
  double energy = 0;
  for (const auto& v : values) energy += std::norm(v);
  for (auto& v : values) v *= float(1.0 / std::sqrt(energy));
  values[n - 1] = {float(std::sqrt((1.0 - config.offer.norm_lo) * 0.5)), 0.f};

  compqsim::compression::BlockMeta meta;
  meta.amplitude_count = n;
  meta.payload_len = n * sizeof(compqsim::StateAmplitude);
  std::vector<std::byte> payload(meta.payload_len);
  context->begin_compression_stage(config);
  context->upload_block(0, meta, reinterpret_cast<const std::byte*>(values.data()),
                        meta.payload_len);
  context->decode_block(0, meta);
  context->begin_group(0);
  const compqsim::BlockId ids[1] = {0};
  int calls = 0;
  context->prepare_group_encode_batch_for_ids(
      0, 1, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
  const auto encoded = context->encode_block(0, 16);
  context->persist(encoded, encoded.meta.payload_len ? payload.data() : nullptr, payload.size());
  context->end_group();
  // 计数经结构化访问器读取(take_trial_quality 会复位 stock/rejected 计数)。
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 1);
  CHECK(quality[0].moments.e == 0.0);
  CHECK(encoded.meta.representation == compqsim::compression::Representation::kRaw);
  CHECK(calls == 1);  // after_submit 恰好一次
  CHECK(counters.budget_windows == 1);
  CHECK(counters.stock_prepared == 1);
  CHECK(counters.stock_committed == 1);
  CHECK(counters.stock_discarded == 0);
}

namespace {

compqsim::CompressionStageConfig make_b16_config(double budget, std::uint64_t held,
                                                 std::uint64_t bpg, std::size_t n) {
  compqsim::compression::ErrorController controller(budget, 1,
                                                    compqsim::FidelityStrategy::kTriangle);
  const auto trial = controller.proposal();
  compqsim::CompressionStageConfig config;
  config.stage = 0;
  config.exact = false;
  config.held_blocks = held;
  config.blocks_per_group = bpg;
  config.rank_count = 1;
  config.numeric_bound = compqsim::compression::numeric_bound(
      16, static_cast<std::size_t>(held), 1);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(
      budget, controller, trial, 1, config.numeric_bound);
  REQUIRE(offers.has_value());
  config.offer = offers->window;
  config.affine = offers->affine;
  config.amplitudes = n;
  config.energy_lower_bound = 1.0;
  return config;
}

compqsim::StageProductPrior coset_product_prior(unsigned bits, std::uint64_t support_mask,
                                                 std::uint64_t support_value) {
  compqsim::StageProductPrior prior;
  prior.present = true;
  prior.block_qubits = bits;
  prior.support_mask = support_mask;
  prior.support_value = support_value;
  const std::uint64_t low = (std::uint64_t{1} << bits) - 1;
  prior.free_mask = low & ~support_mask;
  prior.bits.assign(bits, compqsim::ProductBitPrior{});
  const std::complex<double> quarters[3] = {{0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
  for (unsigned bit = 0; bit < bits; ++bit) {
    auto& row = prior.bits[bit];
    row.valid = true;
    if (support_mask & (std::uint64_t{1} << bit)) {
      const bool value = (support_value & (std::uint64_t{1} << bit)) != 0;
      row.a = value ? std::complex<double>{0.0, 0.0} : std::complex<double>{1.0, 0.0};
      row.b = value ? std::complex<double>{1.0, 0.0} : std::complex<double>{0.0, 0.0};
    } else {
      row.a = {1.0, 0.0};
      row.b = bit < 3 ? quarters[bit] : std::complex<double>{1.0, 0.0};
    }
  }
  return prior;
}

std::unique_ptr<compqsim::ExecutionContext> make_b16_context(
    double budget, unsigned qubits, unsigned group_qubits,
    std::vector<compqsim::StageProductPrior> hints = {}) {
  compqsim::Options options;
  options.device_id = 0;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = group_qubits;
  options.fidelity_error_budget = budget;
  auto builder = compqsim::CircuitBuilder(int(qubits)).h(0);
  if (qubits > 16) builder = builder.cnot(0, 16);  // span both blocks: 2-slot workspace
  const auto planned = compqsim::plan(builder.build(), options, 1);
  return compqsim::create_execution_context(options, planned, std::move(hints),
                                            compqsim::compression::RuntimeSwitches{});
}

void upload_raw_block(compqsim::ExecutionContext& context, std::uint64_t rank,
                      const std::vector<compqsim::StateAmplitude>& values) {
  compqsim::compression::BlockMeta meta;
  meta.amplitude_count = static_cast<std::uint32_t>(values.size());
  meta.payload_len = static_cast<std::uint32_t>(values.size() * sizeof(compqsim::StateAmplitude));
  context.upload_block(rank, meta, reinterpret_cast<const std::byte*>(values.data()),
                       meta.payload_len);
  context.decode_block(rank, meta);
}

std::vector<compqsim::StateAmplitude> phase_pattern(
    std::size_t n, long double tail_amplitude = 0.L) {
  // Exact quarter-turn Product sample (see structure_candidate_tests):
  // rotations are sign/permutation only, so the packet decodes to
  // these values exactly. No renormalization (index ratios only).
  const auto quarter_turn = [](std::complex<float> v, unsigned quarters) {
    switch (quarters & 3u) {
      case 1: return std::complex<float>{-v.imag(), v.real()};
      case 2: return std::complex<float>{-v.real(), -v.imag()};
      case 3: return std::complex<float>{v.imag(), -v.real()};
      default: return v;
    }
  };
  std::vector<std::complex<float>> values(n, {0.f, 0.f});
  for (std::size_t i = 0; i < n; ++i) {
    if ((i & 0xFFF0u) != 0x1230u) continue;
    std::complex<float> v{0.75f, 0.25f};
    const unsigned quarters[3] = {1u, 2u, 3u};
    for (unsigned bit = 0; bit < 3; ++bit)
      if (i & (1u << bit)) v = quarter_turn(v, quarters[bit]);
    values[i] = v;
  }
  std::vector<compqsim::StateAmplitude> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = {values[i].real(), values[i].imag()};
  if (tail_amplitude > 0.L) out[n - 1] = {float(tail_amplitude), 0.f};
  return out;
}

}  // namespace

TEST_CASE("all-zero window submits no generic streams", "[group-quality]") {
  constexpr std::size_t n = 65536;
  auto context = make_b16_context(1e-8, 16, 16);
  const auto config = make_b16_config(1e-8, 1, 1, n);
  const std::vector<compqsim::StateAmplitude> values(n);
  std::vector<std::byte> payload(n * sizeof(compqsim::StateAmplitude));
  context->begin_compression_stage(config);
  upload_raw_block(*context, 0, values);
  context->begin_group(0);
  const compqsim::BlockId ids[1] = {0};
  int calls = 0;
  context->prepare_group_encode_batch_for_ids(
      0, 1, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
  const auto encoded = context->encode_block(0, 16);
  context->persist(encoded, encoded.meta.payload_len ? payload.data() : nullptr, payload.size());
  context->end_group();
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 1);
  CHECK(encoded.meta.representation == compqsim::compression::Representation::kZero);
  CHECK(encoded.meta.payload_len == 0);
  CHECK(calls == 1);
  CHECK(counters.budget_windows == 1);
  CHECK(counters.stock_prepared == 0);
  CHECK(counters.stock_committed == 0);
  CHECK(context->stats().native_batched_encode_streams == 0);
}

TEST_CASE("inexact product is rejected at nomination and generic packet is reused",
          "[group-quality]") {
  // Product 图案带大幅尾项:精确拟合不成立,单块有损判据(tiny-budget)
  // 同样拒绝,提名期无 Product 候选;Generic 应恰准备一次并复用其结果,
  // 最终零误差包。
  constexpr std::size_t n = 65536;
  const auto prior = coset_product_prior(16, 0xFFF0, 0x1230);
  auto context = make_b16_context(1e-8, 16, 16, {prior});
  const auto config = make_b16_config(1e-8, 1, 1, n);
  const auto values = phase_pattern(n, 0.5L);
  std::vector<std::byte> payload(n * sizeof(compqsim::StateAmplitude));
  context->begin_compression_stage(config);
  upload_raw_block(*context, 0, values);
  context->begin_group(0);
  const compqsim::BlockId ids[1] = {0};
  int calls = 0;
  context->prepare_group_encode_batch_for_ids(
      0, 1, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
  const auto encoded = context->encode_block(0, 16);
  context->persist(encoded, encoded.meta.payload_len ? payload.data() : nullptr, payload.size());
  context->end_group();
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 1);
  CHECK(quality[0].moments.e == 0.0);
  CHECK(encoded.meta.representation == compqsim::compression::Representation::kRaw);
  CHECK(calls == 1);
  CHECK(counters.stock_prepared == 1);
  CHECK(counters.stock_committed == 1);
  CHECK(counters.stock_discarded == 0);
}

TEST_CASE("real and product window keeps exact generic comparison", "[group-quality]") {
  // Real 与 Product 同窗:Product 包(184B)不能凭下界直胜,首选仍需
  // Generic 比价,故首轮按完整掩码备包恰一次(仅 Real 待比价时才会
  // 跳过);两块均按槽位精确字节选择并整窗结算通过。
  constexpr std::size_t n = 65536;
  const auto prior = coset_product_prior(16, 0xFFF0, 0x1230);
  auto context = make_b16_context(0.001, 17, 17, {prior});
  const auto config = make_b16_config(0.001, 2, 2, n);
  std::vector<compqsim::StateAmplitude> real_values(n);
  double energy = 0;
  for (std::size_t i = 0; i < n; ++i) {
    real_values[i] = {float(int(i % 13) - 6) / 64.f, 0.f};
    energy += std::norm(std::complex<double>(real_values[i]));
  }
  for (auto& v : real_values) v *= float(1.0 / std::sqrt(energy));
  const auto phase_values = phase_pattern(n);
  std::vector<std::byte> payload0(n * sizeof(compqsim::StateAmplitude));
  std::vector<std::byte> payload1(n * sizeof(compqsim::StateAmplitude));
  context->begin_compression_stage(config);
  upload_raw_block(*context, 0, real_values);
  upload_raw_block(*context, 1, phase_values);
  context->begin_group(0);
  const compqsim::BlockId ids[2] = {0, 1};
  int calls = 0;
  context->prepare_group_encode_batch_for_ids(
      0, 2, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
  const auto encoded_real = context->encode_block(0, 16);
  context->persist(encoded_real,
                    encoded_real.meta.payload_len ? payload0.data() : nullptr, payload0.size());
  const auto encoded_phase = context->encode_block(1, 16);
  context->persist(encoded_phase,
                    encoded_phase.meta.payload_len ? payload1.data() : nullptr, payload1.size());
  context->end_group();
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 2);
  CHECK(calls == 1);
  CHECK(counters.stock_prepared == 1);
  CHECK(counters.stock_committed == 1);
  CHECK(context->stats().native_batched_encode_streams > 0);
  // Both structure facts must exist and win their exact comparisons:
  // Real for the dense pure-real block, exact Product template for the product block.
  CHECK(encoded_real.meta.representation == compqsim::compression::Representation::kReal);
  CHECK(encoded_phase.meta.representation ==
        compqsim::compression::Representation::kStructural);
}

TEST_CASE("interleaved contexts keep gate-plan hits separate", "[hip][executor][stats]") {
  // 两上下文交替派发后各自同步:命中计数按上下文归属,不再按 drain 时刻串账。
  auto a = make_context_and_plan();
  auto b = make_context_and_plan();
  const auto circuit = compqsim::CircuitBuilder(5).h(0).build();
  const auto gates = compqsim::prepare_gates(circuit.ops, 5);
  REQUIRE(!gates.empty());
  const auto total_hits = [](const compqsim::RunStats& stats) {
    const auto& h = stats.gate_plan_hits;
    return h.phase + h.permutation + h.counted + h.axial + h.plain + h.mapped + h.duo +
           h.perm_mix + h.single;
  };
  std::uint32_t ws_qubits = 0;
  for (std::uint64_t amps = a.context->workspace_amplitudes(); amps > 1; amps >>= 1)
    ++ws_qubits;
  a.context->apply_gates_ws(gates.data(), gates.size(), ws_qubits);
  b.context->apply_gates_ws(gates.data(), gates.size(), ws_qubits);
  a.context->apply_gates_ws(gates.data(), gates.size(), ws_qubits);
  a.context->synchronize();
  b.context->synchronize();
  CHECK(total_hits(a.context->stats()) == 2 * gates.size());
  CHECK(total_hits(b.context->stats()) == gates.size());
}



TEST_CASE("selected real falls back to its prepared generic without reprepare",
          "[group-quality]") {
  // Two windows in one group (b=16, four slots). Window 1 is exact
  // Constant blocks that earn ledger credit. Window 2's dense
  // pure-real block first wins Real (its own subset allowance spends
  // the incoming credit a second time), the preferred window then
  // fails certification, and the fixed rung replaces Real with the
  // Generic packet already prepared for the exact byte comparison:
  // exactly one Generic preparation across the whole group, no
  // discard, and both windows settle once each.
  constexpr std::size_t n = 65536;
  compqsim::Options options;
  options.device_id = 0;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.fidelity_error_budget = 0.001;
  auto builder = compqsim::CircuitBuilder(18).h(0).cnot(0, 16).cnot(1, 17);
  const auto planned = compqsim::plan(builder.build(), options, 1);
  auto context = compqsim::create_execution_context(
      options, planned, {}, compqsim::compression::RuntimeSwitches{});
  auto config = make_b16_config(0.001, 4, 4, n);
  config.offer.direction = 0.1;
  config.affine.direction = 0.05L;
  config.affine.slope = 0.1L;
  std::vector<compqsim::StateAmplitude> const_values(n, {0.002f, 0.f});
  std::vector<compqsim::StateAmplitude> real_values(n), complex_values(n);
  double e0 = 0, e1 = 0;
  for (std::size_t i = 0; i < n; ++i) {
    real_values[i] = {float(int(i % 13) - 6) / 64.f, 0.f};
    e0 += std::norm(std::complex<double>(real_values[i]));
    complex_values[i] = {float(int(i % 13) - 6) / 64.f, float(int(i % 7) - 3) / 128.f};
    e1 += std::norm(std::complex<double>(complex_values[i]));
  }
  for (auto& v : real_values) v *= float(1.0 / std::sqrt(e0));
  for (auto& v : complex_values) v *= float(1.0 / std::sqrt(e1));
  std::vector<std::byte> payload(n * sizeof(compqsim::StateAmplitude));
  context->begin_compression_stage(config);
  upload_raw_block(*context, 0, const_values);
  upload_raw_block(*context, 1, const_values);
  upload_raw_block(*context, 2, real_values);
  upload_raw_block(*context, 3, complex_values);
  context->begin_group(0);
  int calls = 0;
  struct EncodedPair {
    compqsim::EncodedResult first;
    compqsim::EncodedResult second;
  };
  const auto run_window = [&](std::uint64_t first) {
    const compqsim::BlockId ids[2] = {first, first + 1};
    context->prepare_group_encode_batch_for_ids(
        first, 2, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
    EncodedPair out;
    out.first = context->encode_block(first, 16);
    context->persist(out.first,
                     out.first.meta.payload_len ? payload.data() : nullptr, payload.size());
    out.second = context->encode_block(first + 1, 16);
    context->persist(out.second,
                     out.second.meta.payload_len ? payload.data() : nullptr, payload.size());
    return out;
  };
  const auto w0 = run_window(0);
  const auto w1 = run_window(2);
  context->end_group();
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 4);
  // Window 1: exact Constant winners, no Generic preparation at all.
  CHECK(w0.first.meta.representation ==
        compqsim::compression::Representation::kStructural);
  CHECK(w0.second.meta.representation ==
        compqsim::compression::Representation::kStructural);
  CHECK(quality[0].moments.e == 0.0);
  CHECK(quality[1].moments.e == 0.0);
  // Window 2: the Real slot's final packet is the prepared Generic
  // (Quantized), not the Real projection that failed certification.
  CHECK(w1.first.meta.representation ==
        compqsim::compression::Representation::kQuantized);
  CHECK(w1.second.meta.representation ==
        compqsim::compression::Representation::kQuantized);
  CHECK(quality[2].moments.e > 0.0);
  CHECK(quality[3].moments.e > 0.0);
  // Exactly one Generic preparation (the round-1 comparison batch,
  // reused by the fallback), committed once, never discarded; the
  // successor callback fired once per window.
  CHECK(counters.stock_prepared == 1);
  CHECK(counters.stock_committed == 1);
  CHECK(counters.stock_discarded == 0);
  CHECK(counters.budget_windows == 2);
  CHECK(calls == 2);
}




TEST_CASE("reprepare refreshes generic quotes for already-generic slots",
          "[group-quality]") {
  // One b=18 window, four slots: direct-win Real (nine spikes, packet
  // below the generic lower bound, so no round-1 Generic), a dense
  // Real that wins its exact comparison, a plain Generic slot, and a
  // Zero slot. The preferred window fails certification; the direct
  // Real has no Generic alternative, so the fallback reprepares once
  // with mask {preferred Generic} U {preferred Real} = all three
  // lossy slots. The reprepare re-encodes the already-Generic slot
  // with fresh dither draws — certification and writeback must both
  // consume the refreshed quote, never the round-1 bytes (regression:
  // stale expected_bytes threw "native byte quote disagrees").
  constexpr std::size_t n = 262144;
  compqsim::Options options;
  options.device_id = 0;
  options.codec = "native";
  options.block_qubits = 18;
  options.group_qubits = 20;
  options.fidelity_error_budget = 0.001;
  auto builder = compqsim::CircuitBuilder(20).h(0).cnot(0, 18).cnot(1, 19);
  const auto planned = compqsim::plan(builder.build(), options, 1);
  auto context = compqsim::create_execution_context(
      options, planned, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::compression::ErrorController controller(0.001, 1,
                                                    compqsim::FidelityStrategy::kTriangle);
  const auto trial = controller.proposal();
  compqsim::CompressionStageConfig config;
  config.stage = 0;
  config.exact = false;
  config.held_blocks = 4;
  config.blocks_per_group = 4;
  config.rank_count = 1;
  config.numeric_bound = compqsim::compression::numeric_bound(18, 4, 1);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(
      0.001, controller, trial, 1, config.numeric_bound);
  REQUIRE(offers.has_value());
  config.offer = offers->window;
  config.affine = offers->affine;
  config.amplitudes = n;
  config.energy_lower_bound = 11000.0;
  config.offer.direction = 0.9;
  config.affine.direction = 0.8L;
  config.affine.slope = 1.6L;
  std::vector<compqsim::StateAmplitude> direct_values(n, {0.f, 0.f});
  for (unsigned k = 0; k < 9; ++k) direct_values[1000 * k] = {1.f, 0.f};
  std::vector<compqsim::StateAmplitude> dense_real(n), complex_values(n);
  double e0 = 0, e1 = 0;
  for (std::size_t i = 0; i < n; ++i) {
    dense_real[i] = {float(int(i % 13) - 6) / 64.f, 0.f};
    e0 += std::norm(std::complex<double>(dense_real[i]));
    complex_values[i] = {float(int(i % 13) - 6) / 64.f, float(int(i % 7) - 3) / 128.f};
    e1 += std::norm(std::complex<double>(complex_values[i]));
  }
  for (auto& v : dense_real) v *= float(105.0 / std::sqrt(e0));
  for (auto& v : complex_values) v *= float(1.0 / std::sqrt(e1));
  std::vector<compqsim::StateAmplitude> zeros(n, {0.f, 0.f});
  std::vector<std::byte> payload(n * sizeof(compqsim::StateAmplitude));
  context->begin_compression_stage(config);
  upload_raw_block(*context, 0, direct_values);
  upload_raw_block(*context, 1, dense_real);
  upload_raw_block(*context, 2, complex_values);
  upload_raw_block(*context, 3, zeros);
  context->begin_group(0);
  const compqsim::BlockId ids[4] = {0, 1, 2, 3};
  int calls = 0;
  context->prepare_group_encode_batch_for_ids(
      0, 4, ids, [](void* state) { ++*static_cast<int*>(state); }, &calls);
  compqsim::EncodedResult enc[4];
  for (unsigned i = 0; i < 4; ++i) {
    enc[i] = context->encode_block(i, 18);
    context->persist(enc[i], enc[i].meta.payload_len ? payload.data() : nullptr, payload.size());
  }
  context->end_group();
  const auto counters = context->compression_counters();
  const auto quality = context->take_trial_quality();
  REQUIRE(quality.size() == 4);
  // Both Real slots were replaced by their reprepared Generic packets;
  // the already-Generic slot consumed the refreshed packet/quote.
  CHECK(enc[0].meta.representation == compqsim::compression::Representation::kQuantized);
  CHECK(enc[1].meta.representation == compqsim::compression::Representation::kQuantized);
  CHECK(enc[2].meta.representation == compqsim::compression::Representation::kQuantized);
  CHECK(enc[3].meta.representation == compqsim::compression::Representation::kZero);
  CHECK(quality[1].moments.e > 0.0);
  CHECK(quality[2].moments.e > 0.0);
  CHECK(quality[3].moments.e == 0.0);
  // Round-1 preparation plus exactly one reprepare (discarding the
  // round-1 batch), committed once; one callback, one settlement.
  CHECK(counters.stock_prepared == 2);
  CHECK(counters.stock_committed == 1);
  CHECK(counters.stock_discarded == 1);
  CHECK(counters.budget_windows == 1);
  CHECK(calls == 1);
}
