// SimulationResult 实现:结果拥有最终编码状态,按需解码查询。
// 查询解码资源由结果延迟创建/持有(D3 起 hipSZ 块需要设备解码),
// 绝不借用已销毁 Runtime 的缓冲或流;查询开销与模拟统计分开。
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "core/layout.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

// 解码单个块为稠密振幅(按块自身元数据分派;不依赖全局 Options)。
// hipSZ 块经查询上下文设备解码(延迟创建,结果自有,绝不借用已销毁
// Runtime 的缓冲或流)。
std::vector<Amplitude> decode_block(const compression::CompressedBlock& block,
                                    const StateLayout& layout, const Options& options,
                                    std::unique_ptr<ExecutionContext>& query_context) {
  if (block.meta.codec == compression::kCodecRaw) {
    std::vector<Amplitude> amps(block.meta.amplitude_count, Amplitude(0.0, 0.0));
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(block.meta.amplitude_count) * 16;
    if (block.payload.size() != bytes) {
      throw_invalid("raw block payload length mismatch");
    }
    std::memcpy(amps.data(), block.payload.data(), bytes);
    return amps;
  }
  if (block.meta.codec != compression::kCodecHipSZ) {
    throw std::runtime_error("compqsim: unknown block codec \"" + block.meta.codec +
                             "\" in query decode");
  }
  if (!query_context) {
    query_context = create_query_context(options, layout);
  }
  query_context->upload_block(0, block.meta, block.payload.data(),
                              block.payload.size());
  query_context->decode_block(0, block.meta);
  std::vector<Amplitude> amps(block.meta.amplitude_count, Amplitude(0.0, 0.0));
  query_context->read_workspace(reinterpret_cast<std::byte*>(amps.data()),
                                static_cast<std::uint64_t>(block.meta.amplitude_count) * 16);
  query_context->synchronize();
  return amps;
}

}  // namespace

struct SimulationResult::Impl {
  CompressedState state;
  double global_phase = 0.0;
  RunStats stats;
  Options options;  // 查询上下文延迟创建所需(设备选择等)
  std::unique_ptr<ExecutionContext> query_context;
  // 单块解码缓存:同块连续查询不重复解码。
  BlockId cached_block = ~BlockId{0};
  std::vector<Amplitude> cache;

  const std::vector<Amplitude>& block_amplitudes(BlockId id) {
    if (cached_block != id) {
      cache = decode_block(state.read_block(id), state.layout(), options, query_context);
      cached_block = id;
    }
    return cache;
  }
};

SimulationResult::SimulationResult(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

SimulationResult::~SimulationResult() = default;
SimulationResult::SimulationResult(SimulationResult&&) noexcept = default;
SimulationResult& SimulationResult::operator=(SimulationResult&&) noexcept = default;

SimulationResult make_simulation_result(CompressedState&& state, double global_phase,
                                        const RunStats& stats, const Options& options) {
  auto impl = std::make_unique<SimulationResult::Impl>();
  impl->state = std::move(state);
  impl->global_phase = global_phase;
  impl->stats = stats;
  impl->options = options;
  return SimulationResult(std::move(impl));
}

std::size_t SimulationResult::num_qubits() const {
  return impl_ ? impl_->state.layout().num_qubits : 0;
}

std::complex<double> SimulationResult::amplitude(std::uint64_t index) {
  if (!impl_ || !impl_->state.complete()) {
    throw_invalid("amplitude: result has no complete state");
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  if (index >= dim) {
    throw_invalid("amplitude: index " + std::to_string(index) + " out of range");
  }
  const std::vector<Amplitude>& amps =
      impl_->block_amplitudes(block_of(index, layout));
  const Amplitude amp = amps[local_of(index, layout)];
  // global_phase 恰乘一次(概率与 Z 期望不受影响,不走此路径)。
  return amp * std::polar(1.0, impl_->global_phase);
}

std::vector<std::complex<double>> SimulationResult::amplitudes(
    const std::vector<std::uint64_t>& indices) {
  if (!impl_ || !impl_->state.complete()) {
    throw_invalid("amplitudes: result has no complete state");
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  for (const std::uint64_t index : indices) {
    if (index >= dim) {
      throw_invalid("amplitudes: index " + std::to_string(index) + " out of range");
    }
  }
  // 按 BlockId 合并请求:每块只解码一次。
  std::map<BlockId, std::vector<std::uint64_t>> by_block;
  for (std::size_t i = 0; i < indices.size(); ++i) {
    by_block[block_of(indices[i], layout)].push_back(i);
  }
  std::vector<std::complex<double>> out(indices.size());
  const std::complex<double> phase = std::polar(1.0, impl_->global_phase);
  for (const auto& [block_id, positions] : by_block) {
    const std::vector<Amplitude>& amps = impl_->block_amplitudes(block_id);
    for (const std::uint64_t pos : positions) {
      out[pos] = amps[local_of(indices[pos], layout)] * phase;
    }
  }
  return out;
}

double SimulationResult::probability(std::uint64_t index) {
  if (!impl_ || !impl_->state.complete()) {
    throw_invalid("probability: result has no complete state");
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint64_t dim = std::uint64_t{1} << layout.num_qubits;
  if (index >= dim) {
    throw_invalid("probability: index " + std::to_string(index) + " out of range");
  }
  const std::vector<Amplitude>& amps =
      impl_->block_amplitudes(block_of(index, layout));
  return std::norm(amps[local_of(index, layout)]);
}

double SimulationResult::norm() {
  if (!impl_ || !impl_->state.complete()) {
    throw_invalid("norm: result has no complete state");
  }
  const StateLayout& layout = impl_->state.layout();
  double sum = 0.0;
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    impl_->cached_block = ~BlockId{0};  // 流式:不复用上块缓存
    for (const Amplitude amp : decode_block(impl_->state.read_block(id), layout,
                                            impl_->options, impl_->query_context)) {
      sum += std::norm(amp);
    }
  }
  impl_->cached_block = ~BlockId{0};
  return std::sqrt(sum);
}

double SimulationResult::z_expectation(const std::vector<std::uint32_t>& qubits) {
  if (!impl_ || !impl_->state.complete()) {
    throw_invalid("z_expectation: result has no complete state");
  }
  const StateLayout& layout = impl_->state.layout();
  const std::uint32_t b = layout.block_qubits;
  std::uint64_t mask = 0;
  for (const std::uint32_t q : qubits) {
    if (static_cast<std::size_t>(q) >= layout.num_qubits) {
      throw_invalid("z_expectation: qubit " + std::to_string(q) + " out of range");
    }
    if (mask & (std::uint64_t{1} << q)) {
      throw_invalid("z_expectation: qubits must be distinct");
    }
    mask |= std::uint64_t{1} << q;
  }
  const std::uint64_t low_mask = mask & ((std::uint64_t{1} << b) - 1);
  const std::uint64_t block_count = layout.num_blocks();

  double sum = 0.0;
  for (BlockId id = 0; id < block_count; ++id) {
    // 块内低位变化、高位恒定:块基址贡献固定符号因子。
    const std::uint64_t base = id << b;
    const bool high_parity_odd =
        __builtin_parityll(mask & base & ~((std::uint64_t{1} << b) - 1)) != 0;
    const double block_sign = high_parity_odd ? -1.0 : 1.0;
    impl_->cached_block = ~BlockId{0};
    const std::vector<Amplitude> amps =
        decode_block(impl_->state.read_block(id), layout, impl_->options,
                     impl_->query_context);
    for (std::uint64_t j = 0; j < amps.size(); ++j) {
      const double factor =
          block_sign * ((__builtin_parityll(low_mask & j) != 0) ? -1.0 : 1.0);
      sum += factor * std::norm(amps[j]);
    }
  }
  impl_->cached_block = ~BlockId{0};
  return sum;
}

const RunStats& SimulationResult::stats() const { return impl_->stats; }

}  // namespace compqsim
