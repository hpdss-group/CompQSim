#include "runtime/window_driver.hpp"

#include <chrono>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "planner/plan_validation.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// 单块的线格式最坏字节(消息头 + 信封 + 容量上界;覆盖 Raw 回退)。
std::uint64_t block_wire_bound(const Options& options, std::uint32_t block_qubits) {
  return communication::single_block_upper_bound(options.codec, block_qubits);
}

}  // namespace

void execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange) {
  validate_plan_for_execute(plan, state.layout(), options);

  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t b = plan.layout.block_qubits;
  const int R = state.shard_size();
  const int me = state.shard_rank();
  const std::uint64_t wire_bound = block_wire_bound(options, b);
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  const std::uint64_t capacity_bound =
      std::max(compression::max_encoded_bytes(options.codec, b), block_bytes);
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0
                                         : options.window_host_budget_mb << 20;
  RunStats& stats = context.stats();

  for (const Stage& stage : plan.stages) {
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();

    std::uint64_t cursor = 0;
    while (cursor < group_count) {
      // ---- 集体窗口准入:候选 = 前至多 R 个组(每 executor ≤1 组)----
      const std::uint64_t cand_size =
          std::min<std::uint64_t>(group_count - cursor, static_cast<std::uint64_t>(R));
      std::vector<GroupFootprint> footprints;
      footprints.reserve(static_cast<std::size_t>(cand_size));
      for (std::uint64_t g = cursor; g < cursor + cand_size; ++g) {
        // 本 rank 对该组的“容纳”对价:作为 owner 的发送+回送,加上作为
        // executor(至多一组)的接收+输出暂存。
        std::uint64_t owned_in_group = 0;
        const int executor = static_cast<int>(g % static_cast<std::uint64_t>(R));
        for (std::uint64_t r = 0; r < bpg; ++r) {
          if (state.owns(it.block_id(g, r))) {
            ++owned_in_group;
          }
        }
        std::uint64_t bytes = owned_in_group * wire_bound * 2;
        if (executor == me) {
          bytes += bpg * wire_bound * 2;
        }
        footprints.push_back(GroupFootprint{bytes});
      }
      const std::uint64_t local_w =
          longest_admissible_prefix(footprints, window_budget);
      const std::uint64_t w = communication::allreduce_min_u64(local_w);
      if (w == 0) {
        // 安全点(上一窗口交换已全部完成):全体一致报错。
        throw_invalid(
            "window admission: a single group exceeds the window host budget (" +
            std::to_string(footprints.front().local_io_bytes) + " bytes needed)");
      }
      const std::uint64_t window_end = cursor + w;

      // ---- 输入交换(owner → executor)----
      std::vector<communication::OutboundBlocks> outbound;
      {
        std::map<int, communication::OutboundBlocks> by_dst;
        for (std::uint64_t g = cursor; g < window_end; ++g) {
          const int executor = static_cast<int>(g % static_cast<std::uint64_t>(R));
          for (std::uint64_t r = 0; r < bpg; ++r) {
            const BlockId id = it.block_id(g, r);
            if (state.owns(id)) {
              by_dst[executor].blocks.push_back(state.read_block(id));  // 拷贝:旧载荷保留至提交
            }
          }
        }
        for (auto& [dst, out] : by_dst) {
          out.dst = dst;
          outbound.push_back(std::move(out));
        }
      }
      exchange.submit(std::move(outbound));
      std::vector<compression::CompressedBlock> arrived = exchange.wait();

      // executor 视角:收到的块必须恰为本窗口自己组的块集(exactly-once)。
      std::map<BlockId, compression::CompressedBlock> inputs;
      {
        std::map<BlockId, int> arrival_counts;
        for (auto& block : arrived) {
          arrival_counts[block.id]++;
          inputs.emplace(block.id, std::move(block));
        }
        for (const auto& [id, count] : arrival_counts) {
          if (count != 1) {
            throw_protocol("duplicate input block " + std::to_string(id) +
                           " arrived " + std::to_string(count) + " times");
          }
        }
      }

      // ---- 组计算(executor 角色;MPI 请求不进入组计算)----
      std::vector<communication::OutboundBlocks> returns;
      {
        std::map<int, communication::OutboundBlocks> by_owner;
        for (std::uint64_t g = cursor; g < window_end; ++g) {
          if (static_cast<int>(g % static_cast<std::uint64_t>(R)) != me) {
            continue;
          }
          std::vector<const compression::CompressedBlock*> group_inputs(
              static_cast<std::size_t>(bpg));
          for (std::uint64_t r = 0; r < bpg; ++r) {
            const BlockId id = it.block_id(g, r);
            const auto found = inputs.find(id);
            if (found == inputs.end()) {
              throw_protocol("missing input block " + std::to_string(id) +
                             " for group " + std::to_string(g));
            }
            group_inputs[static_cast<std::size_t>(r)] = &found->second;
          }
          std::vector<compression::CompressedBlock> updated =
              execute_group(stage, prep, it, g, options, context, group_inputs);
          for (auto& block : updated) {
            const int owner =
                static_cast<int>(CompressedState::owner_of(block.id, R));
            by_owner[owner].blocks.push_back(std::move(block));  // 固定回送:回原 owner
          }
          stats.groups++;
          stats.blocks_materialized += bpg;
          stats.blocks_encoded += bpg;
        }
        for (auto& [owner, out] : by_owner) {
          out.dst = owner;
          returns.push_back(std::move(out));
        }
      }

      // ---- 输出回送(executor → 原 owner)----
      exchange.submit(std::move(returns));
      std::vector<compression::CompressedBlock> back = exchange.wait();

      // ---- owner 提交:校验归属 + 三段校验,exactly-once ----
      {
        std::map<BlockId, int> commit_counts;
        std::uint64_t pending_bytes = 0;
        for (auto& block : back) {
          if (!state.owns(block.id)) {
            throw_protocol("output block " + std::to_string(block.id) +
                           " is not owned by rank " + std::to_string(me));
          }
          if (block.meta.payload_len > capacity_bound) {
            throw_protocol("output block " + std::to_string(block.id) +
                           " payload exceeds capacity bound");
          }
          if (block.meta.codec == compression::kCodecRaw &&
              block.meta.payload_len != block_bytes) {
            throw_protocol("raw output block " + std::to_string(block.id) +
                           " payload length mismatch");
          }
          commit_counts[block.id]++;
          pending_bytes += block.meta.payload_len;
          state.replace_block(std::move(block));  // 提交:校验后原子替换
        }
        for (const auto& [id, count] : commit_counts) {
          if (count != 1) {
            throw_protocol("duplicate output block " + std::to_string(id));
          }
        }
        state.note_transient(pending_bytes);
        stats.host_peak_transient_bytes = state.storage_statistics().peak_transient_bytes;
      }

      cursor = window_end;
    }
    stats.stages++;
    // 每个 Stage 一轮完整重编码;Raw 轮注入零误差(各 rank 一致)。
    stats.encode_round_error_bounds.push_back(
        options.codec == compression::kCodecRaw ? 0.0 : options.abs_error_bound);
  }

  stats.execute_wall_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
}

}  // namespace compqsim
