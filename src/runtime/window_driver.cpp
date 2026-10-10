#include "runtime/window_driver.hpp"

#include <chrono>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "planner/plan_validation.hpp"
#include "runtime/errors.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_admission.hpp"

namespace compqsim {
namespace {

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

  [[maybe_unused]] const auto t0 = std::chrono::steady_clock::now();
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
      // budget==0 且正式构建:不限预算,计划确定性保证候选各 rank 一致,
      // 直接采用候选窗口(跳过 footprint 构造与 MIN 归约,ADR 0009)。
      // 有限预算:各 rank 本地可容纳范围不同,MIN 决定共同执行范围
      //(功能本体,不可省)。budget==0 时的 MIN 仅契约构建执行(验证
      //"候选各 rank 一致"的内部契约)。
      std::uint64_t w = cand_size;
      if (window_budget != 0 || kContractChecks) {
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
        w = communication::allreduce_min_u64(local_w);
        if (w == 0) {
          // 安全点(上一窗口交换已全部完成):MIN 之后全体一致 → 一致配置类
          // 失败,普通返回(ADR 0009 §错误边界)。
          throw UniformConfigError(
              "window admission: a single group exceeds the window host budget (" +
              std::to_string(footprints.front().local_io_bytes) + " bytes needed)");
        }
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

      // executor 视角:收到的块必须恰为本窗口自己组的块集(exactly-once
      // 由驱动保证)。重复计数容器与验证遍历为契约检查 —— 正式构建不
      // 构造、不二次遍历(ADR 0009)。
      std::map<BlockId, compression::CompressedBlock> inputs;
      {
        [[maybe_unused]] std::map<BlockId, int> arrival_counts;
        for (auto& block : arrived) {
          if constexpr (kContractChecks) {
            arrival_counts[block.id]++;
          }
          inputs.emplace(block.id, std::move(block));
        }
        if constexpr (kContractChecks) {
          for (const auto& [id, count] : arrival_counts) {
            if (count != 1) {
              throw_protocol("duplicate input block " + std::to_string(id) +
                             " arrived " + std::to_string(count) + " times");
            }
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
          if constexpr (kProfiling) {
            stats.groups++;
            stats.blocks_materialized += bpg;
            stats.blocks_encoded += bpg;
          }
        }
        for (auto& [owner, out] : by_owner) {
          out.dst = owner;
          returns.push_back(std::move(out));
        }
      }

      // ---- 输出回送(executor → 原 owner)----
      exchange.submit(std::move(returns));
      std::vector<compression::CompressedBlock> back = exchange.wait();

      // ---- owner 提交:归属/容量/raw 长度为保留的轻量本地守卫(单比较,
      // ADR 0009 清单);重复计数容器与二次遍历为契约检查 ----
      {
        [[maybe_unused]] std::map<BlockId, int> commit_counts;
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
          if constexpr (kContractChecks) {
            commit_counts[block.id]++;
          }
          pending_bytes += block.meta.payload_len;
          state.replace_block(std::move(block));  // 提交:校验后原子替换
        }
        if constexpr (kContractChecks) {
          for (const auto& [id, count] : commit_counts) {
            if (count != 1) {
              throw_protocol("duplicate output block " + std::to_string(id));
            }
          }
        }
        state.note_transient(pending_bytes);
        if constexpr (kProfiling) {
          stats.host_peak_transient_bytes = state.storage_statistics().peak_transient_bytes;
        }
      }

      cursor = window_end;
    }
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(Raw 轮为零);与统计开关
    // 无关,恒记录(D3 数值契约)。
    stats.encode_round_error_bounds.push_back(
        options.codec == compression::kCodecRaw ? 0.0 : options.abs_error_bound);
  }

  if constexpr (kProfiling) {
    stats.execute_wall_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
  }
}

}  // namespace compqsim
