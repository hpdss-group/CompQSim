#pragma once
// 分布式执行正确性矩阵(np∈{1,2,4,8},一卡一 rank)。
// 覆盖:强制分片(小 b/g,num_blocks ≥ 2R、单组跨多 owner)、真实多卡
// 覆盖(group_count ≥ R 且各 rank 实际执行组数与计划精确一致)、随机电路
// 对照 CPU 独立参考、集体查询(norm/amplitudes/z_expectation)、预算启用
// 等价性(极小窗口预算结果不变)、hipSZ 误差预算与 engage、空分片边界
// (num_blocks < R)。MQT 全语料对照在 hip_runtime_tests(经 simulate)与
// frontend_corpus_mqt(前端+金值)中覆盖;24q 档见本文件 [mqt24] 用例。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <utility>
#include <unistd.h>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/qasm.hpp>
#include <compqsim/simulator.hpp>
#include "planner/circuit_simplifier.hpp"
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"
#include "communication/mpi_session.hpp"
#include "compression/envelope_format.hpp"
#include "core/errors.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/result_parts.hpp"
#include "runtime/runtime.hpp"
#include "runtime/simulate_internal.hpp"
#include "runtime/window_scheduler.hpp"
#include "runtime/window_driver_internal.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/index_helpers.hpp"
#include "support/reference_sim.hpp"
#include "support/sha256.hpp"
#include "backend/execution_context.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/transport_setup.hpp"
#include "runtime/memory_payload_port.hpp"
#include "memory/device_allocator.hpp"
#include "runtime/device_binding.hpp"
#include "support/block_fixture.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;


namespace compqsim::test::dist_exec_fixture {

struct World {
  int rank = 0;
  int size = 1;
  int node_count = 1;
};
inline World world() {
  const compqsim::ExecutionSessionInfo info = compqsim::execution_session_info();
  return World{info.rank, info.size, info.node_count};
}

// 分层伪随机电路(种子固定 → 各 rank 构造一致)。
inline Circuit layered_random_circuit(std::size_t n, unsigned layers, unsigned seed) {
  std::mt19937 rng(seed);
  CircuitBuilder builder(n);
  for (unsigned layer = 0; layer < layers; ++layer) {
    for (std::size_t q = 0; q < n; ++q) {
      switch (rng() % 4) {
        case 0:
          builder.h(static_cast<std::uint32_t>(q));
          break;
        case 1:
          builder.t(static_cast<std::uint32_t>(q));
          break;
        case 2:
          builder.rz(0.3 * static_cast<double>(rng() % 7),
                     static_cast<std::uint32_t>(q));
          break;
        default:
          break;
      }
    }
    for (std::size_t q = 0; q + 1 < n; q += 2) {
      const std::uint32_t a = static_cast<std::uint32_t>(q);
      const std::uint32_t b = static_cast<std::uint32_t>(q + 1);
      switch (rng() % 3) {
        case 0:
          builder.cnot(a, b);
          break;
        case 1:
          builder.cz(a, b);
          break;
        case 2:
          builder.swap(a, b);
          break;
      }
    }
  }
  return builder.build();
}

// simulate() 实际消费的电路:与生产入口一致的语义化简结果。
inline Circuit effective_circuit(const Circuit& circuit, const Options&) {
  const auto simplified = compqsim::simplify_circuit(circuit);
  return simplified ? *simplified : circuit;
}

// 计划推导:全部组数(M4 起统计为全局归约口径)。executor = group mod R
// 且驱动强制每块 exactly-once —— 总数吻合即每组恰执行一次;某 Stage 的
// 组数 ≥ R 时,鸽笼保证 ≥R 个 executor 各实际执行。
inline std::uint64_t expected_groups_total(const Circuit& circuit, const Options& options) {
  const compqsim::ExecutionPlan p =
      compqsim::plan(effective_circuit(circuit, options), options, world().size);
  std::uint64_t groups = 0;
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    groups += it.group_count();
  }
  return groups;
}

}  // namespace compqsim::test::dist_exec_fixture

using compqsim::test::dist_exec_fixture::World;
using compqsim::test::dist_exec_fixture::world;
using compqsim::test::dist_exec_fixture::layered_random_circuit;
using compqsim::test::dist_exec_fixture::effective_circuit;
using compqsim::test::dist_exec_fixture::expected_groups_total;
