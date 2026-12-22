// 计划指纹(拆分版,计划 C3):
//   input_fingerprint —— 原始 circuit(含重排边界)+ env.digest + 影响规划的 options
//     (codec / fidelity 三项 / block_qubits / group_qubits 原值)+
//     admission_participates 位;排除 device_id 与三个预算数值。
//     启动早期(设备解析前)全体 MIN/MAX 一致性门。
//   plan_structure_fingerprint —— 计划结构(config/stage_decisions/source_indices/stages)。
//   startup_digest = combine(input, structure) —— 最终一致性门。
// 纯函数,可单测;排除 rank 本地属性(device_id)与纯性能参数。
#pragma once

#include <cstdint>

#include "compqsim/circuit.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

std::uint64_t input_fingerprint(const Circuit& circuit, const Options& options,
                                std::uint64_t env_digest, bool admission_participates);

std::uint64_t plan_structure_fingerprint(const ExecutionPlan& plan);

inline std::uint64_t combine_fingerprints(std::uint64_t a, std::uint64_t b) {
  // FNV-1a 一步混合(与 combine_startup_digest 同式由调用方保证一致性;
  // 此处独立定义避免 compression 层反向依赖)。
  std::uint64_t h = a ^ 0x9E3779B97F4A7C15ull;
  h ^= b + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
  return h;
}

inline std::uint64_t startup_digest_of(std::uint64_t input, std::uint64_t structure) {
  return combine_fingerprints(input, structure);
}

}  // namespace compqsim
