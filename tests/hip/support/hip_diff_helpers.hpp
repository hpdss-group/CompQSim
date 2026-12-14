// HIP 测试小型辅助(唯一定义):稠密 HIP 差分对照与全态振幅查询。
// 位于 tests/hip(依赖方向守卫允许区);刻意保持"小而少"——不做带
// 开关的万能 harness。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <hip/hip_runtime.h>

#include "support/index_helpers.hpp"

#include "compqsim/circuit.hpp"
#include "compqsim/result.hpp"
#include "compqsim/simulator.hpp"
#include "backend/executor.hpp"
#include "backend/hip/gate/executor.hpp"
#include "hip/support/device_amplitude_buffer.hpp"

namespace compqsim::test {

// 稠密 FP32 HIP 差分对照(P1 路径,整态单缓冲;独立于 blocked/dist 路径)。
// Host 侧 complex<double> 仅用于输入转换和查询比较，不充当独立 FP64 oracle。
inline std::vector<std::complex<double>> dense_hip(const Circuit& circuit) {
  using C = std::complex<double>;
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<C> initial(dim, C(0.0, 0.0));
  initial[0] = C(1.0, 0.0);
  const auto prepared = prepare_gates(circuit.ops, circuit.num_qubits);
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);
  DeviceAmplitudeBuffer buffer(dim);
  buffer.upload(initial.data(), stream);
  backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  std::vector<C> got(dim);
  buffer.download(got.data(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  REQUIRE(hipStreamDestroy(stream) == hipSuccess);
  return got;
}

// 全态振幅(批量查询,按块合并)。
inline std::vector<std::complex<double>> all_amplitudes(SimulationResult& result,
                                                        std::size_t n) {
  return result.amplitudes(all_indices(n));
}

}  // namespace compqsim::test
