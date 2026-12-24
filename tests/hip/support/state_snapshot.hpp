// Raw CompressedState 全态快照:按布局把各块拼回全态向量(读取侧唯一实现)。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <vector>

#include "state/compressed_state.hpp"

namespace compqsim::test {

inline std::vector<StateAmplitude> raw_state_snapshot(CompressedState& state) {
  const auto& layout = state.layout();
  std::vector<StateAmplitude> values(std::size_t{1} << layout.num_qubits);
  for (BlockId id = 0; id < layout.num_blocks(); ++id) {
    const auto& block = state.read_held(id);
    REQUIRE(block.meta.representation == compqsim::compression::Representation::kRaw);
    std::memcpy(values.data() + id * layout.block_amplitudes(),
                state.host_materialize(id), layout.block_bytes());
  }
  return values;
}

}  // namespace compqsim::test
