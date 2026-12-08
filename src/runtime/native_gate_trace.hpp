#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "runtime/runtime.hpp"

namespace compqsim::proof_gate_trace {

template <class Word, class Real>
Word bits(Real value) {
  static_assert(sizeof(Word) == sizeof(Real));
  Word word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

inline void source(const Circuit& circuit) {
  std::fprintf(stderr, "PROOF_GATE_CIRCUIT n=%zu operations=%zu\n",
               circuit.num_qubits, circuit.ops.size());
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    const auto& op = circuit.ops[i];
    const auto first = op.qubits.empty() ? kNoQubit : op.qubits[0];
    const auto second = op.qubits.size() < 2 ? kNoQubit : op.qubits[1];
    std::fprintf(stderr, "PROOF_GATE_SOURCE i=%zu type=%u q0=%u q1=%u a=%016llx,%016llx,%016llx\n",
                 i, static_cast<unsigned>(op.type), first, second,
                 static_cast<unsigned long long>(bits<std::uint64_t>(op.params[0])),
                 static_cast<unsigned long long>(bits<std::uint64_t>(op.params[1])),
                 static_cast<unsigned long long>(bits<std::uint64_t>(op.params[2])));
  }
}

inline void stage(std::size_t si, const Stage& stage, const StagePreparation& prep,
                  const BlockGroupIterator& it) {
  std::uint64_t inner = 0;
  for (const auto bit : stage.inner) inner |= std::uint64_t{1} << bit;
  std::fprintf(stderr,
               "PROOF_GATE_STAGE s=%zu first=%zu last=%zu operations=%zu b=%u ws=%u groups=%llu inner=%016llx\n",
               si, stage.first_op, stage.last_op, stage.ops.size(), it.layout().block_qubits,
               prep.ws_qubits, static_cast<unsigned long long>(it.group_count()),
               static_cast<unsigned long long>(inner));
  for (std::size_t oi = 0; oi < stage.ops.size(); ++oi) {
    const auto& op = stage.ops[oi];
    for (unsigned slot = 0; slot < 4; ++slot) {
      if ((op.select_bits[0] == kNoSelectBit && (slot & 1u)) ||
          (op.select_bits[1] == kNoSelectBit && (slot & 2u))) continue;
      const auto& effect = op.effects[slot];
      std::fprintf(stderr, "PROOF_GATE_EFFECT s=%zu i=%zu select=%u,%u slot=%u",
                   si, op.orig_index, op.select_bits[0], op.select_bits[1], slot);
      if (effect.kind == OpEffect::Kind::Skip) {
        std::fprintf(stderr, " kind=skip\n");
      } else if (effect.kind == OpEffect::Kind::Scale) {
        std::fprintf(stderr, " kind=scale c=%08x,%08x\n",
                     bits<std::uint32_t>(static_cast<float>(effect.scale.real())),
                     bits<std::uint32_t>(static_cast<float>(effect.scale.imag())));
      } else {
        const auto index = prep.effect_index.at(oi)[slot];
        if (index < 0) throw std::logic_error("gate proof: missing prepared effect");
        const auto& gate = prep.prepared.at(static_cast<std::size_t>(index));
        std::fprintf(stderr, " kind=gate type=%u q0=%u q1=%u c=",
                     static_cast<unsigned>(gate.type), gate.q0, gate.q1);
        for (std::size_t j = 0; j < 8; ++j)
          std::fprintf(stderr, "%s%08x", j ? "," : "", bits<std::uint32_t>(gate.coeff[j]));
        std::fprintf(stderr, "\n");
      }
    }
  }
}

}  // namespace compqsim::proof_gate_trace
