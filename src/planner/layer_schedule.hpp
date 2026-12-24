#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "compqsim/circuit.hpp"

namespace compqsim {

// A proposed execution order plus exclusive ends in the reordered circuit.
struct LayeredOrder {
  Circuit circuit;
  std::vector<std::size_t> ends;
  std::vector<std::size_t> source_indices;
};

// Input is a validated circuit. Bits below b are always local. Each mask
// lists the additional global bits that can mix in one stage. A condition
// can stay external, but is still a dependency when ordering the gates.
std::optional<LayeredOrder> schedule_layers(const Circuit& circuit, unsigned b,
                                            const std::vector<std::uint64_t>& sets);

// Keep distinct partial gate orders across stage boundaries. These are
// candidates for the full native cost model, never a replacement for it.
std::vector<LayeredOrder> beam_orders(const Circuit& circuit, unsigned b, unsigned peak,
                                      unsigned rank_bits, std::size_t max_stages);

// Enumerate a bounded number of frontiers along the interaction order.
std::vector<std::vector<std::uint64_t>> layer_candidates(const Circuit& circuit, unsigned b,
                                                         unsigned peak, unsigned rank_bits);

// Fill unused stage slots from ready gates. An adjacent parity sandwich
// can use either pivot. Only return a strictly shorter partition.
std::optional<LayeredOrder> pack_ready(const Circuit& circuit, unsigned b, unsigned peak,
                                       std::size_t stage_limit,
                                       const std::vector<std::size_t>& prefix);

}  // namespace compqsim
