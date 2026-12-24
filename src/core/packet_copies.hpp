#pragma once

#include <cstddef>
#include <cstdint>

namespace compqsim {

// POD passed to a device kernel by value. Only the active prefix is read.
// Destinations must be disjoint and independent of all sources in the batch.
template <std::size_t Capacity>
struct PacketCopies {
  static constexpr std::size_t capacity = Capacity;
  struct Copy {
    const unsigned char* src;
    unsigned char* dst;
    std::uint32_t bytes;
  } items[Capacity];
};

}  // namespace compqsim
