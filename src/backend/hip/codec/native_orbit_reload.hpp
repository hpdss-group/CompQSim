#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/hip/complex_view.hpp"

namespace compqsim::backend::hip::orbit_reload {

struct BatchItem {
  ComplexView destination;
  std::uint64_t owner_base = 0;
  std::uint64_t flip_low = 0;
  std::uint64_t parity = 0;
  std::uint32_t phase = 0;
};

bool valid_batch_item(const BatchItem& item, std::size_t amplitudes) noexcept;

// The caller queues the owner's ordinary decode directly into destination.
// Enqueue this transform on the same stream, or after its normal ready event.
// No amplitudes are kept beyond the destination slot. Each thread reads an
// entire XOR orbit before writing it, so disjoint threads cannot race.
hipError_t apply_in_place(ComplexView destination, std::size_t count,
                         std::uint64_t owner_base, std::uint64_t flip_low,
                         std::uint64_t parity, unsigned phase, hipStream_t stream);

// Upload checked descriptors after the ordinary batch decode on this stream,
// or order the stream after its ready event. Destination slots must be
// pairwise disjoint. Reuse the device descriptors and slots only after this
// kernel (subsequent work on this stream is already ordered).
hipError_t apply_batch_in_place(const BatchItem* device_items, std::size_t item_count,
                                std::size_t amplitudes, hipStream_t stream);

}  // namespace compqsim::backend::hip::orbit_reload
