#pragma once

#include <cstdint>

#include "backend/execution_context.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {

// The caller retains the input packet and orders consumers on the selected workspace.
inline void submit_block_reload(ExecutionContext& context, std::uint64_t slot,
                                const compression::CompressedBlock& block) {
  const auto length = block.meta.payload_len;
  if (block.payload.tier == MemoryTier::kDevice) {
    context.upload_block_device(slot, block.meta,
        memory::MemoryManager::instance().device_read(block.payload), length);
  } else {
    context.upload_block(slot, block.meta, memory::block_payload_read(block), length);
  }
  context.decode_block(slot, block.meta);
}

}  // namespace compqsim
