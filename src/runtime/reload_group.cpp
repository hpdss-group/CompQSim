#include "runtime/reload_group.hpp"

#include <algorithm>
#include <stdexcept>

#include "backend/execution_context.hpp"
#include "memory/memory_manager.hpp"
#include "state/orbit_alias_owner.hpp"

namespace compqsim {

void submit_block_reload(ExecutionContext& context, std::uint64_t slot,
                         const compression::CompressedBlock& block) {
  if (block.payload.tier == MemoryTier::kDevice) {
    context.upload_block_device(slot, block.meta,
        memory::MemoryManager::instance().device_read(block.payload), block.meta.payload_len);
  } else {
    context.upload_block(slot, block.meta, memory::block_payload_read(block), block.meta.payload_len);
  }
  context.decode_block(slot, block.meta);
}

std::vector<BlockId> submit_group_reload(
    ExecutionContext& context,
    const std::vector<const compression::CompressedBlock*>& inputs,
    const CompressedState* source) {
  std::vector<BlockId> ids(inputs.size());
  for (std::size_t r = 0; r < inputs.size();) {
    const auto& block = *inputs[r];
    std::size_t loaded = 0;
    if (block.meta.codec == compression::kCodecOrbitAlias) {
      if (!source) throw std::invalid_argument("compqsim: orbit alias has no local source state");
      const auto& owner = orbit_alias_owner(block, *source);
      const auto batch = std::min(inputs.size()-r,context.orbit_alias_batch_width());
      if (batch > 1 && compression::is_lossy_codec(owner.meta.codec)) {
        std::vector<const compression::CompressedBlock*> owners{&owner};
        std::vector<compression::OrbitAliasParams> aliases{std::get<compression::OrbitAliasParams>(block.meta.params)};
        for (std::size_t i = 1; i < batch && inputs[r+i]->meta.codec == compression::kCodecOrbitAlias; ++i) {
          const auto& next = orbit_alias_owner(*inputs[r+i], *source);
          if (next.meta.codec != owner.meta.codec || next.meta.layout != owner.meta.layout) break;
          owners.push_back(&next);
          aliases.push_back(std::get<compression::OrbitAliasParams>(inputs[r+i]->meta.params));
        }
        loaded = context.reload_group_native(r, owners.data(), owners.size());
        if (loaded) context.apply_orbit_alias_batch(r, aliases.data(), loaded);
      }
      if (!loaded) {
        submit_block_reload(context, r, owner);
        context.apply_orbit_alias(r, std::get<compression::OrbitAliasParams>(block.meta.params));
        loaded = 1;
      }
    } else {
      if (compression::is_lossy_codec(block.meta.codec)) {
        loaded = context.reload_group_native_bucketed(r, inputs.data()+r, inputs.size()-r);
        if (!loaded) loaded = context.reload_group_native(r, inputs.data()+r, inputs.size()-r);
      }
      if (!loaded) {
        submit_block_reload(context, r, block);
        loaded = 1;
      }
    }
    const auto end = r + loaded;
    for (; r < end; ++r) ids[r] = inputs[r]->id;
  }
  return ids;
}

}  // namespace compqsim
