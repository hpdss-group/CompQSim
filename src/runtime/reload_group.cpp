#include "runtime/reload_group.hpp"

#include <algorithm>
#include <stdexcept>

#include "backend/execution_context.hpp"
#include "backend/reload_block.hpp"
#include "state/orbit_alias_owner.hpp"

namespace compqsim {

std::vector<BlockId> submit_group_reload(
    ExecutionContext& context,
    const std::vector<const compression::CompressedBlock*>& inputs,
    const CompressedState* source) {
  std::vector<BlockId> ids(inputs.size());
  for (std::size_t r = 0; r < inputs.size();) {
    const auto& block = *inputs[r];
    std::size_t loaded = 0;
    if (block.meta.representation == compqsim::compression::Representation::kAlias) {
      const auto& alias = std::get<compression::OrbitAliasParams>(block.meta.params);
      const auto resolve_owner = [&](const compression::CompressedBlock& alias_block)
          -> const compression::CompressedBlock* {
        const auto& params = std::get<compression::OrbitAliasParams>(alias_block.meta.params);
        if (source && source->is_held(params.owner))
          return &orbit_alias_owner(alias_block, *source);
        const auto* cached = context.remote_alias_owner(params.owner);
        if (!cached)
          throw std::invalid_argument(
              "compqsim: orbit alias owner is neither local nor cached");
        if (cached->meta.representation == compqsim::compression::Representation::kAlias)
          throw std::invalid_argument("compqsim: chained orbit alias owner");
        return cached;
      };
      const auto* owner = resolve_owner(block);
      const auto batch = std::min(inputs.size()-r,context.orbit_alias_batch_width());
      if (batch > 1 && compression::is_compressed_representation(owner->meta)) {
        std::vector<const compression::CompressedBlock*> owners{owner};
        std::vector<compression::OrbitAliasParams> aliases{alias};
        for (std::size_t i = 1; i < batch && inputs[r+i]->meta.representation == compqsim::compression::Representation::kAlias; ++i) {
          const auto& next = resolve_owner(*inputs[r+i]);
          if (next->meta.representation != owner->meta.representation) break;
          owners.push_back(next);
          aliases.push_back(std::get<compression::OrbitAliasParams>(inputs[r+i]->meta.params));
        }
        loaded = context.reload_group_native(r, owners.data(), owners.size());
        if (loaded) context.apply_orbit_alias_batch(r, aliases.data(), loaded);
      }
      if (!loaded) {
        submit_block_reload(context, r, *owner);
        context.apply_orbit_alias(r, alias);
        loaded = 1;
      }
    } else {
      if (compression::is_compressed_representation(block.meta)) {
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
