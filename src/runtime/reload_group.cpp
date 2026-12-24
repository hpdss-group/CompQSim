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
  using compression::OrbitAliasParams;
  using compression::Representation;
  const auto width = context.orbit_alias_batch_width();
  const auto is_alias = [](const compression::CompressedBlock& block) {
    return block.meta.representation == Representation::kAlias;
  };
  const auto resolve_owner = [&](const compression::CompressedBlock& alias_block)
      -> const compression::CompressedBlock* {
    if (source) {
      return &orbit_alias_owner(alias_block, source->layout(), [&](BlockId owner_id) {
        if (source->is_held(owner_id)) return &source->read_held(owner_id);
        return context.remote_alias_owner(owner_id);
      });
    }
    const auto& params = std::get<OrbitAliasParams>(alias_block.meta.params);
    compression::validate_block_meta(alias_block.meta);
    if (!alias_block.payload.null() || params.owner == alias_block.id)
      throw std::invalid_argument("compqsim: invalid orbit alias block");
    const auto* cached = context.remote_alias_owner(params.owner);
    if (!cached)
      throw std::invalid_argument(
          "compqsim: orbit alias owner is neither local nor cached");
    if (cached->id != params.owner ||
        cached->meta.representation == Representation::kAlias ||
        cached->meta.amplitude_count != alias_block.meta.amplitude_count)
      throw std::invalid_argument("compqsim: chained orbit alias or incompatible owner");
    return cached;
  };
  std::vector<const compression::CompressedBlock*> owners;
  std::vector<OrbitAliasParams> transforms;
  std::size_t next_alias = 0;
  for (std::size_t r = 0; r < inputs.size();) {
    const auto& block = *inputs[r];
    const bool alias = is_alias(block);
    const auto* first = alias ? resolve_owner(block) : &block;
    std::size_t loaded = 0;
    if (compression::is_batch_reload_representation(first->meta.representation)) {
      if (!alias)
        loaded = context.reload_group_native_bucketed(r, inputs.data() + r, inputs.size() - r);
      const auto batch = std::min(inputs.size() - r, width);
      if (!loaded && batch > 1) {
        // Scan ordinary prefixes only once, even if the decoder accepts a short prefix.
        next_alias = std::max(r, next_alias);
        while (next_alias < r + batch && !is_alias(*inputs[next_alias])) ++next_alias;
        if (next_alias < r + batch) {
          owners.clear();
          owners.push_back(first);
          for (std::size_t i = 1; i < batch; ++i) {
            const auto* input = inputs[r + i];
            const auto* next = is_alias(*input) ? resolve_owner(*input) : input;
            if (next->meta.representation != first->meta.representation) break;
            owners.push_back(next);
          }
          if (owners.size() > 1 && next_alias < r + owners.size()) {
            loaded = context.reload_group_native(r, owners.data(), owners.size());
            // Only decoded slots are live. The device skips ordinary slots
            // whose transform is the identity, preserving their positions.
            if (next_alias < r + loaded) {
              transforms.clear();
              for (auto i = next_alias; i < r + loaded; ++i)
                transforms.push_back(is_alias(*inputs[i])
                    ? std::get<OrbitAliasParams>(inputs[i]->meta.params) : OrbitAliasParams{});
              context.apply_orbit_alias_batch(next_alias, transforms.data(), transforms.size());
            }
          }
        }
      }
      if (!loaded && !alias)
        loaded = context.reload_group_native(r, inputs.data() + r, inputs.size() - r);
    }
    if (!loaded) {
      submit_block_reload(context, r, *first);
      if (alias) context.apply_orbit_alias(r, std::get<OrbitAliasParams>(block.meta.params));
      loaded = 1;
    }
    const auto end = r + loaded;
    for (; r < end; ++r) ids[r] = inputs[r]->id;
  }
  return ids;
}

}  // namespace compqsim
