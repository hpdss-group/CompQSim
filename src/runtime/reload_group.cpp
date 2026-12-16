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
  const auto width = context.orbit_alias_batch_width();
  std::vector<const compression::CompressedBlock*> resolved;
  std::vector<compression::OrbitAliasParams> aliases;
  std::size_t next_alias = 0;
  const auto alias_at = [&](std::size_t i) {
    return inputs[i]->meta.codec == compression::kCodecOrbitAlias;
  };
  const auto resolve = [&](const compression::CompressedBlock& block)
      -> const compression::CompressedBlock& {
    if (block.meta.codec != compression::kCodecOrbitAlias) return block;
    const auto& params = std::get<compression::OrbitAliasParams>(block.meta.params);
    if (source && source->is_held(params.owner)) return orbit_alias_owner(block, *source);
    const auto* cached = context.remote_alias_owner(params.owner);
    compression::validate_block_meta(block.meta);
    if (!cached || cached->id != params.owner || params.owner == block.id || !block.payload.null() ||
        cached->meta.codec == compression::kCodecOrbitAlias ||
        cached->meta.amplitude_count != block.meta.amplitude_count)
      throw std::invalid_argument("compqsim: invalid or missing remote orbit alias owner");
    return *cached;
  };
  for (std::size_t r = 0; r < inputs.size();) {
    const auto& block = *inputs[r];
    const bool alias = alias_at(r);
    const auto& first = resolve(block);
    std::size_t loaded = 0;
    if (!alias && block.meta.codec == compression::kCodecZero) {
      loaded = context.reload_group_native(r, inputs.data()+r, inputs.size()-r);
    } else if (compression::is_lossy_codec(first.meta.codec)) {
      if (!alias)
        loaded = context.reload_group_native_bucketed(r, inputs.data()+r, inputs.size()-r);
      const auto count = std::min(inputs.size()-r, width);
      if (!loaded && count > 1) {
        // Only build a pointer list when an alias is in range. Carry the
        // lookahead across short ordinary runs, including scalar fallbacks.
        next_alias = std::max(next_alias, r);
        while (next_alias < r + count && !alias_at(next_alias)) ++next_alias;
        if (next_alias < r + count) {
          resolved.clear();
          resolved.push_back(&first);
          for (std::size_t i = r + 1; i < r + count; ++i) {
            const auto& next = resolve(*inputs[i]);
            if (next.meta.codec != first.meta.codec) break;
            resolved.push_back(&next);
          }
          if (next_alias < r + resolved.size() && resolved.size() > 1) {
            loaded = context.reload_group_native(r, resolved.data(), resolved.size());
            // Transform only decoded slots. Ordinary packets in the interval
            // use the identity transform, which the device skips without a store.
            if (next_alias < r + loaded) {
              aliases.clear();
              for (auto i = next_alias; i < r + loaded; ++i) {
                aliases.push_back(alias_at(i)
                    ? std::get<compression::OrbitAliasParams>(inputs[i]->meta.params)
                    : compression::OrbitAliasParams{});
              }
              context.apply_orbit_alias_batch(next_alias, aliases.data(), aliases.size());
            }
          }
        }
      }
      if (!loaded && !alias)
        loaded = context.reload_group_native(r, inputs.data()+r, inputs.size()-r);
    }
    if (!loaded) {
      submit_block_reload(context, r, first);
      if (alias) context.apply_orbit_alias(r, std::get<compression::OrbitAliasParams>(block.meta.params));
      loaded = 1;
    }
    const auto end = r + loaded;
    for (; r < end; ++r) ids[r] = inputs[r]->id;
  }
  return ids;
}

}  // namespace compqsim
