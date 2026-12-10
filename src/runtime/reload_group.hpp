#pragma once

#include <cstdint>
#include <vector>

#include "backend/execution_context.hpp"

namespace compqsim {

class CompressedState;

// Both operations enqueue into the selected workspace. The caller owns the
// input packets and orders subsequent consumers on that workspace.
void submit_block_reload(ExecutionContext& context, std::uint64_t slot,
                         const compression::CompressedBlock& block);
void submit_group_reload(ExecutionContext& context,
                         const std::vector<const compression::CompressedBlock*>& inputs,
                         const CompressedState* source, std::vector<BlockId>& ids);

}  // namespace compqsim
