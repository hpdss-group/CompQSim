#pragma once

#include <cstdint>
#include <vector>

#include "core/types.hpp"

namespace compqsim {

class CompressedState;
class ExecutionContext;
namespace compression { struct CompressedBlock; }

// Enqueue reloads into the selected workspace. The caller owns the
// input packets and orders subsequent consumers on that workspace.
std::vector<BlockId> submit_group_reload(
    ExecutionContext& context,
    const std::vector<const compression::CompressedBlock*>& inputs,
    const CompressedState* source);

}  // namespace compqsim
