#pragma once

#include "backend/hip/gate/executor.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/gate/cross_program.hpp"
#include "backend/hip/gate/reflected_program.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip::executor_detail {

static_assert(sizeof(float2) == 8, "float2 must be 8 bytes (re + im floats)");
static_assert(offsetof(float2, y) == sizeof(float), "float2.y must follow float2.x");

constexpr unsigned kBlockThreads = 256;

namespace {
#include "backend/hip/gate/executor_ops.inc"
#include "backend/hip/gate/executor_phase.inc"
#include "backend/hip/gate/executor_exchange.inc"
#include "backend/hip/gate/executor_two_bit.inc"
#include "backend/hip/gate/executor_dispatch.inc"
#include "backend/hip/gate/executor_permutation.inc"
#include "backend/hip/gate/executor_programs.inc"
}  // namespace

}  // namespace compqsim::backend::hip::executor_detail
