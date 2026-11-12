// Compatibility include: the exception boundary lives in core so lower layers
// (planner, format) do not depend on runtime. Keep this forwarding header for
// existing internal consumers and tests.
#pragma once

#include "core/errors.hpp"
