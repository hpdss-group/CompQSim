#include "planner/planner.hpp"

#include <stdexcept>

namespace compqsim {

ExecutionPlan plan(const Circuit&) {
  throw std::logic_error("compqsim: planner::plan not implemented (stage 1)");
}

}  // namespace compqsim
