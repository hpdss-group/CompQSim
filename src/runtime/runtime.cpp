#include "runtime/runtime.hpp"

#include <stdexcept>

namespace compqsim {

void run(const ExecutionPlan&, CompressedState&, const Options&) {
  throw std::logic_error("compqsim: runtime::run not implemented (stage 1)");
}

}  // namespace compqsim
