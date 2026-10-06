#include "backend/executor.hpp"

#include <stdexcept>

namespace compqsim {

void apply_gates(WorkingSet&, const std::vector<GateOp>&) {
  throw std::logic_error("compqsim: backend::cpu apply_gates not implemented (stage 1)");
}

}  // namespace compqsim
