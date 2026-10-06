#include "compqsim/simulator.hpp"

#include <stdexcept>

namespace compqsim {

SimulationResult simulate(const Circuit&, const Options&) {
  throw std::logic_error("compqsim: simulate not implemented (stage 1)");
}

}  // namespace compqsim
