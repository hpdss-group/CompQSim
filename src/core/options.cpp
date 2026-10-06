#include "compqsim/options.hpp"

#include <stdexcept>
#include <string>

namespace compqsim {

void Options::validate() const {
  if (backend != "cpu" && backend != "hip") {
    throw std::invalid_argument(
        "compqsim: Options::backend must be \"cpu\" or \"hip\", got \"" + backend + "\"");
  }
  if (device_id < 0) {
    throw std::invalid_argument("compqsim: Options::device_id must be >= 0, got " +
                                std::to_string(device_id));
  }
}

}  // namespace compqsim
