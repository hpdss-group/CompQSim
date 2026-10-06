#include "compression/codec.hpp"

#include <stdexcept>

namespace compqsim {

void encode(const std::vector<Amplitude>&, CompressedBlock&) {
  throw std::logic_error("compqsim: compression::encode not implemented (stage 1)");
}

void decode(const CompressedBlock&, std::vector<Amplitude>&) {
  throw std::logic_error("compqsim: compression::decode not implemented (stage 1)");
}

}  // namespace compqsim
