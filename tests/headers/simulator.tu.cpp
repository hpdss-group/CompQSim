#include <compqsim/simulator.hpp>

namespace {
void touch() { static_cast<void>(sizeof(&compqsim::simulate)); }
}  // namespace
