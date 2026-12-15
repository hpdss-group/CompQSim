#include "runtime/orbit_alias_exchange.hpp"

#include <stdexcept>

#include "communication/mpi_session.hpp"

namespace compqsim {
namespace {

using orbit_alias_table::append_u64;
using orbit_alias_table::read_u64;

// Length-prefixed gather to root plus broadcast: every rank receives the
// concatenation of all ranks' byte strings in rank order.
std::vector<std::byte> gather_bytes(const std::vector<std::byte>& local) {
  std::vector<std::byte> prefixed;
  prefixed.reserve(8 + local.size());
  append_u64(prefixed, local.size());
  prefixed.insert(prefixed.end(), local.begin(), local.end());
  std::vector<std::byte> gathered = communication::gather_bytes_root(prefixed);
  communication::broadcast_bytes(gathered, 0);
  std::vector<std::byte> out;
  std::size_t position = 0;
  while (position + 8 <= gathered.size()) {
    const auto length = read_u64(gathered.data() + position);
    position += 8;
    if (length > gathered.size() - position)
      throw std::invalid_argument("compqsim: orbit alias table truncation");
    out.insert(out.end(), gathered.begin() + position,
               gathered.begin() + position + length);
    position += length;
  }
  if (position != gathered.size())
    throw std::invalid_argument("compqsim: orbit alias table trailing bytes");
  return out;
}

}  // namespace

std::vector<orbit_alias_table::Record> gather_orbit_alias_records(
    const std::vector<orbit_alias_table::Record>& local) {
  const auto bytes = gather_bytes(orbit_alias_table::serialize(local));
  return orbit_alias_table::parse(bytes.data(), bytes.size());
}

}  // namespace compqsim
