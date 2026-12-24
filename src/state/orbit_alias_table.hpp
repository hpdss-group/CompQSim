// Shared orbit-alias record table: serialization and the amplitude
// rotation, used identically by the execution driver (stage-start owner
// fetch) and by result queries (remote owner resolution). Global gather
// lives in runtime/orbit_alias_exchange.hpp (state stays MPI-free).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <variant>
#include <vector>

#include "compression/block_format.hpp"
#include "core/types.hpp"
#include "state/compressed_state.hpp"

namespace compqsim::orbit_alias_table {

struct Record {
  BlockId alias = 0;
  BlockId owner = 0;
  std::uint64_t parity = 0;
  std::uint32_t local_xor = 0;
  std::uint8_t phase = 0;
};

inline constexpr std::size_t kRecordBytes = 8 + 8 + 8 + 4 + 1;

inline std::vector<Record> records_of(const CompressedState& state) {
  std::vector<Record> records;
  state.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
    const auto* params = std::get_if<compression::OrbitAliasParams>(&block.meta.params);
    if (block.meta.representation != compqsim::compression::Representation::kAlias || !params) return;
    records.push_back({id, params->owner, params->parity, params->local_xor,
                       static_cast<std::uint8_t>(params->phase)});
  });
  return records;
}

inline void append_u64(std::vector<std::byte>& out, std::uint64_t value) {
  for (unsigned i = 0; i < 8; ++i)
    out.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
}

inline std::uint64_t read_u64(const std::byte* data) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i)
    value |= std::uint64_t(static_cast<unsigned char>(data[i])) << (8 * i);
  return value;
}

inline std::vector<std::byte> serialize(const std::vector<Record>& records) {
  std::vector<std::byte> out;
  out.reserve(records.size() * kRecordBytes);
  for (const auto& record : records) {
    append_u64(out, record.alias);
    append_u64(out, record.owner);
    append_u64(out, record.parity);
    for (unsigned i = 0; i < 4; ++i)
      out.push_back(static_cast<std::byte>((record.local_xor >> (8 * i)) & 0xff));
    out.push_back(static_cast<std::byte>(record.phase));
  }
  return out;
}

inline std::vector<Record> parse(const std::byte* data, std::size_t size) {
  if (size % kRecordBytes != 0)
    throw std::invalid_argument("compqsim: orbit alias table size is not a record multiple");
  std::vector<Record> records;
  records.reserve(size / kRecordBytes);
  for (std::size_t position = 0; position < size; position += kRecordBytes) {
    Record record;
    record.alias = read_u64(data + position);
    record.owner = read_u64(data + position + 8);
    record.parity = read_u64(data + position + 16);
    record.local_xor = 0;
    for (unsigned i = 0; i < 4; ++i)
      record.local_xor |= std::uint32_t(static_cast<unsigned char>(data[position + 24 + i]))
                          << (8 * i);
    record.phase = static_cast<std::uint8_t>(
        static_cast<unsigned char>(data[position + 28]));
    records.push_back(record);
  }
  return records;
}

inline float flip_sign_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  bits ^= 0x80000000u;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Rotate one owner amplitude into the alias block: multiply by i^turn where
// turn depends on the parity of source & parity. Sign flips are bitwise so
// signed zeros keep their bit pattern (query bit-exactness).
inline StateAmplitude rotate_alias_value(StateAmplitude value, std::uint64_t source,
                                         std::uint64_t parity, unsigned phase) {
  const unsigned turn = (phase + 2u * __builtin_parityll(source & parity)) & 3u;
  const float re = value.real(), im = value.imag();
  switch (turn) {
    case 0: return {re, im};
    case 1: return {flip_sign_bits(im), re};
    case 2: return {flip_sign_bits(re), flip_sign_bits(im)};
    default: return {im, flip_sign_bits(re)};
  }
}

}  // namespace compqsim::orbit_alias_table
