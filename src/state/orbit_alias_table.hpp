// Shared orbit-alias record table: serialization, global gather, and the
// amplitude rotation, used identically by the execution driver (stage-start
// owner fetch) and by result queries (remote owner resolution).
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "communication/mpi_session.hpp"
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
    if (block.meta.codec != compression::kCodecOrbitAlias || !params) return;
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

// Length-prefixed gather to root plus broadcast: every rank receives the
// concatenation of all ranks' byte strings in rank order.
inline std::vector<std::byte> gather_bytes(const std::vector<std::byte>& local) {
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

inline std::vector<Record> gather_records(const std::vector<Record>& local) {
  const auto bytes = gather_bytes(serialize(local));
  return parse(bytes.data(), bytes.size());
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
