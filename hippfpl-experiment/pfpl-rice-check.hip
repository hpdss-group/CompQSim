#include <hip/hip_runtime.h>
#include <hippfpl/batch_codec.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::size_t kScalarsPerChunk = 4096;
constexpr std::size_t kChunkBytes = kScalarsPerChunk * sizeof(float);
constexpr std::size_t kGroup = 512;
constexpr std::size_t kGroupCount = kScalarsPerChunk / kGroup;
constexpr std::size_t kPackets = 2;
constexpr std::size_t kPrefix = 16;
constexpr std::uint16_t kRice = 0x8000u;
constexpr std::uint16_t kExtentMask = 0x7fffu;
constexpr std::uint32_t kEscape = 1u << 23;
constexpr std::uint32_t kRiceTag = 0x45434952u;
constexpr const char* kRiceEnv = "COMPQSIM_PFPL_RICE";

void check(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Buffer {
  explicit Buffer(std::size_t size) : bytes(size) { check(hipMalloc(&data, bytes)); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  float* floats() const { return static_cast<float*>(data); }
  void* data = nullptr;
  std::size_t bytes;
};

struct Stream {
  Stream() { check(hipStreamCreateWithFlags(&data, hipStreamNonBlocking)); }
  ~Stream() { (void)hipStreamDestroy(data); }
  hipStream_t data = nullptr;
};

template<class T>
T read(const unsigned char* data) {
  T result;
  std::memcpy(&result, data, sizeof(T));
  return result;
}

template<class T>
void write(unsigned char* data, T value) {
  std::memcpy(data, &value, sizeof(value));
}

std::uint32_t advance(std::uint32_t& random) {
  return random = 1664525u * random + 1013904223u;
}

std::vector<unsigned char> load(const Buffer& buffer) {
  std::vector<unsigned char> host(buffer.bytes);
  check(hipMemcpy(host.data(), buffer.data, host.size(), hipMemcpyDeviceToHost));
  return host;
}

void store(const Buffer& buffer, const std::vector<unsigned char>& host) {
  require(host.size() == buffer.bytes, "Invalid fixture upload extent");
  check(hipMemcpy(buffer.data, host.data(), host.size(), hipMemcpyHostToDevice));
}

void set_rice(bool enabled) {
  require(::setenv(kRiceEnv, enabled ? "1" : "0", 1) == 0, "Cannot set Rice test option");
}

struct Encoded {
  std::array<std::size_t, kPackets> lengths{};
  std::vector<unsigned char> packets, preview;
};

Encoded encode(bool rice, const Buffer& source, const Buffer& packets, const Buffer& preview,
               const std::array<float, kPackets>& bounds, const Stream& stream,
               std::size_t scalars, bool mixed_bounds, bool with_preview) {
  set_rice(rice);
  hippfpl::BatchCodecF32 codec(hippfpl::CodecKind::kRaw, scalars, kPackets, stream.data);
  check(hipMemset(packets.data, 0xa5, packets.bytes));
  if (with_preview) check(hipMemset(preview.data, 0x3c, preview.bytes));
  auto* witness = with_preview ? preview.floats() : nullptr;
  Encoded encoded;
  if (mixed_bounds) {
    const auto memory = codec.memory_requirements();
    const auto scalar_stride = memory.input_stride / sizeof(float);
    auto* packet_slots = static_cast<unsigned char*>(packets.data);
    for (std::size_t i = 0; i < kPackets; ++i) {
      const auto offset = i * scalar_stride;
      codec.submit_compression(source.floats() + offset, packet_slots + i * memory.packet_stride,
                               1, bounds[i], witness ? witness + offset : nullptr);
      codec.finish_compression(&encoded.lengths[i]);
    }
  } else {
    codec.submit_compression(source.floats(), packets.data, kPackets, bounds[0], witness);
    codec.finish_compression(encoded.lengths.data());
  }
  encoded.packets = load(packets);
  if (with_preview) encoded.preview = load(preview);
  return encoded;
}

std::vector<unsigned char> reload(bool rice, const Encoded& encoded, const Buffer& packets,
                                  const Buffer& decoded, const std::array<float, kPackets>& bounds,
                                  const Stream& stream, std::size_t scalars,
                                  std::array<int, kPackets>& statuses) {
  set_rice(rice);
  hippfpl::BatchCodecF32 codec(hippfpl::CodecKind::kRaw, scalars, kPackets, stream.data);
  store(packets, encoded.packets);
  check(hipMemset(decoded.data, 0x3c, decoded.bytes));
  codec.submit_decompression_with_bounds(packets.data, encoded.lengths.data(), decoded.floats(),
                                          kPackets, bounds.data());
  codec.finish_decompression(statuses.data());
  return load(decoded);
}

std::vector<unsigned char> source_values(std::size_t scalars, std::size_t stride,
                                         const std::array<float, kPackets>& bounds) {
  std::vector<unsigned char> result(kPackets * stride, 0xa5);
  std::uint32_t random = 81521837u;
  for (std::size_t packet = 0; packet < kPackets; ++packet) {
    const auto step = 2 * bounds[packet];
    auto* block = result.data() + packet * stride;
    for (std::size_t i = 0; i < scalars; ++i) {
      const auto chunk = i / kScalarsPerChunk;
      const auto lane = i % kScalarsPerChunk;
      auto word = advance(random);
      float x = 0.f;
      if (chunk == 1) {
        // Broad finite FP32 bit patterns force a Raw chunk.
        const auto bits = (word & 0x807fffffu) | ((1u + (word >> 24) % 253u) << 23);
        x = read<float>(reinterpret_cast<const unsigned char*>(&bits));
      } else if (chunk % 3 == 0) {
        // Geometric zigzag labels make Rice win by more than its headers.
        const auto u = (double(word) + .5) / 4294967296.;
        const auto z = static_cast<int>(-15. * std::log(u));
        const auto signed_label = (z >> 1) ^ -(z & 1);
        x = (signed_label + .25f) * step;
        // Normal FP32 escape words on both sides of group/word boundaries.
        if (lane == 0 || lane == 31 || lane == 32 || lane == 511 || lane == 512 || lane == 4095)
          x = std::copysign((float(1u << 22) + float(lane + 3)) * step, lane % 2 ? 1.f : -1.f);
      } else if (chunk == 2) {
        // Zero, signed zero and exact nearest-rounding ties should agree bitwise.
        if (lane % 257 == 0) x = (lane % 2 ? -.5f : .5f) * step;
        else if (lane % 2) x = -0.f;
      }
      write(block + i * sizeof(float), x);
    }
  }
  return result;
}

struct Chunks {
  std::size_t rice = 0, stock = 0, raw = 0, saved = 0;
  std::size_t first_rice_directory = 0;
  std::size_t first_rice_payload = 0;
};

std::array<std::uint32_t, kScalarsPerChunk> expected_words(const unsigned char* input, float bound) {
  std::array<std::uint32_t, kScalarsPerChunk> result{};
  const auto step = 2 * bound;
  for (std::size_t lane = 0; lane < result.size(); ++lane) {
    const auto word = read<std::uint32_t>(input + lane * sizeof(float));
    const auto x = read<float>(input + lane * sizeof(float));
    const auto label = std::round(x / step);
    if (!(label > -float(kEscape / 2) && label < float(kEscape / 2)) ||
        std::abs(x - label * step) > bound) {
      require(word >= kEscape, "Fixture escape aliases an integer label");
      result[lane] = word;
    } else {
      const auto value = static_cast<std::int32_t>(label);
      result[lane] = (static_cast<std::uint32_t>(value) << 1) ^ (value < 0 ? UINT32_MAX : 0u);
    }
  }
  return result;
}

std::size_t exact_rice_extent(const std::array<std::uint32_t, kScalarsPerChunk>& words) {
  std::size_t bytes = 2 * kGroupCount;
  for (std::size_t group = 0; group < kGroupCount; ++group) {
    const auto first = words.begin() + group * kGroup;
    const auto last = first + kGroup;
    const auto escapes = std::count_if(first, last, [](auto word) { return word >= kEscape; });
    std::size_t best = kChunkBytes;
    for (unsigned k = 0; k <= 22; ++k) {
      std::size_t unary_bits = kGroup;
      for (auto it = first; it != last; ++it)
        if (*it < kEscape) unary_bits += *it >> k;
      best = std::min(best, kGroup * k / 8 + (unary_bits + 7) / 8);
    }
    bytes += 1 + best + (escapes > 0 ? 2 + 6 * escapes : 0);
  }
  return bytes;
}

unsigned get_bit(const unsigned char* first, std::size_t offset) {
  return (first[offset / 8] >> (offset % 8)) & 1u;
}

void verify_rice_body(const unsigned char* chunk, std::size_t extent,
                      const std::array<std::uint32_t, kScalarsPerChunk>& expected) {
  require(extent >= 2 * kGroupCount && read<std::uint16_t>(chunk) == 2 * kGroupCount,
          "Invalid initial Rice group offset");
  for (std::size_t group = 0; group < kGroupCount; ++group) {
    const auto begin = std::size_t(read<std::uint16_t>(chunk + group * 2));
    const auto end = group + 1 == kGroupCount ? extent :
        std::size_t(read<std::uint16_t>(chunk + (group + 1) * 2));
    require(begin < end && end <= extent, "Invalid Rice group extent");
    const auto header = chunk[begin];
    const auto k = header & 31u;
    require(k <= 22 && !(header & 0x60u), "Invalid Rice group width/reserved bits");
    auto remainder = begin + 1;
    std::size_t escapes = 0;
    if (header & 0x80u) {
      require(end - remainder >= 2, "Truncated Rice escape count");
      escapes = read<std::uint16_t>(chunk + remainder);
      remainder += 2;
      require(escapes > 0 && escapes <= kGroup, "Invalid Rice escape count");
    }
    const auto unary = remainder + kGroup * k / 8;
    require(unary <= end && 6 * escapes <= end - unary, "Truncated Rice remainder or escape table");
    const auto escape_start = end - 6 * escapes;
    const auto unary_extent = (escape_start - unary) * 8;
    std::size_t unary_bit = 0;
    std::size_t escape_index = 0;
    for (std::size_t lane = 0; lane < kGroup; ++lane) {
      const auto q_begin = unary_bit;
      while (unary_bit < unary_extent && !get_bit(chunk + unary, unary_bit)) ++unary_bit;
      require(unary_bit < unary_extent, "Rice unary stream ends inside a label");
      const auto high = unary_bit++ - q_begin;
      std::uint64_t low = 0;
      for (unsigned bit = 0; bit < k; ++bit)
        low |= std::uint64_t(get_bit(chunk + remainder, lane * k + bit)) << bit;
      auto word = (high << k) | low;
      require(word < kEscape, "Rice integer label overflows QABS range");
      if (escape_index < escapes) {
        const auto* escape = chunk + escape_start + 6 * escape_index;
        const auto lane_in_table = read<std::uint16_t>(escape);
        require(lane_in_table < kGroup && lane_in_table >= lane, "Rice escape lanes are not sorted/unique");
        if (lane_in_table == lane) {
          require(word == 0, "Rice escaped label does not use the zero placeholder");
          word = read<std::uint32_t>(escape + 2);
          require(word >= kEscape, "Rice escape does not preserve the exact QABS word");
          ++escape_index;
        }
      }
      require(word == expected[group * kGroup + lane], "Rice stream differs from independent QABS labels");
    }
    require(escape_index == escapes && (unary_bit + 7) / 8 == escape_start - unary,
            "Rice group contains extra symbols or trailing full bytes");
  }
}

Chunks compare_packets(const Encoded& stock, const Encoded& rice, std::size_t stride,
                      std::size_t scalars, std::size_t input_stride,
                      const std::vector<unsigned char>& input, const std::array<float, kPackets>& bounds,
                      bool rice_supported) {
  const auto uncompressed = scalars * sizeof(float);
  const auto chunks = (scalars + kScalarsPerChunk - 1) / kScalarsPerChunk;
  Chunks result;
  for (std::size_t p = 0; p < kPackets; ++p) {
    const auto* original = stock.packets.data() + p * stride;
    const auto* changed = rice.packets.data() + p * stride;
    const auto* source = input.data() + p * input_stride;
    require(read<std::uint64_t>(original) == uncompressed, "Invalid original input extent");
    require(read<std::uint64_t>(changed) == uncompressed && read<std::uint32_t>(original + 12) == 0,
            "Invalid PFPL packet header");
    require(read<float>(changed + 8) == bounds[p] && read<float>(original + 8) == bounds[p],
            "Rice changed the stored ABS bound");
    std::size_t before = kPrefix + 2 * chunks;
    std::size_t after = before;
    bool has_rice = false;
    for (std::size_t c = 0; c < chunks; ++c) {
      const auto raw_bytes = std::min(kChunkBytes, uncompressed - c * kChunkBytes);
      const auto directory_offset = kPrefix + 2 * c;
      const auto stock_bytes = read<std::uint16_t>(original + directory_offset);
      const auto marked_bytes = read<std::uint16_t>(changed + directory_offset);
      const auto changed_bytes = std::size_t(marked_bytes & kExtentMask);
      require(stock_bytes > 0 && stock_bytes <= raw_bytes && changed_bytes > 0 && changed_bytes <= raw_bytes &&
                  before + stock_bytes <= stock.lengths[p] && after + changed_bytes <= rice.lengths[p],
              "Invalid native chunk sizes");
      const bool use_rice = marked_bytes & kRice;
      const bool eligible = rice_supported && stock_bytes < raw_bytes && raw_bytes == kChunkBytes;
      if (eligible) {
        const auto words = expected_words(source + c * kChunkBytes, bounds[p]);
        const auto oracle = exact_rice_extent(words);
        require((oracle < stock_bytes) == use_rice, "Rice selection disagrees with exact byte quote");
        if (use_rice) {
          require(changed_bytes == oracle, "Rice extent differs from independent exhaustive quote");
          verify_rice_body(changed + after, changed_bytes, words);
        }
      } else {
        require(!use_rice, "Rice changed Raw or partial chunk");
      }
      if (use_rice) {
        require(stock_bytes < raw_bytes && changed_bytes < stock_bytes,
                "Rice switched a Raw or cheaper/equal BIT/RZE chunk");
        if (!result.rice) {
          result.first_rice_directory = p * stride + directory_offset;
          result.first_rice_payload = p * stride + after;
        }
        ++result.rice;
        has_rice = true;
        result.saved += stock_bytes - changed_bytes;
      } else {
        require(stock_bytes == changed_bytes && !std::memcmp(original + before, changed + after, stock_bytes),
                "Unselected chunk changed its byte stream");
        ++result.stock;
        result.raw += stock_bytes == raw_bytes;
      }
      before += stock_bytes;
      after += changed_bytes;
    }
    require(before == stock.lengths[p] && after == rice.lengths[p], "Directory does not cover native packet");
    require(read<std::uint32_t>(changed + 12) == (has_rice ? kRiceTag : 0),
            "Rice packet version disagrees with its chunks");
  }
  return result;
}

Chunks audit(std::size_t scalars, bool mixed_bounds, bool check_malformed) {
  // The public encode-time preview is restricted to aligned b16 AoS slots.
  // Exercise the ordinary Raw API and its Rice-off fallback on a partial tail.
  const bool with_preview = scalars == 2 * 65536;
  const auto second = mixed_bounds ? 0x1p-18f : 0x1p-17f;
  const std::array<float, kPackets> bounds{0x1p-17f, second};
  Stream stream;
  const auto memory = hippfpl::BatchCodecF32::estimate(hippfpl::CodecKind::kRaw, scalars, kPackets);
  Buffer source(kPackets * memory.input_stride), packets(kPackets * memory.packet_stride);
  Buffer preview(source.bytes), decoded(source.bytes);
  const auto input = source_values(scalars, memory.input_stride, bounds);
  store(source, input);

  const auto stock = encode(false, source, packets, preview, bounds, stream, scalars, mixed_bounds, with_preview);
  const auto rice = encode(true, source, packets, preview, bounds, stream, scalars, mixed_bounds, with_preview);
  auto stat = compare_packets(stock, rice, memory.packet_stride, scalars, memory.input_stride, input, bounds,
                              with_preview);
  if (with_preview) {
    require(stat.rice > 0 && stat.raw > 0 && stat.stock > 0 && stat.saved > 0,
            "Fixture must exercise Rice, BIT/RZE and Raw on the same call");
    require(stock.preview == rice.preview && stock.preview != input, "Rice changed an encoder preview word");
  } else {
    require(stat.rice == 0 && stat.saved == 0 && stock.lengths == rice.lengths,
            "Partial packets must retain the legacy wire");
  }

  std::array<int, kPackets> statuses{};
  const auto stock_output = reload(true, stock, packets, decoded, bounds, stream, scalars, statuses);
  require(!statuses[0] && !statuses[1] && (!with_preview || stock_output == stock.preview),
          "Rice-capable reload failed an existing native packet");
  require(reload(false, rice, packets, decoded, bounds, stream, scalars, statuses) == stock_output &&
              !statuses[0] && !statuses[1], "Rice reload differs bitwise with Rice encoding disabled");

  if (check_malformed) {
    const auto invalid_slot = stat.first_rice_directory / memory.packet_stride;
    const auto valid_slot = (invalid_slot + 1) % kPackets;
    const auto fails_in_only_one_slot = [&](const Encoded& malformed, const char* failure) {
      const auto output = reload(false, malformed, packets, decoded, bounds, stream, scalars, statuses);
      require(statuses[invalid_slot] && !statuses[valid_slot], failure);
      require(!std::memcmp(output.data() + valid_slot * memory.input_stride,
                           stock.preview.data() + valid_slot * memory.input_stride, memory.input_stride),
              "Malformed Rice packet changed another packet's output");
      const auto first = output.begin() + invalid_slot * memory.input_stride;
      require(std::all_of(first, first + memory.input_stride, [](auto value) { return value == 0x3c; }),
              "Malformed Rice packet wrote partially decoded output");
    };

    auto malformed = rice;
    write(malformed.packets.data() + stat.first_rice_directory, kRice);
    fails_in_only_one_slot(malformed, "Zero Rice extent did not trigger an isolated failure");

    malformed = rice;
    write(malformed.packets.data() + invalid_slot * memory.packet_stride + 12, std::uint32_t{0});
    fails_in_only_one_slot(malformed, "Rice marker without packet tag did not trigger an isolated failure");

    const auto* payload = rice.packets.data() + stat.first_rice_payload;
    const auto first_group = std::size_t(read<std::uint16_t>(payload));
    const auto second_group = std::size_t(read<std::uint16_t>(payload + 2));
    const auto header = payload[first_group];
    const auto k = header & 31u;
    require(header & 0x80u, "Malformed-wire fixture requires escaped words in its first Rice group");
    const auto escapes = std::size_t(read<std::uint16_t>(payload + first_group + 1));
    const auto unary = first_group + 3 + kGroup * k / 8;
    const auto escape_start = second_group - 6 * escapes;
    require(escapes >= 2 && unary < escape_start, "Malformed-wire fixture lacks unary or escaped fields");

    malformed = rice;
    write(malformed.packets.data() + stat.first_rice_payload, std::uint16_t{0});
    fails_in_only_one_slot(malformed, "Invalid Rice group offset did not trigger an isolated failure");

    malformed = rice;
    auto* corrupt = malformed.packets.data() + stat.first_rice_payload;
    corrupt[first_group] = 0x9fu;
    fails_in_only_one_slot(malformed, "Unsupported Rice width did not trigger an isolated failure");

    malformed = rice;
    corrupt = malformed.packets.data() + stat.first_rice_payload;
    write(corrupt + escape_start + 6, read<std::uint16_t>(payload + escape_start));
    fails_in_only_one_slot(malformed, "Duplicate Rice escape did not trigger an isolated failure");

    malformed = rice;
    corrupt = malformed.packets.data() + stat.first_rice_payload;
    std::fill(corrupt + unary, corrupt + escape_start, 0);
    fails_in_only_one_slot(malformed, "Unterminated Rice unary did not trigger an isolated failure");
  }
  return stat;
}

}  // namespace

int main() try {
  const auto uniform = audit(2 * 65536, false, true);
  const auto mixed = audit(2 * 65536, true, false);
  const auto partial = audit(3 * kScalarsPerChunk + 521, true, false);
  std::cout << "PFPL_RICE_AUDIT_PASS rice_chunks=" << uniform.rice + mixed.rice
            << " stock_chunks=" << uniform.stock + mixed.stock + partial.stock
            << " raw_chunks=" << uniform.raw + mixed.raw + partial.raw
            << " saved_bytes=" << uniform.saved + mixed.saved
            << " partial_legacy=1 mixed_preview=1\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "PFPL_RICE_AUDIT_FAIL " << error.what() << '\n';
  return 1;
}
