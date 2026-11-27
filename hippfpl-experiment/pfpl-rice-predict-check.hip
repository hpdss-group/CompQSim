#define main legacy_rice_audit_main
#include "pfpl-rice-check.hip"
#undef main

namespace {

constexpr unsigned kPrediction = 0x20u;
constexpr int kCoefficientScale = 32;
constexpr const char* kPredictEnv = "COMPQSIM_PFPL_PREDICT";
using GroupWords = std::array<std::uint32_t, kGroup>;

void set_prediction(bool enabled) {
  require(::setenv(kPredictEnv, enabled ? "1" : "0", 1) == 0, "Cannot set predictor test option");
}

std::int64_t signed_label(std::uint32_t word) {
  return std::int64_t(word >> 1) ^ -std::int64_t(word & 1u);
}

std::uint32_t coded_label(std::int64_t label) {
  return label >= 0 ? std::uint32_t(2 * label) : std::uint32_t(-2 * label - 1);
}

std::int64_t round_prediction(std::int64_t value) {
  const auto biased = value + kCoefficientScale / 2;
  return biased >= 0 ? biased / kCoefficientScale : -((-biased + kCoefficientScale - 1) / kCoefficientScale);
}

int signed_octet(unsigned octet) {
  return octet < 128 ? static_cast<int>(octet) : static_cast<int>(octet) - 256;
}

std::vector<unsigned char> predictor_input(std::size_t scalars, std::size_t stride,
                                            const std::array<float, kPackets>& bounds) {
  auto input = source_values(scalars, stride, bounds);
  std::uint32_t random = 1965800049u;
  for (std::size_t p = 0; p < kPackets; ++p) {
    auto* dst = input.data() + p * stride;
    const auto step = 2 * bounds[p];
    for (std::size_t c = 0; c < scalars / kScalarsPerChunk; ++c) {
      if (c == 1 || c == 3) continue;  // Original Raw and independent Rice chunks.
      for (std::size_t g = 0; g < kGroupCount; ++g) {
        const auto offset = c * kScalarsPerChunk + g * kGroup;
        if (c == 4) {
          for (std::size_t i = 0; i < kGroup; ++i)
            write(dst + (offset + i) * sizeof(float), (i == 1 ? -.5f : 0.f) * step);
          continue;
        }
        const auto draw_label = [&]() {
          const auto u = (double(advance(random)) + .5) / 4294967296.;
          return signed_label(static_cast<std::uint32_t>(-56. * std::log(u)));
        };
        // Every group shares a pairing distance. Its complex coefficient varies
        // with the chunk, so fitting one global coefficient cannot explain it.
        const int predictor_bit = 6;
        const bool sampled_chunk = c % 8 == 2;
        const int re = sampled_chunk || c % 3 == 1 ? -24 : 24;
        const int im = !sampled_chunk && c % 3 == 2 ? 12 : -16;
        for (std::size_t a = 0; a < kGroup / 2; ++a) {
          if (a & (1u << predictor_bit)) continue;
          const auto b = a | (1u << predictor_bit);
          const auto ar = draw_label();
          const auto ai = draw_label();
          const auto br = round_prediction(re * ar - im * ai);
          const auto bi = round_prediction(re * ai + im * ar);
          write(dst + (offset + 2 * a) * sizeof(float), (float(ar) + .25f) * step);
          write(dst + (offset + 2 * a + 1) * sizeof(float), (float(ai) + .25f) * step);
          write(dst + (offset + 2 * b) * sizeof(float), (float(br) + .25f) * step);
          write(dst + (offset + 2 * b + 1) * sizeof(float), (float(bi) + .25f) * step);
        }
        if (g == 0 || g == kGroupCount - 1) {
          const auto escape = (float(1u << 22) + 31.f) * step;
          // Each affected pair has only one escaped scalar. Its other three
          // words must retain their original labels exactly.
          write(dst + offset * sizeof(float), -escape);
          write(dst + (offset + 131) * sizeof(float), escape);
        }
      }
    }
  }
  return input;
}

std::size_t minimum_rice_group(const GroupWords& words, std::size_t metadata) {
  const auto escapes = std::count_if(words.begin(), words.end(), [](auto word) { return word >= kEscape; });
  std::size_t best = kChunkBytes;
  for (unsigned k = 0; k <= 22; ++k) {
    std::size_t unary = kGroup;
    for (const auto word : words)
      if (word < kEscape) unary += word >> k;
    best = std::min(best, kGroup * k / 8 + (unary + 7) / 8);
  }
  return 1 + metadata + best + (escapes ? 2 + 6 * escapes : 0);
}

struct PredictorAudit {
  std::size_t groups = 0, plain_groups = 0, chosen_chunks = 0, saved = 0;
  std::size_t escaped_groups = 0, negative_groups = 0;
  std::size_t first_slot = 0, first_chunk = 0, first_group = 0;
  bool has_first = false;
};

void verify_predicted_chunk(const unsigned char* chunk, std::size_t length, std::size_t packet,
                            std::size_t chunk_index, const std::array<std::uint32_t, kScalarsPerChunk>& expected,
                            PredictorAudit& audit) {
  require(length >= 2 * kGroupCount && read<std::uint16_t>(chunk) == 2 * kGroupCount,
          "Invalid predictor directory");
  for (std::size_t g = 0; g < kGroupCount; ++g) {
    const auto start = std::size_t(read<std::uint16_t>(chunk + 2 * g));
    const auto end = g + 1 == kGroupCount ? length : std::size_t(read<std::uint16_t>(chunk + 2 * (g + 1)));
    require(start < end && end <= length, "Invalid predictor group extent");
    const auto header = chunk[start];
    const unsigned k = header & 31u;
    const bool model = header & kPrediction;
    require(k <= 22 && !(header & 0x40u), "Invalid predictor group header");
    auto pos = start + 1;
    unsigned pairing_bit = 0;
    int re = 0, im = 0;
    if (model) {
      require(end - pos >= 3, "Truncated prediction model");
      pairing_bit = chunk[pos++];
      re = signed_octet(chunk[pos++]);
      im = signed_octet(chunk[pos++]);
      require(pairing_bit < 8 && re >= -127 && im >= -127, "Invalid serialized prediction model");
      if (!audit.has_first) {
        audit.first_slot = packet;
        audit.first_chunk = chunk_index;
        audit.first_group = g;
        audit.has_first = true;
      }
    }
    std::size_t escapes = 0;
    if (header & 0x80u) {
      require(end - pos >= 2, "Truncated predictor escape count");
      escapes = read<std::uint16_t>(chunk + pos);
      pos += 2;
      require(escapes > 0 && escapes <= kGroup, "Invalid predictor escape count");
    }
    const auto unary = pos + kGroup * k / 8;
    require(unary <= end && 6 * escapes <= end - unary, "Truncated predictor bits");
    const auto escape_start = end - 6 * escapes;
    const auto available = (escape_start - unary) * 8;
    std::size_t bit = 0, e = 0;
    GroupWords words{};
    for (std::size_t lane = 0; lane < kGroup; ++lane) {
      const auto first = bit;
      while (bit < available && !get_bit(chunk + unary, bit)) ++bit;
      require(bit < available, "Predictor unary stream ends inside a label");
      std::uint64_t word = std::uint64_t(bit++ - first) << k;
      for (unsigned i = 0; i < k; ++i)
        word |= std::uint64_t(get_bit(chunk + pos, lane * k + i)) << i;
      require(word < kEscape, "Predictor coded label exceeds QABS range");
      if (e < escapes) {
        const auto* entry = chunk + escape_start + 6 * e;
        const auto escaped = read<std::uint16_t>(entry);
        require(escaped >= lane && escaped < kGroup, "Invalid predictor escape lane order");
        if (escaped == lane) {
          require(word == 0, "Predictor escaped label is not a zero placeholder");
          word = read<std::uint32_t>(entry + 2);
          require(word >= kEscape, "Predictor did not preserve an escape word");
          ++e;
        }
      }
      words[lane] = static_cast<std::uint32_t>(word);
    }
    require(e == escapes && (bit + 7) / 8 == escape_start - unary, "Invalid predictor unary termination");
    require(end - start == minimum_rice_group(words, model ? 3 : 0),
            "Predictor group extent differs from independent exhaustive quote");
    GroupWords original{};
    std::copy_n(expected.begin() + g * kGroup, kGroup, original.begin());
    if (model) {
      require(end - start < minimum_rice_group(original, 0), "Prediction did not pay for its model bytes");
      const auto mask = 1u << pairing_bit;
      for (std::size_t b = 0; b < kGroup / 2; ++b) {
        if (!(b & mask)) continue;
        const auto a = b ^ mask;
        if (words[2 * a] >= kEscape || words[2 * a + 1] >= kEscape ||
            words[2 * b] >= kEscape || words[2 * b + 1] >= kEscape) continue;
        const auto ar = signed_label(words[2 * a]), ai = signed_label(words[2 * a + 1]);
        const auto br = signed_label(words[2 * b]) + round_prediction(re * ar - im * ai);
        const auto bi = signed_label(words[2 * b + 1]) + round_prediction(re * ai + im * ar);
        require(br >= -(1 << 22) && br < (1 << 22) && bi >= -(1 << 22) && bi < (1 << 22),
                "Inverse predictor label overflows QABS range");
        words[2 * b] = coded_label(br);
        words[2 * b + 1] = coded_label(bi);
      }
      ++audit.groups;
      audit.escaped_groups += escapes != 0;
      audit.negative_groups += re < 0 || im < 0;
    } else {
      ++audit.plain_groups;
    }
    require(words == original, "Predictor inverse differs from independent QABS labels");
  }
}

std::size_t chunk_offset(const unsigned char* packet, std::size_t chunks, std::size_t c) {
  std::size_t offset = kPrefix + 2 * chunks;
  for (std::size_t j = 0; j < c; ++j)
    offset += read<std::uint16_t>(packet + kPrefix + 2 * j) & kExtentMask;
  return offset;
}

void set_bit(unsigned char* destination, std::size_t bit) {
  destination[bit / 8] |= 1u << (bit % 8);
}

void replace_with_overflowing_chunk(Encoded& encoded, std::size_t slot, std::size_t stride,
                                     std::size_t chunks, std::size_t c) {
  // All coded labels are in range. Its first anchor is 2^21 with coefficient
  // 127/32, so one detail overflows only after applying the inverse transform.
  std::array<unsigned char, kChunkBytes> body{};
  std::size_t size = 2 * kGroupCount;
  for (std::size_t g = 0; g < kGroupCount; ++g) {
    write(body.data() + 2 * g, static_cast<std::uint16_t>(size));
    if (g == 0) {
      body[size++] = kPrediction | 22u;
      body[size++] = 0;
      body[size++] = 127;
      body[size++] = 0;
      size += kGroup * 22 / 8;
      for (std::size_t lane = 0; lane < kGroup; ++lane) set_bit(body.data() + size, lane + 1);
      size += (kGroup + 8) / 8;
    } else {
      body[size++] = 0;
      std::fill_n(body.data() + size, kGroup / 8, 0xff);
      size += kGroup / 8;
    }
  }
  auto* packet = encoded.packets.data() + slot * stride;
  const auto offset = chunk_offset(packet, chunks, c);
  const auto old = read<std::uint16_t>(packet + kPrefix + 2 * c) & kExtentMask;
  const auto tail = encoded.lengths[slot] - offset - old;
  require(offset + size + tail <= stride, "Overflow fixture exceeds packet slot capacity");
  std::memmove(packet + offset + size, packet + offset + old, tail);
  std::memcpy(packet + offset, body.data(), size);
  write(packet + kPrefix + 2 * c, static_cast<std::uint16_t>(kRice | size));
  encoded.lengths[slot] = offset + size + tail;
}

PredictorAudit predictor_audit() {
  constexpr std::size_t scalars = 2 * 65536;
  constexpr std::size_t chunks = scalars / kScalarsPerChunk;
  const std::array<float, kPackets> bounds{0x1p-17f, 0x1p-18f};
  Stream stream;
  const auto memory = hippfpl::BatchCodecF32::estimate(hippfpl::CodecKind::kRaw, scalars, kPackets);
  Buffer source(kPackets * memory.input_stride), packets(kPackets * memory.packet_stride);
  Buffer preview(source.bytes), decoded(source.bytes);
  const auto input = predictor_input(scalars, memory.input_stride, bounds);
  store(source, input);
  set_prediction(false);
  const auto stock = encode(false, source, packets, preview, bounds, stream, scalars, true, true);
  const auto rice = encode(true, source, packets, preview, bounds, stream, scalars, true, true);
  set_prediction(true);
  const auto predicted = encode(true, source, packets, preview, bounds, stream, scalars, true, true);
  const auto disabled = encode(false, source, packets, preview, bounds, stream, scalars, true, true);
  require(stock.preview == rice.preview && rice.preview == predicted.preview && stock.preview == disabled.preview,
          "Predictor changed an encode-time preview");
  require(disabled.lengths == stock.lengths && disabled.packets == stock.packets,
          "Prediction changed stock encoding with Rice disabled");
  const auto ordinary = compare_packets(stock, rice, memory.packet_stride, scalars,
                                        memory.input_stride, input, bounds, true);
  require(ordinary.rice && ordinary.raw && ordinary.stock > ordinary.raw,
          "Predictor fixture omitted direct Rice, BIT/RZE or Raw");
  PredictorAudit audit{};
  for (std::size_t p = 0; p < kPackets; ++p) {
    const auto* a = rice.packets.data() + p * memory.packet_stride;
    const auto* b = predicted.packets.data() + p * memory.packet_stride;
    require(read<std::uint64_t>(a) == read<std::uint64_t>(b) && read<float>(b + 8) == bounds[p],
            "Prediction changed the packet shape or ABS");
    std::size_t a_pos = kPrefix + 2 * chunks, b_pos = a_pos;
    bool has_rice = false;
    for (std::size_t c = 0; c < chunks; ++c) {
      const auto a_entry = read<std::uint16_t>(a + kPrefix + 2 * c);
      const auto b_entry = read<std::uint16_t>(b + kPrefix + 2 * c);
      const auto a_len = std::size_t(a_entry & kExtentMask);
      const auto b_len = std::size_t(b_entry & kExtentMask);
      require(b_len > 0 && b_len <= a_len && a_pos + a_len <= rice.lengths[p] &&
                  b_pos + b_len <= predicted.lengths[p],
              "Predictor packet extent grew or is invalid");
      if (b_entry & kRice) {
        require(a_len != kChunkBytes, "Prediction changed an original Raw chunk");
        const auto words = expected_words(input.data() + p * memory.input_stride + c * kChunkBytes, bounds[p]);
        verify_predicted_chunk(b + b_pos, b_len, p, c, words, audit);
        has_rice = true;
        ++audit.chosen_chunks;
      } else {
        require(a_entry == b_entry && !std::memcmp(a + a_pos, b + b_pos, a_len),
                "Prediction changed an unchosen chunk");
      }
      audit.saved += a_len - b_len;
      a_pos += a_len;
      b_pos += b_len;
    }
    require(a_pos == rice.lengths[p] && b_pos == predicted.lengths[p] &&
                read<std::uint32_t>(b + 12) == (has_rice ? kRiceTag : 0u),
            "Prediction directory did not cover the packet");
  }
  require(audit.groups && audit.plain_groups && audit.escaped_groups && audit.negative_groups && audit.saved,
          "Prediction fixture omitted the new wire, ordinary Rice, escaped pair, or signed coefficient");
  std::array<int, kPackets> status{};
  require(reload(true, stock, packets, decoded, bounds, stream, scalars, status) == stock.preview &&
              !status[0] && !status[1], "Prediction-capable decode did not preserve a BIT/RZE packet");
  require(reload(true, rice, packets, decoded, bounds, stream, scalars, status) == stock.preview &&
              !status[0] && !status[1], "Prediction-capable decode did not preserve an ordinary Rice packet");
  set_prediction(false);
  require(reload(false, predicted, packets, decoded, bounds, stream, scalars, status) == stock.preview &&
              !status[0] && !status[1], "Decoding with both encoders disabled did not preserve a predicted packet");

  const auto check_isolated = [&](const Encoded& bad, const char* error) {
    const auto output = reload(false, bad, packets, decoded, bounds, stream, scalars, status);
    const auto slot = audit.first_slot;
    const auto other = (slot + 1) % kPackets;
    require(status[slot] && !status[other], error);
    require(!std::memcmp(output.data() + other * memory.input_stride,
                         stock.preview.data() + other * memory.input_stride, memory.input_stride),
            "Malformed predicted packet changed the sibling slot");
    const auto first = output.begin() + slot * memory.input_stride;
    require(std::all_of(first, first + memory.input_stride, [](auto byte) { return byte == 0x3c; }),
            "Malformed predicted packet wrote partial output");
  };
  const auto original = predicted.packets.data() + audit.first_slot * memory.packet_stride;
  const auto payload = chunk_offset(original, chunks, audit.first_chunk);
  const auto model = audit.first_slot * memory.packet_stride + payload +
                     read<std::uint16_t>(original + payload + 2 * audit.first_group) + 1;
  auto bad = predicted;
  bad.packets[model] = 8;
  check_isolated(bad, "Invalid pairing bit did not fail in one slot");
  bad = predicted;
  bad.packets[model + 1] = 0x80;
  check_isolated(bad, "Reserved coefficient did not fail in one slot");
  bad = predicted;
  replace_with_overflowing_chunk(bad, audit.first_slot, memory.packet_stride, chunks, audit.first_chunk);
  check_isolated(bad, "Inverse-prediction overflow did not fail in one slot");
  return audit;
}

}  // namespace

int main() try {
  const auto audit = predictor_audit();
  std::cout << "PFPL_PREDICT_AUDIT_PASS predicted_groups=" << audit.groups
            << " plain_groups=" << audit.plain_groups
            << " escaped_groups=" << audit.escaped_groups
            << " negative_groups=" << audit.negative_groups
            << " rice_chunks=" << audit.chosen_chunks
            << " saved_vs_rice_bytes=" << audit.saved << " isolated_malformed_cases=3\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "PFPL_PREDICT_AUDIT_FAIL " << error.what() << '\n';
  return 1;
}
