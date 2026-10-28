#include "backend/hip/native_workspace.hpp"

#include <climits>
#include <limits>
#include <stdexcept>

#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

namespace compqsim::backend::hip {
namespace {

constexpr std::uint64_t kChunkBytes = 16384;
constexpr std::uint64_t kModelValues = 131072;
constexpr std::uint64_t kBins = 256;
constexpr std::uint64_t kTable = 1024;
constexpr std::uint64_t kPartitions = 1024;
constexpr std::uint64_t kPivots = 511;
constexpr std::uint64_t kTiles = kModelValues / 4096;
constexpr std::uint64_t kStreams = 256;
constexpr std::uint64_t kScratchWords = 512 * 10 / 8 + 2;

// Only allocation-layout mirrors, not codec implementation. These correspond
// to codecs/Pcodec/src/detail/{engine,histogram}.cuh at b8e1945. CMake rejects
// native source changes; the assertions make a different host ABI fail closed.
using Word = unsigned long long;
struct BinLayout {
  Word lower, upper;
  unsigned weight, start, cutoff, bits, minbits;
};
struct NodeLayout {
  unsigned short symbol, next;
  unsigned char bits, pad[3];
};
struct ModelLayout {
  unsigned n, nb, log, ns, header, payload;
  BinLayout bins[kBins];
  unsigned short enc[kTable];
  NodeLayout dec[kTable];
};
struct RangeLayout {
  unsigned begin, end, sorted;
  Word low, high;
};
struct HistogramLayout {
  unsigned count;
  Word lo[kBins], hi[kBins];
  unsigned counts[kBins];
};
struct BoundaryLayout {
  Word value, before, after;
  unsigned left, right;
};
static_assert(sizeof(Word) == 8 && sizeof(unsigned) == 4 && sizeof(int) == 4 &&
              sizeof(float) == 4 && sizeof(unsigned short) == 2);
static_assert(sizeof(BinLayout) == 40 && sizeof(NodeLayout) == 8 &&
              sizeof(ModelLayout) == 20504 && sizeof(RangeLayout) == 32 &&
              sizeof(HistogramLayout) == 5128 && sizeof(BoundaryLayout) == 32);

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) {
    throw std::overflow_error("compqsim: native workspace size overflows");
  }
  return a + b;
}

}  // namespace

std::uint64_t hippfpl_native_workspace_bytes(const std::string& codec_name,
                                            std::size_t values) {
  const bool pfpl = codec_name == "pfpl" || codec_name == "pfpl_raw" ||
                    codec_name == "pfpl_xor";
  if (!pfpl && codec_name != "pcodec") {
    throw std::invalid_argument("compqsim: unknown native codec \"" + codec_name + "\"");
  }
  // Same FP32 scalar geometry as both native constructors. It also bounds all
  // fixed allocation products below uint64_t and hipCUB's int argument limits.
  if (values == 0 || values > std::size_t(INT_MAX - 262176) / sizeof(float)) {
    throw std::invalid_argument("compqsim: native FP32 input length is outside the supported domain");
  }
  const std::uint64_t bytes = std::uint64_t(values) * sizeof(float);
  if (pfpl) {
    const std::uint64_t chunks = (bytes + kChunkBytes - 1) / kChunkBytes;
    return sizeof(int) + chunks * sizeof(int);  // size + carry
  }
  if (bytes % kChunkBytes != 0) {
    throw std::invalid_argument("compqsim: Pcodec requires a whole multiple of 16 KiB per plane");
  }

  const std::uint64_t models = (std::uint64_t(values) + kModelValues - 1) / kModelValues;
  const std::uint64_t histogram_per_model =
      kPartitions * 4 + 4 + kPivots * 8 + kTiles * kPartitions * 4 +
      kPartitions * sizeof(RangeLayout) + 2 * kPartitions * 4 +
      sizeof(HistogramLayout) + kBins * sizeof(BoundaryLayout);
  const std::uint64_t engine_per_model =
      kBins * kBins * sizeof(float) + sizeof(ModelLayout) +
      kStreams * kScratchWords * sizeof(Word) + 2 * kStreams * 4 + 16;
  // Per value: histogram ids(2), partitioned(8), engine words(8), sorted(8).
  // Per context: total(8), error(4). Every native Buffer::alloc is counted.
  std::uint64_t result = 26 * std::uint64_t(values) +
                         models * (histogram_per_model + engine_per_model) + 12;

  std::size_t temporary = 0;
  // Match PartialHistogram's construction query, including models*1024 rather
  // than the models*64 segments used during execution. The null-storage path
  // performs device-property/size queries only and never reads the null arrays.
  const hipError_t status = hipcub::DeviceSegmentedRadixSort::SortKeys(
      nullptr, temporary, static_cast<const Word*>(nullptr), static_cast<Word*>(nullptr),
      static_cast<int>(values), static_cast<int>(models * kPartitions),
      static_cast<int*>(nullptr), static_cast<int*>(nullptr), 0, 64, nullptr);
  if (status != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: Pcodec workspace size query failed: ") +
                             hipGetErrorString(status));
  }
  result = checked_add(result, temporary);
  return result;
}

}  // namespace compqsim::backend::hip
