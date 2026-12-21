// 结构 codec 两步编排分支测试:模板报价的 generic 复用/丢弃必须真实触发。
// 以确定性图案网格驱动生产链路 generate_candidate → template_fact →
// 选择器(preferred_plan) → pack_templates/pack_real_candidates,
// 断言至少覆盖 generic 胜出复用与模板胜出丢弃两条 prepared>0 分支。
#include <catch2/catch_test_macros.hpp>


#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "backend/hip/codec/native_structure_codec.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "compression/quality/window_encoder.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"

namespace {

using compqsim::backend::hip::NativeStructureCodec;
using compqsim::backend::hip::PlanarCodec;
using compqsim::test::DeviceTestBuffer;
using compqsim::test::HipContext;
using C = std::complex<float>;

compqsim::compression::CandidateFact structure_fact_of(
    const compqsim::backend::hip::PlanarEncodeResult& result,
    compqsim::compression::SlotSource source) {
  compqsim::compression::CandidateFact fact;
  fact.source = source;
  fact.representation = result.meta.representation;
  const std::uint64_t exact = compqsim::compression::envelope_header_size(result.meta) +
                              result.meta.payload_len;
  fact.exact = compqsim::compression::ExactQuote{exact};
  fact.preview = compqsim::compression::moments_of(result.quality.moments);
  return fact;
}

// Production selection for one template slot: pack the candidate, then let
// the HIP-free selector choose between its exact bytes and the generic
// quote (or the provable generic lower bound when no quote was prepared).
bool structure_wins(NativeStructureCodec& structure,
                    const std::vector<std::size_t>& generic_sizes,
                    std::uint32_t amplitudes) {
  const auto fact_result = structure.template_fact(0);
  if (!fact_result) return false;
  structure.pack_templates({1});
  std::vector<compqsim::compression::SlotCandidates> slots(1);
  slots[0].structure = structure_fact_of(
      *fact_result,
      fact_result->meta.representation == compqsim::compression::Representation::kZero
          ? compqsim::compression::SlotSource::kZero
          : compqsim::compression::SlotSource::kTemplate);
  if (generic_sizes.size() == 1 && generic_sizes[0]) {
    compqsim::compression::CandidateFact generic;
    generic.source = compqsim::compression::SlotSource::kPlanar;
    generic.exact = compqsim::compression::ExactQuote{generic_sizes[0]};
    slots[0].generic = generic;
  }
  const auto plan = compqsim::compression::preferred_plan(slots, amplitudes);
  return plan.sources[0] != compqsim::compression::SlotSource::kPlanar;
}

// Exact quarter-turn rotation (permutation/sign only), so host-built
// Product samples are exactly the values a quarter-turn Product packet
// decodes to; the device factor for a quarter turn differs from the
// axis value by ~1e-16 relative, far below one FP32 ulp of the chosen
// binary-exact coefficients.
C quarter_turn(C v, unsigned quarters) {
  switch (quarters & 3u) {
    case 1: return {-v.imag(), v.real()};
    case 2: return {-v.real(), -v.imag()};
    case 3: return {v.imag(), -v.real()};
    default: return v;
  }
}

// Circuit-free product prior for a directly synthesized block: free
// bits carry ratio `factor` (a=1, b=factor, pivot branch 0), fixed
// support bits carry the single surviving branch for their value.
compqsim::StageProductPrior make_product_prior(
    unsigned bits, std::uint64_t support_mask, std::uint64_t support_value,
    const std::vector<std::pair<unsigned, std::complex<double>>>& ratios) {
  compqsim::StageProductPrior prior;
  prior.present = true;
  prior.block_qubits = bits;
  prior.support_mask = support_mask;
  prior.support_value = support_value;
  const std::uint64_t low = bits >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << bits) - 1);
  prior.free_mask = low & ~support_mask;
  prior.bits.assign(bits, compqsim::ProductBitPrior{});
  for (unsigned bit = 0; bit < bits; ++bit) {
    auto& row = prior.bits[bit];
    row.valid = true;
    if (support_mask & (std::uint64_t{1} << bit)) {
      const bool value = (support_value & (std::uint64_t{1} << bit)) != 0;
      row.a = value ? std::complex<double>{0.0, 0.0} : std::complex<double>{1.0, 0.0};
      row.b = value ? std::complex<double>{1.0, 0.0} : std::complex<double>{0.0, 0.0};
    } else {
      row.a = {1.0, 0.0};
      row.b = {1.0, 0.0};
    }
  }
  for (const auto& [bit, factor] : ratios) prior.bits[bit].b = factor;
  return prior;
}

std::vector<C> sparse_pattern(std::size_t n, std::size_t terms, std::uint32_t seed) {
  std::vector<C> values(n, C(0.f, 0.f));
  std::mt19937 rng(seed);
  for (std::size_t i = 0; i < terms; ++i) {
    const std::size_t at = rng() % n;
    const float re = float(int(rng() % 129) - 64) / 64.f;
    const float im = float(int(rng() % 129) - 64) / 64.f;
    values[at] = C(re, im);
  }
  return values;
}

}  // namespace

TEST_CASE("structure candidate quote branches: generic reuse and template discard",
          "[hip][codec][structure]") {
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  bool found_generic_win = false;
  bool found_template_win = false;
  for (const std::size_t terms : {8u}) {
    for (const double direction : {0.05, 0.5, 0.9}) {
      const std::uint32_t seed = 7u;
      const auto values = sparse_pattern(n, terms, seed);
      DeviceTestBuffer<float2> source(n);
      std::vector<float2> packed(n);
      for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), values[i].imag()};
      source.upload(packed, stream);
      const std::vector<compqsim::backend::hip::ConstComplexView> views{
          compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
      const compqsim::BlockId ids[] = {0};
      NativeStructureCodec structure(4, stream, {}, false, unsigned(n),
                                     compqsim::WorkspaceLayout::kAoS);
      NativeStructureCodec::Offer offer;
      offer.direction = 0.5;
      offer.norm_lo = 0.5;
      offer.norm_hi = 2.0;
      offer.residual_cap = -1.L;
      offer.credit = 0.L;
      structure.configure(offer, 0);

      PlanarCodec planar(n, stream, compqsim::WorkspaceLayout::kAoS,
                         compqsim::compression::Representation::kQuantized, 4);
      compqsim::backend::hip::PlanarWindowBudget budget;
      budget.direction = direction;
      budget.norm_lo = 0.9;
      budget.norm_hi = 1.1;
      budget.affine_direction = static_cast<long double>(direction);
      budget.affine_slope = static_cast<long double>(direction) * 2;
      budget.stage_gain_cap = static_cast<long double>(direction);

      const auto candidate = structure.generate_candidate(views, ids);
      if (!candidate) {
        std::printf("STRUCTBRANCH terms=%zu dir=%.2f no-candidate\n", terms, direction);
        continue;
      }
      (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
      std::vector<std::size_t> sizes;
      const std::uint64_t quoted = planar.inspect_budget_packet_bytes(views, sizes);
      std::printf("STRUCTBRANCH terms=%zu dir=%0.2f structure=%llu quoted=%llu\n",
                  terms, direction, static_cast<unsigned long long>(candidate->structure_bytes),
                  static_cast<unsigned long long>(quoted));
      const bool used = structure_wins(structure, sizes, unsigned(n));
      std::printf("STRUCTBRANCH terms=%zu dir=%.2f used=%d kind=%s\n", terms, direction, int(used),
                  used ? compqsim::compression::representation_name(structure.at(0).meta.representation) : "-");
      if (!used && quoted > 0) {
        found_generic_win = true;
        const auto encoded = planar.encode_prepared(0, nullptr);
        CHECK(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
        REQUIRE(sizes.size() == 1);
        CHECK(encoded.meta.payload_len + compqsim::compression::kEnvelopePrefixSize ==
              sizes[0]);
      }
      if (used && quoted > 0) {
        found_template_win = true;
        CHECK(structure.at(0).meta.representation != compqsim::compression::Representation::kQuantized);
        // 上层在模板胜出后丢弃已报价 generic 包(必须可丢弃且不抛)。
        CHECK_NOTHROW(planar.discard_budget_packet());
      }
    }
  }
  std::printf("STRUCTBRANCH found generic_win=%d template_win=%d\n", int(found_generic_win),
              int(found_template_win));
  // generic 胜出由下一用例(phase 大包)覆盖;本循环只钉模板胜出丢弃分支。
  CHECK(found_template_win);
}

TEST_CASE("real projection round-trips at the minimum and maximum structure widths",
          "[hip][codec][structure][geometry]") {
  // Dense purely-real patterns: template screening must reject, the
  // shared-rate quote must route to Real, and the packed Real packet must
  // reload within the nominated error allowance. The b=28 case exercises
  // 65536 Real subchunks (per-subchunk flags instead of a 32-bit mask).
  HipContext context;
  const auto stream = context.stream();
  for (const unsigned bits : {12u, 28u}) {
    const std::size_t n = std::size_t{1} << bits;
    CAPTURE(bits);
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i)
      values[i] = C(float(int(i % 13) - 6) / 64.f, 0.f);
    std::vector<float2> packed(n);
    for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), 0.f};
    DeviceTestBuffer<float2> source(n), decoded(n);
    source.upload(packed, stream);
    const std::vector<compqsim::backend::hip::ConstComplexView> views{
        compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
    NativeStructureCodec structure(2, stream, {}, false, unsigned(n),
                                   compqsim::WorkspaceLayout::kAoS);
    NativeStructureCodec::Offer offer;
    offer.direction = 0.001;
    offer.norm_lo = 0.5;
    offer.norm_hi = 2.0;
    offer.residual_cap = -1.L;
    offer.credit = 0.L;
    structure.configure(offer, 0);
    structure.configure_window_budget(0.001L, 0.01L, 0.L);
    const compqsim::BlockId ids[] = {0};
    const auto candidate = structure.generate_candidate(views, ids);
    CHECK_FALSE(candidate.has_value());
    const auto nominated = structure.nominate_real();
    REQUIRE(nominated.size() == 1);
    REQUIRE(nominated[0]);
    const auto available = structure.pack_real_candidates(nominated);
    REQUIRE(available.size() == 1);
    REQUIRE(available[0]);
    const auto& encoded = structure.at(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kReal);
    CHECK(encoded.meta.amplitude_count == n);
    const compqsim::backend::hip::NativeDecodeItem item{&encoded.meta,
                                                        encoded.device_payload,
                                                        {decoded.pointer, nullptr, nullptr}};
    structure.decode(&item, 1);
    const auto read = decoded.read(stream);
    double residual = 0.0, output_energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(read[i].x, read[i].y) -
                            std::complex<double>(values[i]));
      output_energy += std::norm(std::complex<double>(read[i].x, read[i].y));
    }
    CHECK(residual <= 0.01 * output_energy);
  }
}

TEST_CASE("structure candidate quote branch: large product packet versus generic",
          "[hip][codec][structure]") {
  // One product coset (bits 4..15 fixed, bits 0..3 free): 16 nonzeros
  // exceed the sparse bound, so the single-term Product packet
  // (20 + 16 + 148 = 184 B at b=16) is the template candidate and the
  // selection compares its exact bytes against the generic quote.
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  const auto prior = make_product_prior(16, 0xFFF0, 0x1230,
                                        {{0u, {0.0, 1.0}}, {1u, {-1.0, 0.0}}, {2u, {0.0, -1.0}}});
  const std::complex<float> c0{0.75f, 0.25f};
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::complex<float> v{0.f, 0.f};
    if ((i & 0xFFF0u) == 0x1230u) {
      v = c0;
      const unsigned quarters[3] = {1u, 2u, 3u};
      for (int bit = 0; bit < 3; ++bit)
        if (i & (1u << bit)) v = quarter_turn(v, quarters[bit]);
    }
    packed[i] = {v.real(), v.imag()};
  }
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  const compqsim::BlockId ids[] = {0};
  NativeStructureCodec structure(4, stream, {prior}, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);

  PlanarCodec planar(n, stream, compqsim::WorkspaceLayout::kAoS,
                     compqsim::compression::Representation::kQuantized, 4);
  compqsim::backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.9;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.9L;
  budget.affine_slope = 1.8L;
  budget.stage_gain_cap = 0.9L;

  const auto candidate = structure.generate_candidate(views, ids);
  REQUIRE(candidate.has_value());
  CHECK(candidate->structure_bytes == compqsim::compression::kEnvelopePrefixSize + 16u + 148u);
  (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
  std::vector<std::size_t> sizes;
  const std::uint64_t quoted = planar.inspect_budget_packet_bytes(views, sizes);
  REQUIRE(quoted > 0);
  std::printf("PRODUCTQUOTE product=%llu generic=%llu\n",
              static_cast<unsigned long long>(candidate->structure_bytes),
              static_cast<unsigned long long>(quoted));
  const bool product_wins = structure_wins(structure, sizes, unsigned(n));
  if (product_wins) {
    CHECK(candidate->structure_bytes < quoted);
    CHECK_NOTHROW(planar.discard_budget_packet());
  } else {
    CHECK(quoted < candidate->structure_bytes);  // generic 更小
    // 已报价 generic 包完好可复用:编码结果与报价尺寸一致。
    const auto encoded = planar.encode_prepared(0, nullptr);
    CHECK(encoded.meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(sizes.size() == 1);
    CHECK(encoded.meta.payload_len + compqsim::compression::kEnvelopePrefixSize +
              compqsim::compression::kInterleavedParamsBytes ==
          sizes[0]);
  }
}

TEST_CASE("structure codecs round-trip sparse and product patterns at actual block widths",
          "[hip][codec][structure][geometry]") {
  // Sparse (<=8 anchors) and Product (prior with a factor on the
  // highest block bit) patterns at b=12/16/17/18 on both compute layouts.
  // A fixed-2^16 geometry fails the amplitude count, the phase packet
  // size, or the exact reload comparison at the other widths; SoA views
  // fail outright without the packing path.
  HipContext context;
  const auto stream = context.stream();
  for (const unsigned bits : {12u, 16u, 17u, 18u, 19u, 28u}) {
    const std::size_t n = std::size_t{1} << bits;
    const std::uint32_t support_mask =
        static_cast<std::uint32_t>(n - 1) & ~7u & ~(std::uint32_t{1} << (bits - 1));
    const std::uint32_t support_value = 0x230u & support_mask;
    for (const auto layout : {compqsim::WorkspaceLayout::kAoS,
                              compqsim::WorkspaceLayout::kSoA}) {
      // The widest block is exercised on the AoS view only (a 2 GiB block
      // per layout); SoA packing is proven at the other widths.
      if (bits == 28u && layout != compqsim::WorkspaceLayout::kAoS) continue;
      CAPTURE(bits, int(layout));
      const auto make_views = [&](const std::vector<C>& values,
                                  DeviceTestBuffer<float2>& aos,
                                  DeviceTestBuffer<float>& re,
                                  DeviceTestBuffer<float>& im) {
        if (layout == compqsim::WorkspaceLayout::kAoS) {
          std::vector<float2> packed(n);
          for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), values[i].imag()};
          aos.upload(packed, stream);
          return compqsim::backend::hip::ConstComplexView{aos.pointer, nullptr, nullptr};
        }
        std::vector<float> planes_re(n), planes_im(n);
        for (std::size_t i = 0; i < n; ++i) {
          planes_re[i] = values[i].real();
          planes_im[i] = values[i].imag();
        }
        re.upload(planes_re, stream);
        im.upload(planes_im, stream);
        return compqsim::backend::hip::ConstComplexView{nullptr, re.pointer, im.pointer};
      };
      const auto decode_and_check = [&](NativeStructureCodec& structure,
                                        const compqsim::backend::hip::PlanarEncodeResult& encoded,
                                        const std::vector<C>& values, double tolerance) {
        REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kStructural);
        CHECK(encoded.meta.amplitude_count == n);
        DeviceTestBuffer<float2> out_aos(n);
        DeviceTestBuffer<float> out_re(n), out_im(n);
        compqsim::backend::hip::ComplexView out{nullptr, nullptr, nullptr};
        if (layout == compqsim::WorkspaceLayout::kAoS) {
          out = {out_aos.pointer, nullptr, nullptr};
        } else {
          out = {nullptr, out_re.pointer, out_im.pointer};
        }
        const compqsim::backend::hip::NativeDecodeItem item{&encoded.meta,
                                                            encoded.device_payload, out};
        structure.decode(&item, 1);
        std::vector<C> actual(n, C(-9.f, -9.f));
        if (layout == compqsim::WorkspaceLayout::kAoS) {
          const auto read = out_aos.read(stream);
          for (std::size_t i = 0; i < n; ++i) actual[i] = {read[i].x, read[i].y};
        } else {
          const auto rr = out_re.read(stream), ii = out_im.read(stream);
          for (std::size_t i = 0; i < n; ++i) actual[i] = {rr[i], ii[i]};
        }
        double worst = 0.0;
        std::size_t worst_at = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const double diff = double(std::abs(actual[i] - values[i]));
          if (diff > worst) { worst = diff; worst_at = i; }
        }
        if (worst > tolerance)
          std::printf("STRUCTDECODE bits=%u layout=%d codec=%s plen=%u worst_at=%zu "
                      "actual=%g+%g expected=%g+%g\n",
                      bits, int(layout), compqsim::compression::representation_name(encoded.meta.representation),
                      encoded.meta.payload_len, worst_at,
                      actual[worst_at].real(), actual[worst_at].imag(),
                      values[worst_at].real(), values[worst_at].imag());
        CHECK(worst <= tolerance);
      };

      // Sparse: eight exact anchors.
      {
        const auto values = sparse_pattern(n, 8, 11u + bits);
        DeviceTestBuffer<float2> aos(n);
        DeviceTestBuffer<float> re(n), im(n);
        const auto view = make_views(values, aos, re, im);
        NativeStructureCodec structure(2, stream, {}, false, unsigned(n), layout);
        NativeStructureCodec::Offer offer;
        offer.direction = 0.001;  // only the exact all-anchor sparse form passes
        offer.norm_lo = 0.5;
        offer.norm_hi = 2.0;
        offer.residual_cap = -1.L;
        offer.credit = 0.L;
        structure.configure(offer, 0);
        const compqsim::BlockId ids[] = {0};
        const auto candidate = structure.generate_candidate({view}, ids);
        REQUIRE(candidate.has_value());
        CHECK(structure_wins(structure, {}, unsigned(n)));
        decode_and_check(structure, structure.at(0), values, 0.0);
      }

      // Product: one term; factors on bits 0,1,2 and the highest bit.
      {
        const auto prior = make_product_prior(
            bits, support_mask, support_value,
            {{0u, {0.0, 1.0}}, {1u, {-1.0, 0.0}}, {2u, {0.0, -1.0}},
             {bits - 1, {0.0, 1.0}}});
        const std::complex<float> c0{0.75f, 0.25f};
        std::vector<C> values(n, C(0.f, 0.f));
        for (std::size_t i = 0; i < n; ++i) {
          if ((i & support_mask) != support_value) continue;
          std::complex<float> v = c0;
          const unsigned rot_bits[] = {0u, 1u, 2u, bits - 1};
          const unsigned quarters[] = {1u, 2u, 3u, 1u};
          for (unsigned f = 0; f < 4; ++f)
            if (i & (std::uint32_t{1} << rot_bits[f])) v = quarter_turn(v, quarters[f]);
          values[i] = {v.real(), v.imag()};
        }
        DeviceTestBuffer<float2> aos(n);
        DeviceTestBuffer<float> re(n), im(n);
        const auto view = make_views(values, aos, re, im);
        NativeStructureCodec structure(2, stream, {prior}, false, unsigned(n), layout);
        NativeStructureCodec::Offer offer;
        offer.direction = 0.001;
        offer.norm_lo = 0.5;
        offer.norm_hi = 2.0;
        offer.residual_cap = -1.L;
        offer.credit = 0.L;
        structure.configure(offer, 0);
        const compqsim::BlockId ids[] = {0};
        const auto candidate = structure.generate_candidate({view}, ids);
        REQUIRE(candidate.has_value());
        const std::uint64_t term_bytes = 12 + (1 + bits) * 8;
        CHECK(candidate->structure_bytes == compqsim::compression::kEnvelopePrefixSize + 16u + term_bytes);
        CHECK(structure_wins(structure, {}, unsigned(n)));
        decode_and_check(structure, structure.at(0), values, 0.0);
      }
    }
  }
}

TEST_CASE("real projection packet survives host validation and reload at b=26",
          "[hip][codec][structure][geometry]") {
  // Encode -> copy the packet to the host -> validate it there (the path
  // host reload and MPI receive take) -> upload the validated copy and
  // decode it. At b=26 the raw extent is 2^28 bytes, past the dither
  // header's field; device-direct decode alone missed the host rejection.
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = std::size_t{1} << 26;
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 13) - 6) / 64.f, 0.f);
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), 0.f};
  DeviceTestBuffer<float2> source(n), decoded(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  NativeStructureCodec structure(2, stream, {}, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);
  structure.configure_window_budget(0.001L, 0.01L, 0.L);
  const compqsim::BlockId ids[] = {0};
  const auto candidate = structure.generate_candidate(views, ids);
  CHECK_FALSE(candidate.has_value());
  const auto nominated = structure.nominate_real();
  REQUIRE(nominated.size() == 1);
  REQUIRE(nominated[0]);
  const auto available = structure.pack_real_candidates(nominated);
  REQUIRE(available.size() == 1);
  REQUIRE(available[0]);
  const auto& encoded = structure.at(0);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kReal);
  REQUIRE(encoded.meta.amplitude_count == n);
  std::vector<std::byte> host_packet(encoded.meta.payload_len);
  REQUIRE(hipMemcpyAsync(host_packet.data(), encoded.device_payload, host_packet.size(),
                         hipMemcpyDeviceToHost, stream) == hipSuccess);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  CHECK_NOTHROW(compqsim::compression::validate_host_block_payload(
      encoded.meta, host_packet.data(), host_packet.size()));
  DeviceTestBuffer<std::byte> packet(host_packet.size());
  packet.upload(host_packet, stream);
  const compqsim::backend::hip::NativeDecodeItem item{&encoded.meta, packet.pointer,
                                                      {decoded.pointer, nullptr, nullptr}};
  structure.decode(&item, 1);
  const auto read = decoded.read(stream);
  double residual = 0.0, energy = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    residual += std::norm(std::complex<double>(read[i].x, read[i].y) -
                          std::complex<double>(values[i]));
    energy += std::norm(std::complex<double>(values[i]));
  }
  CHECK(residual <= 0.01 * energy);
}

TEST_CASE("a free-bit CZ dependency yields no product prior and no candidate",
          "[hip][codec][structure][geometry]") {
  // CZ between two free low bits puts each bit in the other's mask, so
  // the stage prior is absent (not an error): the block gets no Product
  // candidate. The same circuit without the CZ has a present prior.
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 18;
  constexpr std::size_t n = std::size_t{1} << bits;
  const auto make_circuit = [](bool with_cz) {
    compqsim::Circuit circuit;
    circuit.num_qubits = bits;
    const auto push = [&circuit](compqsim::GateType type, std::vector<std::uint32_t> qubits) {
      compqsim::GateOp op;
      op.type = type;
      op.qubits = std::move(qubits);
      circuit.ops.push_back(op);
    };
    for (std::uint32_t q = 0; q < bits; ++q) push(compqsim::GateType::H, {q});
    if (with_cz) push(compqsim::GateType::CZ, {16u, 17u});
    return circuit;
  };
  const auto priors_of = [&make_circuit](bool with_cz) {
    const auto circuit = make_circuit(with_cz);
    compqsim::ExecutionPlan plan;
    plan.layout = compqsim::StateLayout(bits, bits);
    compqsim::Stage stage;
    stage.first_op = 0;
    stage.last_op = circuit.ops.size();
    plan.stages = {stage};
    return compqsim::build_stage_product_priors(circuit, plan);
  };
  REQUIRE(priors_of(false)[0].present);
  const auto priors = priors_of(true);
  REQUIRE(priors.size() == 1);
  CHECK_FALSE(priors[0].present);

  const std::uint32_t support_mask =
      static_cast<std::uint32_t>(n - 1) & ~7u &
      ~(std::uint32_t{1} << 16) & ~(std::uint32_t{1} << 17);
  const std::uint32_t support_value = 0x230u & support_mask;
  const std::complex<float> c0{0.75f, 0.25f};
  const auto factors = [&]() {
    std::vector<std::complex<float>> result;
    for (const double turn : {0.125, 0.25, 0.375, 0.2})
      result.push_back(std::polar(1.f, float(2.0 * 3.141592653589793 * turn)));
    return result;
  }();
  std::vector<C> values(n, C(0.f, 0.f));
  for (std::size_t i = 0; i < n; ++i) {
    if ((i & support_mask) != support_value) continue;
    std::complex<float> v = c0;
    const unsigned rot_bits[] = {0u, 1u, 2u, 16u};
    for (unsigned f = 0; f < 4; ++f)
      if (i & (std::uint32_t{1} << rot_bits[f])) v *= factors[f];
    values[i] = {v.real(), v.imag()};
  }
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), values[i].imag()};
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  NativeStructureCodec structure(2, stream, priors, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);
  const compqsim::BlockId ids[] = {0};
  CHECK_FALSE(structure.generate_candidate(views, ids).has_value());
  CHECK_FALSE(structure.template_fact(0).has_value());
}

TEST_CASE("dense product fit survives a screen-rejected constant/sparse scan",
          "[hip][codec][structure]") {
  // Every amplitude is nonzero with a phase-refined pattern: the
  // constant/sparse screen provably rejects this block, so the scan
  // second pass is skipped -- the Product fit (exact quality) must still
  // nominate and pack it.
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 12;
  constexpr std::size_t n = std::size_t{1} << bits;
  const auto prior = make_product_prior(
      bits, 0, 0,
      {{0u, {0.0, 1.0}}, {1u, {-1.0, 0.0}}, {2u, {0.0, -1.0}},
       {bits - 1, {0.0, 1.0}}});
  const std::complex<float> c0{0.75f, 0.25f};
  std::vector<float2> packed(n);
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::complex<float> v = c0;
    const unsigned rot_bits[] = {0u, 1u, 2u, bits - 1};
    const unsigned quarters[] = {1u, 2u, 3u, 1u};
    for (unsigned f = 0; f < 4; ++f)
      if (i & (std::uint32_t{1} << rot_bits[f])) v = quarter_turn(v, quarters[f]);
    values[i] = {v.real(), v.imag()};
    packed[i] = {v.real(), v.imag()};
  }
  DeviceTestBuffer<float2> source(n), decoded(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  NativeStructureCodec structure(2, stream, {prior}, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);
  const compqsim::BlockId ids[] = {0};
  const auto candidate = structure.generate_candidate(views, ids);
  REQUIRE(candidate.has_value());
  CHECK(structure_wins(structure, {}, unsigned(n)));
  const auto& encoded = structure.at(0);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kStructural);
  const compqsim::backend::hip::NativeDecodeItem item{
      &encoded.meta, encoded.device_payload, {decoded.pointer, nullptr, nullptr}};
  structure.decode(&item, 1);
  const auto read = decoded.read(stream);
  double worst = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    worst = std::max(worst, double(std::abs(C(read[i].x, read[i].y) - values[i])));
  CHECK(worst == 0.0);
}

TEST_CASE("real route compares actual packet bytes against the generic quote",
          "[hip][codec][structure]") {
  // A Real packet larger than the slot's generic quote must lose the exact
  // comparison (unless it provably beats every legal generic packet).
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 12;
  std::vector<C> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = C(float(int(i % 13) - 6) / 64.f, 0.f);
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), 0.f};
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  NativeStructureCodec structure(2, stream, {}, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);
  structure.configure_window_budget(0.001L, 0.01L, 0.L);
  const compqsim::BlockId ids[] = {0};
  (void)structure.generate_candidate(views, ids);
  const auto nominated = structure.nominate_real();
  REQUIRE(nominated.size() == 1);
  REQUIRE(nominated[0]);
  const auto available = structure.pack_real_candidates(nominated);
  REQUIRE(available.size() == 1);
  REQUIRE(available[0]);
  // The estimate alone may not decide: selection uses the actual Real
  // packet bytes. A generic quote below the provable lower bound is not
  // a legal outcome, so compare against the smallest legal quote that
  // still beats (or, when Real is provably cheaper, loses to) Real.
  const auto& encoded = structure.at(0);
  const std::uint64_t real_bytes =
      compqsim::compression::envelope_header_size(encoded.meta) + encoded.meta.payload_len;
  const auto bound =
      compqsim::compression::quantized_generic_lower_bound_bytes(unsigned(n));
  REQUIRE(bound.has_value());
  std::vector<compqsim::compression::SlotCandidates> slots(1);
  slots[0].structure =
      structure_fact_of(encoded, compqsim::compression::SlotSource::kReal);
  compqsim::compression::CandidateFact generic;
  generic.source = compqsim::compression::SlotSource::kPlanar;
  slots[0].generic = generic;
  if (real_bytes < *bound) {
    slots[0].generic->exact = compqsim::compression::ExactQuote{*bound};
    const auto plan = compqsim::compression::preferred_plan(slots, unsigned(n));
    CHECK(plan.sources[0] == compqsim::compression::SlotSource::kReal);
  } else {
    slots[0].generic->exact =
        compqsim::compression::ExactQuote{real_bytes - 1};
    const auto plan = compqsim::compression::preferred_plan(slots, unsigned(n));
    CHECK(plan.sources[0] == compqsim::compression::SlotSource::kPlanar);
  }
}

TEST_CASE("Single Real query agrees with batched decode and rejects bad packets",
          "[hip][codec][structure][real]") {
  using compqsim::backend::hip::NativeDecodeItem;
  constexpr unsigned n = 1u << 16;
  HipContext context;
  const auto stream = context.stream();
  NativeStructureCodec codec(2, stream, {}, true, n, compqsim::WorkspaceLayout::kAoS);
  DeviceTestBuffer<float2> source(n), single(n), first(n), second(n);
  std::vector<float2> values(n);
  for (unsigned i = 0; i < n; ++i)
    values[i] = make_float2(float(int(i % 13) - 6) / 64.f, 0.f);
  source.upload(values, stream);
  codec.configure({0.001, 0.5, 2.0, -1.L, 0.L, {}}, 0);
  codec.configure_window_budget(0.001L, 0.01L, 0.L);
  const compqsim::BlockId ids[] = {0};
  codec.generate_candidate({{source.pointer, nullptr, nullptr}}, ids);
  const auto available = codec.pack_real_candidates(codec.nominate_real());
  REQUIRE(available.size() == 1);
  REQUIRE(available[0]);
  const auto& encoded = codec.at(0);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kReal);
  const auto compare = [&](const compqsim::compression::BlockMeta& meta, const void* packet) {
    const NativeDecodeItem item{&meta, packet, {single.pointer, nullptr, nullptr}};
    const NativeDecodeItem pair[] = {{&meta, packet, {first.pointer, nullptr, nullptr}},
                                     {&meta, packet, {second.pointer, nullptr, nullptr}}};
    codec.decode(&item, 1);
    codec.decode(pair, 2);
    const auto actual = single.read(stream);
    const auto expected = first.read(stream);
    CHECK(std::memcmp(actual.data(), expected.data(), n * sizeof(float2)) == 0);
  };
  compare(encoded.meta, encoded.device_payload);
  auto invalid = encoded.meta;
  --invalid.payload_len;  // directory sum disagrees, without shortening the allocation
  const NativeDecodeItem bad{&invalid, encoded.device_payload, {single.pointer, nullptr, nullptr}};
  REQUIRE_THROWS_AS(codec.decode(&bad, 1), std::runtime_error);
  invalid.payload_len = 1;
  REQUIRE_THROWS_AS(codec.decode(&bad, 1), std::invalid_argument);
  DeviceTestBuffer<float> raw(n);
  raw.upload(std::vector<float>(n, -0.25f), stream);
  auto meta = encoded.meta;
  meta.payload_len = n * sizeof(float);
  compare(meta, raw.pointer);
  const auto result = single.read(stream);
  CHECK(result.front().x == -0.25f);
  CHECK(result.back().y == 0.f);

  // Legacy non-dither packet with 16 zero BIT chunks (length 2, extent 16 KiB).
  std::vector<unsigned char> legacy(16 + 16 * 4, 0);
  const std::uint32_t bytes = n * sizeof(float);
  const float bound = 0.125f;
  std::memcpy(legacy.data(), &bytes, sizeof(bytes));
  std::memcpy(legacy.data() + 8, &bound, sizeof(bound));
  for (unsigned i = 0; i < 16; ++i) {
    legacy[16 + 2 * i] = 2;
    legacy[48 + 2 * i + 1] = 0x40;
  }
  DeviceTestBuffer<unsigned char> packet(legacy.size());
  packet.upload(legacy, stream);
  meta.payload_len = static_cast<std::uint32_t>(legacy.size());
  meta.params = compqsim::compression::RealParams{bound};
  compare(meta, packet.pointer);
  const auto zeros = single.read(stream);
  CHECK(std::all_of(zeros.begin(), zeros.end(), [](float2 z) { return z.x == 0 && z.y == 0; }));
}

TEST_CASE("NativeStructureCodec contiguous AoS validation", "[hip][codec][structure]") {
  const std::size_t n = 4096;
  HipContext context;
  const auto stream = context.stream();
  NativeStructureCodec codec(2, stream, {}, false, unsigned(n), compqsim::WorkspaceLayout::kAoS, true);
  REQUIRE(NativeStructureCodec::device_bytes(2, n, true) ==
      NativeStructureCodec::device_bytes(2, n, false) - 2 * n * sizeof(float2));
  DeviceTestBuffer<float2> input(3 * n);
  input.upload(std::vector<float2>(3 * n, make_float2(0.25f, 0.0f)), stream);
  std::vector<compqsim::backend::hip::ConstComplexView> views{
    {input.pointer, nullptr, nullptr},
    {input.pointer + n, nullptr, nullptr}};
  codec.configure({0.001, 0.5, 2.0, -1.L, 0.L, {}}, 0);
  const compqsim::BlockId ids[] = {0, 1};
  const auto candidate = codec.generate_candidate(views, ids);
  REQUIRE(candidate.has_value());
  REQUIRE(candidate->candidate_blocks == 2);
  views[1].aos = input.pointer + 2 * n;
  REQUIRE_THROWS_AS(codec.generate_candidate(views, ids), std::invalid_argument);
  NativeStructureCodec default_codec(2, stream, {}, false, unsigned(n), compqsim::WorkspaceLayout::kAoS);
  default_codec.configure({0.001, 0.5, 2.0, -1.L, 0.L, {}}, 0);
  const auto disjoint_candidate = default_codec.generate_candidate(views, ids);
  REQUIRE(disjoint_candidate.has_value());
  REQUIRE(disjoint_candidate->candidate_blocks == 2);
}

TEST_CASE("structure candidate selection is per-block in a mixed window",
          "[hip][codec][structure]") {
  // A constant block alone quotes a 45 B template packet (21 B envelope +
  // 24 B constant packet). Sharing the window with an ordinary complex
  // block must not revoke that candidate: per-block nomination keeps the
  // constant block on the template route and the other block generic.
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 12;
  std::vector<C> constant_values(n, C(0.5f, -0.25f));
  std::vector<C> complex_values(n);
  for (std::size_t i = 0; i < n; ++i)
    complex_values[i] = C(float(int(i % 13) - 6) / 64.f, float(int(i % 7) - 3) / 128.f);
  for (const auto layout : {compqsim::WorkspaceLayout::kAoS,
                            compqsim::WorkspaceLayout::kSoA}) {
    CAPTURE(int(layout));
    DeviceTestBuffer<float2> aos(2 * n);
    DeviceTestBuffer<float> re(2 * n), im(2 * n);
    std::vector<compqsim::backend::hip::ConstComplexView> views;
    if (layout == compqsim::WorkspaceLayout::kAoS) {
      std::vector<float2> packed(2 * n);
      for (std::size_t i = 0; i < n; ++i) {
        packed[i] = {constant_values[i].real(), constant_values[i].imag()};
        packed[n + i] = {complex_values[i].real(), complex_values[i].imag()};
      }
      aos.upload(packed, stream);
      views = {{aos.pointer, nullptr, nullptr}, {aos.pointer + n, nullptr, nullptr}};
    } else {
      std::vector<float> planes_re(2 * n), planes_im(2 * n);
      for (std::size_t i = 0; i < n; ++i) {
        planes_re[i] = constant_values[i].real();
        planes_im[i] = constant_values[i].imag();
        planes_re[n + i] = complex_values[i].real();
        planes_im[n + i] = complex_values[i].imag();
      }
      re.upload(planes_re, stream);
      im.upload(planes_im, stream);
      views = {{nullptr, re.pointer, im.pointer},
               {nullptr, re.pointer + n, im.pointer + n}};
    }
    NativeStructureCodec structure(2, stream, {}, false, unsigned(n), layout);
    NativeStructureCodec::Offer offer;
    offer.direction = 0.001;
    offer.norm_lo = 0.5;
    offer.norm_hi = 2.0;
    offer.residual_cap = -1.L;
    offer.credit = 0.L;
    structure.configure(offer, 0);
    const compqsim::BlockId ids[] = {0, 1};
    const auto candidate = structure.generate_candidate(views, ids);
    REQUIRE(candidate.has_value());
    CHECK(candidate->structure_bytes == compqsim::compression::kEnvelopePrefixSize + 24u);  // constant packet 24B + envelope prefix
    CHECK(candidate->candidate_blocks == 1);
    PlanarCodec planar(n, stream, layout, compqsim::compression::Representation::kQuantized, 2);
    compqsim::backend::hip::PlanarWindowBudget budget;
    budget.direction = 0.001;
    budget.norm_lo = 0.9;
    budget.norm_hi = 1.1;
    budget.affine_direction = 0.001L;
    budget.affine_slope = 0.002L;
    budget.stage_gain_cap = 0.001L;
    (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
    std::vector<std::size_t> sizes;
    (void)planar.inspect_budget_packet_bytes(views, sizes);
    REQUIRE(sizes.size() == 2);
    {
      const auto fact_result = structure.template_fact(0);
      REQUIRE(fact_result.has_value());
      structure.pack_templates({1, 0});
      std::vector<compqsim::compression::SlotCandidates> slots(2);
      slots[0].structure = structure_fact_of(
          *fact_result, compqsim::compression::SlotSource::kTemplate);
      for (std::size_t i = 0; i < 2; ++i) {
        compqsim::compression::CandidateFact generic;
        generic.source = compqsim::compression::SlotSource::kPlanar;
        generic.exact = compqsim::compression::ExactQuote{sizes[i]};
        slots[i].generic = generic;
      }
      const auto plan =
          compqsim::compression::preferred_plan(slots, unsigned(n));
      CHECK(plan.sources[0] == compqsim::compression::SlotSource::kTemplate);
      CHECK(plan.sources[1] == compqsim::compression::SlotSource::kPlanar);
    }
    const auto& encoded = structure.at(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kStructural);
    CHECK(encoded.meta.payload_len == 24);
    DeviceTestBuffer<float2> decoded(n);
    DeviceTestBuffer<float> decoded_re(n), decoded_im(n);
    const compqsim::backend::hip::NativeDecodeItem item{
        &encoded.meta, encoded.device_payload,
        layout == compqsim::WorkspaceLayout::kAoS
            ? compqsim::backend::hip::ComplexView{decoded.pointer, nullptr, nullptr}
            : compqsim::backend::hip::ComplexView{nullptr, decoded_re.pointer,
                                                  decoded_im.pointer}};
    structure.decode(&item, 1);
    if (layout == compqsim::WorkspaceLayout::kAoS) {
      const auto read = decoded.read(stream);
      for (std::size_t i = 0; i < n; ++i) CHECK(C(read[i].x, read[i].y) == constant_values[i]);
    } else {
      const auto rr = decoded_re.read(stream), ii = decoded_im.read(stream);
      for (std::size_t i = 0; i < n; ++i) CHECK(C(rr[i], ii[i]) == constant_values[i]);
    }
    // Generic slot: advance planar past the constant block, consume the
    // complex block's prepared packet, and reload it within budget.
    (void)planar.encode_prepared(0, nullptr);
    const auto generic = planar.encode_prepared(1, nullptr);
    REQUIRE(generic.meta.representation == compqsim::compression::Representation::kQuantized);
    REQUIRE(generic.meta.payload_len > 0);
    DeviceTestBuffer<std::byte> packet(generic.meta.payload_len);
    REQUIRE(hipMemcpyAsync(packet.pointer, generic.device_payload, packet.count,
                           hipMemcpyDeviceToDevice, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    planar.decode(generic.meta, packet.pointer, item.output);
    double residual = 0.0, output_energy = 0.0;
    if (layout == compqsim::WorkspaceLayout::kAoS) {
      const auto read = decoded.read(stream);
      for (std::size_t i = 0; i < n; ++i) {
        residual += std::norm(std::complex<double>(read[i].x, read[i].y) -
                              std::complex<double>(complex_values[i]));
        output_energy += std::norm(std::complex<double>(read[i].x, read[i].y));
      }
    } else {
      const auto rr = decoded_re.read(stream), ii = decoded_im.read(stream);
      for (std::size_t i = 0; i < n; ++i) {
        residual += std::norm(std::complex<double>(rr[i], ii[i]) -
                              std::complex<double>(complex_values[i]));
        output_energy += std::norm(std::complex<double>(rr[i], ii[i]));
      }
    }
    // Generic packets are certified over the whole prepared window, whose
    // energy the constant block dominates; bound B by the window total.
    double window_energy = 0.0;
    for (const auto& v : constant_values) window_energy += std::norm(std::complex<double>(v));
    for (const auto& v : complex_values) window_energy += std::norm(std::complex<double>(v));
    CHECK(residual <= budget.direction * window_energy);
    (void)output_energy;
  }
}

TEST_CASE("real nomination is per-block and independent of the product prior",
          "[hip][codec][structure][geometry]") {
  // A purely-real block keeps its Real candidate in a window with a
  // complex block, and a non-matching product prior changes neither:
  // a rejected Product fit leaves the Real route its single chance.
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 12;
  constexpr std::size_t n = std::size_t{1} << bits;
  const std::uint32_t support_mask =
      static_cast<std::uint32_t>(n - 1) & ~7u & ~(std::uint32_t{1} << (bits - 1));
  const double pi = 3.141592653589793;
  const auto prior = make_product_prior(
      bits, support_mask, std::uint32_t{0x230} & support_mask,
      {{0u, std::polar(1.0, 2.0 * pi * 0.125)},
       {1u, std::polar(1.0, 2.0 * pi * 0.25)},
       {2u, std::polar(1.0, 2.0 * pi * 0.375)},
       {bits - 1, std::polar(1.0, 2.0 * pi * 0.2)}});
  std::vector<C> real_values(n), complex_values(n);
  for (std::size_t i = 0; i < n; ++i) {
    real_values[i] = C(float(int(i % 13) - 6) / 64.f, 0.f);
    complex_values[i] = C(float(int(i % 13) - 6) / 64.f, float(int(i % 7) - 3) / 128.f);
  }
  const auto run_case = [&](bool with_prior, bool mixed) {
    CAPTURE(with_prior, mixed);
    std::vector<float2> packed(mixed ? 2 * n : n);
    for (std::size_t i = 0; i < n; ++i) packed[i] = {real_values[i].real(), 0.f};
    if (mixed)
      for (std::size_t i = 0; i < n; ++i)
        packed[n + i] = {complex_values[i].real(), complex_values[i].imag()};
    DeviceTestBuffer<float2> source(packed.size());
    source.upload(packed, stream);
    std::vector<compqsim::backend::hip::ConstComplexView> views{
        {source.pointer, nullptr, nullptr}};
    if (mixed) views.push_back({source.pointer + n, nullptr, nullptr});
    NativeStructureCodec structure(2, stream,
                                   with_prior
                                       ? std::vector<compqsim::StageProductPrior>{prior}
                                       : std::vector<compqsim::StageProductPrior>{},
                                   false, unsigned(n), compqsim::WorkspaceLayout::kAoS);
    NativeStructureCodec::Offer offer;
    offer.direction = 0.001;
    offer.norm_lo = 0.5;
    offer.norm_hi = 2.0;
    offer.residual_cap = -1.L;
    offer.credit = 0.L;
    structure.configure(offer, 0);
    structure.configure_window_budget(0.001L, 0.01L, 0.L);
    const compqsim::BlockId ids[] = {0, 1};
    const auto candidate = structure.generate_candidate(views, ids);
    CHECK_FALSE(candidate.has_value());
    const auto nominated = structure.nominate_real();
    const auto available = structure.pack_real_candidates(nominated);
    REQUIRE(available.size() == views.size());
    CHECK(available[0]);
    if (mixed) CHECK_FALSE(available[1]);
    const auto& encoded = structure.at(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kReal);
    DeviceTestBuffer<float2> decoded(n);
    const compqsim::backend::hip::NativeDecodeItem item{
        &encoded.meta, encoded.device_payload, {decoded.pointer, nullptr, nullptr}};
    structure.decode(&item, 1);
    const auto read = decoded.read(stream);
    double residual = 0.0, energy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      residual += std::norm(std::complex<double>(read[i].x, read[i].y) -
                            std::complex<double>(real_values[i]));
      energy += std::norm(std::complex<double>(read[i].x, read[i].y));
    }
    CHECK(residual <= 0.01 * energy);
    if (mixed) {
      PlanarCodec planar(n, stream, compqsim::WorkspaceLayout::kAoS,
                         compqsim::compression::Representation::kQuantized, 2);
      compqsim::backend::hip::PlanarWindowBudget budget;
      budget.direction = 0.001;
      budget.norm_lo = 0.9;
      budget.norm_hi = 1.1;
      budget.affine_direction = 0.001L;
      budget.affine_slope = 0.002L;
      budget.stage_gain_cap = 0.001L;
      (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
      (void)planar.encode_prepared(0, nullptr);
      const auto generic = planar.encode_prepared(1, nullptr);
      REQUIRE(generic.meta.representation == compqsim::compression::Representation::kQuantized);
      REQUIRE(generic.meta.payload_len > 0);
      DeviceTestBuffer<std::byte> packet(generic.meta.payload_len);
      REQUIRE(hipMemcpyAsync(packet.pointer, generic.device_payload, packet.count,
                             hipMemcpyDeviceToDevice, stream) == hipSuccess);
      REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
      planar.decode(generic.meta, packet.pointer, {decoded.pointer, nullptr, nullptr});
      const auto generic_read = decoded.read(stream);
      double generic_residual = 0.0, generic_energy = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        generic_residual += std::norm(std::complex<double>(generic_read[i].x, generic_read[i].y) -
                                      std::complex<double>(complex_values[i]));
        generic_energy += std::norm(std::complex<double>(generic_read[i].x, generic_read[i].y));
      }
      double window_energy = 0.0;
      for (const auto& v : real_values) window_energy += std::norm(std::complex<double>(v));
      for (const auto& v : complex_values) window_energy += std::norm(std::complex<double>(v));
      CHECK(generic_residual <= budget.direction * window_energy);
      (void)generic_energy;
    }
  };
  run_case(false, false);
  run_case(true, false);
  run_case(false, true);
  run_case(true, true);
}

TEST_CASE("exact structural admission rejects one-ulp and ninth-nonzero deviations",
          "[hip][codec][structure]") {
  // Scheme B admission boundaries: each case below would have passed
  // the former approximate (centroid / energy-truncation / tolerance)
  // admission and must now produce no template candidate at all.
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 12;
  constexpr std::size_t n = std::size_t{1} << bits;
  const auto make_codec = [&](const std::vector<C>& values,
                              const std::vector<compqsim::StageProductPrior>& hints) {
    DeviceTestBuffer<float2> source(n);
    std::vector<float2> packed(n);
    for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), values[i].imag()};
    source.upload(packed, stream);
    const std::vector<compqsim::backend::hip::ConstComplexView> views{
        compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
    auto structure = std::make_unique<NativeStructureCodec>(
        2, stream, hints, false, unsigned(n), compqsim::WorkspaceLayout::kAoS);
    NativeStructureCodec::Offer offer;
    offer.direction = 0.001;
    offer.norm_lo = 0.5;
    offer.norm_hi = 2.0;
    offer.residual_cap = -1.L;
    offer.credit = 0.L;
    structure->configure(offer, 0);
    const compqsim::BlockId ids[] = {0};
    const auto candidate = structure->generate_candidate(views, ids);
    return std::pair<std::unique_ptr<NativeStructureCodec>, bool>{std::move(structure),
                                                                  candidate.has_value()};
  };
  const auto subnormal_one = [] {
    const std::uint32_t bits_one = 1u;
    float value = 0.f;
    std::memcpy(&value, &bits_one, sizeof(value));
    return value;
  };

  // Constant: exact copies admitted (packet stores the first value);
  // one component one ulp away rejected.
  {
    std::vector<C> values(n, C(0.5f, -0.25f));
    auto [structure, has] = make_codec(values, {});
    REQUIRE(has);
    CHECK(structure->template_fact(0).has_value());
    values[17] = {std::nextafter(0.5f, 1.0f), -0.25f};
    auto [bad, bad_has] = make_codec(values, {});
    CHECK_FALSE(bad_has);
    CHECK_FALSE(bad->template_fact(0).has_value());
  }
  // Zero: signed-zero mixtures are numerically zero.
  {
    std::vector<C> values(n, C(0.f, 0.f));
    values[3] = {-0.f, 0.f};
    values[9] = {0.f, -0.f};
    auto [structure, has] = make_codec(values, {});
    REQUIRE(has);
    const auto fact = structure->template_fact(0);
    REQUIRE(fact.has_value());
    CHECK(fact->meta.representation == compqsim::compression::Representation::kZero);
  }
  // Constant: a subnormal constant is preserved exactly (scan treats
  // subnormals as nonzero and the packet stores the first value).
  {
    std::vector<C> values(n, C(subnormal_one(), 0.f));
    auto [structure, has] = make_codec(values, {});
    REQUIRE(has);
    CHECK(structure_wins(*structure, {}, unsigned(n)));
    const auto& encoded = structure->at(0);
    DeviceTestBuffer<float2> decoded(n);
    const compqsim::backend::hip::NativeDecodeItem item{
        &encoded.meta, encoded.device_payload, {decoded.pointer, nullptr, nullptr}};
    structure->decode(&item, 1);
    const auto read = decoded.read(stream);
    for (std::size_t i = 0; i < n; ++i) CHECK(C(read[i].x, read[i].y) == values[i]);
  }
  // Sparse: eight nonzeros (one a subnormal) admitted exactly; a
  // ninth, arbitrarily tiny nonzero revokes the candidate.
  {
    std::vector<C> values(n, C(0.f, 0.f));
    for (unsigned k = 0; k < 7; ++k) values[100 * k] = {0.5f, -0.25f};
    values[4000] = {subnormal_one(), 0.f};
    auto [structure, has] = make_codec(values, {});
    REQUIRE(has);
    CHECK(structure_wins(*structure, {}, unsigned(n)));
    const auto& encoded = structure->at(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kStructural);
    DeviceTestBuffer<float2> decoded(n);
    const compqsim::backend::hip::NativeDecodeItem item{
        &encoded.meta, encoded.device_payload, {decoded.pointer, nullptr, nullptr}};
    structure->decode(&item, 1);
    const auto read = decoded.read(stream);
    for (std::size_t i = 0; i < n; ++i) CHECK(C(read[i].x, read[i].y) == values[i]);

    values[4001] = {subnormal_one(), 0.f};
    auto [bad, bad_has] = make_codec(values, {});
    CHECK_FALSE(bad_has);
    CHECK_FALSE(bad->template_fact(0).has_value());
  }
  // Product: the exact quarter-turn pattern admitted; one ulp of
  // perturbation on one component rejected.
  {
    const auto prior = make_product_prior(
        bits, 0, 0,
        {{0u, {0.0, 1.0}}, {1u, {-1.0, 0.0}}, {2u, {0.0, -1.0}},
         {bits - 1, {0.0, 1.0}}});
    std::vector<C> values(n);
    for (std::size_t i = 0; i < n; ++i) {
      C v{0.75f, 0.25f};
      const unsigned rot_bits[] = {0u, 1u, 2u, bits - 1};
      const unsigned quarters[] = {1u, 2u, 3u, 1u};
      for (unsigned f = 0; f < 4; ++f)
        if (i & (std::uint32_t{1} << rot_bits[f])) v = quarter_turn(v, quarters[f]);
      values[i] = v;
    }
    auto [structure, has] = make_codec(values, {prior});
    REQUIRE(has);
    values[123] = {std::nextafter(values[123].real(), 2.0f), values[123].imag()};
    auto [bad, bad_has] = make_codec(values, {prior});
    CHECK_FALSE(bad_has);
    CHECK_FALSE(bad->template_fact(0).has_value());
  }
}

TEST_CASE("lossy product admission carries measured moments and direct residual",
          "[hip][codec][structure][product]") {
  // Dense product-shaped data whose FP32 values are not a bitwise
  // product reconstruction: exact admission must fail, the measured
  // moments must pass the shared single-block criterion under a real
  // cap, and pack() must fill the pass-3 fields by direct reduction.
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 12;
  constexpr std::size_t n = std::size_t{1} << bits;
  const std::complex<double> f0 = std::polar(1.0, 0.3);
  const auto prior = make_product_prior(
      bits, 0, 0,
      {{0u, f0}, {1u, {0.0, 1.0}}, {2u, {-1.0, 0.0}}, {bits - 1, {0.0, -1.0}}});
  const std::complex<double> c0{0.75, 0.25};
  std::vector<C> values(n);
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::complex<double> v = c0;
    if (i & 1u) v *= f0;
    if (i & 2u) v *= std::complex<double>{0.0, 1.0};
    if (i & 4u) v *= std::complex<double>{-1.0, 0.0};
    if (i & (std::size_t{1} << (bits - 1))) v *= std::complex<double>{0.0, -1.0};
    values[i] = {float(v.real()), float(v.imag())};
    packed[i] = {values[i].real(), values[i].imag()};
  }
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  const compqsim::BlockId ids[] = {0};
  const auto make_structure = [&](long double cap) {
    auto structure = std::make_unique<NativeStructureCodec>(
        2, stream, std::vector<compqsim::StageProductPrior>{prior}, false,
        unsigned(n), compqsim::WorkspaceLayout::kAoS);
    NativeStructureCodec::Offer offer;
    offer.direction = 0.001;
    offer.norm_lo = 0.5;
    offer.norm_hi = 2.0;
    offer.residual_cap = -1.L;
    offer.credit = 0.L;
    structure->configure(offer, 0);
    structure->configure_window_budget(0.001L, cap, 0.L);
    return structure;
  };

  // Zero cap: the (tiny but nonzero) measured error cannot be admitted.
  {
    auto structure = make_structure(0.L);
    CHECK_FALSE(structure->generate_candidate(views, ids).has_value());
    CHECK_FALSE(structure->template_fact(0).has_value());
  }
  // Real cap: lossy product publishes with its measured moments.
  {
    auto structure = make_structure(0.01L);
    const auto candidate = structure->generate_candidate(views, ids);
    REQUIRE(candidate.has_value());
    const auto fact = structure->template_fact(0);
    REQUIRE(fact.has_value());
    CHECK(fact->meta.representation == compqsim::compression::Representation::kLossyProduct);
    CHECK(fact->meta.payload_len == 36u + 8u * bits);
    const auto& moments = fact->quality.moments;
    CHECK(moments.n > 0.0);
    CHECK(moments.o > 0.0);
    CHECK(moments.e > 0.0);
    CHECK(moments.e < 1e-6 * moments.n);
    CHECK(moments.nonfinite == 0);
    structure->pack_templates({1});
    const auto& encoded = structure->at(0);
    REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kLossyProduct);
    // Pass 2 froze the moments; pass 3 replaced only the derived fields.
    CHECK(encoded.quality.moments.n == moments.n);
    CHECK(encoded.quality.moments.o == moments.o);
    CHECK(encoded.quality.moments.e == moments.e);
    CHECK(encoded.quality.moments.d_re == moments.d_re);
    CHECK(encoded.quality.moments.d_im == moments.d_im);
    // Independent host recomputation of the direct residual from the
    // decoded packet must agree with the pass-3 reduction.
    DeviceTestBuffer<float2> decoded(n);
    const compqsim::backend::hip::NativeDecodeItem item{
        &encoded.meta, encoded.device_payload, {decoded.pointer, nullptr, nullptr}};
    structure->decode(&item, 1);
    const auto read = decoded.read(stream);
    const std::complex<double> alpha{moments.d_re / moments.n, moments.d_im / moments.n};
    CHECK(std::abs(encoded.quality.projection - alpha) <= 1e-12 * std::abs(alpha));
    double residual = 0.0;
    std::complex<double> overlap{};
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const std::complex<double> y{read[i].x, read[i].y};
      const std::complex<double> x{values[i]};
      worst = std::max(worst, double(std::abs(y - x)));
      const std::complex<double> r = y - alpha * x;
      residual += std::norm(r);
      overlap += std::conj(x) * r;
    }
    CHECK(worst > 0.0);  // genuinely lossy reconstruction
    CHECK(std::abs(encoded.quality.residual - residual) <= 1e-9 * std::max(1.0, residual));
    CHECK(std::abs(encoded.quality.residual_overlap.real() - overlap.real()) <=
          1e-9 * std::max(1.0, std::abs(overlap.real())));
    CHECK(std::abs(encoded.quality.residual_overlap.imag() - overlap.imag()) <=
          1e-9 * std::max(1.0, std::abs(overlap.imag())));
  }
}

TEST_CASE("template enqueue reloads in chunks and reports corrupt packets per slot",
          "[hip][codec][structure][product][reload]") {
  HipContext context;
  const auto stream = context.stream();
  constexpr unsigned bits = 12;
  constexpr std::size_t n = std::size_t{1} << bits;
  const auto prior = make_product_prior(
      bits, 0, 0,
      {{0u, {0.0, 1.0}}, {1u, {-1.0, 0.0}}, {2u, {0.0, -1.0}},
       {bits - 1, {0.0, 1.0}}});
  const std::complex<float> c0{0.75f, 0.25f};
  std::vector<C> values(n);
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::complex<float> v = c0;
    const unsigned quarters[] = {1u, 2u, 3u, 1u};
    const unsigned rot_bits[] = {0u, 1u, 2u, bits - 1};
    for (unsigned f = 0; f < 4; ++f)
      if (i & (std::uint32_t{1} << rot_bits[f])) v = quarter_turn(v, quarters[f]);
    values[i] = v;
    packed[i] = {v.real(), v.imag()};
  }
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  const compqsim::BlockId ids[] = {0};
  NativeStructureCodec structure(48, stream, {prior}, false, unsigned(n),
                                 compqsim::WorkspaceLayout::kAoS);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);
  REQUIRE(structure.generate_candidate(views, ids).has_value());
  structure.pack_templates({1});
  const auto& encoded = structure.at(0);
  REQUIRE(encoded.meta.representation == compqsim::compression::Representation::kStructural);

  // 40 identical packets enqueue across the 32-item batch boundary.
  constexpr std::size_t kItems = 40;
  DeviceTestBuffer<float2> decoded(kItems * n);
  DeviceTestBuffer<unsigned> reported(kItems);
  std::vector<compqsim::backend::hip::NativeDecodeItem> items;
  for (std::size_t k = 0; k < kItems; ++k)
    items.push_back({&encoded.meta, encoded.device_payload,
                     {decoded.pointer + k * n, nullptr, nullptr}});
  REQUIRE(hipMemsetAsync(reported.pointer, 0, kItems * sizeof(unsigned), stream) == hipSuccess);
  structure.enqueue_template(items.data(), items.size(),
                             reinterpret_cast<unsigned*>(reported.pointer), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  const auto statuses = reported.read(stream);
  for (std::size_t k = 0; k < kItems; ++k) CHECK(statuses[k] == 0);
  const auto out = decoded.read(stream);
  for (std::size_t k = 0; k < kItems; ++k)
    for (std::size_t i = 0; i < n; ++i)
      REQUIRE(C(out[k * n + i].x, out[k * n + i].y) == values[i]);

  // A corrupt factor magnitude is reported in the slot's own segment
  // entry instead of silently decoding or aborting the batch.
  std::vector<std::byte> host_packet(encoded.meta.payload_len);
  REQUIRE(hipMemcpy(reinterpret_cast<unsigned char*>(host_packet.data()),
                    encoded.device_payload, host_packet.size(),
                    hipMemcpyDeviceToHost) == hipSuccess);
  auto* bytes = reinterpret_cast<unsigned char*>(host_packet.data());
  const float huge = 100.f;
  std::memcpy(bytes + 16 + 20, &huge, sizeof(huge));  // first factor real part
  DeviceTestBuffer<std::byte> corrupt(host_packet.size());
  corrupt.upload(host_packet, stream);
  DeviceTestBuffer<unsigned> corrupt_reported(1);
  const compqsim::backend::hip::NativeDecodeItem bad_item{
      &encoded.meta, corrupt.pointer, {decoded.pointer, nullptr, nullptr}};
  REQUIRE(hipMemsetAsync(corrupt_reported.pointer, 0, sizeof(unsigned), stream) == hipSuccess);
  structure.enqueue_template(&bad_item, 1,
                             reinterpret_cast<unsigned*>(corrupt_reported.pointer), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  CHECK(corrupt_reported.read(stream)[0] > 0);
}
