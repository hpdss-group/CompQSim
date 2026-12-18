// Trial GPU 质量测量回归(HIP 设备测试):
// - 独立 long-double 参考逐项核对全部质量矩/投影/残差/残差重叠;
// - AoS/SoA、b=12/16/17、非零 local_xor/parity、四种 phase 参数化;
// - 精确相等复用 Owner 质量,非精确以解码后 Owner(x̂)实测;
// - 多槽同时归约互不串扰;大误差非精确整组拒绝且零修改;
// - 真实 Planar 编码包解码后测量;组内 Alias 仅替换 mate 槽。
#include <catch2/catch_test_macros.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "backend/hip/codec/native_orbit_alias.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "compression/envelope_format.hpp"
#include "compression/quality/alias_selection.hpp"
#include "compression/quality/budget_ledger.hpp"

namespace {

using compqsim::backend::hip::orbit_alias::Trial;
using compqsim::compression::BlockQuality;
using compqsim::compression::CompressedBlock;
using compqsim::compression::Representation;
using compqsim::compression::WindowBudgetLedger;

constexpr unsigned kSlots = 2;

// ---- 独立参考:mask 旋转语义的双遍 long double 测度(与生产公式独立实现) ----
float2 rotate_ref(float2 v, std::uint64_t source, std::uint64_t parity, unsigned phase) {
  const unsigned turn = (phase + 2u * __builtin_parityll(source & parity)) & 3u;
  auto neg = [](float f) { return -f; };
  switch (turn) {
    case 0: return v;
    case 1: return {neg(v.y), v.x};
    case 2: return {neg(v.x), neg(v.y)};
    default: return {v.y, neg(v.x)};
  }
}

struct ReferenceQuality {
  BlockQuality quality;
  long double scale_n = 0, scale_o = 0, scale_d = 0, scale_e = 0, scale_r = 0, scale_ov = 0;
};

// 两遍测度:input=a(真振幅),output=b(重建)。与旧 CPU alias_block_quality 同口径。
ReferenceQuality reference_measure(const std::vector<float2>& a,
                                   const std::vector<float2>& b) {
  ReferenceQuality ref;
  long double n = 0, o = 0, dre = 0, dim = 0, e = 0;
  std::uint64_t nonfinite = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const long double ar = a[i].x, ai = a[i].y, br = b[i].x, bi = b[i].y;
    if (!std::isfinite(ar) || !std::isfinite(ai) || !std::isfinite(br) || !std::isfinite(bi)) {
      ++nonfinite;
      continue;
    }
    n += ar * ar + ai * ai;
    o += br * br + bi * bi;
    dre += ar * br + ai * bi;
    dim += ar * bi - ai * br;
    e += (br - ar) * (br - ar) + (bi - ai) * (bi - ai);
    ref.scale_n += std::fabs(ar * ar + ai * ai);
    ref.scale_o += std::fabs(br * br + bi * bi);
    ref.scale_d += std::fabs(ar * br) + std::fabs(ai * bi) + std::fabs(ar * bi) +
                   std::fabs(ai * br);
    ref.scale_e += std::fabs((br - ar) * (br - ar) + (bi - ai) * (bi - ai));
  }
  BlockQuality q;
  q.moments = {double(n), double(o), double(dre), double(dim), double(e), nonfinite};
  if (!nonfinite) {
    const std::complex<long double> proj =
        n > 0 ? std::complex<long double>(dre, dim) / n : std::complex<long double>{};
    q.projection = {double(proj.real()), double(proj.imag())};
    long double residual = 0, ovr = 0, ovi = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const long double ar = a[i].x, ai = a[i].y, br = b[i].x, bi = b[i].y;
      const long double rr = br - (proj.real() * ar - proj.imag() * ai);
      const long double ri = bi - (proj.real() * ai + proj.imag() * ar);
      residual += rr * rr + ri * ri;
      ovr += ar * rr + ai * ri;
      ovi += ar * ri - ai * rr;
      ref.scale_r += std::fabs(rr * rr + ri * ri);
      ref.scale_ov += std::fabs(ar * rr) + std::fabs(ai * ri) + std::fabs(ar * ri) +
                      std::fabs(ai * rr);
    }
    q.residual = double(residual);
    q.residual_overlap = {double(ovr), double(ovi)};
  }
  ref.quality = q;
  return ref;
}

void check_quality_close(const BlockQuality& got, const ReferenceQuality& ref,
                         long double amps) {
  // 双精度树形归约误差界:条数项 × eps × 绝对项和(宽松常数,公式错误量级远超)。
  const long double tol_unit = 256.0L * std::numeric_limits<long double>::epsilon() * amps;
  auto close = [&](double g, double r, long double scale) {
    const long double bound = tol_unit * std::max<long double>(scale, 1.0L) + 1e-12L;
    CHECK(std::fabs(static_cast<long double>(g) - r) <= bound);
  };
  close(got.moments.n, ref.quality.moments.n, ref.scale_n);
  close(got.moments.o, ref.quality.moments.o, ref.scale_o);
  close(got.moments.d_re, ref.quality.moments.d_re, ref.scale_d);
  close(got.moments.d_im, ref.quality.moments.d_im, ref.scale_d);
  close(got.moments.e, ref.quality.moments.e, ref.scale_e);
  close(got.residual, ref.quality.residual, ref.scale_r);
  close(got.projection.real(), ref.quality.projection.real(), 1.0L);
  close(got.projection.imag(), ref.quality.projection.imag(), 1.0L);
  close(got.residual_overlap.real(), ref.quality.residual_overlap.real(), ref.scale_ov);
  close(got.residual_overlap.imag(), ref.quality.residual_overlap.imag(), ref.scale_ov);
  CHECK(got.moments.nonfinite == ref.quality.moments.nonfinite);
}

struct StreamGuard {
  hipStream_t stream = nullptr;
  StreamGuard() { compqsim::hip_check(hipStreamCreate(&stream), "create stream"); }
  ~StreamGuard() { static_cast<void>(hipStreamDestroy(stream)); }
};

struct DeviceFloat2 {
  float2* data = nullptr;
  explicit DeviceFloat2(std::size_t count) {
    compqsim::hip_check(hipMalloc(reinterpret_cast<void**>(&data), count * sizeof(float2)),
                        "alloc float2");
  }
  ~DeviceFloat2() {
    if (data) static_cast<void>(hipFree(data));
  }
  DeviceFloat2(const DeviceFloat2&) = delete;
  DeviceFloat2& operator=(const DeviceFloat2&) = delete;
  void upload(const std::vector<float2>& host) {
    compqsim::hip_check(hipMemcpy(data, host.data(), host.size() * sizeof(float2),
                                  hipMemcpyHostToDevice),
                        "upload float2");
  }
  std::vector<float2> download(std::size_t count) const {
    std::vector<float2> out(count);
    compqsim::hip_check(hipMemcpy(out.data(), data, count * sizeof(float2),
                                  hipMemcpyDeviceToHost),
                        "download float2");
    return out;
  }
};

struct DeviceFloat {
  float* data = nullptr;
  explicit DeviceFloat(std::size_t count) {
    compqsim::hip_check(hipMalloc(reinterpret_cast<void**>(&data), count * sizeof(float)),
                        "alloc float");
  }
  ~DeviceFloat() {
    if (data) static_cast<void>(hipFree(data));
  }
  DeviceFloat(const DeviceFloat&) = delete;
  DeviceFloat& operator=(const DeviceFloat&) = delete;
  void upload(const float* host, std::size_t count) {
    compqsim::hip_check(hipMemcpy(data, host, count * sizeof(float), hipMemcpyHostToDevice),
                        "upload float");
  }
};

compqsim::stage_fidelity::CertifiedStageLimits test_limits() {
  compqsim::stage_fidelity::CertifiedStageLimits limits;
  limits.direction = 0.1L;
  limits.slope = 0.2L;
  limits.lo = 1.L;
  limits.hi = 1.L;
  return limits;
}

std::vector<CompressedBlock> make_outputs(const std::vector<compqsim::BlockId>& ids,
                                          std::size_t amps) {
  std::vector<CompressedBlock> outputs(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    outputs[i].id = ids[i];
    outputs[i].meta.representation = Representation::kRaw;
    outputs[i].meta.amplitude_count = static_cast<std::uint32_t>(amps);
    outputs[i].meta.payload_len = amps * sizeof(float2);
  }
  return outputs;
}

compqsim::compression::unified_window::Moments aggregate_of(
    const std::vector<BlockQuality>& q) {
  compqsim::compression::unified_window::Moments m;
  for (const auto& b : q) m.add(b.moments);
  return m;
}

std::vector<float2> random_amps(std::mt19937& rng, std::size_t amps) {
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float2> out(amps);
  for (auto& v : out) v = {dist(rng), dist(rng)};
  return out;
}

// 生成 (x, x̂, y, recon) 四元组:owner 块 base,local_xor 置换、parity/phase 旋转。
struct CaseData {
  std::vector<std::vector<float2>> x, xh, y, recon;
};

CaseData make_case(std::mt19937& rng, unsigned b, unsigned local_xor, std::uint64_t parity,
                   unsigned phase, float delta, float perturb) {
  const std::size_t amps = std::size_t{1} << b;
  CaseData data;
  for (unsigned slot = 0; slot < kSlots; ++slot) {
    const compqsim::BlockId owner_id = slot;  // block bit0 = slot
    const auto base = std::uint64_t(owner_id) << b;
    auto xs = random_amps(rng, amps);
    auto xhs = xs;
    for (auto& v : xhs) v.x += delta * (slot == 0 ? 1.f : 0.37f);
    std::vector<float2> ys(amps), recs(amps);
    for (std::size_t i = 0; i < amps; ++i) {
      const std::size_t j = i ^ local_xor;
      ys[j] = rotate_ref(xs[i], base | i, parity, phase);
      recs[j] = rotate_ref(xhs[i], base | i, parity, phase);
    }
    ys[(slot * 131 + 7) % amps].x += perturb * (slot == 0 ? 1.f : -0.6f);
    ys[(slot * 977 + 3) % amps].y += perturb * 0.5f;
    data.x.push_back(std::move(xs));
    data.xh.push_back(std::move(xhs));
    data.y.push_back(std::move(ys));
    data.recon.push_back(std::move(recs));
  }
  return data;
}

void run_cross_case(unsigned b, compqsim::WorkspaceLayout layout, unsigned local_xor,
                    std::uint64_t parity, unsigned phase, float delta, float perturb,
                    std::uint32_t seed) {
  const std::size_t amps = std::size_t{1} << b;
  std::mt19937 rng(seed);
  const CaseData data = make_case(rng, b, local_xor, parity, phase, delta, perturb);

  StreamGuard guard;
  DeviceFloat2 owner_aos(kSlots * amps);
  DeviceFloat2 mate_aos(kSlots * amps);
  DeviceFloat owner_real(kSlots * amps), owner_imag(kSlots * amps);
  DeviceFloat mate_real(kSlots * amps), mate_imag(kSlots * amps);
  auto split = [](const std::vector<std::vector<float2>>& blocks, unsigned slots,
                  DeviceFloat& real, DeviceFloat& imag) {
    std::vector<float> r(slots * blocks[0].size()), im(slots * blocks[0].size());
    for (unsigned s = 0; s < slots; ++s)
      for (std::size_t i = 0; i < blocks[s].size(); ++i) {
        r[s * blocks[s].size() + i] = blocks[s][i].x;
        im[s * blocks[s].size() + i] = blocks[s][i].y;
      }
    real.upload(r.data(), r.size());
    imag.upload(im.data(), im.size());
  };
  compqsim::backend::hip::ConstComplexView owner_view;
  compqsim::backend::hip::ConstComplexView mate_view;
  if (layout == compqsim::WorkspaceLayout::kAoS) {
    std::vector<float2> host(kSlots * amps);
    std::copy(data.x[0].begin(), data.x[0].end(), host.begin());
    std::copy(data.x[1].begin(), data.x[1].end(), host.begin() + amps);
    owner_aos.upload(host);
    std::copy(data.y[0].begin(), data.y[0].end(), host.begin());
    std::copy(data.y[1].begin(), data.y[1].end(), host.begin() + amps);
    mate_aos.upload(host);
    owner_view = {owner_aos.data, nullptr, nullptr};
    mate_view = {mate_aos.data, nullptr, nullptr};
  } else {
    split(data.x, kSlots, owner_real, owner_imag);
    split(data.y, kSlots, mate_real, mate_imag);
    owner_view = {nullptr, owner_real.data, owner_imag.data};
    mate_view = {nullptr, mate_real.data, mate_imag.data};
  }

  Trial trial;
  trial.reserve(kSlots, kSlots, amps, layout);
  compqsim::pauli_orbit::Mask mask;
  mask.flip = std::uint64_t{1} << (b + 1);
  mask.parity = parity;
  mask.phase = phase;
  mask.known = true;
  trial.configure(mask, /*group_xor=*/1, /*slot=*/0, local_xor, b, amps, layout);
  const compqsim::BlockId owner_ids[2] = {0, 1};
  const compqsim::BlockId mate_ids[2] = {2, 3};
  trial.observe(0, owner_ids, kSlots, owner_view, layout, guard.stream);
  REQUIRE(trial.observed(0));

  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(true);
  std::vector<BlockQuality> owner_slice;
  for (unsigned s = 0; s < kSlots; ++s)
    owner_slice.push_back(reference_measure(data.x[s], data.xh[s]).quality);
  auto owner_outputs = make_outputs({0, 1}, amps);
  REQUIRE(ledger.settle(aggregate_of(owner_slice)));
  CHECK(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
  ledger.commit();

  trial.observe(1, mate_ids, kSlots, mate_view, layout, guard.stream);
  REQUIRE(trial.observed(1));
  CHECK_FALSE(trial.exact_slot(0));
  CHECK_FALSE(trial.exact_slot(1));

  // 解码后 Owner(x̂)写入存储(与生产解码落位一致:跨组整组槽位)。
  for (unsigned s = 0; s < kSlots; ++s) {
    const auto view = trial.storage_view(s);
    if (layout == compqsim::WorkspaceLayout::kAoS) {
      compqsim::hip_check(hipMemcpy(view.aos, data.xh[s].data(), amps * sizeof(float2),
                                    hipMemcpyHostToDevice),
                          "store decoded owner AoS");
    } else {
      std::vector<float> r(amps), im(amps);
      for (std::size_t i = 0; i < amps; ++i) {
        r[i] = data.xh[s][i].x;
        im[i] = data.xh[s][i].y;
      }
      compqsim::hip_check(hipMemcpy(view.real, r.data(), amps * sizeof(float),
                                    hipMemcpyHostToDevice),
                          "store decoded owner real");
      compqsim::hip_check(hipMemcpy(view.imaginary, im.data(), amps * sizeof(float),
                                    hipMemcpyHostToDevice),
                          "store decoded owner imaginary");
    }
  }
  REQUIRE(trial.measure_live(mate_view, layout,
                             {{0, 0, 0}, {1, 1, 1}}, guard.stream));

  ledger.begin_group(false);
  std::vector<BlockQuality> mate_slice;
  for (unsigned s = 0; s < kSlots; ++s)
    mate_slice.push_back(reference_measure(data.y[s], data.y[s]).quality);
  REQUIRE(ledger.settle(aggregate_of(mate_slice)));
  auto mate_outputs = make_outputs({2, 3}, amps);
  const auto installed = trial.finish_group(1, mate_outputs, mate_slice.data(), ledger);
  CHECK(installed == 2);
  for (unsigned s = 0; s < kSlots; ++s) {
    CHECK(mate_outputs[s].meta.representation == Representation::kAlias);
    check_quality_close(mate_slice[s], reference_measure(data.y[s], data.recon[s]),
                        static_cast<long double>(amps));
  }
}

}  // namespace

TEST_CASE("trial measured quality matches long-double reference across layouts and phases",
          "[hip][alias-trial]") {
  for (const auto layout :
       {compqsim::WorkspaceLayout::kAoS, compqsim::WorkspaceLayout::kSoA}) {
    for (unsigned phase = 0; phase < 4; ++phase) {
      CAPTURE(int(layout), phase);
      run_cross_case(12, layout, /*local_xor=*/0, /*parity=*/0, phase, 0.02f, 0.05f,
                     1000u + phase);
    }
  }
  // 非零 local_xor 与 parity(块内源索引相位),b=16。
  run_cross_case(16, compqsim::WorkspaceLayout::kAoS, /*local_xor=*/8,
                 std::uint64_t{1} << 5, /*phase=*/2, 0.01f, 0.03f, 2001u);
  // b>16(多子包块宽)SoA。
  run_cross_case(17, compqsim::WorkspaceLayout::kSoA, /*local_xor=*/0, /*parity=*/0,
                 /*phase=*/3, 0.015f, 0.04f, 2002u);
}

TEST_CASE("trial rejects non-exact mates whose decoded-owner error blows the budget",
          "[hip][alias-trial]") {
  // 两槽均非精确(相对原始快照),解码误差 δ=0.5 使实测远超信用 → 整组拒绝。
  const unsigned b = 12;
  const std::size_t amps = std::size_t{1} << b;
  std::mt19937 rng(777u);
  const CaseData data = make_case(rng, b, 0, 0, 1, 0.5f, 0.05f);
  StreamGuard guard;
  DeviceFloat2 owner_raw(kSlots * amps), mates(kSlots * amps);
  std::vector<float2> host(kSlots * amps);
  std::copy(data.x[0].begin(), data.x[0].end(), host.begin());
  std::copy(data.x[1].begin(), data.x[1].end(), host.begin() + amps);
  owner_raw.upload(host);
  std::copy(data.y[0].begin(), data.y[0].end(), host.begin());
  std::copy(data.y[1].begin(), data.y[1].end(), host.begin() + amps);
  mates.upload(host);

  Trial trial;
  trial.reserve(kSlots, kSlots, amps, compqsim::WorkspaceLayout::kAoS);
  compqsim::pauli_orbit::Mask mask;
  mask.flip = std::uint64_t{1} << 13;
  mask.parity = 0;
  mask.phase = 1;
  mask.known = true;
  trial.configure(mask, 1, 0, 0, b, amps, compqsim::WorkspaceLayout::kAoS);
  const compqsim::BlockId owner_ids[2] = {0, 1};
  const compqsim::BlockId mate_ids[2] = {2, 3};
  compqsim::backend::hip::ConstComplexView owner_view{owner_raw.data, nullptr, nullptr};
  compqsim::backend::hip::ConstComplexView mate_view{mates.data, nullptr, nullptr};
  trial.observe(0, owner_ids, kSlots, owner_view, compqsim::WorkspaceLayout::kAoS, guard.stream);
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(true);
  std::vector<BlockQuality> owner_slice;
  for (unsigned s = 0; s < kSlots; ++s)
    owner_slice.push_back(reference_measure(data.x[s], data.xh[s]).quality);
  auto owner_outputs = make_outputs({0, 1}, amps);
  // Owner 组以精确基线结算后提交(聚焦 mate 侧基于实测的决断)。
  std::vector<BlockQuality> settle_slice;
  for (unsigned s = 0; s < kSlots; ++s)
    settle_slice.push_back(reference_measure(data.x[s], data.x[s]).quality);
  REQUIRE(ledger.settle(aggregate_of(settle_slice)));
  CHECK(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
  ledger.commit();

  trial.observe(1, mate_ids, kSlots, mate_view, compqsim::WorkspaceLayout::kAoS, guard.stream);
  REQUIRE(trial.observed(1));
  CHECK_FALSE(trial.exact_slot(0));
  CHECK_FALSE(trial.exact_slot(1));
  for (unsigned s = 0; s < kSlots; ++s) {
    compqsim::hip_check(hipMemcpy(trial.storage_view(s).aos, data.xh[s].data(),
                                  amps * sizeof(float2), hipMemcpyHostToDevice),
                        "store decoded owner");
  }
  REQUIRE(trial.measure_live(mate_view, compqsim::WorkspaceLayout::kAoS,
                             {{0, 0, 0}, {1, 1, 1}}, guard.stream));
  ledger.begin_group(false);
  std::vector<BlockQuality> mate_slice;
  for (unsigned s = 0; s < kSlots; ++s)
    mate_slice.push_back(reference_measure(data.y[s], data.y[s]).quality);
  REQUIRE(ledger.settle(aggregate_of(mate_slice)));
  auto mate_outputs = make_outputs({2, 3}, amps);
  const auto installed = trial.finish_group(1, mate_outputs, mate_slice.data(), ledger);
  CHECK(installed == 0);
  CHECK(mate_outputs[0].meta.representation == Representation::kRaw);
  CHECK(mate_outputs[1].meta.representation == Representation::kRaw);
  // 切片未被安装改写。
  CHECK(mate_slice[0].moments.e == 0.0);
  CHECK(mate_slice[1].moments.e == 0.0);
}

TEST_CASE("trial measures a real planar-encoded owner packet after decode",
          "[hip][alias-trial]") {
  const unsigned b = 12;
  const std::size_t amps = std::size_t{1} << b;
  std::mt19937 rng(31337u);
  const auto x = random_amps(rng, amps);
  StreamGuard guard;
  DeviceFloat2 source(amps);
  source.upload(x);
  namespace hipb = compqsim::backend::hip;
  hipb::PlanarCodec codec(amps, guard.stream, compqsim::WorkspaceLayout::kAoS,
                          Representation::kQuantized, 2);
  hipb::PlanarWindowBudget budget;
  budget.direction = 0.001;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.001L;
  budget.affine_slope = 0.002L;
  budget.stage_gain_cap = 0.001L;
  compqsim::backend::hip::ConstComplexView source_view{source.data, nullptr, nullptr};
  REQUIRE(codec.prepare_budget_encode_batch({source_view}, budget, nullptr, nullptr) == 1);
  const auto encoded = codec.encode_prepared(0);
  REQUIRE(encoded.meta.representation == Representation::kQuantized);
  DeviceFloat2 packet_owner(amps);
  compqsim::hip_check(hipMemcpy(packet_owner.data, encoded.device_payload,
                                encoded.meta.payload_len, hipMemcpyDeviceToDevice),
                      "copy encoded packet");
  compqsim::hip_check(hipStreamSynchronize(guard.stream), "sync encode");
  // 先解码到独立缓冲读回作为判别 oracle(x̂);此时 Trial 快照仍是原始 x。
  DeviceFloat2 decoded_probe(amps);
  codec.decode(encoded.meta, packet_owner.data,
               compqsim::backend::hip::ComplexView{decoded_probe.data, nullptr, nullptr});
  const auto xh = decoded_probe.download(amps);
  const double decode_e = reference_measure(x, xh).quality.moments.e;
  const double energy = reference_measure(x, x).quality.moments.n;
  REQUIRE(decode_e > 0.0);  // 有损编码确有 x̂≠x,否则判别用例无意义
  CHECK(decode_e < 0.05 * energy);

  // 两判别输入(生产顺序:observe 比较在解码覆盖快照之前):
  //  A: y=Ux(与原始精确相等)→ 精确匹配,复用 Owner 质量;
  //  B: y=U·x̂(与原始不等、与解码相等)→ 非精确,实测误差为零。
  for (const bool decoded_mate : {false, true}) {
    CAPTURE(decoded_mate ? "y=U*xhat" : "y=U*x");
    std::vector<float2> y(amps), recon(amps);
    for (std::size_t i = 0; i < amps; ++i) {
      y[i] = rotate_ref(decoded_mate ? xh[i] : x[i], i, 0, 1);
      recon[i] = rotate_ref(xh[i], i, 0, 1);
    }
    DeviceFloat2 mates(amps);
    mates.upload(y);
    compqsim::backend::hip::ConstComplexView mate_view{mates.data, nullptr, nullptr};

    Trial trial;
    trial.reserve(1, 1, amps, compqsim::WorkspaceLayout::kAoS);
    compqsim::pauli_orbit::Mask mask;
    mask.flip = std::uint64_t{1} << 13;
    mask.parity = 0;
    mask.phase = 1;
    mask.known = true;
    trial.configure(mask, 1, 0, 0, b, amps, compqsim::WorkspaceLayout::kAoS);
    const compqsim::BlockId owner_ids[1] = {0};
    const compqsim::BlockId mate_ids[1] = {2};
    trial.observe(0, owner_ids, 1, source_view, compqsim::WorkspaceLayout::kAoS,
                  guard.stream);
    REQUIRE(trial.observed(0));
    WindowBudgetLedger ledger;
    ledger.begin_stage(test_limits(), true);
    ledger.begin_group(true);
    std::vector<BlockQuality> owner_slice = {encoded.quality};
    auto owner_outputs = make_outputs({0}, amps);
    REQUIRE(ledger.settle(aggregate_of(owner_slice)));
    CHECK(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
    ledger.commit();

    // 先比较原始快照(production 顺序),再解码覆盖。
    trial.observe(1, mate_ids, 1, mate_view, compqsim::WorkspaceLayout::kAoS, guard.stream);
    REQUIRE(trial.observed(1));
    CHECK(trial.exact_slot(0) == !decoded_mate);
    codec.decode(encoded.meta, packet_owner.data, trial.storage_view(0));
    if (decoded_mate) {
      REQUIRE(trial.measure_live(mate_view, compqsim::WorkspaceLayout::kAoS, {{0, 0, 0}},
                                 guard.stream));
    }
    ledger.begin_group(false);
    std::vector<BlockQuality> mate_slice = {reference_measure(y, y).quality};
    REQUIRE(ledger.settle(aggregate_of(mate_slice)));
    auto mate_outputs = make_outputs({2}, amps);
    const auto installed = trial.finish_group(1, mate_outputs, mate_slice.data(), ledger);
    CHECK(installed == 1);
    CHECK(mate_outputs[0].meta.representation == Representation::kAlias);
    if (!decoded_mate) {
      // 精确复用:切片质量整份等于 Owner 编码质量。
      CHECK(mate_slice[0].moments.e == encoded.quality.moments.e);
      CHECK(mate_slice[0].moments.n == encoded.quality.moments.n);
    } else {
      // 非精确实测 vs 解码后 Owner 且误差为零。
      check_quality_close(mate_slice[0], reference_measure(y, recon),
                          static_cast<long double>(amps));
      CHECK(std::abs(mate_slice[0].moments.e) <= 1e-12);
    }
  }
}

TEST_CASE("within-group trial replaces only the mate slot with the measured quality",
          "[hip][alias-trial]") {
  const unsigned b = 12;
  const std::size_t amps = std::size_t{1} << b;
  std::mt19937 rng(4242u);
  const auto x0 = random_amps(rng, amps);
  std::vector<float2> x1(amps);
  for (std::size_t i = 0; i < amps; ++i) x1[i] = rotate_ref(x0[i], i, 0, 1);
  x1[3].y += 0.03f;
  auto xh0 = x0;
  for (auto& v : xh0) v.x += 0.01f;

  DeviceFloat2 workspace(kSlots * amps);
  std::vector<float2> ws_host(kSlots * amps);
  std::copy(x0.begin(), x0.end(), ws_host.begin());
  std::copy(x1.begin(), x1.end(), ws_host.begin() + amps);
  workspace.upload(ws_host);

  Trial trial;
  trial.reserve(kSlots, 1, amps, compqsim::WorkspaceLayout::kAoS);
  compqsim::pauli_orbit::Mask mask;
  mask.flip = std::uint64_t{1} << 12;
  mask.parity = 0;
  mask.phase = 1;
  mask.known = true;
  trial.configure(mask, /*group_xor=*/0, /*slot=*/1, /*local=*/0, b, amps,
                  compqsim::WorkspaceLayout::kAoS);
  StreamGuard guard;
  const compqsim::BlockId ids[2] = {30, 31};
  compqsim::backend::hip::ConstComplexView view{workspace.data, nullptr, nullptr};
  trial.observe(0, ids, kSlots, view, compqsim::WorkspaceLayout::kAoS, guard.stream);
  REQUIRE(trial.observed(0));
  CHECK_FALSE(trial.exact_slot(0));
  CHECK_FALSE(trial.exact_slot(1));

  compqsim::hip_check(hipMemcpy(trial.storage_view(0).aos, xh0.data(),
                                amps * sizeof(float2), hipMemcpyHostToDevice),
                      "store decoded within-group owner");
  REQUIRE(trial.measure_live(view, compqsim::WorkspaceLayout::kAoS, {{1, 0, 0}}, guard.stream));

  std::vector<float2> recon(amps);
  for (std::size_t i = 0; i < amps; ++i) recon[i] = rotate_ref(xh0[i], i, 0, 1);
  const ReferenceQuality expected = reference_measure(x1, recon);

  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  std::vector<BlockQuality> slice = {reference_measure(x0, x0).quality,
                                     reference_measure(x1, x1).quality};
  REQUIRE(ledger.settle(aggregate_of(slice)));
  auto outputs = make_outputs({30, 31}, amps);
  const auto installed = trial.finish_group(0, outputs, slice.data(), ledger);
  CHECK(installed == 1);
  CHECK(outputs[0].meta.representation == Representation::kRaw);
  CHECK(outputs[1].meta.representation == Representation::kAlias);
  check_quality_close(slice[1], expected, static_cast<long double>(amps));
  CHECK(slice[0].moments.e == 0.0);
}

TEST_CASE("measured quality stays inside NumericBound pads on cancellation-heavy inputs",
          "[hip][alias-trial]") {
  const unsigned b = 12;
  const std::size_t amps = std::size_t{1} << b;
  const auto bound = compqsim::compression::numeric_bound(b, /*stage_bmax=*/1024, 1);
  std::mt19937 rng(90210u);
  auto scaled = [&](float scale) {
    auto v = random_amps(rng, amps);
    for (auto& a : v) {
      a.x *= scale;
      a.y *= scale;
    }
    return v;
  };
  struct Case {
    const char* name;
    std::vector<float2> a;
    std::vector<float2> b;
  };
  std::vector<Case> cases;
  {
    auto a = scaled(1e-8f);
    auto bb = a;
    for (auto& v : bb) v.x *= 1.0001f;
    cases.push_back({"tiny-energy", a, bb});
  }
  {
    auto a = scaled(1.f);
    std::vector<float2> bb(amps);
    for (std::size_t i = 0; i < amps; ++i) bb[i] = {-a[i].y, a[i].x};  // 近正交
    cases.push_back({"orthogonal", a, bb});
  }
  {
    auto a = scaled(1.f);
    std::vector<float2> bb(amps);
    for (std::size_t i = 0; i < amps; ++i) bb[i] = {-a[i].y * 1e-6f, a[i].x * 1e-6f};
    cases.push_back({"near-zero-residual", a, bb});
  }
  {
    auto a = scaled(1.f);
    std::vector<float2> bb(amps);
    for (std::size_t i = 0; i < amps; ++i) bb[i] = {a[i].x * (1.f + 1e-7f), a[i].y};
    cases.push_back({"near-exact", a, bb});
  }
  // 宽松账本(slope=10、hi=100):确保实测必经安装写回切片,逐项对界核验。
  compqsim::stage_fidelity::CertifiedStageLimits generous;
  generous.direction = 0.L;
  generous.slope = 10.L;
  generous.lo = 1.L;
  generous.hi = 100.L;
  for (auto& c : cases) {
    CAPTURE(c.name);
    StreamGuard guard;
    DeviceFloat2 owners(amps), mates(amps);
    owners.upload(c.b);
    mates.upload(c.a);
    Trial trial;
    trial.reserve(1, 1, amps, compqsim::WorkspaceLayout::kAoS);
    compqsim::pauli_orbit::Mask mask;
    mask.flip = std::uint64_t{1} << 13;
    mask.parity = 0;
    mask.phase = 0;  // recon 即存储逐点(无旋转)
    mask.known = true;
    trial.configure(mask, 1, 0, 0, b, amps, compqsim::WorkspaceLayout::kAoS);
    const compqsim::BlockId owner_ids[1] = {0};
    const compqsim::BlockId mate_ids[1] = {2};
    compqsim::backend::hip::ConstComplexView owner_view{owners.data, nullptr, nullptr};
    compqsim::backend::hip::ConstComplexView mate_view{mates.data, nullptr, nullptr};
    trial.observe(0, owner_ids, 1, owner_view, compqsim::WorkspaceLayout::kAoS, guard.stream);
    REQUIRE(trial.observed(0));
    WindowBudgetLedger ledger;
    ledger.begin_stage(generous, true);
    ledger.begin_group(true);
    std::vector<BlockQuality> owner_slice = {reference_measure(c.b, c.b).quality};
    auto owner_outputs = make_outputs({0}, amps);
    REQUIRE(ledger.settle(aggregate_of(owner_slice)));
    REQUIRE(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
    ledger.commit();
    trial.observe(1, mate_ids, 1, mate_view, compqsim::WorkspaceLayout::kAoS, guard.stream);
    REQUIRE(trial.observed(1));
    REQUIRE(trial.measure_live(mate_view, compqsim::WorkspaceLayout::kAoS, {{0, 0, 0}},
                               guard.stream));
    ledger.begin_group(false);
    std::vector<BlockQuality> slice = {reference_measure(c.a, c.a).quality};
    REQUIRE(ledger.settle(aggregate_of(slice)));
    auto outputs = make_outputs({2}, amps);
    const auto installed = trial.finish_group(1, outputs, slice.data(), ledger, {0});
    REQUIRE(installed == 1);
    const ReferenceQuality ref = reference_measure(c.a, c.b);
    const auto& m = slice[0].moments;
    const auto& r = ref.quality.moments;
    auto energy_ok = [&](long double got, long double want) {
      return std::fabs(got - want) <= bound.energy_pad * std::max(want, 1e-300L);
    };
    CHECK(energy_ok(m.n, r.n));
    CHECK(energy_ok(m.o, r.o));
    CHECK(energy_ok(m.e, r.e));
    const long double inner_scale =
        std::sqrt(std::max<long double>(r.n, 0) * std::max<long double>(r.o, 0));
    CHECK(std::fabs(static_cast<long double>(m.d_re) - r.d_re) <=
          bound.signed_pad * inner_scale);
    CHECK(std::fabs(static_cast<long double>(m.d_im) - r.d_im) <=
          bound.signed_pad * inner_scale);
    CHECK(std::fabs(static_cast<long double>(slice[0].residual) - ref.quality.residual) <=
          bound.residual_pad * (r.n + r.o));
  }
}

TEST_CASE("Orbit alias metadata covers 65536 slots and rejects narrowing", "[hip][codec][orbit]") {
  Trial trial;
  constexpr std::size_t count = 1u << 16;
  constexpr std::size_t amps = 1u << 16;
  trial.reserve(count, 0, amps, compqsim::WorkspaceLayout::kAoS);
  CHECK(trial.device_bytes() == Trial::estimate_device_bytes(count, 0, amps));
  constexpr auto too_many = std::size_t{1} + std::numeric_limits<unsigned>::max();
  CHECK_THROWS_AS(Trial::estimate_device_bytes(too_many, 0, amps), std::invalid_argument);
  CHECK_THROWS_AS(trial.reserve(too_many, 0, amps, compqsim::WorkspaceLayout::kAoS),
                  std::invalid_argument);
}

TEST_CASE("Orbit alias compares and measures across strided grid rows", "[hip][codec][orbit]") {
  constexpr unsigned b = 12;
  constexpr unsigned count = 512;
  constexpr std::size_t amps = std::size_t{1} << b;
  StreamGuard guard;

  // Part A: exact compare_live over strided compare rows, within-group and
  // cross-group. Only the last amplitude of slots 0, 1 and count-2 is
  // nonzero, so the mate of slot 0 (slot count-1, via slot_xor) mismatches
  // while every other mate compares equal.
  for (const bool cross : {false, true}) {
    CAPTURE(cross);
    DeviceFloat2 data(count * amps);
    Trial trial;
    trial.reserve(count, cross ? count : 0, amps, compqsim::WorkspaceLayout::kAoS);
    CHECK(trial.device_bytes() ==
          Trial::estimate_device_bytes(count, cross ? count : 0, amps));
    constexpr unsigned slot_xor = count - 1;
    compqsim::pauli_orbit::Mask mask{
        (std::uint64_t(cross ? count : 0) | slot_xor) << b, 0, 0, true};
    trial.configure(mask, cross ? 1 : 0, slot_xor, 0, b, amps,
                    compqsim::WorkspaceLayout::kAoS);
    std::vector<compqsim::BlockId> owner_ids(count), mate_ids(count);
    for (unsigned i = 0; i < count; ++i) {
      owner_ids[i] = i;
      mate_ids[i] = cross ? std::uint64_t(count) + i : i;
    }
    compqsim::hip_check(
        hipMemsetAsync(data.data, 0, count * amps * sizeof(float2), guard.stream),
        "zero orbit alias data");
    for (const unsigned slot : {0u, 1u, count - 2}) {
      compqsim::hip_check(hipMemsetAsync(data.data + (slot + 1) * amps - 1, 0x3f,
                                         sizeof(float2), guard.stream),
                          "mark orbit alias block tail");
    }
    compqsim::backend::hip::ConstComplexView view{data.data, nullptr, nullptr};
    const unsigned first_mate = cross ? 0 : count / 2;
    if (!cross) {
      trial.observe(0, owner_ids.data(), count, view, compqsim::WorkspaceLayout::kAoS,
                    guard.stream);
      REQUIRE(trial.observed(0));
      CHECK_FALSE(trial.exact_slot(count - 1));
      WindowBudgetLedger ledger;
      ledger.begin_stage(test_limits(), true);
      ledger.begin_group(false);
      std::vector<BlockQuality> slice(count);
      REQUIRE(ledger.settle(aggregate_of(slice)));
      auto outputs = make_outputs(owner_ids, amps);
      CHECK(trial.finish_group(0, outputs, slice.data(), ledger) ==
            count - first_mate - 1);
      CHECK(outputs[count - 1].meta.representation == Representation::kRaw);
    } else {
      trial.observe(0, owner_ids.data(), count, view, compqsim::WorkspaceLayout::kAoS,
                    guard.stream);
      REQUIRE(trial.observed(0));
      WindowBudgetLedger ledger;
      ledger.begin_stage(test_limits(), true);
      ledger.begin_group(true);
      std::vector<BlockQuality> owner_slice(count);
      REQUIRE(ledger.settle(aggregate_of(owner_slice)));
      auto owner_outputs = make_outputs(owner_ids, amps);
      CHECK(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
      ledger.commit();
      // The owner snapshot above still holds slot 0's nonzero tail; clearing
      // it in the mate buffer makes slot count-1 mismatch its owner slot 0.
      compqsim::hip_check(
          hipMemsetAsync(data.data + amps - 1, 0, sizeof(float2), guard.stream),
          "clear orbit alias owner tail in mate buffer");
      trial.observe(1, mate_ids.data(), count, view, compqsim::WorkspaceLayout::kAoS,
                    guard.stream);
      REQUIRE(trial.observed(1));
      CHECK_FALSE(trial.exact_slot(count - 1));
      ledger.begin_group(false);
      std::vector<BlockQuality> mate_slice(count);
      REQUIRE(ledger.settle(aggregate_of(mate_slice)));
      auto mate_outputs = make_outputs(mate_ids, amps);
      CHECK(trial.finish_group(1, mate_outputs, mate_slice.data(), ledger) ==
            count - first_mate - 1);
      CHECK(mate_outputs[count - 1].meta.representation == Representation::kRaw);
    }
  }

  // Part B: lossy measure_live over strided partial/project/residual/reduce
  // rows (128 compare rows, 256 reduce rows) for 512 lossy mates.
  {
    constexpr float delta = 0.05f;
    constexpr float perturb = 0.08f;
    std::mt19937 rng(20261218u);
    std::vector<std::vector<float2>> x(count), xh(count), y(count), recon(count);
    for (unsigned s = 0; s < count; ++s) {
      x[s] = random_amps(rng, amps);
      xh[s] = x[s];
      for (auto& v : xh[s]) v.x += delta * (s == 0 ? 1.f : 0.37f);
      y[s].assign(amps, float2{0.f, 0.f});
      recon[s].assign(amps, float2{0.f, 0.f});
      const auto base = std::uint64_t(s) << b;
      for (std::size_t i = 0; i < amps; ++i) {
        y[s][i] = rotate_ref(x[s][i], base | i, 0, 0);
        recon[s][i] = rotate_ref(xh[s][i], base | i, 0, 0);
      }
      y[s][(s * 131 + 7) % amps].x += perturb * (s == 0 ? 1.f : -0.6f);
      y[s][(s * 977 + 3) % amps].y += perturb * 0.5f;
    }
    std::vector<float2> owner_host(count * amps), mate_host(count * amps);
    for (unsigned s = 0; s < count; ++s) {
      std::copy(x[s].begin(), x[s].end(), owner_host.begin() + s * amps);
      std::copy(y[s].begin(), y[s].end(), mate_host.begin() + s * amps);
    }
    DeviceFloat2 owners(count * amps), mates(count * amps);
    owners.upload(owner_host);
    mates.upload(mate_host);
    compqsim::backend::hip::ConstComplexView owner_view{owners.data, nullptr, nullptr};
    compqsim::backend::hip::ConstComplexView mate_view{mates.data, nullptr, nullptr};

    Trial trial;
    trial.reserve(count, count, amps, compqsim::WorkspaceLayout::kAoS);
    compqsim::pauli_orbit::Mask mask{std::uint64_t(count) << b, 0, 0, true};
    trial.configure(mask, 1, 0, 0, b, amps, compqsim::WorkspaceLayout::kAoS);
    std::vector<compqsim::BlockId> owner_ids(count), mate_ids(count);
    for (unsigned i = 0; i < count; ++i) {
      owner_ids[i] = i;
      mate_ids[i] = std::uint64_t(count) + i;
    }
    trial.observe(0, owner_ids.data(), count, owner_view, compqsim::WorkspaceLayout::kAoS,
                  guard.stream);
    REQUIRE(trial.observed(0));

    const compqsim::stage_fidelity::CertifiedStageLimits limits{0.1L, 0.2L, 1.L, 1.L};
    WindowBudgetLedger ledger;
    ledger.begin_stage(limits, true);
    ledger.begin_group(true);
    std::vector<BlockQuality> owner_slice;
    owner_slice.reserve(count);
    for (unsigned s = 0; s < count; ++s)
      owner_slice.push_back(reference_measure(x[s], xh[s]).quality);
    auto owner_outputs = make_outputs(owner_ids, amps);
    REQUIRE(ledger.settle(aggregate_of(owner_slice)));
    CHECK(trial.finish_group(0, owner_outputs, owner_slice.data(), ledger) == 0);
    ledger.commit();

    trial.observe(1, mate_ids.data(), count, mate_view, compqsim::WorkspaceLayout::kAoS,
                  guard.stream);
    REQUIRE(trial.observed(1));
    CHECK_FALSE(trial.exact_slot(0));
    CHECK_FALSE(trial.exact_slot(count - 1));
    for (unsigned s = 0; s < count; ++s) {
      compqsim::hip_check(hipMemcpy(trial.storage_view(s).aos, xh[s].data(),
                                    amps * sizeof(float2), hipMemcpyHostToDevice),
                          "store decoded owner");
    }
    std::vector<std::array<unsigned, 3>> entries;
    entries.reserve(count);
    for (unsigned s = 0; s < count; ++s) entries.push_back({s, s, s});
    REQUIRE(trial.measure_live(mate_view, compqsim::WorkspaceLayout::kAoS, entries,
                               guard.stream));

    ledger.begin_group(false);
    std::vector<BlockQuality> mate_slice;
    mate_slice.reserve(count);
    for (unsigned s = 0; s < count; ++s)
      mate_slice.push_back(reference_measure(y[s], y[s]).quality);
    REQUIRE(ledger.settle(aggregate_of(mate_slice)));
    auto mate_outputs = make_outputs(mate_ids, amps);
    CHECK(trial.finish_group(1, mate_outputs, mate_slice.data(), ledger) == count);
    for (const unsigned s : {0u, 127u, 128u, 255u, 256u, 383u, 511u}) {
      CAPTURE(s);
      check_quality_close(mate_slice[s], reference_measure(y[s], recon[s]),
                          static_cast<long double>(amps));
      CHECK(mate_outputs[s].meta.representation == Representation::kAlias);
    }
  }
}
