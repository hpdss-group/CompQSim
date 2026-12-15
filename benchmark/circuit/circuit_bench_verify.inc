// 分节片段:计时/验证产物类型、阈值判定与参考读入、ref/GHZ/W 验证路径。
// 由 circuit_bench_impl.hpp 按序包含,不可独立包含。
// ---------------------------------------------------------------------------
// 计时与验证产物。
// 每 rank 本地诊断(不同于主 JSONL 的全局归约值):单次 simulate 前后的
// 计量快照差值,不继承进程累计;由每个 rank 各自追加到 <out>.rank<r>。
// retained_watermark 为采集时点的进程内保留水位(自分配器挂载起单调,
// 同构重复下 ≈ 单轮峰值,跨轮不可差分)。
struct RunDiag {
  bool warmup = false;
  double wall_ms = 0.0;  // 本 rank 局部墙钟(未归约)
  std::uint64_t oom_events = 0;
  std::uint64_t oom_recovered = 0;
  std::uint64_t oom_spilled = 0;
  std::uint64_t device_spills = 0;
  std::uint64_t device_spilled_bytes = 0;
  std::uint64_t device_pool_allocs = 0;
  std::uint64_t device_reuse_hits = 0;
  std::uint64_t device_retained_now_bytes = 0;
  std::uint64_t device_retained_watermark_bytes = 0;
};

struct QueryTimings {
  bool ran = false;
  unsigned k = 0;
  double cold_ms = 0.0;
  double warm_ms = 0.0;
  double batch_ms = 0.0;
  double sink = 0.0;
};

struct VerifyResult {
  std::string mode = "none";
  bool ran = false;
  bool evaluated = false;  // 是否有阈值判定(none = 未评估)
  bool passed = false;
  std::string fail_reason;
  double wall_ms = 0.0;
  double norm = -1.0;             // result.norm()(集体流式)
  double fidelity = -1.0;         // 归一化 |<ref|psi>|^2(<0 = 不适用)
  double l2_phase_aligned = -1.0; // sqrt(|psi|^2+|ref|^2-2|overlap|)
  double ref_norm = -1.0;
  double overlap_abs = -1.0;
  double phase = 0.0;  // arg(overlap)
};

struct RepRecord {
  double wall_ms = 0.0;  // Global max of simulate() walls, excluding all queries.
  bool has_stats = false;
  double host_submit_ms = 0.0;
  double device_ms = 0.0;
  double init_ms = 0.0;
  double execute_ms = 0.0;
  compqsim::StorageSummary storage;
  compqsim::RunStats codec_stats;
  VerifyResult verification;
};

// 参考态与解析(GHZ/W)路径共用的最终判定:先检查实际参与判定的范数、
// fidelity、重叠与派生量是否有限,再按原严格不等式检查阈值(等号通过)。
// 非有限值不先拦截时,fabs(NaN-1) > tol 与 NaN < min 均为假,会把 NaN
// 范数误判为通过。调用方须已把 vr.passed 置真并填好上述字段;
// 本函数只将其改判为失败并写明原因(沿用原失败文案口径)。
void apply_verification_thresholds(VerifyResult& vr, double fidelity_min, double norm_tol) {
  if (!std::isfinite(vr.norm) || !std::isfinite(vr.fidelity) ||
      !std::isfinite(vr.l2_phase_aligned) || !std::isfinite(vr.overlap_abs) ||
      !std::isfinite(vr.ref_norm)) {
    vr.passed = false;
    vr.fail_reason = "nonfinite norm, fidelity, or overlap";
    return;
  }
  if (fidelity_min > 0.0 && vr.fidelity < fidelity_min) {
    vr.passed = false;
    vr.fail_reason = "fidelity " + fmt_g(vr.fidelity) + " < " + fmt_g(fidelity_min);
  }
  if (std::fabs(vr.norm - 1.0) > norm_tol) {
    vr.passed = false;
    vr.fail_reason += (vr.fail_reason.empty() ? std::string() : std::string("; ")) +
                      "norm dev " + fmt_g(std::fabs(vr.norm - 1.0)) + " > " +
                      fmt_g(norm_tol);
  }
}

void enforce_h_target(VerifyResult& result, double target) {
  const double g = result.overlap_abs;
  const double h = 1.0 - std::abs(g * g - 1.0);
  if (!result.ran || !result.evaluated || !(g >= 0.0) || !std::isfinite(h) || h < target) {
    result.passed = false;
    result.evaluated = true;
    if (!result.fail_reason.empty()) result.fail_reason += "; ";
    result.fail_reason += !(g >= 0.0) || !std::isfinite(h)
                              ? "independent H measurement unavailable"
                              : "H " + fmt_g(h) + " < " + fmt_g(target);
  }
}

// 查询计时(cold/warm/batch 三档,最慢 rank 归约;在最后一次重复的
// 结果上、数值验证之前执行 —— 保持"simulate 后首个单块查询必为冷"
// 的语义)。
QueryTimings time_queries(compqsim::SimulationResult& result, std::size_t n, std::size_t b,
                          unsigned k) {
  QueryTimings t;
  t.ran = true;
  t.k = k;
  const std::uint64_t block_amps = std::uint64_t{1} << b;
  const std::uint64_t num_blocks = std::uint64_t{1} << (n - b);
  std::vector<std::uint64_t> batch_idx(k);
  for (unsigned i = 0; i < k; ++i) {
    batch_idx[i] = ((i * 7ULL) % num_blocks) * block_amps + (i % block_amps);
  }
  const std::uint64_t probe = block_amps - 1;
  const auto t0 = std::chrono::steady_clock::now();
  const std::complex<double> cold = result.amplitude(probe);
  const auto t1 = std::chrono::steady_clock::now();
  t.sink += std::abs(cold);
  result.amplitude(probe);  // 计时区间外预热目标块
  const auto t2 = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < k; ++i) {
    t.sink -= std::abs(result.amplitude(probe)) * 1e-30;  // 防优化
  }
  const auto t3 = std::chrono::steady_clock::now();
  const auto batch = result.amplitudes(batch_idx);
  const auto t4 = std::chrono::steady_clock::now();
  t.sink += static_cast<double>(batch.size()) * 1e-30;
  // 最慢 rank(归约在计时区间之外)。
  const auto reduce_max = [](double v) {
    compqsim::communication::allreduce_max_f64_span(&v, 1);
    return v;
  };
  t.cold_ms = reduce_max(std::chrono::duration<double, std::milli>(t1 - t0).count());
  t.warm_ms = reduce_max(std::chrono::duration<double, std::milli>(t3 - t2).count());
  t.batch_ms = reduce_max(std::chrono::duration<double, std::milli>(t4 - t3).count());
  return t;
}

constexpr std::size_t kReferenceBatchAmplitudes = 65536;

std::uint64_t binary_reference_extent(std::size_t n) {
  if (n > 32 || std::numeric_limits<std::streamoff>::max() < (std::uint64_t{16} << n))
    throw std::invalid_argument("streamed binary-fp64 reference requires <=32q and 64-bit file offsets");
  return std::uint64_t{16} << n;
}

// Sequential little-endian FP64 input, bounded to one amplitude batch. The
// preflight and verification hash the same bytes they decode, without loading
// the complete state or adding a separate hash pass.
class BinaryReferenceReader {
 public:
  BinaryReferenceReader(const std::string& path, std::size_t n, bool hash = false)
      : file_(path, std::ios::binary | std::ios::ate), hash_(hash) {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "binary-fp64 requires IEEE-754 binary64");
    const auto expected = binary_reference_extent(n);
    if (!file_) throw std::invalid_argument("cannot open binary-fp64 reference");
    const auto length = file_.tellg();
    if (length < 0 || static_cast<std::uint64_t>(length) != expected)
      throw std::invalid_argument("binary-fp64 reference: expected exactly " +
                                  std::to_string(expected) + " bytes");
    file_.seekg(0);
    if (!file_) throw std::invalid_argument("cannot seek binary-fp64 reference");
    remaining_ = expected / 16;
    bytes_.resize(std::min<std::uint64_t>(remaining_, kReferenceBatchAmplitudes) * 16);
  }

  std::uint64_t remaining() const { return remaining_; }
  void read(std::size_t count, std::vector<std::complex<double>>& out) {
    if (count == 0 || count > kReferenceBatchAmplitudes || count > remaining_)
      throw std::invalid_argument("binary-fp64 reference: invalid sequential batch");
    const auto size = static_cast<std::streamsize>(count * 16);
    file_.read(reinterpret_cast<char*>(bytes_.data()), size);
    if (file_.gcount() != size || !file_)
      throw std::invalid_argument("binary-fp64 reference: truncated batch or read error");
    if (hash_) sha_.update(reinterpret_cast<const std::uint8_t*>(bytes_.data()), count * 16);
    const auto component = [&](std::size_t offset) {
      std::uint64_t bits = 0;
      for (unsigned k = 0; k < 8; ++k)
        bits |= std::uint64_t(std::to_integer<unsigned char>(bytes_[offset + k])) << (8 * k);
      double value = 0;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    };
    out.resize(count);
    for (std::size_t j = 0; j < count; ++j) {
      out[j] = {component(j * 16), component(j * 16 + 8)};
      if (!std::isfinite(out[j].real()) || !std::isfinite(out[j].imag()))
        throw std::invalid_argument("binary-fp64 reference: nonfinite component");
      nonzero_ = nonzero_ || out[j] != std::complex<double>{};
    }
    remaining_ -= count;
  }

  std::string finish() {
    if (remaining_ != 0) throw std::invalid_argument("binary-fp64 reference: unread amplitudes");
    if (file_.peek() != std::char_traits<char>::eof() || file_.bad())
      throw std::invalid_argument("binary-fp64 reference: trailing data or read error");
    if (!nonzero_) throw std::invalid_argument("binary-fp64 reference: zero state");
    return hash_ ? sha_.final_hex() : std::string{};
  }

 private:
  std::ifstream file_;
  bool hash_ = false, nonzero_ = false;
  std::uint64_t remaining_ = 0;
  std::vector<std::byte> bytes_;
  Sha256 sha_;
};

std::string inspect_binary_reference(const std::string& path, std::size_t n) {
  BinaryReferenceReader reader(path, n, true);
  std::vector<std::complex<double>> batch;
  while (reader.remaining())
    reader.read(static_cast<std::size_t>(std::min<std::uint64_t>(
        reader.remaining(), kReferenceBatchAmplitudes)), batch);
  return reader.finish();
}

// Legacy text / small multi-rank input, decoded outside simulate() timers.
std::vector<std::complex<double>> parse_reference(
    const std::vector<std::byte>& bytes, std::size_t n, const std::string& format) {
  if (n > 28 || (n > 24 && format != "binary-fp64"))
    throw std::invalid_argument("reference state supports binary-fp64 <=28q and text <=24q");
  const std::size_t amps = std::size_t{1} << n;
  // Check binary extent before allocating a potentially 4 GiB reference.
  if (format == "binary-fp64" && bytes.size() != amps * 16)
    throw std::invalid_argument("binary-fp64 reference: expected exactly " +
                                std::to_string(amps * 16) + " bytes");
  std::vector<std::complex<double>> ref(amps);
  if (format == "binary-fp64") {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "binary-fp64 requires IEEE-754 binary64");
    auto component = [&](std::size_t offset) {
      std::uint64_t bits = 0;
      for (unsigned k = 0; k < 8; ++k)
        bits |= std::uint64_t(std::to_integer<unsigned char>(bytes[offset + k])) << (8 * k);
      double value = 0;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    };
    for (std::size_t i = 0; i < amps; ++i)
      ref[i] = {component(16 * i), component(16 * i + 8)};
  } else {
    // Own a terminator: strtod must never read beyond the file buffer.
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const char* cursor = text.c_str();
    for (std::size_t i = 0; i < amps; ++i) {
      char* end = nullptr;
      const double re = std::strtod(cursor, &end);
      if (end == cursor) throw std::invalid_argument("reference state: missing real component at " + std::to_string(i));
      cursor = end;
      const double im = std::strtod(cursor, &end);
      if (end == cursor) throw std::invalid_argument("reference state: missing imaginary component at " + std::to_string(i));
      cursor = end;
      ref[i] = {re, im};
    }
    while (*cursor && std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
    if (cursor != text.c_str() + text.size())
      throw std::invalid_argument("reference state: trailing data");
  }
  bool nonzero = false;
  for (const auto& value : ref) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
      throw std::invalid_argument("reference state: nonfinite component");
    nonzero = nonzero || value != std::complex<double>{};
  }
  if (!nonzero) throw std::invalid_argument("reference state: zero state");
  return ref;
}

// Full-amplitude independent comparison. Providers change input storage only;
// preserve the old base/j traversal and long-double accumulation order exactly.
template <class ReadReference, class QueryAmplitudes, class QueryNorm, class FinishReference>
VerifyResult verify_ref_batches(std::size_t n, ReadReference read_reference,
                               QueryAmplitudes query_amplitudes, QueryNorm query_norm,
                               FinishReference finish_reference, double fidelity_min,
                               double norm_tol, bool h_only, double h_min) {
  if (n > 32) throw std::invalid_argument("full reference verification supports <=32q");
  VerifyResult vr;
  vr.mode = h_only ? "ref-h" : "ref";
  vr.ran = true;
  vr.evaluated = true;
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint64_t amps = std::uint64_t{1} << n;
  long double sum_re = 0.0L, sum_im = 0.0L;  // overlap = Σ conj(ref)·psi
  long double psi_sq = 0.0L, ref_sq = 0.0L;
  const std::uint64_t batch = n > 24 ? kReferenceBatchAmplitudes : 4096;
  std::vector<std::uint64_t> idx;
  std::vector<std::complex<double>> ref;
  idx.reserve(batch);
  for (std::uint64_t base = 0; base < amps; base += batch) {
    idx.clear();
    for (std::uint64_t j = base; j < std::min(base + batch, amps); ++j) {
      idx.push_back(j);
    }
    read_reference(base, idx.size(), ref);
    const std::vector<std::complex<double>> vals = query_amplitudes(idx);
    if (vals.size() != idx.size() || ref.size() != idx.size())
      throw std::invalid_argument("reference verification: batch dimension mismatch");
    for (std::size_t j = 0; j < idx.size(); ++j) {
      const std::complex<double> psi = vals[j];
      const std::complex<double> r = ref[j];
      if (!std::isfinite(psi.real()) || !std::isfinite(psi.imag())) {
        vr.fail_reason = "nonfinite output amplitude at " + std::to_string(idx[j]);
        vr.wall_ms = steady_ms_since(t0);
        return vr;
      }
      sum_re += static_cast<long double>(r.real()) * psi.real() +
                static_cast<long double>(r.imag()) * psi.imag();
      sum_im += static_cast<long double>(r.real()) * psi.imag() -
                static_cast<long double>(r.imag()) * psi.real();
      psi_sq += static_cast<long double>(psi.real()) * psi.real() +
                static_cast<long double>(psi.imag()) * psi.imag();
      ref_sq += static_cast<long double>(r.real()) * r.real() +
                static_cast<long double>(r.imag()) * r.imag();
    }
  }
  finish_reference();
  const std::complex<long double> overlap(sum_re, sum_im);
  const double overlap_abs = static_cast<double>(std::abs(overlap));
  const double psi_norm = static_cast<double>(std::sqrt(psi_sq));
  const double ref_norm = static_cast<double>(std::sqrt(ref_sq));
  vr.overlap_abs = overlap_abs;
  vr.phase = static_cast<double>(std::arg(overlap));
  vr.ref_norm = ref_norm;
  if (!std::isfinite(overlap_abs) || !std::isfinite(psi_norm) || !std::isfinite(ref_norm)) {
    vr.fail_reason = "nonfinite overlap or norm";
    vr.wall_ms = steady_ms_since(t0);
    return vr;
  }
  if (h_only) {
    // Already accumulated in the independent reference pass; diagnostics only.
    vr.norm = psi_norm;
    vr.passed = true;
    enforce_h_target(vr, h_min);
    vr.wall_ms = steady_ms_since(t0);
    return vr;
  }
  vr.norm = query_norm();
  const double denom = psi_norm * ref_norm;
  vr.fidelity = denom > 0.0 ? (overlap_abs * overlap_abs) / (denom * denom) : 0.0;
  vr.l2_phase_aligned =
      std::sqrt(std::max(0.0, psi_norm * psi_norm + ref_norm * ref_norm - 2.0 * overlap_abs));
  vr.passed = true;
  apply_verification_thresholds(vr, fidelity_min, norm_tol);
  vr.wall_ms = steady_ms_since(t0);
  return vr;
}

VerifyResult verify_ref(compqsim::SimulationResult& result, std::size_t n,
                        const std::vector<std::complex<double>>& ref, double fidelity_min,
                        double norm_tol, bool h_only, double h_min) {
  if (n > 28 || ref.size() != (std::uint64_t{1} << n))
    throw std::invalid_argument("reference state: dimension mismatch");
  return verify_ref_batches(n,
      [&](std::uint64_t base, std::size_t count, std::vector<std::complex<double>>& out) {
        out.assign(ref.begin() + base, ref.begin() + base + count);
      }, [&](const auto& idx) { return result.amplitudes(idx); },
      [&]() { return result.norm(); }, []() {}, fidelity_min, norm_tol, h_only, h_min);
}

template <class Result>
VerifyResult verify_ref_binary(Result& result, std::size_t n,
                               const std::string& path, const std::string& expected_sha,
                               double fidelity_min, double norm_tol, bool h_only, double h_min) {
  const auto started = std::chrono::steady_clock::now();
  VerifyResult verification;
  try {
    BinaryReferenceReader reader(path, n, true);
    verification = verify_ref_batches(n,
        [&](std::uint64_t, std::size_t count, std::vector<std::complex<double>>& out) {
          reader.read(count, out);
        }, [&](const auto& idx) { return result.amplitudes(idx); },
        [&]() { return result.norm(); }, [&]() {
          if (reader.finish() != expected_sha)
            throw std::invalid_argument("SHA256 mismatch against preflight reference");
        }, fidelity_min, norm_tol, h_only, h_min);
  } catch (const std::exception& error) {
    verification.mode = h_only ? "ref-h" : "ref";
    verification.ran = verification.evaluated = true;
    verification.passed = false;
    verification.fail_reason = std::string("streamed reference: ") + error.what();
  }
  verification.wall_ms = steady_ms_since(started);
  return verification;
}

// 解析参考(GHZ / W):O(n) 次振幅查询即得 overlap,大规模 fidelity
// 验证成本与 n 线性(§5.2 第 4 条)。
VerifyResult verify_analytic(compqsim::SimulationResult& result, std::size_t n, bool ghz,
                             double fidelity_min, double norm_tol) {
  VerifyResult vr;
  vr.mode = ghz ? "analytic:ghz" : "analytic:w";
  vr.ran = true;
  vr.evaluated = true;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::uint64_t> idx;
  std::vector<std::complex<double>> ref;
  if (ghz) {
    idx = {0, (std::uint64_t{1} << n) - 1};
    const double a = 1.0 / std::sqrt(2.0);
    ref = {std::complex<double>(a, 0.0), std::complex<double>(a, 0.0)};
  } else {
    const double a = 1.0 / std::sqrt(static_cast<double>(n));
    for (std::size_t k = 0; k < n; ++k) {
      idx.push_back(std::uint64_t{1} << k);
      ref.emplace_back(a, 0.0);
    }
  }
  const std::vector<std::complex<double>> psi = result.amplitudes(idx);
  long double sum_re = 0.0L, sum_im = 0.0L;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    if (!std::isfinite(psi[i].real()) || !std::isfinite(psi[i].imag())) {
      vr.fail_reason = "nonfinite output amplitude at " + std::to_string(idx[i]);
      vr.wall_ms = steady_ms_since(t0);
      return vr;
    }
    sum_re += static_cast<long double>(ref[i].real()) * psi[i].real() +
              static_cast<long double>(ref[i].imag()) * psi[i].imag();
    sum_im += static_cast<long double>(ref[i].real()) * psi[i].imag() -
              static_cast<long double>(ref[i].imag()) * psi[i].real();
  }
  const std::complex<long double> overlap(sum_re, sum_im);
  const double overlap_abs = static_cast<double>(std::abs(overlap));
  vr.overlap_abs = overlap_abs;
  vr.phase = static_cast<double>(std::arg(overlap));
  vr.ref_norm = 1.0;
  vr.norm = result.norm();
  vr.fidelity = vr.norm > 0.0 ? (overlap_abs * overlap_abs) / (vr.norm * vr.norm) : 0.0;
  vr.l2_phase_aligned =
      std::sqrt(std::max(0.0, vr.norm * vr.norm + 1.0 - 2.0 * overlap_abs));
  vr.passed = true;
  apply_verification_thresholds(vr, fidelity_min, norm_tol);
  vr.wall_ms = steady_ms_since(t0);
  return vr;
}

