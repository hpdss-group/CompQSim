// hipSZ native scratch/size contracts and validated PlanarCodec ABS contract.
// 不再经由测试侧探针复刻守卫/容量逻辑——期望全部独立推导(数学误差界、
// 主机侧 max|x|、字节级一致),守卫与扫描器调用真实生产函数;编排链
// (扫描 → 守护 → 异步压缩 → 轮询 → 解压)镜像 execution_context 的用法。
// 装配层契约(解码前 memset 0 由 context 保证、cmpSize ≥ raw 判回退、
// 元数据装配)在 hipsz_runtime_tests 经 simulate 生产链路覆盖;此处只
// 保留一条厂商行为探针(rate-0 依赖清零输出)作为该 memset 的依据。
// 完成协议:不要求提交后首次 poll 返回 false(设备可能已完成);断言的是
// poll 未就绪时不写长度、就绪后长度与数据正确。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/hip/hipsz_codec.hpp"
#include "backend/hip/planar_codec.hpp"
#include "backend/execution_context.hpp"
#include "compqsim/circuit_builder.hpp"
#include "planner/planner.hpp"
#include "hip/support/hip_context.hpp"

namespace adapter = compqsim::backend::hip;

namespace {

struct DeviceBuf {
  void* p = nullptr;
  std::size_t bytes = 0;
  explicit DeviceBuf(std::size_t n) : bytes(n) {
    REQUIRE(hipMalloc(&p, n) == hipSuccess);
  }
  ~DeviceBuf() { hipFree(p); }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  void upload(const void* host, hipStream_t stream) {
    REQUIRE(hipMemcpyAsync(p, host, bytes, hipMemcpyHostToDevice, stream) == hipSuccess);
  }
  void zero(hipStream_t stream) {
    REQUIRE(hipMemsetAsync(p, 0, bytes, stream) == hipSuccess);
  }
  void download(void* host, hipStream_t stream) {
    REQUIRE(hipMemcpyAsync(host, p, bytes, hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  }
};

std::vector<float> make_data(const std::string& kind, std::size_t n, unsigned seed) {
  std::vector<float> data(n);
  std::mt19937_64 rng(seed);
  if (kind == "ramp") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = static_cast<float>(static_cast<double>(i) / static_cast<double>(n));
    }
  } else if (kind == "sine") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.01));
    }
  } else if (kind == "random") {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (float& v : data) {
      v = static_cast<float>(dist(rng));
    }
  } else if (kind == "small_amp") {
    std::uniform_real_distribution<double> dist(-1e-3, 1e-3);
    for (float& v : data) {
      v = static_cast<float>(dist(rng));
    }
  } else if (kind == "zeros") {
    // 全零(rate-0)。
  }
  return data;
}

double host_max_abs(const std::vector<float>& data) {  // 独立于生产扫描器
  double m = 0.0;
  for (const float v : data) {
    m = std::max(m, std::abs(double(v)));
  }
  return m;
}

bool within_strict_bound(const std::vector<float>& got, const std::vector<float>& want,
                         double eb) {
  for (std::size_t i = 0; i < want.size(); ++i) {
    // 期望是实际 FP32 输入的精确提升;差值在 FP64 中计算,不增加 FP32 容差。
    if (!std::isfinite(got[i]) || !std::isfinite(want[i]) ||
        std::abs(double(got[i]) - double(want[i])) > eb * (1.0 + 1e-9)) {
      return false;
    }
  }
  return true;
}

// The native f32 arithmetic can exceed tight ABS bounds. The production
// planar adapter must detect that actual error and preserve the input exactly.
std::vector<float> validated_roundtrip(const std::vector<float>& data, double eb,
                                      hipStream_t stream, bool interleaved = false,
                                      adapter::PlanarCodec* reusable = nullptr) {
  const std::size_t n = interleaved ? data.size() / 2 : data.size();
  std::vector<float2> input(n), result(n);
  for (std::size_t i = 0; i < n; ++i)
    input[i] = interleaved ? make_float2(data[2*i], data[2*i+1]) : make_float2(data[i], 0.0f);
  DeviceBuf device(n * sizeof(float2)), decoded(n * sizeof(float2));
  device.upload(input.data(), stream);
  std::unique_ptr<adapter::PlanarCodec> owned;
  if (!reusable) {
    owned = std::make_unique<adapter::PlanarCodec>("hipsz", n, stream);
    reusable = owned.get();
  }
  const auto encoded = reusable->encode(static_cast<const float2*>(device.p), eb, false);
  reusable->decode(encoded.meta, encoded.device_payload, static_cast<float2*>(decoded.p));
  decoded.download(result.data(), stream);
  std::vector<float> output(data.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (interleaved) { output[2*i] = result[i].x; output[2*i+1] = result[i].y; }
    else { output[i] = result[i].x; CHECK(result[i].y == 0.0f); }
  }
  return output;
}

// 单次编码结果(设备编码字节 + 长度),用于字节级一致比较。
struct Encoded {
  std::vector<unsigned char> bytes;
  std::size_t cmp_size = 0;
};

// 镜像生产编排:守护(生产纯函数,主机侧 max)→ 异步提交 → 轮询至就绪。
// 不要求首次 poll 为 false;未就绪时不得写入长度(哨兵校验)。
Encoded compress_via_adapter(hipStream_t stream, adapter::HipSZCodecScratch& scratch,
                             const DeviceBuf& ws, const DeviceBuf& out, std::size_t alloc,
                             std::size_t nb_ele, double eb) {
  std::size_t cmp_size = std::numeric_limits<std::size_t>::max();  // 哨兵
  adapter::hipsz_compress_async(ws.p, static_cast<unsigned char*>(out.p), nb_ele, eb, stream,
                                scratch);
  bool ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    std::size_t got = std::numeric_limits<std::size_t>::max();
    const bool done = adapter::poll_compress(&got, stream, scratch, nb_ele);
    if (!done) {
      REQUIRE(got == std::numeric_limits<std::size_t>::max());  // 未就绪不写长度
    } else {
      cmp_size = got;
      ready = true;
    }
  }
  REQUIRE(ready);
  REQUIRE(cmp_size > 0);
  REQUIRE(cmp_size <= alloc);
  Encoded enc;
  enc.bytes.resize(cmp_size);
  REQUIRE(hipMemcpyAsync(enc.bytes.data(), out.p, cmp_size, hipMemcpyDeviceToHost, stream) ==
          hipSuccess);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  enc.cmp_size = cmp_size;
  return enc;
}

}  // namespace

TEST_CASE("interleaved context preserves original async native packets and zero template",
          "[hipsz][contract][hipsz-interleaved]") {
  using namespace compqsim;
  const test::HipContext hip_ctx;
  const auto stream = hip_ctx.stream();
  constexpr std::uint32_t b = 12;
  constexpr std::size_t amplitudes = std::size_t{1} << b;
  constexpr std::size_t scalars = amplitudes * 2;
  const double bound = double(1e-6f);
  Options options;
  options.device_id = 0; options.codec = "hipsz";
  options.error_control = ErrorControl::kAbsolute;
  options.abs_error_bound = bound;
  options.block_qubits = b; options.group_qubits = b;
  const auto planned = plan(CircuitBuilder(b).build(), options);
  auto context = create_execution_context(options, planned);
  Options raw = options;
  raw.codec = "raw"; raw.abs_error_bound = 0;
  auto decoder = create_execution_context(raw, planned);
  compression::BlockMeta raw_meta;
  raw_meta.amplitude_count = amplitudes;
  raw_meta.payload_len = scalars * sizeof(float);
  DeviceBuf native_input(raw_meta.payload_len), native_output(raw_meta.payload_len * 2),
            native_decoded(raw_meta.payload_len);
  adapter::HipSZCodecScratch scratch;
  std::uint64_t calls_before_cached_zero = 0;
  unsigned sequence = 0;
  for (const auto* kind : {"small_amp", "zeros", "small_amp", "zeros"}) {
    CAPTURE(kind, sequence);
    const auto input = make_data(kind, scalars, 41);
    native_input.upload(input.data(), stream);
    // The pre-port adapter remains the byte-level oracle: one 2N stream, not
    // a concatenation of independently compressed real and imaginary planes.
    const auto expected = compress_via_adapter(stream, scratch, native_input, native_output,
                                                native_output.bytes, scalars, bound);
    REQUIRE(expected.cmp_size < raw_meta.payload_len);
    context->upload_block(0, raw_meta, reinterpret_cast<const std::byte*>(input.data()),
                           raw_meta.payload_len);
    auto pending = context->begin_encode(0, b, compression::make_requested_params("hipsz", bound));
    CHECK(pending.phase == AsyncEncode::Phase::kGuardPending);
    EncodedResult encoded;
    bool done = false;
    for (unsigned spin = 0; spin < 2000000 && !done; ++spin)
      done = context->advance_encode(pending, encoded);
    REQUIRE(done);
    REQUIRE(std::holds_alternative<compression::HipSZParams>(encoded.meta.params));
    CHECK(encoded.meta.layout == compression::PayloadLayout::kAoS);
    CHECK(encoded.length == expected.cmp_size);
    CHECK(encoded.from_zero_template == (std::string(kind) == "zeros"));
    std::vector<std::byte> payload(encoded.length);
    context->persist(encoded, payload.data(), payload.size());
    CHECK(std::memcmp(payload.data(), expected.bytes.data(), payload.size()) == 0);
    if (sequence == 2) calls_before_cached_zero = context->stats().native_compress_calls;
    if (sequence == 3) CHECK(context->stats().native_compress_calls == calls_before_cached_zero);

    // Decode from metadata in a context whose global codec is Raw. A dirty
    // destination verifies the native rate-zero lanes are cleared first.
    native_decoded.zero(stream);
    adapter::hipsz_decompress(native_decoded.p, static_cast<const unsigned char*>(native_output.p),
        scalars, expected.cmp_size, bound, stream, scratch);
    std::vector<float> want(scalars), got(scalars);
    native_decoded.download(want.data(), stream);
    std::vector<float> dirty(scalars, 17.0f);
    decoder->upload_block(0, raw_meta, reinterpret_cast<const std::byte*>(dirty.data()), raw_meta.payload_len);
    decoder->upload_block(0, encoded.meta, payload.data(), payload.size());
    decoder->decode_block(0, encoded.meta);
    const auto decoded = decoder->encode_block(0, b, compression::RawParams{});
    decoder->persist(decoded, reinterpret_cast<std::byte*>(got.data()), raw_meta.payload_len);
    CHECK(got == want);
    auto malformed = payload;
    malformed[0] = std::byte{32};
    CHECK_THROWS_AS(decoder->upload_block(0, encoded.meta, malformed.data(), malformed.size()),
                    std::invalid_argument);
    ++sequence;
  }

  // Unsafe quantization must exit at the guard, before any native kernel call.
  const auto unsafe = make_data("random", scalars, 19);
  context->upload_block(0, raw_meta, reinterpret_cast<const std::byte*>(unsafe.data()), raw_meta.payload_len);
  const auto calls = context->stats().native_compress_calls;
  const auto fallback = context->encode_block(0, b, compression::make_requested_params("hipsz", 1e-12));
  CHECK(fallback.meta.codec == compression::kCodecRaw);
  CHECK(context->stats().native_compress_calls == calls);
  std::vector<float> exact(scalars);
  context->persist(fallback, reinterpret_cast<std::byte*>(exact.data()), raw_meta.payload_len);
  CHECK(exact == unsafe);
}

TEST_CASE("adapter roundtrip holds the strict bound on branch-crossing tuples",
          "[hipsz][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  // 元组跨实际分支:小块(4/8,元数据主导)、非 2 幂(1000)、rate 桶切换
  // (32768)、大规模(131072)、小振幅与强/弱误差界。全积无额外区分力,不跑。
  struct Tuple {
    std::size_t n;
    double eb;
    const char* kind;
  };
  const Tuple tuples[] = {
      {4, 1e-6, "random"},    {8, 1e-3, "ramp"},      {64, 1e-9, "random"},
      {1000, 1e-6, "sine"},   {32768, 1e-9, "small_amp"}, {131072, 1e-6, "random"},
  };
  for (const Tuple& t : tuples) {
    const std::vector<float> data = make_data(t.kind, t.n, 7u + static_cast<unsigned>(t.n));
    REQUIRE(adapter::hipsz_quantization_safe(host_max_abs(data), t.eb));  // 生产守护
    const std::size_t alloc = t.n * 16 + 8192;
    DeviceBuf ws(t.n * sizeof(float)), out(alloc);
    ws.upload(data.data(), stream);
    adapter::HipSZCodecScratch scratch;
    const Encoded enc =
        compress_via_adapter(stream, scratch, ws, out, alloc, t.n, t.eb);
    INFO("n=" << t.n << " eb=" << t.eb << " kind=" << t.kind
              << " cmp=" << enc.cmp_size);
    std::vector<float> back(t.n);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);  // 解码契约
    adapter::hipsz_decompress(ws.p, static_cast<const unsigned char*>(out.p), t.n, enc.cmp_size, t.eb, stream, scratch);
    ws.download(back.data(), stream);
    CHECK(std::all_of(back.begin(), back.end(), [](float v) { return std::isfinite(v); }));
    CHECK(within_strict_bound(validated_roundtrip(data, t.eb, stream), data, t.eb));
  }
}

TEST_CASE("adapter scratch serial reuse is byte-identical to fresh scratch",
          "[hipsz][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  // n=65536 → gsize=2(偏移数组两个组桶);半零块让零半区产生 rate-0
  // 组 —— 组内核不写 rate-0 桶,scratch 初值(每轮 memset)由此承重,
  // 陈旧状态跨轮泄漏才会显形。
  const std::size_t n = 65536;
  const double eb = 1e-6;
  std::vector<float> a = make_data("random", n, 101u);
  for (std::size_t i = 0; i < n / 2; ++i) {
    a[i] = 0.0;  // 左半零(rate-0 组在低位桶)
  }
  std::vector<float> b = make_data("random", n, 202u);
  for (std::size_t i = n / 2; i < n; ++i) {
    b[i] = 0.0;  // 右半零(rate-0 组在高位桶)
  }
  const std::size_t alloc = n * 16 + 8192;

  auto run = [&](const std::vector<float>& data, adapter::HipSZCodecScratch& scratch,
                 DeviceBuf& ws, DeviceBuf& out) {
    ws.upload(data.data(), stream);
    return compress_via_adapter(stream, scratch, ws, out, alloc, n, eb);
  };

  DeviceBuf ws_a(n * sizeof(float)), out_a(alloc), ws_b(n * sizeof(float)), out_b(alloc);
  {  // 基线:各用全新 scratch。
    adapter::HipSZCodecScratch fresh;
    const Encoded a1 = run(a, fresh, ws_a, out_a);
    const Encoded b1 = run(b, fresh, ws_b, out_b);
    // 复用:同一 scratch 串行 A,B,A。
    adapter::HipSZCodecScratch reused;
    const Encoded a2 = run(a, reused, ws_a, out_a);
    const Encoded b2 = run(b, reused, ws_b, out_b);
    const Encoded a3 = run(a, reused, ws_a, out_a);
    REQUIRE(a1.cmp_size == a2.cmp_size);
    REQUIRE(std::memcmp(a1.bytes.data(), a2.bytes.data(), a1.cmp_size) == 0);
    REQUIRE(a1.cmp_size == a3.cmp_size);  // 第三次(A)与首次字节一致:无残留
    REQUIRE(std::memcmp(a1.bytes.data(), a3.bytes.data(), a1.cmp_size) == 0);
    REQUIRE(b1.cmp_size == b2.cmp_size);
    REQUIRE(std::memcmp(b1.bytes.data(), b2.bytes.data(), b1.cmp_size) == 0);
  }
}

TEST_CASE("adapter alternates zero and nonzero blocks under one scratch",
          "[hipsz][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  const std::size_t n = 4096;
  const double eb = 1e-6;
  const std::vector<float> nonzero = make_data("random", n, 33u);
  const std::vector<float> zeros(n, 0.0);
  const std::size_t alloc = n * 16 + 8192;
  DeviceBuf ws(n * sizeof(float)), out(alloc);
  adapter::HipSZCodecScratch scratch;

  adapter::PlanarCodec validated("hipsz", n, stream);
  // A(非零) → Z(全零,rate-0) → A:同一 scratch,解码逐次校验。
  for (int round = 0; round < 3; ++round) {
    const std::vector<float>& data = (round == 1) ? zeros : nonzero;
    ws.upload(data.data(), stream);
    const Encoded enc = compress_via_adapter(stream, scratch, ws, out, alloc, n, eb);
    std::vector<float> back(n);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);
    adapter::hipsz_decompress(ws.p, static_cast<const unsigned char*>(out.p), n, enc.cmp_size, eb, stream, scratch);
    ws.download(back.data(), stream);
    CHECK(within_strict_bound(validated_roundtrip(data, eb, stream, false, &validated), data, eb));
    if (round == 1) {
      CHECK(std::all_of(back.begin(), back.end(), [](float v) { return v == 0.0; }));
    } else {
      CHECK(std::all_of(back.begin(), back.end(), [](float v) { return std::isfinite(v); }));
    }
  }
}

TEST_CASE("adapter decompress relies on zeroed output (vendor rate-0 contract)",
          "[hipsz][contract]") {
  // 厂商行为探针:rate-0 块不解码写入,输出保持调用前内容 —— 这是
  // execution_context 解码前 memset 0 的依据。阳性:预置毒化值且不清零
  // → 违反严格界。
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  const std::size_t n = 1024;
  const double eb = 1e-6;
  std::vector<float> data = make_data("random", n, 5u);
  for (std::size_t i = 0; i < n / 2; ++i) {
    data[i] = 0.0;  // 零半区产生 rate-0 块
  }
  std::vector<float> poison(n);
  for (float& v : poison) {
    v = 8.0;  // 远超误差界
  }
  const std::size_t alloc = n * 16 + 8192;
  DeviceBuf ws(n * sizeof(float)), out(alloc);
  ws.upload(data.data(), stream);
  adapter::HipSZCodecScratch scratch;
  const Encoded enc = compress_via_adapter(stream, scratch, ws, out, alloc, n, eb);
  REQUIRE(enc.cmp_size > 0);

  std::vector<float> back(n);
  ws.upload(poison.data(), stream);  // 故意不清零
  adapter::hipsz_decompress(ws.p, static_cast<const unsigned char*>(out.p), n, enc.cmp_size, eb, stream, scratch);
  ws.download(back.data(), stream);
  CHECK(!within_strict_bound(back, data, eb));  // 毒化残留 → 界被违反
}

TEST_CASE("adapter records a downward FP32 bound and rejects unsupported scalar bounds",
          "[hipsz][contract]") {
  float effective = -1.0f;
  REQUIRE(adapter::hipsz_effective_bound(0.1, effective));
  CHECK(double(effective) <= 0.1);
  CHECK(double(std::nextafter(effective, std::numeric_limits<float>::infinity())) > 0.1);
  REQUIRE(adapter::hipsz_effective_bound(0.125, effective));
  CHECK(effective == 0.125f);
  for (const double requested : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN(),
                                double(std::numeric_limits<float>::denorm_min()),
                                double(std::numeric_limits<float>::max())}) {
    effective = -1.0f;
    CHECK(!adapter::hipsz_effective_bound(requested, effective));
    CHECK(effective == -1.0f);
    CHECK(!adapter::hipsz_quantization_safe(0.0, requested));
  }
}

TEST_CASE("production quantization guard boundaries", "[hipsz][contract]") {
  const double limit = std::numeric_limits<int>::max() / 4.0;
  const double eb = 1e-6;
  CHECK(!adapter::hipsz_quantization_safe(1.0, 1e-12));  // 量化值溢出
  CHECK(adapter::hipsz_quantization_safe(2.0, 1e-8));    // 归一化态安全域
  CHECK(adapter::hipsz_quantization_safe(0.0, eb));      // 全零块
  // eb=.5 的倒数精确为 1。2^29 已越过 INT_MAX/4;前一个 float 在域内。
  const float first_unsafe = 0x1p29f;
  const float last_safe = std::nextafter(first_unsafe, 0.0f);
  REQUIRE(double(last_safe) + 1.0 <= limit);
  REQUIRE(double(first_unsafe) > limit);
  CHECK(adapter::hipsz_quantization_safe(double(last_safe), 0.5));
  CHECK(!adapter::hipsz_quantization_safe(double(first_unsafe), 0.5));
  CHECK(!adapter::hipsz_quantization_safe(std::numeric_limits<double>::infinity(), eb));
  CHECK(!adapter::hipsz_quantization_safe(std::numeric_limits<double>::quiet_NaN(), eb));
}

TEST_CASE("maxabs scanner async protocol and values", "[hipsz][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  const std::size_t amps = 4096;  // float2 元素
  std::vector<float> flat(2 * amps);
  std::mt19937_64 rng(64u);
  std::uniform_real_distribution<double> dist(-0.5, 0.5);
  for (float& v : flat) {
    v = static_cast<float>(dist(rng));
  }
  flat[2 * 137 + 1] = 0.75;  // 已知最大幅
  flat[2 * 900] = -0.75;
  DeviceBuf ws(flat.size() * sizeof(float));
  ws.upload(flat.data(), stream);

  adapter::MaxAbsScanner scanner;
  scanner.scan_async(ws.p, amps, stream);
  adapter::MaxAbsResult got{};
  bool ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    ready = scanner.poll_scan(got);  // 未就绪返回 false,不阻塞
  }
  REQUIRE(ready);
  CHECK(got.nonfinite == false);
  CHECK(got.max_abs == 0.75);  // 独立期望(主机侧注入)

  std::vector<float> with_nan = flat;
  with_nan[2 * 512] = std::numeric_limits<float>::quiet_NaN();
  ws.upload(with_nan.data(), stream);
  scanner.scan_async(ws.p, amps, stream);
  ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    ready = scanner.poll_scan(got);
  }
  REQUIRE(ready);
  CHECK(got.nonfinite == true);
}

TEST_CASE("adapter roundtrips interleaved amplitudes per component", "[hipsz][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();

  const double eb = 1e-6;
  for (const std::size_t amps : {std::size_t{2}, std::size_t{517}, std::size_t{4096}}) {
    const std::size_t nb = 2 * amps;  // 交错 re/im 的 float 数
    std::vector<float> interleaved(nb);
    std::mt19937_64 rng(19u + amps);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (float& v : interleaved) {
      v = static_cast<float>(dist(rng));
    }
    REQUIRE(adapter::hipsz_quantization_safe(host_max_abs(interleaved), eb));
    const std::size_t alloc = nb * 16 + 8192;
    DeviceBuf ws(nb * sizeof(float)), out(alloc);
    ws.upload(interleaved.data(), stream);
    adapter::HipSZCodecScratch scratch;
    const Encoded enc = compress_via_adapter(stream, scratch, ws, out, alloc, nb, eb);
    std::vector<float> back(nb);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);
    adapter::hipsz_decompress(ws.p, static_cast<const unsigned char*>(out.p), nb, enc.cmp_size, eb, stream, scratch);
    ws.download(back.data(), stream);
    INFO("amps=" << amps);
    CHECK(std::all_of(back.begin(), back.end(), [](float v) { return std::isfinite(v); }));
    CHECK(within_strict_bound(validated_roundtrip(interleaved, eb, stream, true), interleaved, eb));
  }
}
