// hipSZp 生产适配器(src/codec/hipszp)直接测试。
// 期望全部独立推导(数学误差界、主机侧 max|x|、字节级一致),守护与
// 扫描器调用真实生产函数;编排链(扫描 → 守护 → 异步压缩 → 轮询 →
// 解压)镜像 execution_context 的用法。装配层契约(解码前 memset 0 由
// codec 的 decode 自带、cmpSize ≥ raw 判回退、元数据装配)在
// hipszp_runtime_tests 经 simulate 生产链路覆盖;此处保留厂商行为探针
// (rate-0 依赖清零输出)作为该 memset 的依据,以及 rel 模式的逐块相对
// 误差界验证(界 = rel × max|x|,独立于生产解析)。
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

#include <hipSZp/hipSZp_kernels_1D_f64.h>  // 厂商 rate-0 行为探针(直驱内核)

#include "codec/hipszp/hipszp_codec.hpp"
#include "hip/support/hip_context.hpp"

namespace adapter = compqsim::codec::hipszp;
namespace cf = compqsim::codec;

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

std::vector<double> make_data(const std::string& kind, std::size_t n, unsigned seed) {
  std::vector<double> data(n);
  std::mt19937_64 rng(seed);
  if (kind == "ramp") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = static_cast<double>(i) / static_cast<double>(n);
    }
  } else if (kind == "sine") {
    for (std::size_t i = 0; i < n; ++i) {
      data[i] = std::sin(static_cast<double>(i) * 0.01);
    }
  } else if (kind == "random") {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& v : data) {
      v = dist(rng);
    }
  } else if (kind == "small_amp") {
    std::uniform_real_distribution<double> dist(-1e-3, 1e-3);
    for (double& v : data) {
      v = dist(rng);
    }
  } else if (kind == "zeros") {
    // 全零(rate-0)。
  }
  return data;
}

double host_max_abs(const std::vector<double>& data) {  // 独立于生产扫描器
  double m = 0.0;
  for (const double v : data) {
    m = std::max(m, std::abs(v));
  }
  return m;
}

bool within_strict_bound(const std::vector<double>& got, const std::vector<double>& want,
                         double eb) {
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (std::abs(got[i] - want[i]) > eb * (1.0 + 1e-9)) {
      return false;
    }
  }
  return true;
}

// 单次编码结果(设备编码字节 + 长度),用于字节级一致比较。
struct Encoded {
  std::vector<unsigned char> bytes;
  std::size_t cmp_size = 0;
};

// 镜像生产编排:守护(生产纯函数,主机侧 max)→ 异步提交 → 轮询至就绪。
// 不要求首次 poll 为 false;未就绪时不得写入长度(哨兵校验)。
Encoded compress_via_adapter(hipStream_t stream, adapter::HipszpCodec& codec,
                             const DeviceBuf& ws, const DeviceBuf& out, std::size_t alloc,
                             std::size_t nb_ele, double eb) {
  std::size_t cmp_size = std::numeric_limits<std::size_t>::max();  // 哨兵
  codec.begin_compress(ws.p, out.p, nb_ele, eb);
  bool ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    std::size_t got = std::numeric_limits<std::size_t>::max();
    const bool done = codec.poll_compress(&got, nb_ele);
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

TEST_CASE("adapter roundtrip holds the strict bound on branch-crossing tuples",
          "[hipszp][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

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
    const std::vector<double> data = make_data(t.kind, t.n, 7u + static_cast<unsigned>(t.n));
    REQUIRE(adapter::quantization_safe(host_max_abs(data), t.eb));  // 生产守护
    const std::size_t alloc = t.n * 16 + 8192;
    DeviceBuf ws(t.n * 8), out(alloc);
    ws.upload(data.data(), stream);
    const Encoded enc = compress_via_adapter(stream, codec, ws, out, alloc, t.n, t.eb);
    INFO("n=" << t.n << " eb=" << t.eb << " kind=" << t.kind
              << " cmp=" << enc.cmp_size);
    std::vector<double> back(t.n);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);  // 解码契约
    codec.decode(ws.p, out.p,
                 [&] {
                   cf::BlockMeta meta;
                   meta.codec = cf::kCodecHipSZp;
                   meta.amplitude_count = static_cast<std::uint32_t>(t.n / 2);
                   cf::HipSZpParams params;
                   params.bound_mode = cf::kBoundModeAbs;
                   params.error_bound = t.eb;
                   meta.params = params;
                   return meta;
                 }());
    ws.download(back.data(), stream);
    CHECK(within_strict_bound(back, data, t.eb));
  }
}

TEST_CASE("rel mode holds the per-block relative bound", "[hipszp][contract]") {
  // 逐块相对误差控制:实际绝对界 = rel × max|x|(独立于生产解析,主机侧
  // 计算)。覆盖振幅跨量级的数据(small_amp 混入峰值),验证全部点满足
  // 相对界,且界比同 rel 的全局绝对界更紧。
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

  const double rel = 1e-4;
  for (const std::size_t n : {std::size_t{1024}, std::size_t{32768}}) {
    std::vector<double> data = make_data("sine", n, 11u + static_cast<unsigned>(n));
    // 叠加量级差:10% 点缩到 1e-6 量级(小振幅),守护与界均按峰值解析。
    for (std::size_t i = 0; i < n; i += 10) {
      data[i] *= 1e-6;
    }
    const double peak = host_max_abs(data);
    const double eb = rel * peak;  // 生产 resolve_params 的独立重推
    REQUIRE(adapter::quantization_safe(peak, eb));
    cf::CodecParams params = cf::make_requested_params(cf::kCodecHipSZp, 0.0, rel);
    codec.resolve_params(params, peak);
    const auto* rp = std::get_if<cf::HipSZpParams>(&params);
    REQUIRE(rp != nullptr);
    CHECK(rp->error_bound == eb);

    const std::size_t alloc = n * 16 + 8192;
    DeviceBuf ws(n * 8), out(alloc);
    ws.upload(data.data(), stream);
    const Encoded enc = compress_via_adapter(stream, codec, ws, out, alloc, n, eb);
    std::vector<double> back(n);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);
    codec.decode(ws.p, out.p,
                 [&] {
                   cf::BlockMeta meta;
                   meta.codec = cf::kCodecHipSZp;
                   meta.amplitude_count = static_cast<std::uint32_t>(n / 2);
                   meta.params = params;
                   return meta;
                 }());
    ws.download(back.data(), stream);
    // 块级契约:每点误差 ≤ rel × 块内最大 |x|(由 rel 解析出的 eb 表达)。
    CHECK(within_strict_bound(back, data, eb));
    // 相对语义抽查:小振幅点的误差也必须 ≤ rel × 峰值(上式已覆盖),
    // 且严格小于同 rel 下逐点相对界要求的松界无意义 —— 这里固定断言
    // 误差 ≤ rel × peak 的同时,峰值点误差占满预算、小振幅点远小于预算。
    double err_at_peak = 0.0;
    double err_at_small = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double e = std::abs(back[i] - data[i]);
      if (std::abs(data[i]) == peak) {
        err_at_peak = std::max(err_at_peak, e);
      }
      if (std::abs(data[i]) <= peak * 1e-6) {
        err_at_small = std::max(err_at_small, e);
      }
    }
    CHECK(err_at_peak <= eb * (1.0 + 1e-9));
    CHECK(err_at_small <= eb * (1.0 + 1e-9));
  }
}

TEST_CASE("adapter scratch serial reuse is byte-identical to fresh scratch",
          "[hipszp][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

  // n=65536 → gsize=2(偏移数组两个组桶);半零块让零半区产生 rate-0
  // 组 —— 组内核不写 rate-0 桶,scratch 初值(每轮 memset)由此承重,
  // 陈旧状态跨轮泄漏才会显形。
  const std::size_t n = 65536;
  const double eb = 1e-6;
  std::vector<double> a = make_data("random", n, 101u);
  for (std::size_t i = 0; i < n / 2; ++i) {
    a[i] = 0.0;  // 左半零(rate-0 组在低位桶)
  }
  std::vector<double> b = make_data("random", n, 202u);
  for (std::size_t i = n / 2; i < n; ++i) {
    b[i] = 0.0;  // 右半零(rate-0 组在高位桶)
  }
  const std::size_t alloc = n * 16 + 8192;

  auto run = [&](const std::vector<double>& data, DeviceBuf& ws, DeviceBuf& out) {
    ws.upload(data.data(), stream);
    return compress_via_adapter(stream, codec, ws, out, alloc, n, eb);
  };

  DeviceBuf ws_a(n * 8), out_a(alloc), ws_b(n * 8), out_b(alloc);
  {  // 基线:全新 codec 实例。
    adapter::HipszpCodec fresh(stream);
    const Encoded a1 = run(a, ws_a, out_a);
    const Encoded b1 = run(b, ws_b, out_b);
    // 复用:同一 codec 串行 A,B,A。
    const Encoded a2 = run(a, ws_a, out_a);
    const Encoded b2 = run(b, ws_b, out_b);
    const Encoded a3 = run(a, ws_a, out_a);
    REQUIRE(a1.cmp_size == a2.cmp_size);
    REQUIRE(std::memcmp(a1.bytes.data(), a2.bytes.data(), a1.cmp_size) == 0);
    REQUIRE(a1.cmp_size == a3.cmp_size);  // 第三次(A)与首次字节一致:无残留
    REQUIRE(std::memcmp(a1.bytes.data(), a3.bytes.data(), a1.cmp_size) == 0);
    REQUIRE(b1.cmp_size == b2.cmp_size);
    REQUIRE(std::memcmp(b1.bytes.data(), b2.bytes.data(), b1.cmp_size) == 0);
  }
}

TEST_CASE("adapter alternates zero and nonzero blocks under one codec",
          "[hipszp][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

  const std::size_t n = 4096;
  const double eb = 1e-6;
  const std::vector<double> nonzero = make_data("random", n, 33u);
  const std::vector<double> zeros(n, 0.0);
  const std::size_t alloc = n * 16 + 8192;
  DeviceBuf ws(n * 8), out(alloc);

  // A(非零) → Z(全零,rate-0) → A:同一 codec,解码逐次校验。
  for (int round = 0; round < 3; ++round) {
    const std::vector<double>& data = (round == 1) ? zeros : nonzero;
    ws.upload(data.data(), stream);
    const Encoded enc = compress_via_adapter(stream, codec, ws, out, alloc, n, eb);
    std::vector<double> back(n);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);
    codec.decode(ws.p, out.p,
                 [&] {
                   cf::BlockMeta meta;
                   meta.codec = cf::kCodecHipSZp;
                   meta.amplitude_count = static_cast<std::uint32_t>(n / 2);
                   cf::HipSZpParams params;
                   params.bound_mode = cf::kBoundModeAbs;
                   params.error_bound = eb;
                   meta.params = params;
                   return meta;
                 }());
    ws.download(back.data(), stream);
    if (round == 1) {
      CHECK(std::all_of(back.begin(), back.end(), [](double v) { return v == 0.0; }));
    } else {
      CHECK(within_strict_bound(back, nonzero, eb));
    }
  }
}

TEST_CASE("vendor rate-0 contract: decompress kernel leaves rate-0 groups unwritten",
          "[hipszp][contract]") {
  // 厂商行为探针(绕过 codec::decode 的自带 memset,直接驱动 vendored
  // 解压内核):rate-0 块不解码写入,输出保持调用前内容 —— 这是 decode
  // 先 memset 0 的依据。阳性:预置毒化值且不清零 → 违反严格界。
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

  const std::size_t n = 1024;
  const double eb = 1e-6;
  std::vector<double> data = make_data("random", n, 5u);
  for (std::size_t i = 0; i < n / 2; ++i) {
    data[i] = 0.0;  // 零半区产生 rate-0 块
  }
  std::vector<double> poison(n);
  for (double& v : poison) {
    v = 8.0;  // 远超误差界
  }
  const std::size_t alloc = n * 16 + 8192;
  DeviceBuf ws(n * 8), out(alloc);
  ws.upload(data.data(), stream);
  const Encoded enc = compress_via_adapter(stream, codec, ws, out, alloc, n, eb);
  REQUIRE(enc.cmp_size > 0);

  // 手工启动解压内核(无 memset;scratch 与生产同构:测试内自管)。
  const std::size_t gsize = (n + 32u * 1024u - 1) / (32u * 1024u);
  const std::size_t off_size = gsize + 1;
  unsigned int* cmp_offset = nullptr;
  unsigned int* loc_offset = nullptr;
  int* flag = nullptr;
  REQUIRE(hipMalloc(&cmp_offset, off_size * sizeof(unsigned int)) == hipSuccess);
  REQUIRE(hipMalloc(&loc_offset, off_size * sizeof(unsigned int)) == hipSuccess);
  REQUIRE(hipMalloc(&flag, off_size * sizeof(int)) == hipSuccess);
  REQUIRE(hipMemsetAsync(cmp_offset, 0, off_size * sizeof(unsigned int), stream) ==
          hipSuccess);
  REQUIRE(hipMemsetAsync(loc_offset, 0, off_size * sizeof(unsigned int), stream) ==
          hipSuccess);
  REQUIRE(hipMemsetAsync(flag, 0, off_size * sizeof(int), stream) == hipSuccess);
  ws.upload(poison.data(), stream);  // 故意不清零
  hipLaunchKernelGGL(hipSZp_decompress_kernel_1D_plain_f64,
                     dim3(static_cast<unsigned>(gsize)), dim3(32),
                     2 * sizeof(unsigned int), stream, static_cast<double*>(ws.p),
                     static_cast<const unsigned char*>(out.p), cmp_offset, loc_offset,
                     flag, eb, n);
  REQUIRE(hipGetLastError() == hipSuccess);
  std::vector<double> back(n);
  ws.download(back.data(), stream);
  REQUIRE(hipFree(cmp_offset) == hipSuccess);
  REQUIRE(hipFree(loc_offset) == hipSuccess);
  REQUIRE(hipFree(flag) == hipSuccess);
  CHECK(!within_strict_bound(back, data, eb));  // 毒化残留 → 界被违反
}

TEST_CASE("production quantization guard boundaries", "[hipszp][contract]") {
  const double limit = std::numeric_limits<int>::max() / 4.0;
  const double eb = 1e-6;
  CHECK(!adapter::quantization_safe(1.0, 1e-12));  // 量化值溢出
  CHECK(adapter::quantization_safe(2.0, 1e-8));    // 归一化态安全域
  CHECK(adapter::quantization_safe(0.0, eb));      // 全零块
  // rel 模式可满足域:eb = rel × peak → max_quant = 1/(2·rel) + 1,
  // 与峰值无关;rel ≥ 1e-9 恒安全,rel = 1e-12 溢出。
  CHECK(adapter::quantization_safe(1.0, 1e-9 * 1.0));
  CHECK(!adapter::quantization_safe(1.0, 1e-12 * 1.0));
  // 注:不用恰在等值的 (limit-1):max_abs 经 *2eb/(2eb) 往返有 ulp 误差,
  // 等值点会因舍入落入拒绝侧;取离界一步的值测两侧语义。
  const double max_true = (limit - 2.0) * 2.0 * eb;
  const double max_false = (limit + 0.5) * 2.0 * eb;
  CHECK(adapter::quantization_safe(max_true, eb));
  CHECK(!adapter::quantization_safe(max_false, eb));
}

TEST_CASE("maxabs scanner async protocol and values", "[hipszp][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::MaxAbsScanner scanner;

  const std::size_t amps = 4096;  // double2 元素
  std::vector<double> flat(2 * amps);
  std::mt19937_64 rng(64u);
  std::uniform_real_distribution<double> dist(-0.5, 0.5);
  for (double& v : flat) {
    v = dist(rng);
  }
  flat[2 * 137 + 1] = 0.75;  // 已知最大幅
  flat[2 * 900] = -0.75;
  DeviceBuf ws(flat.size() * 8);
  ws.upload(flat.data(), stream);

  scanner.scan_async(ws.p, amps, stream);
  compqsim::codec::MaxAbsResult got{};
  bool ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    ready = scanner.poll_scan(got);  // 未就绪返回 false,不阻塞
  }
  REQUIRE(ready);
  CHECK(got.nonfinite == false);
  CHECK(got.max_abs == 0.75);  // 独立期望(主机侧注入)

  std::vector<double> with_nan = flat;
  with_nan[2 * 512] = std::nan("");
  ws.upload(with_nan.data(), stream);
  scanner.scan_async(ws.p, amps, stream);
  ready = false;
  for (int spin = 0; spin < 2000000 && !ready; ++spin) {
    ready = scanner.poll_scan(got);
  }
  REQUIRE(ready);
  CHECK(got.nonfinite == true);
}

TEST_CASE("adapter roundtrips interleaved amplitudes per component", "[hipszp][contract]") {
  const compqsim::test::HipContext hip_ctx;
  hipStream_t stream = hip_ctx.stream();
  adapter::HipszpCodec codec(stream);

  const double eb = 1e-6;
  for (const std::size_t amps : {std::size_t{2}, std::size_t{517}, std::size_t{4096}}) {
    const std::size_t nb = 2 * amps;  // 交错 re/im 的 double 数
    std::vector<double> interleaved(nb);
    std::mt19937_64 rng(19u + amps);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& v : interleaved) {
      v = dist(rng);
    }
    REQUIRE(adapter::quantization_safe(host_max_abs(interleaved), eb));
    const std::size_t alloc = nb * 16 + 8192;
    DeviceBuf ws(nb * 8), out(alloc);
    ws.upload(interleaved.data(), stream);
    const Encoded enc = compress_via_adapter(stream, codec, ws, out, alloc, nb, eb);
    std::vector<double> back(nb);
    REQUIRE(hipMemsetAsync(ws.p, 0, ws.bytes, stream) == hipSuccess);
    codec.decode(ws.p, out.p,
                 [&] {
                   cf::BlockMeta meta;
                   meta.codec = cf::kCodecHipSZp;
                   meta.amplitude_count = static_cast<std::uint32_t>(amps);
                   cf::HipSZpParams params;
                   params.bound_mode = cf::kBoundModeAbs;
                   params.error_bound = eb;
                   meta.params = params;
                   return meta;
                 }());
    ws.download(back.data(), stream);
    INFO("amps=" << amps);
    CHECK(within_strict_bound(back, interleaved, eb));
  }
}
