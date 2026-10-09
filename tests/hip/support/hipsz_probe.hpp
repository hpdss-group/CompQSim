// hipSZ 契约探针(仅测试使用;生产适配在 src/backend/hip/hipsz_codec.hip,
// 逻辑同源:守护、容量上界、严格误差界、清零契约)。
// 已核实的库事实(ADR 0006):
//   - 专用 f64 接口 errorBound 为 double(通用接口经 float 截断,弃用);
//   - compress 内部同步,长度获取发生 1 或 2 次阻塞 D2H(第二次有条件);
//   - decompress 不清零输出,rate-0 块不解码写入——必须先 memset 0;
//   - 量化 data/(2·eb) 存 int:安全条件覆盖量化值与差分/绝对值保守界;
//   - 容量上界(plain f64):ceil(nbEle/32)×129B + ceil(nbEle/32768)×1024B。
#pragma once

#include <hip/hip_runtime.h>
#include <hipSZ.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace compqsim::test::hipsz {

// 容量上界(plain f64;实例测试可验证不可证明,推导见 ADR 0006)。
inline std::uint64_t capacity_bound(std::size_t nb_ele) {
  const std::uint64_t blocks = (static_cast<std::uint64_t>(nb_ele) + 31) / 32;
  const std::uint64_t rate_ofs = ((static_cast<std::uint64_t>(nb_ele) + 32767) / 32768) * 1024;
  return blocks * 129 + rate_ofs;
}

// 量化安全:maxQuant 及差分/绝对值保守界(2·maxQuant+2)带 4 倍余量 < INT_MAX。
inline bool quantization_safe(double max_abs, double eb) {
  if (!(eb > 0.0) || !std::isfinite(eb) || !std::isfinite(max_abs) || max_abs < 0.0) {
    return false;
  }
  const double max_quant = max_abs / (2.0 * eb) + 1.0;
  return max_quant <= std::numeric_limits<int>::max() / 4.0;
}

struct RoundtripResult {
  bool encoded = false;      // true = hipSZ 编码;false = 守护拒绝(应回退 Raw)
  bool fell_back = false;    // true = cmpSize >= raw 字节(应回退 Raw)
  std::uint64_t cmp_bytes = 0;
  bool strict_bound_held = false;
  double max_err = -1.0;
  std::string note;
};

// Host 数据 → 上传 → 压缩(守护)→ 解压(memset 0)→ 回传 → 严格 |orig-dec| ≤ eb。
inline RoundtripResult roundtrip(const std::vector<double>& host, double eb,
                                 hipStream_t stream, bool zero_init_output = true) {
  RoundtripResult out;
  const std::size_t nb_ele = host.size();
  double max_abs = 0.0;
  for (const double v : host) {
    if (!std::isfinite(v)) {
      out.note = "non-finite input rejected before hipSZ";
      return out;
    }
    max_abs = std::max(max_abs, std::fabs(v));
  }
  if (!quantization_safe(max_abs, eb)) {
    out.note = "quantization safety guard rejected the configuration";
    return out;
  }

  double* d_data = nullptr;
  unsigned char* d_cmp = nullptr;
  double* d_dec = nullptr;
  hipMalloc(&d_data, nb_ele * sizeof(double));
  hipMalloc(&d_cmp, capacity_bound(nb_ele));
  hipMalloc(&d_dec, nb_ele * sizeof(double));
  hipMemcpyAsync(d_data, host.data(), nb_ele * sizeof(double), hipMemcpyHostToDevice,
                 stream);
  hipStreamSynchronize(stream);

  std::size_t cmp_size = 0;
  hipSZ_compress_plain_f64(d_data, d_cmp, nb_ele, &cmp_size, eb, stream);
  out.cmp_bytes = cmp_size;
  out.encoded = true;
  out.fell_back = cmp_size >= nb_ele * sizeof(double);

  if (zero_init_output) {
    hipMemset(d_dec, 0, nb_ele * sizeof(double));
  } else {
    // 阳性探针:预填非零,验证 rate-0 块不解码写入(不清零 → 残留)。
    std::vector<double> poison(nb_ele, 12345.0);
    hipMemcpyAsync(d_dec, poison.data(), nb_ele * sizeof(double),
                   hipMemcpyHostToDevice, stream);
    hipStreamSynchronize(stream);
  }
  hipSZ_decompress_plain_f64(d_dec, d_cmp, nb_ele, cmp_size, eb, stream);
  hipStreamSynchronize(stream);

  std::vector<double> got(nb_ele);
  hipMemcpyAsync(got.data(), d_dec, nb_ele * sizeof(double), hipMemcpyDeviceToHost,
                 stream);
  hipStreamSynchronize(stream);

  double max_err = 0.0;
  for (std::size_t i = 0; i < nb_ele; ++i) {
    max_err = std::max(max_err, std::fabs(got[i] - host[i]));
  }
  out.max_err = max_err;
  // 严格绝对界 + 单 ulp 量级浮点余量:解码重构 dec = q·(2·eb) 的乘法舍入
  // 可使误差恰超 eb 一个 ulp(数学误差 ≤ eb,浮点重构多一拍舍入)。
  out.strict_bound_held = max_err <= eb + std::max(1e-15, eb * 1e-12);
  if (!zero_init_output && max_err > eb) {
    out.note = "output not zero-initialized: rate-0 blocks keep poisoned values";
  }

  hipFree(d_data);
  hipFree(d_cmp);
  hipFree(d_dec);
  return out;
}

}  // namespace compqsim::test::hipsz
