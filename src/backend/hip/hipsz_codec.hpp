// hipSZ 设备编解码适配(HIP 类型只存在于 src/backend/hip;仅
// COMPQSIM_WITH_HIPSZ=ON 编入)。数值与缓冲契约见 ADR 0006 与
// tests/hip/support/hipsz_probe.hpp(逻辑同源):
//   - 只用专用 f64 接口(double errorBound);
//   - 编码前守护:量化值与差分/绝对值保守界带 4 倍余量 < INT_MAX;
//   - 解码前 memset 0(rate-0 块不解码写入);
//   - 容量按 plain f64 上界预分配(调用前保证,不用“压完发现更大再回退”)。
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {

// 设备端 max-|x| 归约;同时检测非有限值(不忽略 NaN)。
struct MaxAbsResult {
  double max_abs = 0.0;
  bool nonfinite = false;
};
MaxAbsResult maxabs_scan(const void* amps_double2, std::uint64_t num_amps,
                         hipStream_t stream);

// 量化安全守护:量化值与差分/绝对值保守界带 4 倍余量 < INT_MAX。
bool hipsz_quantization_safe(double max_abs, double error_bound);

// 压缩:ws 槽(nbEle = 2·2^b 个 double)→ out_dev(容量须 ≥ 上界)。
// cmpSize 仅在内部同步 + 1–2 次阻塞 D2H 之后有效(如实计入统计)。
void hipsz_compress(const void* ws_slot_double2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream);

// 解压:输入设备编码缓冲 → ws 槽(调用方保证已 memset 0)。
void hipsz_decompress(void* ws_slot_double2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream);

}  // namespace compqsim::backend::hip
