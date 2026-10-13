// hipSZ 设备编解码适配(HIP 类型只存在于 src/backend/hip;仅
// COMPQSIM_WITH_HIPSZ=ON 编入)。数值与缓冲契约见
// tests/hip/support/hipsz_probe.hpp(逻辑同源):
//   - 只用专用 f64 接口(double errorBound);
//   - 编码前守护:量化值与差分/绝对值保守界带 4 倍余量 < INT_MAX;
//   - 解码前 memset 0(rate-0 块不解码写入);
//   - 容量按 plain f64 上界预分配(调用前保证,不用“压完发现更大再回退”)。
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {

// 设备端 max-|x| 归约结果;非有限值走独立标志位(fmax 忽略 NaN)。
struct MaxAbsResult {
  double max_abs = 0.0;
  bool nonfinite = false;
};

// 每实例独占归约输出缓冲的扫描器。不用共享 static 设备指针:并发
// 上下文会互相覆盖,多设备下缓冲挂在错误的设备上;由唯一所有者
// (ExecutionContext)持有,首个 hipSZ 编码前延迟创建。
class MaxAbsScanner {
 public:
  MaxAbsScanner();   // 当前设备上分配归约输出块(16B)
  ~MaxAbsScanner();  // 释放
  MaxAbsScanner(const MaxAbsScanner&) = delete;
  MaxAbsScanner& operator=(const MaxAbsScanner&) = delete;

  MaxAbsResult scan(const void* amps_double2, std::uint64_t num_amps,
                    hipStream_t stream);

 private:
  double* out_max_ = nullptr;        // 16B 设备块前 8 字节
  int* out_nonfinite_ = nullptr;     // 同块后 4 字节
};

// 量化安全守护:量化值与差分/绝对值保守界带 4 倍余量 < INT_MAX。
bool hipsz_quantization_safe(double max_abs, double error_bound);

// 常驻压缩/解压 scratch(替代库入口的每轮 hipMalloc/Memset/Free 抖动):
// 三组偏移/标志数组(gsize+1 元素),只增不减;每轮 memset 重建必要
// 初始化。由唯一所有者(ExecutionContext)持有,同一 stream 串行使用。
class HipSZCodecScratch {
 public:
  HipSZCodecScratch() = default;
  ~HipSZCodecScratch();  // 释放(安全点:无在途 kernel 引用)
  HipSZCodecScratch(const HipSZCodecScratch&) = delete;
  HipSZCodecScratch& operator=(const HipSZCodecScratch&) = delete;

  // 确保偏移数组容量 ≥ off_size(增长时同步流后重分配)。
  void ensure(std::size_t off_size, hipStream_t stream);
  std::size_t bytes() const noexcept { return off_capacity_ * 12; }

  unsigned int* cmp_offset = nullptr;
  unsigned int* loc_offset = nullptr;
  int* flag = nullptr;

 private:
  std::size_t off_capacity_ = 0;  // 每数组的元素数(非字节)
};

// 压缩:ws 槽(nbEle = 2·2^b 个 double)→ out_dev(容量须 ≥ 上界),
// 经调用方 scratch(常驻)。cmpSize 在内部同步 + 1–2 次阻塞 D2H 之后
// 有效(②同步语义;④改 pinned + 事件异步读回)。
void hipsz_compress(const void* ws_slot_double2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream, HipSZCodecScratch& scratch);

// 解压:输入设备编码缓冲 → ws 槽(调用方保证已 memset 0),经 scratch。
void hipsz_decompress(void* ws_slot_double2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream, HipSZCodecScratch& scratch);

}  // namespace compqsim::backend::hip
