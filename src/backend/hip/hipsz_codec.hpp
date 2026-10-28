// hipSZ 设备编解码适配(HIP 类型只存在于 src/backend/hip;仅
// COMPQSIM_WITH_HIPSZ=ON 编入)。适配器由 tests/hip/hipsz_contract_tests.cpp
// 直接测试;数值与缓冲契约:
//   - 只用专用 f32 接口(float errorBound);
//   - 编码前守护:量化值与差分/绝对值保守界带 4 倍余量 < INT_MAX;
//   - 解码前 memset 0(rate-0 块不解码写入);
//   - 容量按 plain f32 上界预分配(调用前保证,不用“压完发现更大再回退”)。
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
  MaxAbsScanner();   // 当前设备上分配归约输出块(16B)+ pinned 读回目标 + 事件
  ~MaxAbsScanner();  // 释放(等待事件)
  MaxAbsScanner(const MaxAbsScanner&) = delete;
  MaxAbsScanner& operator=(const MaxAbsScanner&) = delete;

  // ④:启动扫描并异步读回 pinned 目标(不等待);完成判定经 poll_scan。
  void scan_async(const void* amps_float2, std::uint64_t num_amps,
                  hipStream_t stream);
  // 完成推进:事件完成 → 取回 pinned 结果并返回 true;未完成返回 false
  //(不阻塞)。结果仅在返回 true 后有效(下次 scan_async 前读取)。
  bool poll_scan(MaxAbsResult& out);
  // 兼容的同步封装(查询上下文等安全点路径)。
  MaxAbsResult scan(const void* amps_float2, std::uint64_t num_amps,
                    hipStream_t stream);
  // 设备侧字节数(12B 结果块 + 两段归约中间产物;pinned 读回为 Host 侧):
  // 供执行上下文台账登记。
  std::uint64_t device_bytes() const noexcept;

 private:
  double* out_max_ = nullptr;        // 12B 设备块前 8 字节
  int* out_nonfinite_ = nullptr;     // 同块后 4 字节
  // 两段归约的中间产物(单一分配):partial_max_[kMaxabsPartialBlocks] 前
  // 段、partial_nonfinite_ 紧随其后。多 CTA 部分归约 + 单 CTA 终归约,
  // 结果与单 CTA 逐位一致(fmax 结合序无关、非有限标志为 OR)。
  double* partial_max_ = nullptr;
  int* partial_nonfinite_ = nullptr;
  // pinned 读回目标(double + int 两段;MaxAbsResult 的 bool 标志在
  // poll 时转换)。
  struct GuardReadback {
    double max_abs;
    int nonfinite;
  };
  GuardReadback* pinned_ = nullptr;
  hipEvent_t done_ = nullptr;        // 读回完成事件
  bool in_flight_ = false;
};

// 请求界向下舍入到 FP32;超出有限 normal 范围或倒数/重建步长不支持时返回 false。
// effective 只在成功时写入;调用方将 double(effective) 持久化为实际误差界。
bool hipsz_effective_bound(double requested, float& effective) noexcept;

// 按实际 FP32 倒数/乘法计算量化安全界,差分/绝对值带 4 倍余量 < INT_MAX。
// 此守护只保证整数转换范围,不代替严格 ABS 往返验收。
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
  // 每轮必要初始化:一次 memset 覆盖三数组有效段(rate-0 依赖零初值)。
  void clear_async(hipStream_t stream);
  // ④:长度异步读回目标与完成事件(唯一所有者持有;同一 stream 串行
  // 复用 —— 上一次 poll 返回 true 前不得发起新压缩)。读回目标是尾部
  // 偏移元素(unsigned int,4B);poll 按库同式由它推得最终长度。
  void ensure_len_readback();
  unsigned int* pinned_len = nullptr;
  hipEvent_t len_done = nullptr;
  std::size_t bytes() const noexcept { return backing_bytes_; }

  unsigned int* cmp_offset = nullptr;
  unsigned int* loc_offset = nullptr;
  int* flag = nullptr;

 private:
  std::size_t off_capacity_ = 0;   // 每数组的元素数(非字节)
  unsigned char* backing_ = nullptr;  // 三数组的单一背衬分配(按 256B 对齐分
                                      // 段;上三指针是其视图,memset 一次覆盖
                                      // 全背衬)
  std::size_t backing_bytes_ = 0;  // 实际分配字节数(账本与清零口径)
};

// 压缩(④异步):ws 槽(nbEle = 2·2^b 个 float)→ out_dev(容量须 ≥ 上
// 界),经调用方 scratch(常驻)。内核与 memset 异步提交;cmpSize 异步读
// 回 pinned_scratch 目标 + 记录 done 事件 —— poll_compress 完成前长度
// 未知(推进状态机的"长度就绪"点)。
void hipsz_compress_async(const void* ws_slot_float2, unsigned char* out_dev,
                          std::size_t nb_ele, double error_bound,
                          hipStream_t stream, HipSZCodecScratch& scratch);
// 完成推进:len_done 事件完成 → 按库同式从 scratch 偏移数组推得长度,
// 写入 *cmp_size 并返回 true;未完成返回 false(不阻塞)。
bool poll_compress(std::size_t* cmp_size, hipStream_t stream,
                   HipSZCodecScratch& scratch, std::size_t nb_ele);

// 同步封装(查询上下文等安全点路径;内部即 异步 + 事件等待)。
void hipsz_compress(const void* ws_slot_float2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream, HipSZCodecScratch& scratch);

// 解压:输入设备编码缓冲 → ws 槽(调用方保证已 memset 0),经 scratch。
void hipsz_decompress(void* ws_slot_float2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream, HipSZCodecScratch& scratch);

}  // namespace compqsim::backend::hip
