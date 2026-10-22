// hipSZp(cuSZp v3.0.0 的 HIP 移植)设备编解码适配 —— DeviceCodec 的
// 唯一实现。本目录是 hipSZp 接入的唯一隔离点:hipSZp 公共内核头只在
// 此处与 tests/hip 出现(deps guard 守卫)。
//
// 数值与缓冲契约(与 vendored 安装 third-party/hipSZp 的内核头一致):
//   - 只用 1D plain f64 内核对(32 线程/1024 chunk,几何与库入口逐参
//     一致;确定性由同一 kernel + 同一几何保证);
//   - 编码前守护:量化值保守界带 4 倍余量 < INT_MAX(abs 与解析后的
//     rel 同式);
//   - 解码前 memset 0(rate-0 块不解码写入,由 decode 自带);
//   - 容量按 plain f64 上界预分配(调用前保证,不用"压完发现更大再
//     回退");
//   - rel 模式 = 逐块相对误差控制:实际绝对界 = rel × 块内 max|x|,
//     由守护扫描值解析,随块元数据持久(解码自足)。
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "codec/device_codec.hpp"

namespace compqsim {
namespace codec {
namespace hipszp {

// 每实例独占归约输出缓冲的扫描器。不用共享 static 设备指针:并发
// 上下文会互相覆盖,多设备下缓冲挂在错误的设备上;由 DeviceCodec 实现
// 持有,构造时创建。
class MaxAbsScanner {
 public:
  MaxAbsScanner();   // 当前设备上分配归约输出块(16B)+ pinned 读回目标 + 事件
  ~MaxAbsScanner();  // 释放(等待事件)
  MaxAbsScanner(const MaxAbsScanner&) = delete;
  MaxAbsScanner& operator=(const MaxAbsScanner&) = delete;

  // ④:启动扫描并异步读回 pinned 目标(不等待);完成判定经 poll_scan。
  void scan_async(const void* amps_double2, std::uint64_t num_amps,
                  hipStream_t stream);
  // 完成推进:事件完成 → 取回 pinned 结果并返回 true;未完成返回 false
  //(不阻塞)。结果仅在返回 true 后有效(下次 scan_async 前读取)。
  bool poll_scan(MaxAbsResult& out);
  // 设备侧字节数(12B 结果块 + 两段归约中间产物;pinned 读回为 Host 侧)。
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

// 常驻压缩/解压 scratch(替代库入口的每轮 hipMalloc/Memset/Free 抖动):
// 三组偏移/标志数组(gsize+1 元素),只增不减;每轮 memset 重建必要
// 初始化。同一 stream 串行使用。
class CodecScratch {
 public:
  CodecScratch() = default;
  ~CodecScratch();  // 释放(安全点:无在途 kernel 引用)
  CodecScratch(const CodecScratch&) = delete;
  CodecScratch& operator=(const CodecScratch&) = delete;

  // 确保偏移数组容量 ≥ off_size(增长时同步流后重分配)。
  void ensure(std::size_t off_size, hipStream_t stream);
  // 每轮必要初始化:一次 memset 覆盖三数组有效段(rate-0 依赖零初值)。
  void clear_async(hipStream_t stream);
  // ④:长度异步读回目标与完成事件(同一 stream 串行复用 —— 上一次
  // poll 返回 true 前不得发起新压缩)。
  void ensure_len_readback();
  unsigned int* pinned_len = nullptr;
  hipEvent_t len_done = nullptr;
  std::size_t bytes() const noexcept { return backing_bytes_; }

  unsigned int* cmp_offset = nullptr;
  unsigned int* loc_offset = nullptr;
  int* flag = nullptr;

 private:
  std::size_t off_capacity_ = 0;      // 每数组的元素数(非字节)
  unsigned char* backing_ = nullptr;  // 三数组的单一背衬分配(按 256B 对齐
                                      // 分段;上三指针是其视图,memset 一次
                                      // 覆盖全背衬)
  std::size_t backing_bytes_ = 0;     // 实际分配字节数(账本与清零口径)
};

// 量化安全守护:量化值保守界带 4 倍余量 < INT_MAX。
bool quantization_safe(double max_abs, double error_bound);

// DeviceCodec 实现:一个执行上下文一个实例,绑定上下文的单一流。
class HipszpCodec final : public DeviceCodec {
 public:
  explicit HipszpCodec(hipStream_t stream) : stream_(stream) {}
  ~HipszpCodec() override = default;
  HipszpCodec(const HipszpCodec&) = delete;
  HipszpCodec& operator=(const HipszpCodec&) = delete;

  void begin_guard(const void* ws_slot, std::uint64_t num_amps) override;
  bool poll_guard(MaxAbsResult& out) override;
  bool quantization_safe(double max_abs, double error_bound) const override;
  void resolve_params(CodecParams& requested, double max_abs) const override;
  void begin_compress(const void* ws_slot, void* out_dev, std::size_t nb_ele,
                      double error_bound) override;
  bool poll_compress(std::size_t* cmp_size, std::size_t nb_ele) override;
  void decode(void* ws_slot, const void* encoded_dev, const BlockMeta& meta) override;
  std::uint64_t device_scratch_bytes() const override;

 private:
  hipStream_t stream_;
  MaxAbsScanner scanner_;
  CodecScratch scratch_;
};

}  // namespace hipszp
}  // namespace codec
}  // namespace compqsim
