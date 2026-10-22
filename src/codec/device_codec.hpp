// DeviceCodec:设备侧编解码的抽象缝(HIP 头只在本目录与 backend/hip、
// tests/hip 可见,见 scripts/check_deps.sh)。
//
// 隔离边界:执行上下文(backend/hip/execution_context.hip)只依赖本接口
// —— 守护扫描、量化安全判定、误差界解析、压缩/解压内核与 scratch 全部
// 在各 codec 子目录的实现内(当前唯一实现 = hipszp/)。接入新 codec =
// 新增 src/codec/<name>/ 实现 DeviceCodec + 工厂加一臂 + block_format
// 参数变体/容量公式 + 线格式注册表各一条。
//
// 线程模型:实例由执行上下文独有,全部操作在上下文的单一流上串行提交;
// 异步推进语义 = ④协议(begin_* 提交不等待,poll_* 查询不阻塞,同一
// begin 至多一个在途 poll 序列,完成前不得发起新 begin)。
//
// 容量契约:编码 IO 设备缓冲由上下文拥有并按
// codec::max_encoded_bytes(名称, b) 预分配;实现只消费传入指针,不
// 自行管理载荷缓冲。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>

#include "codec/block_format.hpp"

namespace compqsim {
namespace codec {

// 设备端 max-|x| 归约结果;非有限值走独立标志位(fmax 忽略 NaN)。
struct MaxAbsResult {
  double max_abs = 0.0;
  bool nonfinite = false;
};

class DeviceCodec {
 public:
  virtual ~DeviceCodec() = default;

  // 编码守护:启动工作集槽位(double2 振幅)的 max-|x| 扫描并异步读回。
  virtual void begin_guard(const void* ws_slot, std::uint64_t num_amps) = 0;
  // 推进守护:完成返回 true 并填 out;未完成返回 false(不阻塞)。
  virtual bool poll_guard(MaxAbsResult& out) = 0;

  // 量化安全判定(有限 max|x| + 误差界 → 量化值不溢出的保守检查)。
  virtual bool quantization_safe(double max_abs, double error_bound) const = 0;

  // 误差界解析:rel 模式按守护值把请求参数的 error_bound 解析为
  // rel × max|x| 并就地回填(abs 模式原样);解码凭解析后的参数自足。
  virtual void resolve_params(CodecParams& requested, double max_abs) const = 0;

  // 压缩(④异步):工作集槽位(nb_ele = 2·2^b 个交错 double)→ out_dev
  //(容量由调用方保证 ≥ 编码上界)。长度经 poll_compress 推进。
  virtual void begin_compress(const void* ws_slot, void* out_dev, std::size_t nb_ele,
                              double error_bound) = 0;
  // 推进压缩:长度就绪返回 true 并写入 *cmp_size;未就绪 false(不阻塞,
  // 不得写 *cmp_size)。
  virtual bool poll_compress(std::size_t* cmp_size, std::size_t nb_ele) = 0;

  // 解码:设备编码载荷 → 工作集槽位。实现自带"解码前清零"契约
  //(rate-0 块不解码写入,输出必须先全零)。
  virtual void decode(void* ws_slot, const void* encoded_dev, const BlockMeta& meta) = 0;

  // 设备侧常驻资源字节数(实现内的扫描器/scratch;账本登记口径)。
  virtual std::uint64_t device_scratch_bytes() const = 0;
};

// 链接期工厂(COMPQSIM_WITH_HIPSZP=ON 时实现编入 compqsim_hip):
//   "raw" → nullptr(Raw 是上下文内的恒等路径,无 codec 对象);
//   "hipszp" → hipszp 适配器;
//   其余 → 抛 std::invalid_argument(Options::validate 前置已拒)。
std::unique_ptr<DeviceCodec> create_device_codec(const std::string& codec,
                                                 hipStream_t stream);

}  // namespace codec
}  // namespace compqsim
