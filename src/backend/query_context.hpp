// 查询侧窄接口:结果层只依赖单块上传/解码/读回/同步与 Alias 旋转,
// 不依赖编码、门执行或组质量等执行面。ExecutionContext 实现之;
// 结果(SimulationResult)持有本接口的自有指针(延迟创建,寿命越过 simulate)。
// 独立成头:消费方不必拉入整个执行契约的 17 个头。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "compression/block_format.hpp"

namespace compqsim {

struct Options;
struct StateLayout;

struct QueryContext {
  virtual ~QueryContext() = default;
  virtual void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                            const std::byte* payload, std::uint64_t len) = 0;
  virtual void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                                   const void* device_payload, std::uint64_t len) = 0;
  virtual void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) = 0;
  virtual void apply_orbit_alias(std::uint64_t, const compression::OrbitAliasParams&) {
    throw std::logic_error("compqsim: orbit aliases require the HIP backend");
  }
  virtual void read_workspace(std::byte* out, std::uint64_t bytes) = 0;
  // Read a bounded amplitude range for queries and cross-card alias measurements.
  virtual void read_workspace_range(std::uint64_t first_amplitude, std::byte* out,
                                    std::uint64_t bytes) {
    if (first_amplitude != 0)
      throw std::logic_error("compqsim: range workspace read is unavailable");
    read_workspace(out, bytes);
  }
  virtual void synchronize() = 0;
};

// 查询用最小上下文工厂:工作集 = 单块(结果查询延迟创建,不借用已销毁
// Runtime 的资源)。链接期选择语义同 create_execution_context。
std::unique_ptr<QueryContext> create_query_context(const Options& options,
                                                   const StateLayout& layout);

}  // namespace compqsim
