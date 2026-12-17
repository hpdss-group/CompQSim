// ExecutionContext:设备执行上下文的 HIP-free 契约(实现在 src/backend/hip,
// HIP=OFF 时由 compqsim 内 stub 提供)。单槽位阶段的执行资源所有者:
// 设备置位、生产流、工作集缓冲、编码 IO 与可选批量工作槽(按 Codec 需求;
// Raw 恒等编解码零额外设备缓冲)、有界 pinned staging。持久块存储不在
// 本类型 —— MemoryManager 管理编码载荷的本地存储。
//
// 三段完成条件(资源生命周期契约,v1 在边界同步,不实现状态机):
//   输入完成 = 本组全部旧载荷上传完毕(旧 Host 输入缓冲可释放);
//   长度完成 = 本组全部新编码长度可读(Host 可按实际长度安排输出);
//   载荷完成 = 本组全部新载荷 persist 完毕(可提交新块,设备输出缓冲可复用)。
//
// 统一执行流程(编解码接口统一,具体设备操作不同;Raw = 恒等实现):
//   Host 编码载荷 → H2D → 设备解码到 WorkingSet → 门执行 → 设备编码
//   → 显式编码结果 → persist 到持久缓冲 → 校验 → 提交。
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <complex>
#include <memory>
#include <optional>
#include <stdexcept>

#include "backend/executor.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "backend/query_context.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"
#include "compression/alias_selection.hpp"
#include "compression/block_format.hpp"
#include "compression/compression_env.hpp"
#include "compression/error_control.hpp"
#include "compression/stage_fidelity.hpp"
#include "compression/numeric_bound.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// Interleaved native planning with a common device budget across ranks. The context still admits the
// selected plan against current physical memory and all caller quotas.
struct NativePlanLimits {
  std::uint64_t usable;  // after fixed scratch, before banks, aliases and packets
  std::size_t metadata_per_block;
  std::size_t reload_per_block = 0;

  unsigned group_cap() const {
    // Two workspaces plus one group of packets or an orbit snapshot.
    // Below the normal floor, context admission can still reduce batch width
    // or decline a second workspace.
    constexpr auto block_bytes = (std::uint64_t{1} << 16) * sizeof(std::complex<float>);
    const auto blocks = usable / (3 * block_bytes + metadata_per_block);
    unsigned cap = kDefaultGroupQubits;
    while (cap < 30 && (std::uint64_t{1} << (cap + 1 - 16)) <= blocks) ++cap;
    return cap;
  }
};
NativePlanLimits native_plan_limits(const Options& options, bool norm_audit);
std::uint64_t native_stage_traffic(const Stage& stage, const StateLayout& layout,
                                   std::uint64_t prior_mixing);

namespace pauli_orbit { struct Mask; }

// 显式编码结果:persist 系列的唯一输入。载荷来源(设备侧)保证存活至
// persist 的最后一次读取完成;同一执行槽位至多一个未消费的临时编码
// 结果(接口约束 —— persist 消费后来源方可复用)。
struct EncodedResult {
  compression::BlockMeta meta;     // 实际元数据(最终 codec 与 payload_len)
  std::uint64_t token = 0;         // 消费身份(上下文校验;防陈旧结果 persist)
  std::uint64_t ws_rank = 0;       // 载荷来源:工作集槽位(Raw/回退)
  bool from_encoded_io = false;    // 载荷来源:codec-owned output; Raw AoS borrows its slot.
};

struct CompressionStageConfig {
  std::size_t stage = 0;
  // 本 rank 实际持有块数与组几何:质量数组按此尺寸直接索引预分配。
  std::size_t held_blocks = 0;
  std::uint64_t blocks_per_group = 0;
  int rank_count = 1;
  bool exact = true;
  compression::WindowOffer offer;
  stage_fidelity::AffineOffer affine;
  double energy_lower_bound = 0.;
  std::uint64_t amplitudes = 0;
  compression::NumericBound numeric_bound;
  bool norm_audit = false;  // 启动时解析一次并透传(见 execute_distributed)
};

// Compression orchestration counters, readable without parsing log output.
// stock_*/structure_rejected count since the last take_trial_quality()
// (that call resets them); budget_windows is the stage-cumulative ledger
// commit count.
struct CompressionCounters {
  std::uint64_t budget_windows = 0;
  std::uint64_t structure_rejected = 0;
  std::uint64_t stock_prepared = 0;
  std::uint64_t stock_committed = 0;
  std::uint64_t stock_discarded = 0;
};

class ExecutionContext : public QueryContext {
 public:
  ~ExecutionContext() override = default;

  // 工作集振幅数 = 2^max(b + |inner|)(至少容纳一个块,供初始化/查询)。
  virtual std::uint64_t workspace_amplitudes() const = 0;

  // Optional two-bank stage scheduling; packet and quality paths stay shared.
  virtual bool stage_pipeline_enabled() const noexcept { return false; }
  virtual void select_group_workspace(unsigned bank) {
    if (bank != 0) throw std::invalid_argument("compqsim: group workspace is unavailable");
  }
  // A prepared successor may still be validating a resident reload.
  virtual bool successor_ready() const { return true; }
  // Input-only lookahead for the selected bank. Defer credit and routing
  // until the previous group has committed its quality.
  virtual void prefetch_screen() {}
  virtual void begin_overlap_gates() {}
  virtual void end_overlap_gates() {}
  virtual void wait_overlap_gates() {}

  // upload_block/upload_block_device/decode_block 见 QueryContext。
  // Reloads an independent prefix into its original workspace slots.
  virtual std::size_t reload_group_native_bucketed(std::uint64_t,
      const compression::CompressedBlock* const*, std::size_t) { return 0; }
  // Consumes a native prefix while the group holds its payload leases.
  virtual std::size_t reload_group_native(std::uint64_t,
      const compression::CompressedBlock* const*, std::size_t) { return 0; }
  // 按原序提交整段门到工作集(先完成整段参数校验再提交任何 kernel)。
  virtual void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                              std::uint32_t ws_qubits) = 0;
  // 设置当前有效工作集范围(振幅数;Stage 边界调用)。缩放/扫描只作用
  // 于有效范围;工作集缓冲仍按计划最大位宽一次分配(不重分)。
  virtual void set_valid_range(std::uint64_t amplitudes) = 0;
  // 有效范围内的一致标量乘(组间相对相位用;D4 条件模板使用)。
  virtual void scale_working_set(std::complex<double> factor) = 0;
  // 设备编码:认证阶段使用窗口额度并测量质量；其他内部调用精确导出
  // Raw。返回即完成结果(载荷由单结果 token 约束,持久化仍可异步推进)。
  virtual EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) = 0;
  // Prepare immutable post-gate slots for ordered encode/persist. An optional
  // host callback runs synchronously after batch submission, before its wait.
  virtual void prepare_group_encode_batch_for_ids(std::uint64_t, std::uint64_t,
      const BlockId*, void (*)(void*) = nullptr, void* = nullptr) {}
  // 持久化:把编码结果的载荷显式落到目标 Host 缓冲(经 pinned staging;
  // ①同步语义 —— 返回即字节就绪)。同一结果至多 persist 一次(重复或
  // 陈旧结果抛 std::invalid_argument)。
  virtual void persist(const EncodedResult& result, std::byte* dst,
                       std::uint64_t cap) = 0;
  // 持久化的设备落点(D2D,同消费约束;产出即驻留路径)。
  virtual void persist_to_device(const EncodedResult& result, void* device_dst,
                                 std::uint64_t cap) = 0;

  // ④:异步 persist(Host 落点)—— 提交设备→pinned staging 的 D2H,
  // 不等待;最终 pinned→dst 拷贝由 poll_persists 在事件完成后执行。
  // dst 须存活至 poll_persists 报告落定(操作持有租约保证)。同 EncodedResult
  // 单次消费约束。
  virtual void persist_async(const EncodedResult& result, std::byte* dst,
                             std::uint64_t cap) = 0;
  // 推进全部未完成的异步 persist(事件查询;完成即最终拷贝并释放
  // staging 槽)。返回 false = 全部落定;true = 仍有在途。
  virtual bool poll_persists() = 0;
  // read_workspace 见 QueryContext。
  // Read a bounded amplitude range for cross-card alias quality measurement.
  virtual void read_workspace_range(std::uint64_t first_amplitude, std::byte* out,
                                    std::uint64_t bytes) {
    if (first_amplitude != 0)
      throw std::logic_error("compqsim: range workspace read is unavailable");
    read_workspace(out, bytes);
  }
  // synchronize 见 QueryContext。

  // Reserve stage quality records and install the window offer together.
  virtual void begin_compression_stage(const CompressionStageConfig& stage) = 0;
  // Diagnostic gate-norm audit (COMPQSIM_NORM_AUDIT); default no-op/zero cost.
  virtual void audit_begin_gate_group() {}
  virtual void audit_end_gate_group() {}
  virtual void audit_take_gate_energies(double& before, double& after) {
    before = 0.0;
    after = 0.0;
  }
  virtual CompressionCounters compression_counters() const { return {}; }
  virtual std::optional<stage_fidelity::CertifiedStageLimits> certified_stage_limits() const {
    return std::nullopt;
  }
  // Single-rank visit geometry for the current optional orbit trial.
  // Unknown masks clear any trial-local partner state.
  virtual void configure_orbit_group_order(const pauli_orbit::Mask&, std::uint64_t,
                                           std::uint64_t, std::uint64_t) {}
  virtual void observe_orbit_alias_group(std::uint64_t, const BlockId*, std::size_t) {}
  // Returns the number of installed OrbitAlias replacements (Zero replacements
  // are not aliases).
  virtual std::size_t finalize_orbit_alias_group(
      std::uint64_t, std::vector<compression::CompressedBlock>&) {
    return 0;
  }
  // Cross-card aliases created in an earlier stage keep their owner packet in
  // this context until the aliases are consumed by the next stage.
  virtual void configure_cross_card_alias(bool) {}
  virtual void replace_remote_alias_owners(std::vector<compression::CompressedBlock>) {}
  virtual const compression::CompressedBlock* remote_alias_owner(BlockId) const {
    return nullptr;
  }
  // Re-certify the whole group against its saved incoming balance after
  // replacing selected slots with measured cross-card alias candidates.
  virtual std::size_t finalize_cross_card_alias_group(
      std::uint64_t, std::vector<compression::CompressedBlock>&,
      const std::vector<compression::AliasProposal>&) {
    return 0;
  }
  // apply_orbit_alias 见 QueryContext。
  virtual std::size_t orbit_alias_batch_width() const { return 1; }
  virtual void apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                                       std::size_t count) {
    for (std::size_t i=0;i<count;++i) apply_orbit_alias(first+i,aliases[i]);
  }
  // 组质量绑定(与 begin/end 成对):实际编码组在编码前 begin_group,
  // alias 决策后、发布前 end_group(校验写全并清绑定)。默认空实现供
  // 非采集路径;全零跳过组不创建活跃组,直接 write_zero_quality 按组号写。
  virtual void begin_group(std::uint64_t /*group*/) {}
  virtual void end_group() {}
  // A skipped canonical-Zero group still contributes one quality record per block.
  virtual void write_zero_quality(std::uint64_t group, std::size_t count) = 0;
  virtual std::vector<compression::BlockQuality> take_trial_quality() = 0;

  virtual const RunStats& stats() const = 0;
  virtual RunStats& stats() = 0;
};

// 链接期工厂(拒绝静态注册副作用):
//   COMPQSIM_BUILD_HIP=OFF —— stub 定义编入 compqsim(抛"backend not built");
//   COMPQSIM_BUILD_HIP=ON  —— 强符号定义唯一存在于 compqsim_hip,
//   漏链 compqsim_hip 即构建期 undefined reference。
// 创建时按计划最大工作集位宽分配并检查设备预算
// (来源 = min(device_memory_budget_mb, 当前空闲 − 保留余量),超限列明细)。
std::unique_ptr<ExecutionContext> create_execution_context(
    const Options& options, const ExecutionPlan& plan,
    const std::vector<compression::TemplateHintRecipe>& template_hints,
    const compression::RuntimeSwitches& runtime_switches,
    std::size_t rank_count = 1,
    const std::vector<pauli_orbit::Mask>* orbit_masks = nullptr);

// 查询用最小上下文工厂:工作集 = 单块(结果查询延迟创建,不借用已销毁
// Runtime 的资源)。链接期选择语义同上。
std::unique_ptr<QueryContext> create_query_context(const Options& options,
                                                        const StateLayout& layout);

// Deterministic context-memory estimate for explicit budgets. Used by startup
// validation and by the context allocator (single profile implementation).
struct ContextMemoryEstimate {
  std::uint64_t device_bytes = 0;
  std::uint64_t host_bytes = 0;
};

// 容量估算的显式快照(由调用方在确定时点采集,估算函数本身不查全局状态):
// 设备已绑定 → room = 已配置总预算 − 不可回收占用(无预算时为无限);
// 设备未绑定(自动设备预检)→ room = 已配置总预算本身(合法性上界,
// 占用未知,不得以设备 0 的占用冒充);Host room 同理(与设备无关,恒可测)。
struct ContextMemorySnapshot {
  std::uint64_t device_room_bytes = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t host_room_bytes = std::numeric_limits<std::uint64_t>::max();
  // 后端按本地组数判定第二工作区资格,不自行读取 MPI 状态。
  std::size_t rank_count = 1;
};
ContextMemoryEstimate estimate_context_memory(
    const Options& options, const ExecutionPlan& plan,
    const ContextMemorySnapshot& snapshot, bool norm_audit = false,
    const std::vector<pauli_orbit::Mask>* orbit_masks = nullptr);

// 可见设备数(HIP 构建来自 hipGetDeviceCount;stub 返回 0)。设备绑定
// 在进入执行/查询上下文前经 resolve_device_id 一次性解析。
int available_device_count();

// 设备稳定物理标识(节点内唯一性检查用):"pci:domain:bus:device"。
// HIP 构建 hipGetDeviceProperties 的 PCI 三元组;stub 抛错(无设备)。
// 无效设备号抛 std::invalid_argument。
std::string device_physical_id(int device_id);

}  // namespace compqsim
