#include "runtime/group_operation.hpp"
#include "core/errors.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/packet_forecast.hpp"
#include "runtime/reload_group.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

GroupOperation::GroupOperation(const PreparedGateGroup& gates,
                               const BlockGroupIterator& it, std::uint64_t group,
                               const Options& options, ExecutionContext& context,
                               std::vector<const compression::CompressedBlock*> inputs,
                               bool prefer_device_output,
                               float input_reconstruction_gain, unsigned workspace_bank, const CompressedState* source)
    : gates_(&gates),
      it_(&it),
      group_(group),
      workspace_bank_(workspace_bank),
      input_reconstruction_gain_(input_reconstruction_gain),
      options_(&options),
      context_(&context),
      prefer_device_output_(prefer_device_output),
      block_bytes_(it.layout().block_bytes()) {
  const std::uint64_t blocks_per_group = it.blocks_per_group();
  if (inputs.size() != blocks_per_group) {
    throw_invalid("GroupOperation: inputs size " + std::to_string(inputs.size()) +
                  " != blocks per group " + std::to_string(blocks_per_group));
  }
  if (!(input_reconstruction_gain_ > 0.0f) || !std::isfinite(input_reconstruction_gain_)) {
    throw_invalid("GroupOperation: input reconstruction gain must be finite and positive");
  }
  // Price this rank's share, rounding up to a whole group. The existing
  // reusable pool is part of its packet budget, not external scratch.
  auto& pool = memory::MemoryManager::instance();
  const unsigned b = it.layout().block_qubits;
  if (prefer_device_output && blocks_per_group > 1 && b <= 16 &&
      options.codec == "native" && options.host_memory_budget_mb == 0 &&
      pool.device_allocator(options.device_id)) {
    const auto ranks = source ? source->shard_size() : 1;
    const auto groups = 1 + (it.group_count() - 1) / ranks;
    const schedule_cost::PacketModel model{options.fidelity_error_budget};
    const auto usage = pool.device_usage(options.device_id, options.device_memory_budget_mb);
    const auto held = pool.device_meters(options.device_id).device_retained_now_bytes;
    batch_allocations_ = model.allow_pages(usage, held, groups * blocks_per_group, b);
  }
  context_->select_group_workspace(workspace_bank_);
  ids_ = submit_group_reload(context, inputs, source);
  phase_ = Phase::kInputs;
}

void GroupOperation::submit_gates() {
  // All block decodes are ordered on the same stream. Apply the one whole-state
  // FP32 gain once to this group's valid range, including Raw/Zero inputs,
  // before any gate.
  if (input_reconstruction_gain_ != 1.0f) {
    context_->scale_working_set({double(input_reconstruction_gain_), 0.0});
  }
  context_->audit_begin_gate_group();
  gates_->submit(*it_, group_,
      [this](const PreparedGate* gates, std::size_t count, std::uint32_t qubits) {
        context_->apply_gates_ws(gates, count, qubits);
      });
}

void GroupOperation::start_gates() {
  if (phase_ != Phase::kInputs) return;
  context_->select_group_workspace(workspace_bank_);
  context_->begin_overlap_gates();
  submit_gates();
  context_->end_overlap_gates();
  phase_ = Phase::kGatesSubmitted;
}

bool GroupOperation::advance(SuccessorProvider successor_provider,
                             std::function<void()> before_output) {
  if (phase_ == Phase::kDone) {
    return true;
  }
  if (phase_ == Phase::kMoved) {
    return false;  // 无工作
  }
  start_gates();
  if (phase_ == Phase::kGatesSubmitted) {
    // 门审计与别名观测只在此转入相位执行一次;此后的重复轮询只推进
    // 异步写回,不得再等待/审计(后继组可能已在本_bank 之外开始门计算)。
    context_->select_group_workspace(workspace_bank_);
    context_->wait_overlap_gates();
    context_->audit_end_gate_group();
    context_->observe_orbit_alias_group(group_, ids_.data(), ids_.size());
    context_->begin_group(group_);
    group_open_ = true;
    // 编码流水线:逐槽编码、校验、分配(设备首选时先试设备,无路径降级
    // Host)、persist 提交,再进入下一槽位。编码返回即完成;未落定的是
    // 异步 persist,由下面的 poll 推进。循环无中途退出点,游标取局部变量;
    // encode 全部提交后进入 kPersisting,移动只需转移相位与现有资源。
    auto& manager = memory::MemoryManager::instance();
    const auto retire = [&] {
      if (before_output) {
        before_output();
        before_output = {};
      }
    };
    outputs_.reserve(ids_.size());
    std::uint64_t cursor = 0;
    // C5 两阶段:构建(批前安全点;重载须先于本批编码准备提交,否则与
    // prepared 编码重叠)→ 启动门(批内回调;仅切换 bank 提交门,不触编码器)。
    auto build_successor = [&] {
      if (successor_ || !successor_provider || context_->encode_batch_pending()) return;
      successor_ = successor_provider();  // 有界:未就绪返回 nullptr
      if (successor_) {
        // 构建已切到后继 bank(构造期选择+重载提交);批准备前恢复本组 bank。
        context_->select_group_workspace(workspace_bank_);
      }
    };
    auto launch_successor = [&] {
      if (!successor_ || successor_->gates_prelaunched()) return;
      retire();
      if (!context_->successor_ready()) return;  // bank 未被触碰(构建已恢复)
      successor_->start_gates();
      context_->select_group_workspace(workspace_bank_);
    };
    while (cursor < ids_.size()) {
      const auto remaining = ids_.size() - cursor;
      build_successor();
      if (successor_provider && !(successor_ && successor_->gates_prelaunched())) {
        const auto start_successor = [](void* opaque) {
          (*static_cast<decltype(launch_successor)*>(opaque))();
        };
        context_->prepare_group_encode_batch_for_ids(cursor, remaining, ids_.data() + cursor,
                                                     start_successor,
                                                     static_cast<void*>(&launch_successor));
        // A scalar batch may skip the callback: direct launch fallback
        // (仅启动已构建后继,不在此构建——构建只在批前安全点)。
        if (!(successor_ && successor_->gates_prelaunched())) launch_successor();
      } else {
        context_->prepare_group_encode_batch_for_ids(cursor, remaining, ids_.data() + cursor);
      }
      if (cursor == 0) retire();
      const std::uint32_t b = it_->layout().block_qubits;
      EncodedResult encoded = context_->encode_block(cursor, b);
      switch (payload_bound_violation(encoded.meta.payload_len, block_bytes_,
                                      encoded.meta.representation == compqsim::compression::Representation::kRaw)) {
        case PayloadBoundViolation::kCapacity:
          throw_invalid("encode: payload length " + std::to_string(encoded.meta.payload_len) +
                        " exceeds block capacity " + std::to_string(block_bytes_));
        case PayloadBoundViolation::kRawLength:
          throw_invalid("encode: raw payload length must equal block bytes");
        case PayloadBoundViolation::kNone:
          break;
      }
      auto& block = outputs_.emplace_back();
      block.id = ids_[static_cast<std::size_t>(cursor)];
      block.meta = encoded.meta;
      if (encoded.meta.payload_len == 0) {
        context_->persist(encoded, nullptr, 0);
      } else {
        if (prefer_device_output_) {
          block.payload = manager.try_allocate_device(encoded.meta.payload_len, options_->device_id,
                                                      options_->device_memory_budget_mb,
                                                      batch_allocations_ ? remaining : 1);
        }
        if (block.payload.null()) {
          block.payload = manager.allocate_payload(encoded.meta.payload_len);
          context_->persist_async(encoded,
                                  manager.host_write(block.payload, encoded.meta.payload_len),
                                  encoded.meta.payload_len);
        } else {
          context_->persist_to_device(
              encoded, manager.device_write(block.payload, encoded.meta.payload_len), encoded.meta.payload_len);
        }
      }
      ++cursor;
    }
    phase_ = Phase::kPersisting;
  }
  // 在途异步 persist 的完成推进(最终 Host 拷贝在此执行)。
  if (context_->poll_persists()) {
    return false;
  }
  // 全部输出落定:设备侧 persist/上传按流序,边界 fence 统一收口后输出
  // 可发布(载荷完成)。
  context_->synchronize();
  // Only the device-side input scan crosses this publication boundary.
  // Gate audit, alias checks and budget commits remain in group order.
  if (successor_ && successor_->gates_prelaunched()) {
    context_->select_group_workspace(successor_->workspace_bank_);
    context_->prefetch_screen();
    context_->select_group_workspace(workspace_bank_);
  }
  phase_ = Phase::kDone;
  return true;
}

void GroupOperation::end_group() {
  if (!group_open_) return;
  context_->end_group();
  group_open_ = false;
}

std::vector<compression::CompressedBlock> GroupOperation::take_outputs() {
  if (phase_ != Phase::kDone) {
    throw_invalid("GroupOperation: take_outputs before completion");
  }
  phase_ = Phase::kMoved;
  return std::move(outputs_);
}

GroupOperation::~GroupOperation() {
  if constexpr (kContractChecks) {
    if (phase_ != Phase::kDone && phase_ != Phase::kMoved) {
      // 在途操作不支持无接管者丢弃:操作是输入租约/输出预约/在途设备
      // 工作的持有者 —— 析构丢失它们 = 资源失管。异常路径必须走作业
      // 中止协议(在途请求随之终结),不得静默吞掉。
      std::fprintf(stderr,
                   "compqsim: GroupOperation destroyed while in flight "
                   "(a job-level failure path must follow)\n");
      std::fflush(stderr);
      std::abort();
    }
  }
  if (phase_ != Phase::kDone && phase_ != Phase::kMoved && context_ != nullptr) {
    // 异常栈展开:先排干在途异步 D2H,再取消绑定并销毁 outputs_ 释放
    // Host 租约,防止 PinnedStaging::deliver 写入已释放/复用内存。
    try {
      context_->synchronize();
    } catch (...) {
    }
  }
  if (group_open_ && context_ != nullptr) {
    // Failure unwind never commits ledger balance/window counts.
    context_->cancel_group();
    group_open_ = false;
  }
}

GroupOperation::GroupOperation(GroupOperation&& other) noexcept
    : gates_(other.gates_),
      it_(other.it_),
      group_(other.group_),
      workspace_bank_(other.workspace_bank_),
      input_reconstruction_gain_(other.input_reconstruction_gain_),
      options_(other.options_),
      context_(other.context_),
      prefer_device_output_(other.prefer_device_output_),
      batch_allocations_(other.batch_allocations_),
      group_open_(std::exchange(other.group_open_, false)),
      ids_(std::move(other.ids_)),
      outputs_(std::move(other.outputs_)),
      successor_(other.successor_),
      block_bytes_(other.block_bytes_),
      phase_(std::exchange(other.phase_, Phase::kMoved)) {}

}  // namespace compqsim
