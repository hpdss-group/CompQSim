#include "runtime/group_stream.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "codec/block_format.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

GroupStream::GroupStream(const Stage& stage, const StagePreparation& prep,
                         const BlockGroupIterator& it, const Options& options,
                         ExecutionContext& context, std::uint64_t storage_set,
                         int max_active, GroupStreamSink& sink)
    : stage_(&stage),
      prep_(&prep),
      it_(it),
      options_(options),
      context_(&context),
      storage_set_(storage_set),
      max_active_(max_active),
      sink_(&sink) {
  const std::uint32_t b = it_.layout().block_qubits;
  block_bytes_ = it_.layout().block_bytes();
  capacity_bound_ = std::max(codec::max_encoded_bytes(options_.codec, b), block_bytes_);
  tracker_.reset(it_.blocks_per_group());
  if (max_active_ < 1 || max_active_ > 2) {
    throw_invalid("GroupStream: max_active must be 1 or 2");
  }
  if (context_->lane_count() > 8) {
    throw_invalid("GroupStream: lane_count exceeds bookkeeping bound");
  }
}

GroupStream::~GroupStream() {
  if constexpr (kContractChecks) {
    if (!active_.empty()) {
      std::fprintf(stderr,
                   "compqsim: GroupStream destroyed with %zu active group(s)\n",
                   active_.size());
      std::abort();
    }
  }
}

bool GroupStream::can_admit() const {
  if (static_cast<int>(active_.size()) >= max_active_) {
    return false;
  }
  // P3 语义:最老组门已提交(其全部输入已完成、范围将逐块释放)即可
  // 准入后继;max_active=1 时 active 为空才可准入 = 组末完成。
  return active_.empty() || active_.front().op->gates_submitted();
}

bool GroupStream::budget_admits(std::uint64_t increment) const {
  auto& manager = memory::MemoryManager::instance();
  const std::uint64_t pending = manager.pending_reservation_bytes(storage_set_);
  // 设备优先:统一口径占用(外部执行资源 + 在用[含退休持有] + 待回收
  // [退休已释放部分] + 空闲保留)+ 预约 + 增量 ≤ 预算。
  if (manager.has_device_allocator(options_.device_id)) {
    const std::uint64_t budget =
        manager.device_budget_bytes(options_.device_id, options_.device_memory_budget_mb);
    const std::uint64_t occupied =
        manager.device_occupied_bytes(options_.device_id);
    if (occupied + pending + increment <= budget) {
      return true;
    }
  }
  // 设备放不下:已预约 Host 完成额度保障(预算 0 = 不限)。
  if (options_.host_memory_budget_mb == 0) {
    return true;
  }
  const memory::Accounting host = manager.global_accounting(MemoryTier::kHost);
  const std::uint64_t used = host.reserved_in_use + host.reserved_idle_retained +
                             manager.external_host_bytes() + pending;
  const std::uint64_t budget = options_.host_memory_budget_mb << 20;
  return used + increment <= budget;
}

bool GroupStream::try_admit(std::uint64_t group,
                            std::vector<const codec::CompressedBlock*> inputs,
                            std::vector<bool> device_outputs) {
  if (!can_admit()) {
    return false;
  }
  // 预约增量 = 全部槽位 × 保守容量(零证书输出在产出时逐槽冲销)。
  const std::uint64_t increment = it_.blocks_per_group() * capacity_bound_;
  if (!budget_admits(increment)) {
    return false;  // 先判后预约:绝不先申请再判超
  }
  auto op = std::make_unique<GroupOperation>(
      *stage_, *prep_, it_, group, ++generation_, options_, *context_, tracker_,
      storage_set_, std::move(inputs), std::move(device_outputs));
  memory::MemoryManager::instance().reserve_pending(storage_set_, increment);
  Active entry{group, std::move(op)};
  active_.push_back(std::move(entry));
  return true;
}

void GroupStream::clear_lane_of(const GroupOperation* op, std::size_t slot) {
  for (auto& use : lane_use_) {
    if (use.op == op && use.slot == slot) {
      use.op = nullptr;
      return;
    }
  }
}

void GroupStream::note_lane_peak() {
  std::uint32_t busy = 0;
  for (const auto& use : lane_use_) {
    if (use.op != nullptr) {
      ++busy;
    }
  }
  context_->stats().peak_lanes_busy = std::max(context_->stats().peak_lanes_busy, busy);
}

bool GroupStream::advance() {
  bool progress = false;
  RunStats& stats = context_->stats();

  // ① 处理已完成 persist:发布结果并回收资源。
  context_->poll_persists();
  for (std::size_t gi = 0; gi < active_.size();) {
    GroupOperation& g = *active_[gi].op;
    for (std::size_t r = 0; r < g.slot_count(); ++r) {
      const auto ph = g.slot_phase(r);
      if (ph == GroupOperation::SlotPhase::kPersistSubmitted) {
        if (!g.persist_ready(r)) {
          continue;
        }
        // 通道持有至 PayloadReady:完成即释放。预约冲销随取走(保守
        // 容量/槽;实际分配在提交时按实际长度入账)。
        clear_lane_of(&g, r);
        sink_->on_output(g.take_output(r), g.input_lease(r));
        memory::MemoryManager::instance().release_pending(storage_set_,
                                                          capacity_bound_);
        --persist_tasks_;
        progress = true;
      } else if (ph == GroupOperation::SlotPhase::kZeroDone) {
        clear_lane_of(&g, r);
        sink_->on_output(g.take_output(r), g.input_lease(r));
        memory::MemoryManager::instance().release_pending(storage_set_,
                                                          capacity_bound_);
        progress = true;
      }
    }
    if (g.complete()) {
      if constexpr (kContractChecks) {
        for (const auto& use : lane_use_) {
          if (use.op == &g) {
            throw_invalid("GroupStream: lane still held by completed group");
          }
        }
      }
      sink_->on_group_complete(active_[gi].group);
      active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(gi));
      if constexpr (kProfiling) {
        stats.groups++;
      }
      progress = true;
      continue;  // gi 保持(后续元素前移)
    }
    ++gi;
  }

  // ② 推进编码通道。
  const bool persist_room = persist_tasks_ < kMaxPersistTasks;
  for (int lane = 0; lane < context_->lane_count(); ++lane) {
    LaneUse& use = lane_use_[lane];
    if (use.op == nullptr) {
      continue;
    }
    const auto lane_phase = use.op->slot_phase(use.slot);
    if (lane_phase == GroupOperation::SlotPhase::kPersistSubmitted) {
      continue;  // persist 在途:通道持有至 PayloadReady(① 完成时释放)
    }
    if (lane_phase != GroupOperation::SlotPhase::kGuardPending &&
        lane_phase != GroupOperation::SlotPhase::kCompressPending &&
        lane_phase != GroupOperation::SlotPhase::kWaitPersistTask) {
      continue;  // 防御:非可推进相位不 poll
    }
    const auto outcome = use.op->poll_encode(use.slot, lane, persist_room);
    switch (outcome) {
      case GroupOperation::PollOutcome::kBusy:
        break;  // 守护/压缩在途;通道保持占用
      case GroupOperation::PollOutcome::kZeroDone:
        // 零证书输出由下一轮 ① 取走;通道即刻可复用。
        use.op = nullptr;
        progress = true;
        break;
      case GroupOperation::PollOutcome::kPersistSubmitted:
        ++persist_tasks_;
        progress = true;
        break;  // 通道保持占用至 PayloadReady(① 释放)
      case GroupOperation::PollOutcome::kTaskWaitOwned:
        progress = true;
        break;  // PersistTask 满;压缩成功保留通道(io 所有权)
      case GroupOperation::PollOutcome::kTaskWaitRaw:
        use.op = nullptr;  // Raw 回退:通道释放,persist 稍后借通道
        progress = true;
        break;
    }
  }
  note_lane_peak();

  // ③ 按序推进后继输入(最年轻组;其余组输入在准入期已完成)。
  if (!active_.empty()) {
    if (active_.back().op->submit_next_inputs()) {
      progress = true;
    }
  }

  // ④ 输入完整 → 提交该组门。
  for (auto& entry : active_) {
    if (!entry.op->gates_submitted() && entry.op->inputs_complete()) {
      entry.op->submit_gates_once();
      progress = true;
    }
  }

  // ⑤ 有空闲通道 → 提交下一块(前驱组优先,槽位序);随后为
  //    kWaitPersistTask 的 raw 槽借通道提交 persist。
  for (int lane = 0; lane < context_->lane_count(); ++lane) {
    if (lane_use_[lane].op != nullptr) {
      continue;
    }
    bool submitted = false;
    for (auto& entry : active_) {
      const std::size_t r = entry.op->next_encode_slot();
      if (r != GroupOperation::kNoSlot) {
        entry.op->start_encode(r, lane);
        lane_use_[lane] = LaneUse{entry.op.get(), r};
        submitted = true;
        progress = true;
        break;
      }
    }
    if (submitted) {
      continue;
    }
    if (persist_tasks_ < kMaxPersistTasks) {
      for (auto& entry : active_) {
        bool done = false;
        for (std::size_t r = 0; r < entry.op->slot_count() && !done; ++r) {
          if (entry.op->slot_phase(r) ==
                  GroupOperation::SlotPhase::kWaitPersistTask &&
              !entry.op->slot_persist_owns_lane(r)) {
            entry.op->try_submit_raw_persist(r, lane);
            lane_use_[lane] = LaneUse{entry.op.get(), r};
            ++persist_tasks_;
            done = true;
            progress = true;
          }
        }
        if (done) {
          break;
        }
      }
    }
  }

  return progress;
}

std::string GroupStream::debug_state() const {
  std::string out;
  for (const auto& entry : active_) {
    out += "g" + std::to_string(entry.group) + ":";
    for (std::size_t r = 0; r < entry.op->slot_count(); ++r) {
      out += std::to_string(static_cast<int>(entry.op->slot_phase(r)));
    }
    out += " ";
  }
  return out;
}

void GroupStream::finish() {
  if (!active_.empty()) {
    throw_invalid("GroupStream::finish with active groups");
  }
  tracker_.destroy_all(*context_);
}

}  // namespace compqsim
