#include "runtime/group_operation.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "codec/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/runtime.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

constexpr std::size_t kNoSlot = static_cast<std::size_t>(-1);

}  // namespace

// ---- RangeTracker ----

void RangeTracker::reset(std::uint64_t slots) {
  slots_.assign(static_cast<std::size_t>(slots), SlotRange{});
  occupant_ = ~0ull;
}

bool RangeTracker::slot_ticket(std::uint64_t r, std::uint64_t pred_gen,
                               Ticket& out) const {
  if (r >= slots_.size()) {
    throw_invalid("RangeTracker: slot " + std::to_string(r) + " out of range");
  }
  const SlotRange& s = slots_[static_cast<std::size_t>(r)];
  // 记录代身份必须与直接前任一致:陈旧的已记录事件(更早代残留)对
  // 逐块门一律不可用(原型缺陷 2 的安全协议)。
  if (!s.ticket.valid() || s.recorded_by != pred_gen) {
    return false;
  }
  out = s.ticket;
  return true;
}

void RangeTracker::record(ExecutionContext& ctx, std::uint64_t r, Ticket t,
                          std::uint64_t generation) {
  if (r >= slots_.size()) {
    throw_invalid("RangeTracker: slot " + std::to_string(r) + " out of range");
  }
  SlotRange& s = slots_[static_cast<std::size_t>(r)];
  if (s.ticket.valid() && s.recorded_by != generation) {
    // 上一代票据:唯一等待方 = 本代(ws_wait 已入队),销毁安全;事件
    // 未完成时由票据池延迟回池(双条件)。
    ctx.ticket_destroy(s.ticket);
  }
  s.ticket = t;
  s.recorded_by = generation;
}

void RangeTracker::destroy_all(ExecutionContext& ctx) {
  for (auto& s : slots_) {
    if (s.ticket.valid()) {
      ctx.ticket_destroy(s.ticket);
      s.ticket = Ticket{};
    }
    s.recorded_by = ~0ull;
  }
}

// ---- GroupOperation ----

GroupOperation::GroupOperation(const Stage& stage, const StagePreparation& prep,
                               const BlockGroupIterator& it, std::uint64_t group,
                               std::uint64_t generation, const Options& options,
                               ExecutionContext& context, RangeTracker& tracker,
                               std::uint64_t storage_set,
                               std::vector<const codec::CompressedBlock*> inputs,
                               std::vector<bool> device_outputs)
    : stage_(&stage),
      prep_(&prep),
      it_(&it),
      group_(group),
      generation_(generation),
      options_(&options),
      context_(&context),
      tracker_(&tracker),
      storage_set_(storage_set),
      device_outputs_(std::move(device_outputs)) {
  const std::uint32_t b = it.layout().block_qubits;
  block_bytes_ = it.layout().block_bytes();
  capacity_bound_ =
      std::max(codec::max_encoded_bytes(options.codec, b), block_bytes_);
  requested_ = codec::make_requested_params(options.codec, options.abs_error_bound,
                                            options.rel_error_bound);
  const std::uint64_t blocks_per_group = it.blocks_per_group();
  if (inputs.size() != blocks_per_group) {
    throw_invalid("GroupOperation: inputs size " + std::to_string(inputs.size()) +
                  " != blocks per group " + std::to_string(blocks_per_group));
  }
  // 直接前任 = 最近实际占用者(全零组不推进占用者)。首组无前任。
  pred_gen_ = tracker.occupant();
  ids_.resize(inputs.size());
  slots_.resize(inputs.size());
  auto& manager = memory::MemoryManager::instance();
  for (std::size_t r = 0; r < inputs.size(); ++r) {
    const codec::CompressedBlock& block = *inputs[r];
    ids_[r] = block.id;
    slots_[r].in.meta = block.meta;
    if (block.meta.is_zero) {
      continue;  // Zero 输入:无来源载荷读取
    }
    // 指针稳定:块表/退休条目保活租约;快照仅在输入提交时使用。
    if (block.payload.tier == MemoryTier::kDevice) {
      slots_[r].in.device_tier = true;
      slots_[r].in.device_src = manager.device_read(block.payload);
    } else {
      slots_[r].in.host_src = memory::block_payload_read(block);
    }
  }
}

bool GroupOperation::complete() const noexcept {
  for (const SlotRun& s : slots_) {
    if (s.phase != SlotPhase::kDone) {
      return false;
    }
  }
  return true;
}

bool GroupOperation::submit_next_inputs() {
  bool progress = false;
  const std::uint32_t block_qubits = it_->layout().block_qubits;
  while (write_cursor_ < ids_.size()) {
    const std::size_t r = static_cast<std::size_t>(write_cursor_);
    SlotRun& s = slots_[r];
    const InputBind& in = s.in;
    // 范围等待:直接前任(最近实际占用者)该槽的范围票据,记录代必须
    // 匹配;未就绪即停(槽位序保留,不跳过)。首组无前任。
    if (pred_gen_ != ~0ull && !s.range_waited) {
      Ticket range;
      if (!tracker_->slot_ticket(r, pred_gen_, range)) {
        break;
      }
      context_->ws_wait_ticket(range);
      s.range_waited = true;
    }
    if (pred_gen_ != ~0ull && !s.range_waited) {
      break;  // 防御(上一分支已 break;保持显式)
    }
    // 首次实际写之前推进占用者(零 memset 也是写;仅实际占用者推进)。
    if (!occupant_noted_) {
      tracker_->note_occupant(generation_);
      occupant_noted_ = true;
    }
    if (in.meta.is_zero) {
      context_->zero_workspace_slot(static_cast<std::uint64_t>(r), block_qubits);
      if constexpr (kProfiling) {
        context_->stats().zero_input_memsets++;
        context_->stats().blocks_materialized++;
      }
      s.phase = SlotPhase::kWriteSubmitted;
      ++write_cursor_;
      progress = true;
      continue;
    }
    if (in.device_tier) {
      context_->upload_block_device(static_cast<std::uint64_t>(r), in.meta,
                                    in.device_src, in.meta.payload_len);
      // 设备源 D2D 读取完成票据:ws 流在提交后记录(设备序保证读取
      // 先于票据;完成 = 设备槽可回池 —— 退休完成条件)。
      Ticket lease = context_->ticket_create();
      context_->ticket_record_on_ws(lease);
      s.input_lease = lease;
    } else {
      if (!context_->try_upload_block(static_cast<std::uint64_t>(r), in.meta,
                                      in.host_src, in.meta.payload_len)) {
        break;  // 上传槽 Pending:源未消费,同一源可原样重试
      }
      // Host 源读取义务完成(已拷入 pinned);租约由块表/退休管理。
    }
    context_->decode_block(static_cast<std::uint64_t>(r), in.meta);
    if constexpr (kProfiling) {
      context_->stats().blocks_decoded++;
      context_->stats().blocks_materialized++;
    }
    s.phase = SlotPhase::kWriteSubmitted;
    ++write_cursor_;
    progress = true;
  }
  return progress;
}

void GroupOperation::submit_gates_once() {
  if (gates_submitted_) {
    throw_invalid("GroupOperation: gates already submitted");
  }
  if (!inputs_complete()) {
    throw_invalid("GroupOperation: submit_gates before all inputs submitted");
  }
  submit_gate_template(*stage_, *prep_, *it_, group_, *context_);
  gates_done_ = context_->ticket_create();
  context_->ticket_record_on_ws(gates_done_);
  gates_submitted_ = true;
  for (SlotRun& s : slots_) {
    if (s.phase == SlotPhase::kWriteSubmitted) {
      s.phase = SlotPhase::kWaitLane;
    }
  }
}

std::size_t GroupOperation::next_encode_slot() const {
  for (std::size_t r = 0; r < slots_.size(); ++r) {
    if (slots_[r].phase == SlotPhase::kWaitLane) {
      return r;
    }
  }
  return kNoSlot;
}

void GroupOperation::start_encode(std::size_t r, int lane) {
  SlotRun& s = slots_[r];
  if (!gates_submitted_ || s.phase != SlotPhase::kWaitLane) {
    throw_invalid("GroupOperation: start_encode on slot not waiting for a lane");
  }
  // 编码读取工作集:通道先等待本组 gates_done(全部输入+门之后)。
  context_->lane_wait_ticket(lane, gates_done_);
  context_->lane_begin_encode(lane, static_cast<std::uint64_t>(r),
                              it_->layout().block_qubits, requested_);
  s.phase = SlotPhase::kGuardPending;
}

GroupOperation::PollOutcome GroupOperation::poll_encode(std::size_t r, int lane,
                                                        bool persist_room) {
  SlotRun& s = slots_[r];
  if (s.phase == SlotPhase::kWaitPersistTask) {
    // 压缩成功者保留通道(io 所有权):余量出现即在本通道提交;raw 回退
    // 者的通道已释放(persist 读工作集,借任意已等待 gates_done 的通道)。
    if (!s.encoded.from_encoded_io) {
      return PollOutcome::kTaskWaitRaw;
    }
    if (!persist_room) {
      return PollOutcome::kTaskWaitOwned;
    }
    allocate_and_submit_persist(r, s.encoded.lane);
    return PollOutcome::kPersistSubmitted;
  }
  if (s.phase != SlotPhase::kGuardPending && s.phase != SlotPhase::kCompressPending) {
    throw_invalid("GroupOperation: poll_encode on slot without a lane task");
  }
  EncodedResult out;
  if (!context_->lane_poll_encode(lane, out)) {
    return PollOutcome::kBusy;
  }
  // 本轮约定误差界(rel 模式为逐块解析后的实际绝对界;abs 即请求值;
  // Raw 回退贡献 0)。与统计开关无关(D3 数值契约)。
  if (const auto* p = std::get_if<codec::HipSZpParams>(&out.meta.params)) {
    context_->stats().round_codec_eb_max =
        std::max(context_->stats().round_codec_eb_max, p->error_bound);
  }
  if (out.meta.is_zero) {
    // 零证书输出:guard 是该槽唯一读者且已完成 —— 在本通道记录范围
    // 票据后通道即可复用。
    Ticket range = context_->ticket_create();
    context_->ticket_record_on_lane(lane, range);
    tracker_->record(*context_, static_cast<std::uint64_t>(r), range, generation_);
    s.output = codec::make_zero_block(ids_[r], out.meta.codec, out.meta.params,
                                      out.meta.amplitude_count);
    s.phase = SlotPhase::kZeroDone;
    if constexpr (kProfiling) {
      context_->stats().blocks_zero_from_guard++;
    }
    return PollOutcome::kZeroDone;
  }
  if (out.meta.payload_len != out.length) {
    throw_invalid("encode: metadata length mismatch");
  }
  if (out.length > capacity_bound_) {
    throw_invalid("encode: payload length " + std::to_string(out.length) +
                  " exceeds capacity bound " + std::to_string(capacity_bound_));
  }
  if (out.meta.codec == codec::kCodecRaw && out.length != block_bytes_) {
    throw_invalid("encode: raw payload length must equal block bytes");
  }
  s.encoded = out;
  if (!persist_room) {
    // PersistTask 满:压缩成功者保留通道(编码缓冲所有权);Raw 回退
    // 者释放通道(persist 读工作集,可借任意已等待 gates_done 的通道)。
    s.phase = SlotPhase::kWaitPersistTask;
    if constexpr (kProfiling) {
      context_->stats().persist_task_waits++;
    }
    return out.from_encoded_io ? PollOutcome::kTaskWaitOwned
                               : PollOutcome::kTaskWaitRaw;
  }
  allocate_and_submit_persist(r, lane);
  return PollOutcome::kPersistSubmitted;
}

void GroupOperation::allocate_and_submit_persist(std::size_t r, int lane) {
  SlotRun& s = slots_[r];
  auto& manager = memory::MemoryManager::instance();
  codec::CompressedBlock block;
  block.id = ids_[r];
  block.meta = s.encoded.meta;
  // 输出优先 Device(按实际编码长度分配;OOM 恢复由管理器处理);无
  // 设备路径降级 Host —— 完成额度已由准入预约保证。
  const bool prefer_device = !device_outputs_.empty() && device_outputs_[r];
  if (prefer_device) {
    block.payload = manager.try_allocate_device(
        s.encoded.length, options_->device_id, options_->device_memory_budget_mb);
  }
  Ticket range;
  if (block.payload.null()) {
    block.payload = manager.allocate_payload(s.encoded.length);
    s.ready = context_->lane_persist_host(
        lane, s.encoded, manager.host_write(block.payload, s.encoded.length),
        s.encoded.length, &range);
  } else {
    s.ready = context_->lane_persist_device(
        lane, s.encoded, manager.device_write(block.payload, s.encoded.length),
        s.encoded.length, &range);
  }
  // 范围票据已在 persist 读取义务提交后于同通道记录:后继等待它即在
  // 设备时间线上严格晚于本槽最后一次读取完成。
  tracker_->record(*context_, static_cast<std::uint64_t>(r), range, generation_);
  s.output = std::move(block);
  s.phase = SlotPhase::kPersistSubmitted;
}

void GroupOperation::try_submit_raw_persist(std::size_t r, int lane) {
  SlotRun& s = slots_[r];
  if (s.phase != SlotPhase::kWaitPersistTask || s.encoded.from_encoded_io) {
    throw_invalid("GroupOperation: raw persist on slot not waiting lane-free");
  }
  // Raw persist 读取工作集槽位:通道先等待本组 gates_done。
  context_->lane_wait_ticket(lane, gates_done_);
  allocate_and_submit_persist(r, lane);
}

bool GroupOperation::persist_ready(std::size_t r) {
  SlotRun& s = slots_[r];
  if (s.phase != SlotPhase::kPersistSubmitted) {
    return false;
  }
  return context_->ticket_done(s.ready);
}

codec::CompressedBlock GroupOperation::take_output(std::size_t r) {
  SlotRun& s = slots_[r];
  if (s.phase != SlotPhase::kPersistSubmitted && s.phase != SlotPhase::kZeroDone) {
    throw_invalid("GroupOperation: take_output on slot not ready");
  }
  if (s.ready.valid()) {
    if (!context_->ticket_done(s.ready)) {
      throw_invalid("GroupOperation: take_output before PayloadReady");
    }
    context_->ticket_destroy(s.ready);
    s.ready = Ticket{};
  }
  s.phase = SlotPhase::kDone;
  if constexpr (kProfiling) {
    if (!s.output.meta.is_zero) {
      context_->stats().blocks_encoded++;
    }
  }
  if (complete() && gates_done_.valid()) {
    // 全部槽的通道等待均已入队:票据引用者已全部越出。
    context_->ticket_destroy(gates_done_);
    gates_done_ = Ticket{};
  }
  return std::move(s.output);
}

GroupOperation::~GroupOperation() {
  if constexpr (kContractChecks) {
    if (!complete()) {
      // 在途操作/未回收票据不支持无接管者丢弃:操作是输入读取票据、
      // 范围票据与在途设备工作的持有者。异常路径必须走作业中止协议。
      std::fprintf(stderr,
                   "compqsim: GroupOperation destroyed while in flight "
                   "(a job-level failure path must follow)\n");
      std::fflush(stderr);
      std::abort();
    }
  }
}

GroupOperation::GroupOperation(GroupOperation&& other) noexcept
    : stage_(other.stage_),
      prep_(other.prep_),
      it_(other.it_),
      group_(other.group_),
      generation_(other.generation_),
      pred_gen_(other.pred_gen_),
      options_(other.options_),
      context_(other.context_),
      tracker_(other.tracker_),
      storage_set_(other.storage_set_),
      ids_(std::move(other.ids_)),
      device_outputs_(std::move(other.device_outputs_)),
      slots_(std::move(other.slots_)),
      write_cursor_(other.write_cursor_),
      gates_submitted_(other.gates_submitted_),
      gates_done_(other.gates_done_),
      occupant_noted_(other.occupant_noted_),
      requested_(other.requested_),
      capacity_bound_(other.capacity_bound_),
      block_bytes_(other.block_bytes_) {
  other.slots_.clear();
  other.ids_.clear();
  other.gates_submitted_ = false;
  other.gates_done_ = Ticket{};
}

GroupOperation& GroupOperation::operator=(GroupOperation&& other) noexcept {
  if (this != &other) {
    stage_ = other.stage_;
    prep_ = other.prep_;
    it_ = other.it_;
    group_ = other.group_;
    generation_ = other.generation_;
    pred_gen_ = other.pred_gen_;
    options_ = other.options_;
    context_ = other.context_;
    tracker_ = other.tracker_;
    storage_set_ = other.storage_set_;
    ids_ = std::move(other.ids_);
    device_outputs_ = std::move(other.device_outputs_);
    slots_ = std::move(other.slots_);
    write_cursor_ = other.write_cursor_;
    gates_submitted_ = other.gates_submitted_;
    gates_done_ = other.gates_done_;
    occupant_noted_ = other.occupant_noted_;
    requested_ = other.requested_;
    capacity_bound_ = other.capacity_bound_;
    block_bytes_ = other.block_bytes_;
    other.slots_.clear();
    other.ids_.clear();
    other.gates_submitted_ = false;
    other.gates_done_ = Ticket{};
  }
  return *this;
}

}  // namespace compqsim
