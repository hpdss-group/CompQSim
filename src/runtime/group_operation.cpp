#include "runtime/group_operation.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/runtime.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

GroupOperation::GroupOperation(const Stage& stage, const StagePreparation& prep,
                               const BlockGroupIterator& it, std::uint64_t group,
                               const Options& options, ExecutionContext& context,
                               std::vector<const compression::CompressedBlock*> inputs,
                               std::vector<bool> device_outputs,
                               float input_reconstruction_gain, unsigned workspace_bank)
    : stage_(&stage),
      prep_(&prep),
      it_(&it),
      group_(group),
      workspace_bank_(workspace_bank),
      input_reconstruction_gain_(input_reconstruction_gain),
      options_(&options),
      context_(&context),
      inputs_(std::move(inputs)),
      device_outputs_(std::move(device_outputs)) {
  const std::uint32_t b = it.layout().block_qubits;
  block_bytes_ = it.layout().block_bytes();
  capacity_bound_ =
      std::max(compression::max_encoded_bytes(options.codec, b), block_bytes_);
  const std::uint64_t blocks_per_group = it.blocks_per_group();
  if (inputs_.size() != blocks_per_group) {
    throw_invalid("GroupOperation: inputs size " + std::to_string(inputs_.size()) +
                  " != blocks per group " + std::to_string(blocks_per_group));
  }
  if (!(input_reconstruction_gain_ > 0.0f) || !std::isfinite(input_reconstruction_gain_)) {
    throw_invalid("GroupOperation: input reconstruction gain must be finite and positive");
  }
  context_->select_group_workspace(workspace_bank_);
  submit_inputs();
  phase_ = Phase::kInputs;
}

void GroupOperation::submit_inputs() {
  // 上传/解码按流序提交(设备驻留输入走 D2D;Host 输入经 staging,源
  // 字节在提交时即拷入 pinned,输入租约此后可释放)。
  ids_.resize(inputs_.size());
  auto& manager = memory::MemoryManager::instance();
  for (std::size_t r = 0; r < inputs_.size();) {
    const compression::CompressedBlock& block = *inputs_[r];
    if (compression::is_lossy_codec(block.meta.codec)) {
      const auto reloaded = context_->reload_group_native(r, inputs_.data() + r, inputs_.size() - r);
      if (reloaded) {
        const auto end = r + reloaded;
        for (; r < end; ++r) ids_[r] = inputs_[r]->id;
        continue;
      }
    }
    ids_[r] = block.id;
    if (block.payload.tier == MemoryTier::kDevice) {
      context_->upload_block_device(static_cast<std::uint64_t>(r), block.meta,
                                    manager.device_read(block.payload),
                                    block.meta.payload_len);
    } else {
      context_->upload_block(static_cast<std::uint64_t>(r), block.meta,
                             memory::block_payload_read(block),
                             block.meta.payload_len);
    }
    context_->decode_block(static_cast<std::uint64_t>(r), block.meta);
    ++r;
  }
}

void GroupOperation::submit_gates() {
  // All block decodes are ordered on the same stream. Apply the one whole-state
  // FP32 gain once to this group's valid range, including Raw/Zero inputs,
  // before any gate. A rejected stage rebuilds from the unchanged source.
  if (input_reconstruction_gain_ != 1.0f) {
    context_->scale_working_set({double(input_reconstruction_gain_), 0.0});
  }
  submit_gate_template(*stage_, *prep_, *it_, group_, *context_);
}

void GroupOperation::start_gates() {
  if (phase_ != Phase::kInputs) return;
  context_->select_group_workspace(workspace_bank_);
  context_->begin_overlap_gates();
  submit_gates();
  context_->end_overlap_gates();
  phase_ = Phase::kPipeline;
}

bool GroupOperation::advance_pipeline(GroupOperation* successor) {
  auto& manager = memory::MemoryManager::instance();
  // 编码流水线:同槽位至多一个在途编码;长度就绪 → 校验 → 分配(设备
  // 首选时先试设备,无路径降级 Host)→ persist 提交 → 下一槽位。
  while (encode_cursor_ < ids_.size()) {
    if (!encode_in_flight_) {
      const auto remaining = ids_.size() - encode_cursor_;
      if (successor && !successor->gates_prelaunched()) {
        struct Handoff { GroupOperation& current; GroupOperation& next; };
        Handoff handoff{*this, *successor};
        const auto start_successor = [](void* opaque) {
          auto& work = *static_cast<Handoff*>(opaque);
          work.next.start_gates();
          work.current.context_->select_group_workspace(work.current.workspace_bank_);
        };
        context_->prepare_group_encode_batch(encode_cursor_, remaining, start_successor, &handoff);
        // Scalar, singleton and Raw/Zero batches may submit no native work.
        // Start the independent gates before begin_encode borrows a result;
        // the successor never touches the shared codec or current workspace.
        if (!successor->gates_prelaunched()) start_successor(&handoff);
      } else {
        context_->prepare_group_encode_batch(encode_cursor_, remaining);
      }
      const std::uint32_t b = it_->layout().block_qubits;
      pending_encode_ = context_->begin_encode(encode_cursor_, b);
      encode_in_flight_ = true;
      continue;
    }
    EncodedResult encoded;
    if (!context_->advance_encode(pending_encode_, encoded)) {
      break;  // 守护/长度未就绪:留待下次推进(不阻塞)
    }
    encode_in_flight_ = false;
    if (encoded.meta.payload_len != encoded.length) {
      throw_invalid("encode: metadata length mismatch");
    }
    if (encoded.length > capacity_bound_) {
      throw_invalid("encode: payload length " + std::to_string(encoded.length) +
                    " exceeds capacity bound " + std::to_string(capacity_bound_));
    }
    if (encoded.meta.codec == compression::kCodecRaw && encoded.length != block_bytes_) {
      throw_invalid("encode: raw payload length must equal block bytes");
    }
    compression::CompressedBlock block;
    block.id = ids_[static_cast<std::size_t>(encode_cursor_)];
    block.meta = encoded.meta;
    const bool prefer_device =
        !device_outputs_.empty() && device_outputs_[static_cast<std::size_t>(encode_cursor_)];
    if (encoded.length == 0) {
      context_->persist(encoded, nullptr, 0);
      outputs_.push_back(std::move(block));
      ++encode_cursor_;
      continue;
    }
    if (prefer_device) {
      block.payload = manager.try_allocate_device(encoded.length, options_->device_id,
                                                  options_->device_memory_budget_mb);
    }
    if (block.payload.null()) {
      block.payload = manager.allocate_payload(encoded.length);
      context_->persist_async(encoded,
                              manager.host_write(block.payload, encoded.length),
                              encoded.length);
    } else {
      context_->persist_to_device(
          encoded, manager.device_write(block.payload, encoded.length), encoded.length);
    }
    outputs_.push_back(std::move(block));
    ++encode_cursor_;
  }
  // 在途异步 persist 的完成推进(最终 Host 拷贝在此执行)。
  const bool persists_pending = context_->poll_persists();
  if (encode_cursor_ < ids_.size() || persists_pending || encode_in_flight_) {
    return false;
  }
  // 全部输出落定:设备侧 persist/上传按流序,边界 fence 统一收口后输出
  // 可发布(载荷完成)。
  context_->synchronize();
  return true;
}

bool GroupOperation::advance(GroupOperation* successor) {
  if (phase_ == Phase::kDone) {
    return true;
  }
  start_gates();
  if (phase_ != Phase::kPipeline) {
    return false;  // kMoved:无工作
  }
  context_->select_group_workspace(workspace_bank_);
  context_->wait_overlap_gates();
  if (advance_pipeline(successor)) {
    phase_ = Phase::kDone;
    return true;
  }
  return false;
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
}

GroupOperation::GroupOperation(GroupOperation&& other) noexcept
    : stage_(other.stage_),
      prep_(other.prep_),
      it_(other.it_),
      group_(other.group_),
      workspace_bank_(other.workspace_bank_),
      input_reconstruction_gain_(other.input_reconstruction_gain_),
      options_(other.options_),
      context_(other.context_),
      inputs_(std::move(other.inputs_)),
      device_outputs_(std::move(other.device_outputs_)),
      ids_(std::move(other.ids_)),
      outputs_(std::move(other.outputs_)),
      capacity_bound_(other.capacity_bound_),
      block_bytes_(other.block_bytes_),
      encode_cursor_(other.encode_cursor_),
      encode_in_flight_(other.encode_in_flight_),
      pending_encode_(other.pending_encode_),
      phase_(other.phase_) {
  other.phase_ = Phase::kMoved;
}

GroupOperation& GroupOperation::operator=(GroupOperation&& other) noexcept {
  if (this != &other) {
    stage_ = other.stage_;
    prep_ = other.prep_;
    it_ = other.it_;
    group_ = other.group_;
    workspace_bank_ = other.workspace_bank_;
    input_reconstruction_gain_ = other.input_reconstruction_gain_;
    options_ = other.options_;
    context_ = other.context_;
    inputs_ = std::move(other.inputs_);
    device_outputs_ = std::move(other.device_outputs_);
    ids_ = std::move(other.ids_);
    outputs_ = std::move(other.outputs_);
    capacity_bound_ = other.capacity_bound_;
    block_bytes_ = other.block_bytes_;
    encode_cursor_ = other.encode_cursor_;
    encode_in_flight_ = other.encode_in_flight_;
    pending_encode_ = other.pending_encode_;
    phase_ = other.phase_;
    other.phase_ = Phase::kMoved;
  }
  return *this;
}

}  // namespace compqsim
