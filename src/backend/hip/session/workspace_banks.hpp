// Owns the one/two group workspaces and their gate stream/fences. The execution
// context still decides when a bank may be selected (active encode result,
// trial gate state); this class owns allocation, bank identity, and fence
// submission/query.
#pragma once

#include <cstdint>
#include <stdexcept>

#include <hip/hip_runtime.h>

#include "backend/hip/hip_error.hpp"

namespace compqsim {

class WorkspaceBanks {
 public:
  WorkspaceBanks(hipStream_t producer, std::uint64_t bytes, bool second)
      : producer_(producer), bytes_(bytes) {
    try {
      hip_check(hipMalloc(&banks_[0], bytes), "hipMalloc(workspace)");
      if (second) {
        hip_check(hipMalloc(&banks_[1], bytes), "allocate second group workspace");
        hip_check(hipStreamCreateWithFlags(&gate_stream_, hipStreamNonBlocking),
                  "create group gate stream");
        for (unsigned bank = 0; bank < 2; ++bank) {
          hip_check(hipEventCreateWithFlags(&inputs_ready_[bank], hipEventDisableTiming),
                    "create group input fence");
          hip_check(hipEventCreateWithFlags(&done_[bank], hipEventDisableTiming),
                    "create group gate fence");
        }
      }
    } catch (...) {
      release();
      throw;
    }
  }
  ~WorkspaceBanks() { release(); }
  WorkspaceBanks(const WorkspaceBanks&) = delete;
  WorkspaceBanks& operator=(const WorkspaceBanks&) = delete;

  bool second_available() const noexcept { return gate_stream_ != nullptr; }
  unsigned current_bank() const noexcept { return bank_; }

  void select(unsigned bank) { bank_ = bank; }

  bool gate_submission_active() const noexcept { return submission_active_; }
  bool any_gate_pending() const noexcept { return pending_[0] || pending_[1]; }

  hipStream_t reload_stream() const noexcept { return gate_stream_ ? gate_stream_ : producer_; }
  void enter_reload() {
    if (!gate_stream_) return;
    hip_check(hipEventRecord(inputs_ready_[bank_], producer_), "record scratch available");
    hip_check(hipStreamWaitEvent(gate_stream_, inputs_ready_[bank_], 0), "acquire scratch");
  }

  // A retired bank has no gate work left. Its gate fence can mark the
  // last refill on the same stream until the next gate submission.
  void mark_refill() {
    if (!gate_stream_ || pending_[bank_] || submission_active_)
      throw std::logic_error("compqsim: refill overlaps live gates");
    hip_check(hipEventRecord(done_[bank_], gate_stream_), "record resident refill");
  }

  bool refill_ready(unsigned bank) const {
    const auto status = hipEventQuery(done_[bank]);
    if (status == hipErrorNotReady) return false;
    hip_check(status, "query resident refill");
    return true;
  }

  void begin_gates(bool inputs_checked) {
    if (!gate_stream_) return;
    if (submission_active_ || pending_[bank_])
      throw std::logic_error("compqsim: group gates already pending");
    if (!inputs_checked) enter_reload();
    submission_active_ = true;
  }

  void end_gates() {
    if (!gate_stream_) return;
    if (!submission_active_) throw std::logic_error("compqsim: no group gate submission");
    hip_check(hipEventRecord(done_[bank_], gate_stream_), "record group gates");
    pending_[bank_] = true;
    submission_active_ = false;
  }

  bool gates_in_flight() const {
    if (!gate_stream_ || !pending_[bank_]) return false;
    const auto state = hipEventQuery(done_[bank_]);
    if (state == hipErrorNotReady) return true;
    hip_check(state, "query overlapped group gates");
    return false;
  }

  void wait_gates() {
    if (!gate_stream_ || !pending_[bank_]) return;
    hip_check(hipStreamWaitEvent(producer_, done_[bank_], 0), "wait for group gates");
    pending_[bank_] = false;
  }

  hipStream_t submission_stream() const noexcept {
    return submission_active_ ? gate_stream_ : producer_;
  }

  void fold() {
    if (!banks_[1] || submission_active_ || any_gate_pending())
      throw std::logic_error("compqsim: group workspace cannot be folded");
    hip_check(hipStreamSynchronize(producer_), "drain workspace consumers");
    if (gate_stream_) hip_check(hipStreamSynchronize(gate_stream_), "drain workspace gates");
    hip_check(hipFree(banks_[1]), "free unused group workspace");
    banks_[1] = nullptr;
  }

  void* current() const noexcept {
    if (bank_ == 1 && !banks_[1])
      return static_cast<unsigned char*>(banks_[0]) + bytes_ / 2;
    return banks_[bank_];
  }
  std::uint64_t allocated_bytes() const noexcept {
    return (banks_[0] ? bytes_ : 0) + (banks_[1] ? bytes_ : 0);
  }

 private:
  void release() noexcept {
    if (gate_stream_) static_cast<void>(hipStreamSynchronize(gate_stream_));
    if (banks_[0]) static_cast<void>(hipFree(banks_[0]));
    if (banks_[1]) static_cast<void>(hipFree(banks_[1]));
    for (unsigned bank = 0; bank < 2; ++bank) {
      if (inputs_ready_[bank]) static_cast<void>(hipEventDestroy(inputs_ready_[bank]));
      if (done_[bank]) static_cast<void>(hipEventDestroy(done_[bank]));
    }
    if (gate_stream_) static_cast<void>(hipStreamDestroy(gate_stream_));
    banks_[0] = banks_[1] = nullptr;
    inputs_ready_[0] = inputs_ready_[1] = nullptr;
    done_[0] = done_[1] = nullptr;
    gate_stream_ = nullptr;
    pending_[0] = pending_[1] = false;
    submission_active_ = false;
    bank_ = 0;
  }

  hipStream_t producer_ = nullptr;
  std::uint64_t bytes_ = 0;
  void* banks_[2] = {nullptr, nullptr};
  hipStream_t gate_stream_ = nullptr;
  hipEvent_t inputs_ready_[2] = {nullptr, nullptr};
  hipEvent_t done_[2] = {nullptr, nullptr};
  bool pending_[2] = {false, false};
  bool submission_active_ = false;
  unsigned bank_ = 0;
};

}  // namespace compqsim
