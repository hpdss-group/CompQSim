// 窗口预取控制器状态机(内部头文件,不进公开 API):
// 封装下一窗口在途交换、已物化输入与预准备组的所有权,锁定 5 正常态 +
// 终止失败态(kFailed)及单步原子交接,禁止外部直接改写状态字段或通过空值兜底掩盖非法状态。
#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "build_config.hpp"
#include "core/errors.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim::window_detail {

// 状态转移:
//   kIdle -> kExchangeInFlight (submit)
//         -> kReceived         (complete_receive)
//         -> kZero             (mark_zero)
//         |  kGroupPrepared    (prepare_group)
// 四个正常非空闲态均通过 adopt() 一次原子移交给当前窗口并复位回 kIdle。
// submit / complete_receive / prepare_group 内部抛出异常时立即释放持有资源并进入
// 终止态 kFailed,防止破坏不变量或重复完成已提交的通信交换。
template <class ExchangeOp, class InputsT, class GroupOp>
class BasicPrefetchController {
 public:
  enum class State { kIdle, kExchangeInFlight, kReceived, kZero, kGroupPrepared, kFailed };

  struct AdoptedWindow {
    WindowSchedule window;
    WindowFlow flow;
    std::vector<std::uint64_t> footprints;
    std::optional<ExchangeOp> in_flight_op;
    std::optional<InputsT> ready_inputs;
    std::optional<GroupOp> ready_group;
    bool prefetched_zero = false;
  };

  State state() const noexcept { return state_; }
  bool is_idle() const noexcept { return state_ == State::kIdle; }
  bool is_in_flight() const noexcept { return state_ == State::kExchangeInFlight; }
  bool is_zero() const noexcept { return state_ == State::kZero; }
  bool is_group_prepared() const noexcept { return state_ == State::kGroupPrepared; }
  bool is_failed() const noexcept { return state_ == State::kFailed; }

  const WindowSchedule& window() const {
    if (state_ == State::kIdle || state_ == State::kFailed)
      throw_protocol("prefetch window accessed while idle or failed");
    return window_;
  }

  const WindowFlow& flow() const {
    if (state_ == State::kIdle || state_ == State::kFailed)
      throw_protocol("prefetch flow accessed while idle or failed");
    return flow_;
  }

  const InputsT& ready_inputs() const {
    if (state_ == State::kIdle || state_ == State::kExchangeInFlight || state_ == State::kFailed)
      throw_protocol("prefetch ready inputs accessed before receive");
    if (!ready_inputs_)
      throw_protocol("prefetch ready state missing materialized inputs");
    return *ready_inputs_;
  }

  GroupOp* prepared_group() noexcept {
    if (state_ != State::kGroupPrepared) return nullptr;
    return ready_group_ ? &*ready_group_ : nullptr;
  }

  // kIdle -> kExchangeInFlight: 每个预取交换只允许提交一次。
  void submit(WindowSchedule window, WindowFlow flow,
              std::vector<std::uint64_t> footprints, ExchangeOp op) {
    if (state_ != State::kIdle)
      throw_protocol("prefetch submit while previous prefetch is not idle");
    assert_invariants();
    try {
      window_ = std::move(window);
      flow_ = std::move(flow);
      footprints_ = std::move(footprints);
      op_.emplace(std::move(op));
    } catch (...) {
      enter_failed();
      throw;
    }
    state_ = State::kExchangeInFlight;
    assert_invariants();
  }

  // 有界推测轮询:仅在 kExchangeInFlight 推进一次,不阻塞他 rank。
  bool poll_inflight() {
    if (state_ != State::kExchangeInFlight) return false;
    if (!op_) throw_protocol("prefetch in-flight state missing exchange");
    return op_->poll();
  }

  // kExchangeInFlight -> kReceived: 完成交换并立即释放 op_ 所有权。
  // 任一步骤抛异常均进入终止态 kFailed,不恢复已提交的交换。
  template <class CollectFn>
  void complete_receive(CollectFn&& collect) {
    if (state_ != State::kExchangeInFlight)
      throw_protocol("prefetch receive requires in-flight exchange");
    if (!op_) throw_protocol("prefetch in-flight state missing exchange");
    assert_invariants();
    ExchangeOp local_op = std::move(*op_);
    op_.reset();
    try {
      ready_inputs_.emplace(std::forward<CollectFn>(collect)(local_op.complete(), flow_));
    } catch (...) {
      enter_failed();
      throw;
    }
    state_ = State::kReceived;
    assert_invariants();
  }

  // kReceived -> kZero
  void mark_zero() {
    if (state_ != State::kReceived)
      throw_protocol("prefetch mark_zero requires received state");
    assert_invariants();
    state_ = State::kZero;
    assert_invariants();
  }

  // kReceived -> kGroupPrepared
  // 构造失败时立即释放已物化输入并进入终止态 kFailed。
  template <class... Args>
  GroupOp& prepare_group(Args&&... args) {
    if (state_ != State::kReceived)
      throw_protocol("prefetch prepare_group requires received state");
    assert_invariants();
    try {
      ready_group_.emplace(std::forward<Args>(args)...);
    } catch (...) {
      enter_failed();
      throw;
    }
    state_ = State::kGroupPrepared;
    assert_invariants();
    return *ready_group_;
  }

  // 原子单步交接:kExchangeInFlight / kReceived / kZero / kGroupPrepared -> kIdle。
  // 空闲态返回 std::nullopt,终止失败态抛协议异常,保证每个预取输入至多被接管一次。
  std::optional<AdoptedWindow> adopt() {
    assert_invariants();
    if (state_ == State::kFailed)
      throw_protocol("prefetch adopt called after terminal failure");
    if (state_ == State::kIdle) return std::nullopt;

    AdoptedWindow out;
    out.window = window_;
    out.flow = std::move(flow_);
    out.footprints = std::move(footprints_);
    footprints_.clear();

    switch (state_) {
      case State::kExchangeInFlight:
        if (!op_) throw_protocol("prefetch submitted without in-flight exchange");
        out.in_flight_op.emplace(std::move(*op_));
        op_.reset();
        break;
      case State::kReceived:
        if (!ready_inputs_)
          throw_protocol("prefetch received state without materialized inputs");
        out.ready_inputs.emplace(std::move(*ready_inputs_));
        ready_inputs_.reset();
        break;
      case State::kZero:
        if (!ready_inputs_)
          throw_protocol("prefetch zero state without materialized inputs");
        out.ready_inputs.emplace(std::move(*ready_inputs_));
        ready_inputs_.reset();
        out.prefetched_zero = true;
        break;
      case State::kGroupPrepared:
        if (!ready_inputs_)
          throw_protocol("prefetch prepared state without materialized inputs");
        if (!ready_group_)
          throw_protocol("prefetch prepared state without group operation");
        out.ready_inputs.emplace(std::move(*ready_inputs_));
        out.ready_group.emplace(std::move(*ready_group_));
        ready_group_.reset();
        ready_inputs_.reset();
        break;
      case State::kIdle:
      case State::kFailed:
        break;
    }

    window_ = WindowSchedule{};
    flow_ = WindowFlow{};
    state_ = State::kIdle;
    assert_invariants();
    return out;
  }

 private:
  void enter_failed() noexcept {
    ready_group_.reset();
    ready_inputs_.reset();
    op_.reset();
    footprints_.clear();
    window_ = WindowSchedule{};
    flow_ = WindowFlow{};
    state_ = State::kFailed;
  }

  void assert_invariants() const {
    if constexpr (kContractChecks) {
      switch (state_) {
        case State::kIdle:
        case State::kFailed:
          if (op_ || ready_inputs_ || ready_group_ || !footprints_.empty())
            throw_protocol("prefetch idle/failed state holds stale resources");
          break;
        case State::kExchangeInFlight:
          if (!op_ || ready_inputs_ || ready_group_)
            throw_protocol("prefetch in-flight state resource invariant violated");
          break;
        case State::kReceived:
        case State::kZero:
          if (op_ || !ready_inputs_ || ready_group_)
            throw_protocol("prefetch received/zero state resource invariant violated");
          break;
        case State::kGroupPrepared:
          if (op_ || !ready_inputs_ || !ready_group_)
            throw_protocol("prefetch prepared state resource invariant violated");
          break;
      }
    }
  }

  State state_ = State::kIdle;
  WindowSchedule window_;
  WindowFlow flow_;
  std::vector<std::uint64_t> footprints_;
  std::optional<ExchangeOp> op_;
  std::optional<InputsT> ready_inputs_;
  std::optional<GroupOp> ready_group_;
};

}  // namespace compqsim::window_detail
