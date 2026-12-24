// 窗口预取控制器状态机(内部头文件,不进公开 API):
// 用 std::variant 持有状态,每个备选只携带该态合法的数据,非法组合无法构造。
// 状态转移:
//   Idle -> InFlight (submit) -> Received (complete_receive)
//        -> Zero (mark_zero) | GroupPrepared (prepare_group)
// 任一非空闲态经 adopt() 一次交接全部所有权并复位回 Idle。每步先把当前态
// 移出到局部变量并复位为 Idle 再执行可能抛异常的步骤,异常传播时控制器
// 保持干净的 Idle(生产路径不捕获,异常直接展开析构本对象)。
#pragma once

#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "core/errors.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim::window_detail {

template <class ExchangeOp, class InputsT, class GroupOp>
class BasicPrefetchController {
 public:
  struct AdoptedWindow {
    WindowSchedule window;
    WindowFlow flow;
    std::vector<std::uint64_t> footprints;
    std::optional<ExchangeOp> in_flight_op;
    std::optional<InputsT> ready_inputs;
    std::optional<GroupOp> ready_group;
    bool prefetched_zero = false;
  };

  bool is_idle() const noexcept { return std::holds_alternative<Idle>(state_); }
  bool is_in_flight() const noexcept { return std::holds_alternative<InFlight>(state_); }
  bool is_zero() const noexcept { return std::holds_alternative<Zero>(state_); }
  bool is_group_prepared() const noexcept {
    return std::holds_alternative<GroupPrepared>(state_);
  }

  const WindowSchedule& window() const { return base().window; }
  const WindowFlow& flow() const { return base().flow; }

  const InputsT& ready_inputs() const {
    if (const auto* p = std::get_if<Received>(&state_)) return p->inputs;
    if (const auto* p = std::get_if<Zero>(&state_)) return p->inputs;
    if (const auto* p = std::get_if<GroupPrepared>(&state_)) return p->inputs;
    throw_protocol("prefetch ready inputs accessed before receive");
  }

  GroupOp* prepared_group() noexcept {
    auto* p = std::get_if<GroupPrepared>(&state_);
    return p ? &p->group : nullptr;
  }

  // Idle -> InFlight:每个预取交换只允许提交一次。
  void submit(WindowSchedule window, WindowFlow flow,
              std::vector<std::uint64_t> footprints, ExchangeOp op) {
    if (!is_idle()) throw_protocol("prefetch submit while previous prefetch is not idle");
    state_.template emplace<InFlight>(InFlight{Base{std::move(window), std::move(flow),
                                            std::move(footprints)},
                                       std::move(op)});
  }

  // 有界推测轮询:仅在 InFlight 推进一次,不阻塞他 rank。
  bool poll_inflight() {
    auto* p = std::get_if<InFlight>(&state_);
    return p && p->op.poll();
  }

  // InFlight -> Received:先移出在途态并复位,complete/collect 抛异常时
  // 控制器已是干净的 Idle 且在途操作随局部变量销毁。
  template <class CollectFn>
  void complete_receive(CollectFn&& collect) {
    if (!is_in_flight()) throw_protocol("prefetch receive requires in-flight exchange");
    auto cur = std::move(std::get<InFlight>(state_));
    state_.template emplace<Idle>();
    auto inputs = collect(cur.op.complete(), cur.base.flow);
    state_.template emplace<Received>(Received{std::move(cur.base), std::move(inputs)});
  }

  // Received -> Zero
  void mark_zero() {
    if (!std::holds_alternative<Received>(state_))
      throw_protocol("prefetch mark_zero requires received state");
    auto cur = std::move(std::get<Received>(state_));
    state_.template emplace<Zero>(Zero{std::move(cur.base), std::move(cur.inputs)});
  }

  // Received -> GroupPrepared。构造失败时控制器是干净的 Idle,已物化输入
  // 随局部变量销毁。
  template <class... Args>
  GroupOp& prepare_group(Args&&... args) {
    if (!std::holds_alternative<Received>(state_))
      throw_protocol("prefetch prepare_group requires received state");
    auto cur = std::move(std::get<Received>(state_));
    state_.template emplace<Idle>();
    GroupOp group(std::forward<Args>(args)...);
    state_.template emplace<GroupPrepared>(GroupPrepared{std::move(cur.base),
                                                 std::move(cur.inputs), std::move(group)});
    return std::get<GroupPrepared>(state_).group;
  }

  // 单步交接:任一非空闲态 -> Idle;空闲态返回 std::nullopt。先整体移交
  // 给 AdoptedWindow 再复位,保证每个预取输入至多被接管一次。
  std::optional<AdoptedWindow> adopt() {
    if (is_idle()) return std::nullopt;
    AdoptedWindow out;
    std::visit(
        [&](auto&& st) {
          using T = std::decay_t<decltype(st)>;
          if constexpr (!std::is_same_v<T, Idle>) {
            out.window = std::move(st.base.window);
            out.flow = std::move(st.base.flow);
            out.footprints = std::move(st.base.footprints);
            if constexpr (std::is_same_v<T, InFlight>) {
              out.in_flight_op.emplace(std::move(st.op));
            } else if constexpr (std::is_same_v<T, Received>) {
              out.ready_inputs.emplace(std::move(st.inputs));
            } else if constexpr (std::is_same_v<T, Zero>) {
              out.ready_inputs.emplace(std::move(st.inputs));
              out.prefetched_zero = true;
            } else if constexpr (std::is_same_v<T, GroupPrepared>) {
              out.ready_inputs.emplace(std::move(st.inputs));
              out.ready_group.emplace(std::move(st.group));
            }
          }
        },
        state_);
    state_.template emplace<Idle>();
    return out;
  }

 private:
  struct Base {
    WindowSchedule window;
    WindowFlow flow;
    std::vector<std::uint64_t> footprints;
  };
  struct Idle {};
  struct InFlight {
    Base base;
    ExchangeOp op;
  };
  struct Received {
    Base base;
    InputsT inputs;
  };
  struct Zero {
    Base base;
    InputsT inputs;
  };
  struct GroupPrepared {
    Base base;
    InputsT inputs;
    GroupOp group;
  };
  using StateVariant = std::variant<Idle, InFlight, Received, Zero, GroupPrepared>;

  const Base& base() const {
    if (const auto* p = std::get_if<InFlight>(&state_)) return p->base;
    if (const auto* p = std::get_if<Received>(&state_)) return p->base;
    if (const auto* p = std::get_if<Zero>(&state_)) return p->base;
    if (const auto* p = std::get_if<GroupPrepared>(&state_)) return p->base;
    throw_protocol("prefetch state accessed while idle");
  }

  StateVariant state_;
};

}  // namespace compqsim::window_detail
