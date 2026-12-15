#include "planner/plan_validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "frontend/gate_catalog.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

void validate_plan_for_execute(const ExecutionPlan& plan, const StateLayout& state_layout,
                               const Options& options) {
  if (plan.layout != state_layout) {
    throw_invalid("plan layout (n=" + std::to_string(plan.layout.num_qubits) + ", b=" +
                  std::to_string(plan.layout.block_qubits) +
                  ") does not match state layout (n=" +
                  std::to_string(state_layout.num_qubits) + ", b=" +
                  std::to_string(state_layout.block_qubits) + ")");
  }
  if (plan.config.block_qubits != plan.layout.block_qubits ||
      plan.config.block_qubits == 0 || plan.config.group_qubits < plan.config.block_qubits) {
    throw_invalid("plan carries an invalid resolved PlanConfig");
  }
  if (options.group_qubits != 0 && options.group_qubits != plan.config.group_qubits) {
    throw_invalid("Options::group_qubits (" + std::to_string(options.group_qubits) +
                  ") differs from the plan's resolved group_qubits (" +
                  std::to_string(plan.config.group_qubits) + ")");
  }
  const PlanConfig cfg = plan.config;
  const std::uint32_t b = plan.layout.block_qubits;
  const std::size_t n = plan.layout.num_qubits;

  std::size_t prev_last = 0;
  std::size_t prev_last_barrier = 0;
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Stage& st = plan.stages[si];

    if (st.first_op >= st.last_op) {
      throw_invalid("stage " + std::to_string(si) + " span is empty");
    }
    if (si > 0 && prev_last > st.first_op) {
      throw_invalid("stage spans must be ordered and non-overlapping");
    }
    prev_last = st.last_op;
    if (st.ops.empty()) {
      throw_invalid("stage " + std::to_string(si) + " has no operations");
    }

    for (std::size_t i = 0; i < st.inner.size(); ++i) {
      const std::uint32_t q = st.inner[i];
      if (q < b || static_cast<std::size_t>(q) >= n) {
        throw_invalid("stage " + std::to_string(si) + " inner qubit " +
                      std::to_string(q) + " out of [b, n)");
      }
      if (i > 0 && st.inner[i - 1] >= q) {
        throw_invalid("stage " + std::to_string(si) +
                      " inner must be strictly ascending");
      }
    }
    if (static_cast<std::uint64_t>(b) + st.inner.size() > cfg.group_qubits) {
      throw_invalid("stage " + std::to_string(si) + " working set width " +
                    std::to_string(b + st.inner.size()) + " exceeds group_qubits=" +
                    std::to_string(cfg.group_qubits));
    }
    const std::uint32_t ws_width =
        b + static_cast<std::uint32_t>(st.inner.size());

    for (std::size_t oi = 0; oi < st.ops.size(); ++oi) {
      const StageOp& op = st.ops[oi];
      if (oi > 0 && st.ops[oi - 1].orig_index >= op.orig_index) {
        throw_invalid("stage " + std::to_string(si) +
                      " ops must have strictly increasing orig_index");
      }

      std::uint32_t select[2] = {op.select_bits[0], op.select_bits[1]};
      int n_select = 0;
      for (int s = 0; s < 2; ++s) {
        if (select[s] == kNoSelectBit) {
          continue;
        }
        const std::uint32_t q = select[s];
        if (q < b || static_cast<std::size_t>(q) >= n) {
          throw_invalid("select bit " + std::to_string(q) + " out of [b, n)");
        }
        if (std::find(st.inner.begin(), st.inner.end(), q) != st.inner.end()) {
          throw_invalid("select bit " + std::to_string(q) +
                        " must not be an inner qubit");
        }
        if (n_select > 0 && select[n_select - 1] >= q) {
          throw_invalid("select bits must be strictly ascending and distinct");
        }
        select[n_select++] = q;
      }
      const int reachable_slots = 1 << n_select;

      for (int slot = 0; slot < 4; ++slot) {
        const OpEffect& effect = op.effects[slot];
        if (slot >= reachable_slots && effect.kind != OpEffect::Kind::Skip) {
          throw_invalid("effect slot " + std::to_string(slot) +
                        " beyond select range must stay Skip");
        }
        if (effect.kind == OpEffect::Kind::Gate) {
          if (effect.gate.type == GateType::I) {
            throw_invalid("identity gate in plan effect");
          }
          frontend::check_gate_op(effect.gate, ws_width);
        } else if (effect.kind == OpEffect::Kind::Scale) {
          if (!std::isfinite(effect.scale.real()) ||
              !std::isfinite(effect.scale.imag())) {
            throw_invalid("scale effect must be finite");
          }
        }
      }
    }

    for (std::size_t i = 0; i < st.barrier_ids.size(); ++i) {
      if (i > 0 && st.barrier_ids[i - 1] >= st.barrier_ids[i]) {
        throw_invalid("stage " + std::to_string(si) +
                      " barrier_ids must be strictly ascending");
      }
    }
    if (!st.barrier_ids.empty()) {
      if (st.barrier_ids.front() < prev_last_barrier) {
        throw_invalid("barrier_ids must be non-decreasing across stages");
      }
      prev_last_barrier = st.barrier_ids.back();
    }
  }
}

}  // namespace compqsim
