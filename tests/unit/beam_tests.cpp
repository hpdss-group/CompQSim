#include <catch2/catch_test_macros.hpp>
#include <random>
#include <set>

#include "planner/layer_schedule.hpp"
#include "support/circuit_compare.hpp"

namespace {
using namespace compqsim;

TEST_CASE("Beam preserves barriers, wire dependencies and per-stage capacity", "[planner][beam]") {
  std::size_t total = 0u;
  for (unsigned seed = 0u; seed < 10u; ++seed) {
    Circuit c;
    c.num_qubits = 7u;
    std::mt19937 rng(12345u + seed * 7919u);
    std::uniform_int_distribution<unsigned> qd(0u, 6u), kd(0u, 2u);
    for (unsigned i = 0u; i < 12u; ++i) {
      if (i == 6u) c.barriers.push_back({c.ops.size(), {0u}});
      unsigned q = qd(rng), k = kd(rng);
      if (k == 0u)
        c.ops.push_back({GateType::H, {q}});
      else if (k == 1u) {
        unsigned t = qd(rng);
        if (t == q) t = (q + 1u) % 7u;
        c.ops.push_back({GateType::CX, {q, t}});
      } else {
        c.ops.push_back({GateType::RX, {q}, {0.6, 0., 0.}});
      }
    }
    auto orders = beam_orders(c, 2u, 4u, 2u, 14u);
    auto again = beam_orders(c, 2u, 4u, 2u, 14u);
    total += orders.size();
    CHECK(orders.size() <= 8u);
    REQUIRE(again.size() == orders.size());
    for (std::size_t oi = 0u; oi < orders.size(); ++oi) {
      const auto& o = orders[oi];
      const std::size_t n = c.ops.size();
      REQUIRE(o.circuit.ops.size() == n);
      REQUIRE(o.source_indices.size() == n);
      REQUIRE(!o.ends.empty());
      CHECK(o.ends.back() == n);
      std::set<std::size_t> seen(o.source_indices.begin(), o.source_indices.end());
      CHECK(seen.size() == n);
      std::vector<int> last(7, -1);
      bool post = false;
      for (std::size_t j = 0u; j < n; ++j) {
        std::size_t s = o.source_indices[j];
        REQUIRE(s < n);
        CHECK(o.circuit.ops[j].type == c.ops[s].type);
        CHECK(o.circuit.ops[j].qubits == c.ops[s].qubits);
        if (s < 6u) {
          CHECK(!post);
        } else {
          post = true;
        }
        for (unsigned q : c.ops[s].qubits) {
          REQUIRE(q < 7u);
          CHECK(static_cast<int>(s) > last[q]);
          last[q] = static_cast<int>(s);
        }
      }
      std::size_t prev = 0u;
      for (std::size_t e : o.ends) {
        CHECK(e > prev);
        REQUIRE(e <= n);
        std::set<unsigned> high;
        for (std::size_t j = prev; j < e; ++j) {
          const auto& g = o.circuit.ops[j];
          REQUIRE(!g.qubits.empty());
          unsigned mq = g.qubits[0];
          if (g.type == GateType::CX) {
            REQUIRE(g.qubits.size() >= 2u);
            mq = g.qubits[1];
          }
          if (mq >= 2u) high.insert(mq);
        }
        CHECK(high.size() <= 2u);
        prev = e;
      }
      CHECK(again[oi].source_indices == o.source_indices);
      CHECK(again[oi].ends == o.ends);
    }
  }
  CHECK(total != std::size_t(0));
}
TEST_CASE("Beam guards empty and degenerate search spaces", "[planner][beam]") {
  Circuit e;
  e.num_qubits = 7u;
  bool e_empty = beam_orders(e, 2u, 4u, 2u, 14u).empty();
  CHECK(e_empty);
  Circuit p;
  p.num_qubits = 7u;
  p.ops.push_back({GateType::H, {4u}});
  p.ops.push_back({GateType::CX, {4u, 5u}});
  CHECK(beam_orders(p, 2, 2, 2, 4).empty());
  CHECK(beam_orders(p, 2, 4, 2, 1).empty());
}

TEST_CASE("Beam preserves parity phases and does not move through intervening barriers",
          "[planner][beam]") {
  Circuit original;
  original.num_qubits = 6;
  for (unsigned q = 0; q < 6; ++q)
    original.ops.push_back({GateType::RY, {q}, {0.23 * (q + 1)}});
  for (unsigned q = 1; q < 6; ++q) {
    original.ops.push_back({GateType::CX, {q - 1, q}});
    if (q == 3) original.barriers.push_back({original.ops.size(), {0}});
    original.ops.push_back({GateType::RZ, {q}, {-1.16}});
    original.ops.push_back({GateType::CX, {q - 1, q}});
  }
  original.ops.push_back({GateType::SWAP, {1, 4}});
  const auto orders = beam_orders(original, 2, 4, 2, 8);
  REQUIRE(orders.size() > 1);
  const auto expected = test::reference_statevector(original);
  bool flipped = false;
  for (const auto& alt : orders) {
    test::require_amplitudes_close(expected, test::reference_statevector(alt.circuit));
    for (std::size_t i = 0; i < alt.source_indices.size(); ++i) {
      const auto j = alt.source_indices[i];
      if (alt.circuit.ops[i].qubits != original.ops[j].qubits) flipped = true;
      CHECK((i < original.barriers[0].before_op_index) ==
            (j < original.barriers[0].before_op_index));
    }
  }
  CHECK(flipped);
}

}  // namespace
