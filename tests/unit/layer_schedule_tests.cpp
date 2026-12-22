#include <catch2/catch_test_macros.hpp>

#include <random>
#include <set>
#include <stdexcept>

#include "planner/layer_schedule.hpp"
#include "planner/plan_validation.hpp"
#include "planner/planner.hpp"
#include "runtime/placement_search.hpp"
#include "runtime/schedule_cost.hpp"
#include "support/circuit_compare.hpp"

namespace {
using namespace compqsim;
using schedule_cost::detail::difference_rank;

TEST_CASE("schedule_layers moves qubit 3 gates into first segment", "[planner]") {
  Circuit c;
  c.num_qubits = 4;
  c.num_clbits = 2;
  c.global_phase = 0.37;
  c.readout = {Readout{2u, 0u}, Readout{3u, 1u}};
  c.ops = {
      {GateType::RY, {2u}, {0.7, 0.0, 0.0}},
      {GateType::H, {3u}, {0.0, 0.0, 0.0}},
      {GateType::RX, {3u}, {-1.2, 0.0, 0.0}},
      {GateType::RZ, {2u}, {2.0, 0.0, 0.0}},
  };

  const auto r = schedule_layers(c, 2u, std::vector<std::uint64_t>{8, 4});
  REQUIRE(r.has_value());
  REQUIRE(r->circuit.num_qubits == 4u);
  REQUIRE(r->circuit.num_clbits == 2u);
  REQUIRE(r->circuit.global_phase == 0.37);
  REQUIRE(r->circuit.readout.size() == 2u);
  REQUIRE(r->circuit.readout[0].qubit == 2u);
  REQUIRE(r->circuit.readout[0].clbit == 0u);
  REQUIRE(r->circuit.readout[1].qubit == 3u);
  REQUIRE(r->circuit.readout[1].clbit == 1u);
  REQUIRE(r->circuit.ops.size() == 4u);

  const std::vector<std::size_t> expected_ends{2u, 4u};
  REQUIRE(r->ends == expected_ends);
  REQUIRE((r->source_indices == std::vector<std::size_t>{1, 2, 0, 3}));
  REQUIRE(r->circuit.ops[0].type == GateType::H);
  REQUIRE(r->circuit.ops[0].qubits == std::vector<std::uint32_t>{3u});
  REQUIRE(r->circuit.ops[1].type == GateType::RX);
  REQUIRE(r->circuit.ops[1].qubits == std::vector<std::uint32_t>{3u});
  REQUIRE(r->circuit.ops[1].params[0] == -1.2);
  REQUIRE(r->circuit.ops[2].type == GateType::RY);
  REQUIRE(r->circuit.ops[2].qubits == std::vector<std::uint32_t>{2u});
  REQUIRE(r->circuit.ops[2].params[0] == 0.7);
  REQUIRE(r->circuit.ops[3].type == GateType::RZ);
  REQUIRE(r->circuit.ops[3].qubits == std::vector<std::uint32_t>{2u});
  REQUIRE(r->circuit.ops[3].params[0] == 2.0);

  c.barriers.push_back(Barrier{1u, {0u, 1u, 2u, 3u}});
  REQUIRE_FALSE(schedule_layers(c, 2u, std::vector<std::uint64_t>{8, 4}).has_value());
}

TEST_CASE("schedule_layers respects control wires and mixing rules", "[planner]") {
  Circuit control;
  control.num_qubits = 4;
  control.ops = {
      {GateType::H, {3u}, {0.0, 0.0, 0.0}},
      {GateType::CX, {3u, 2u}, {0.0, 0.0, 0.0}},
  };
  REQUIRE_FALSE(schedule_layers(control, 2u, std::vector<std::uint64_t>{4, 8}).has_value());

  Circuit cx;
  cx.num_qubits = 4;
  cx.ops = {
      {GateType::CX, {3u, 2u}, {0.0, 0.0, 0.0}},
      {GateType::H, {3u}, {0.0, 0.0, 0.0}},
  };
  const auto rcx = schedule_layers(cx, 2u, std::vector<std::uint64_t>{4, 8});
  REQUIRE(rcx.has_value());
  const std::vector<std::size_t> cx_ends{1u, 2u};
  REQUIRE(rcx->ends == cx_ends);
  REQUIRE(rcx->circuit.ops.size() == 2u);
  REQUIRE(rcx->circuit.ops[0].type == GateType::CX);
  REQUIRE((rcx->circuit.ops[0].qubits == std::vector<std::uint32_t>{3u, 2u}));
  REQUIRE(rcx->circuit.ops[1].type == GateType::H);
  REQUIRE(rcx->circuit.ops[1].qubits == std::vector<std::uint32_t>{3u});

  Circuit swap;
  swap.num_qubits = 4;
  swap.ops = {{GateType::SWAP, {2u, 3u}, {0.0, 0.0, 0.0}}};
  REQUIRE_FALSE(schedule_layers(swap, 2u, std::vector<std::uint64_t>{4, 8}).has_value());

  const auto rswap = schedule_layers(swap, 2u, std::vector<std::uint64_t>{12});
  REQUIRE(rswap.has_value());
  const std::vector<std::size_t> swap_ends{1u};
  REQUIRE(rswap->ends == swap_ends);
  REQUIRE(rswap->circuit.ops.size() == 1u);
  REQUIRE(rswap->circuit.ops[0].type == GateType::SWAP);
  REQUIRE((rswap->circuit.ops[0].qubits == std::vector<std::uint32_t>{2u, 3u}));
}
TEST_CASE("difference_rank handles duplicates, zero row, bit 63, and prefix", "[planner]") {
  // Differences: 1010, 1010, 0101, 0, bit63, bit63|1010, 0001.
  const std::vector<std::uint64_t> a = {0, 1, 2, 3, 4, 5, 6};
  const std::vector<std::uint64_t> b = {
      0xAULL, 0xBULL, 0x7ULL, 0x3ULL, (1ULL << 63) | 4ULL, (1ULL << 63) | 15ULL, 0x7ULL};

  REQUIRE(difference_rank(a, b, 0) == 0u);
  REQUIRE(difference_rank(a, b, 3) == 2u);
  REQUIRE(difference_rank(a, b, 4) == 2u);
  REQUIRE(difference_rank(a, b, 5) == 3u);
  REQUIRE(difference_rank(a, b, 6) == 3u);
  REQUIRE(difference_rank(a, b, 7) == 4u);
}
TEST_CASE("explicit cuts enforce coverage, capacity and barrier assignment", "[planner]") {
  Circuit c;
  c.num_qubits = 4;
  c.ops = {{GateType::H, {3}}, {GateType::H, {2}}};
  c.barriers = {{0, {0}}, {1, {0}}, {2, {0}}};
  Options o;
  o.block_qubits = 2;
  o.group_qubits = 3;
  auto cut = [&](std::vector<std::size_t> ends) { return plan(c, o, 1, {}, 0, {}, ends); };
  REQUIRE_THROWS_AS(cut({1}), std::invalid_argument);
  REQUIRE_THROWS_AS(cut({1, 1, 2}), std::invalid_argument);
  REQUIRE_THROWS_AS(cut({3, 2}), std::invalid_argument);
  REQUIRE_THROWS_AS(cut({2}), std::invalid_argument);
  const auto p = cut({1, 2});
  REQUIRE(p.stages.size() == 2);
  REQUIRE(p.stages.front().barrier_ids.size() == 2);
  REQUIRE(p.stages.back().barrier_ids.size() == 1);
  validate_plan_against_circuit(c, p);
}

TEST_CASE("pack_ready preserves amplitudes on random circuits", "[planner]") {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<double> angle(-3.14159, 3.14159);
  std::uniform_int_distribution<std::uint32_t> qubit(0, 5);
  std::uniform_int_distribution<int> action(0, 4);
  std::bernoulli_distribution barrier(0.25);
  bool saw_reorder = false;
  for (int trial = 0; trial < 32; ++trial) {
    Circuit original;
    original.num_qubits = 6;
    for (std::uint32_t q = 0; q < 6; ++q) {
      original.ops.push_back({GateType::RY, {q}, {angle(rng)}});
    }
    while (original.ops.size() < 32) {
      std::uint32_t a = qubit(rng);
      std::uint32_t b = qubit(rng);
      while (b == a) {
        b = qubit(rng);
      }
      int pick = action(rng);
      if (pick <= 1 && original.ops.size() + 3 <= 32) {
        GateType mid = pick == 0 ? GateType::RZ : GateType::P;
        original.ops.push_back({GateType::CX, {a, b}, {}});
        if (barrier(rng)) {
          original.barriers.push_back({original.ops.size(), {0u}});
        }
        original.ops.push_back({mid, {b}, {angle(rng)}});
        original.ops.push_back({GateType::CX, {a, b}, {}});
      } else if (pick == 2) {
        original.ops.push_back({GateType::SWAP, {a, b}, {}});
      } else if (pick == 3) {
        original.ops.push_back({GateType::H, {a}, {}});
      } else {
        original.ops.push_back({GateType::CX, {a, b}, {}});
      }
      if (barrier(rng)) {
        original.barriers.push_back({original.ops.size(), {0u}});
      }
    }
    auto result = pack_ready(original, 2, 4, 50, {});
    CAPTURE(trial);
    REQUIRE(result.has_value());
    if (result) {
      const auto p = plan(
          result->circuit,
          [] {
            Options o;
            o.block_qubits = 2;
            o.group_qubits = 4;
            return o;
          }(),
          1, {}, 0, {}, result->ends);
      validate_plan_against_circuit(result->circuit, p);
      test::require_amplitudes_close(test::reference_statevector(original),
                                     test::reference_statevector(result->circuit));
      saw_reorder = saw_reorder || !test::circuits_exactly_equal(result->circuit, original);
    }
  }
  REQUIRE(saw_reorder);
}

TEST_CASE("packing respects a frozen prefix and barrier-separated phases", "[planner]") {
  Circuit c;
  c.num_qubits = 4;
  c.ops = {{GateType::H, {2}},
           {GateType::CX, {2, 3}},
           {GateType::P, {3}, {.51}},
           {GateType::CX, {2, 3}}};
  const auto joined = pack_ready(c, 2, 3, 2, {});
  REQUIRE(joined);
  REQUIRE(joined->ends.size() == 1);
  REQUIRE(joined->circuit.ops[2].qubits[0] == 2);
  test::require_amplitudes_close(test::reference_statevector(c),
                                 test::reference_statevector(joined->circuit));
  c.barriers = {{2, {1}}};
  REQUIRE_FALSE(pack_ready(c, 2, 3, 2, {}));
  REQUIRE_FALSE(pack_ready(c, 2, 3, 4, {2}));
  const auto split = pack_ready(c, 2, 3, 3, {1});
  REQUIRE(split);
  REQUIRE(test::circuits_exactly_equal(split->circuit, c));
}

TEST_CASE("projected parities match reference support", "[planner]") {
  auto parity = [](std::uint64_t x) {
    unsigned p = 0;
    while (x) {
      p ^= static_cast<unsigned>(x & 1u);
      x >>= 1;
    }
    return p;
  };
  auto check = [&](const Circuit& c, schedule_cost::Support& support,
                   const std::vector<std::uint64_t>& masks) {
    auto ref = test::reference_statevector(c);
    std::set<unsigned> seen;
    for (std::uint64_t i = 0; i < ref.size(); ++i) {
      if (std::abs(ref[i]) > 1e-10) {
        unsigned code = 0;
        for (std::size_t k = 0; k < masks.size(); ++k)
          code |= parity(i & masks[k]) << k;
        seen.insert(code);
      }
    }
    REQUIRE(seen.size() == (1u << support.image().dimensions(masks)));
  };
  auto add = [](Circuit& c, schedule_cost::Support& support, GateOp op) {
    c.ops.push_back(op);
    support.apply(op);
  };
  std::mt19937 rng(12345);
  std::uniform_int_distribution<int> qubit_dist(0, 4);
  std::uniform_int_distribution<int> gate_dist(0, 5);
  std::uniform_int_distribution<int> mask_dist(0, 31);
  for (int trial = 0; trial < 32; ++trial) {
    Circuit c;
    c.num_qubits = 5;
    schedule_cost::Support support(5);
    add(c, support, {GateType::H, {static_cast<std::uint32_t>(qubit_dist(rng))}});
    for (int g = 0; g < 15; ++g) {
      std::uint32_t a = static_cast<std::uint32_t>(qubit_dist(rng));
      std::uint32_t b = static_cast<std::uint32_t>(qubit_dist(rng));
      while (b == a)
        b = static_cast<std::uint32_t>(qubit_dist(rng));
      switch (gate_dist(rng)) {
      case 0:
        add(c, support, {GateType::H, {a}});
        break;
      case 1:
        add(c, support, {GateType::X, {a}});
        break;
      case 2:
        add(c, support, {GateType::CX, {a, b}});
        break;
      case 3:
        add(c, support, {GateType::CZ, {a, b}});
        break;
      case 4:
        add(c, support, {GateType::S, {a}});
        break;
      default:
        add(c, support, {GateType::SWAP, {a, b}});
        break;
      }
    }
    std::vector<std::uint64_t> masks{static_cast<std::uint64_t>(mask_dist(rng)),
                                     static_cast<std::uint64_t>(mask_dist(rng)),
                                     static_cast<std::uint64_t>(mask_dist(rng))};
    check(c, support, masks);
  }
  {
    Circuit c;
    c.num_qubits = 5;
    schedule_cost::Support support(5);
    add(c, support, {GateType::H, {0}});
    add(c, support, {GateType::CX, {0, 1}});
    check(c, support, {1, 1, 0});
    check(c, support, {0, 0, 0});
    check(c, support, {1, 2, 3});
  }
  {
    Circuit c;
    c.num_qubits = 5;
    schedule_cost::Support support(5);
    check(c, support, {0, 0, 0});
    check(c, support, {0, 31, 21});
  }
}

TEST_CASE("placement follows independent support coordinates across ranks", "[planner]") {
  Circuit c;
  c.num_qubits = 6;
  c.ops = {{GateType::H, {4}}, {GateType::H, {5}}, {GateType::H, {2}}};
  Options o;
  o.block_qubits = 2;
  o.group_qubits = 4;
  NativePlanLimits limits{};
  limits.topology =
      std::make_shared<ClusterTopology>(ClusterTopology::from_rank_nodes({0, 0, 1, 1}));
  auto p = plan(c, o, 4, {}, 0, limits.topology, {2, 3});
  p.config.alias_mode = AliasMode::kOff;
  p.stage_decisions = pauli_orbit::build_stage_decisions(p, {}, 4, ExecutorPolicy::kRoundRobin,
                                                         AliasMode::kOff, limits.topology);
  auto& last = p.stage_decisions[1].schedule;
  last.placement = PlacementMode::kFlat;
  last.placement_bit_count = 0;
  std::vector<schedule_cost::PlacementLoad> loads(2);
  schedule_cost::Support support(6);
  loads[0].image = support.image();
  loads[0].active_groups = 1;
  support.apply(c.ops[0]);
  support.apply(c.ops[1]);
  loads[1].image = support.image();
  loads[1].active_groups = 4;
  loads[1].group_work = 100.;
  CHECK(schedule_cost::busiest_rank(last, loads[1], schedule_cost::owner_bits(p, 1, last)) == 2.);
  const auto path = schedule_cost::placement_path(p, loads, limits);
  REQUIRE(path.size() == 2);
  const auto& next = path[1];
  CHECK(schedule_cost::busiest_rank(next, loads[1], schedule_cost::owner_bits(p, 1, next)) == 1.);
  std::set<int> ranks;
  for (unsigned group : {0u, 2u, 4u, 6u})
    ranks.insert(next.executor(group));
  CHECK(ranks.size() == 4);
  for (std::uint64_t unit = 0; unit < next.unit_count(); ++unit)
    CHECK(next.canonical_unit(next.placed_unit(unit)) == unit);
  last = next;
  validate_plan_for_execute(p, p.layout, o);
  p.source_indices = {0, 1, 1};
  CHECK_THROWS_AS(validate_plan_for_execute(p, p.layout, o), std::invalid_argument);
}

TEST_CASE("paired stages can share an XOR node bit missed by both sweeps", "[planner]") {
  ExecutionPlan p{};
  p.layout = StateLayout(6, 2);
  p.stages.resize(2);
  p.stages[0].inner = {2};
  p.stages[1].inner = {3};
  std::vector<schedule_cost::PlacementLoad> loads(2);
  for (auto& load : loads) {
    for (unsigned q = 2; q < 6; ++q) load.image.rows[q] = 1ull << q;
    load.active_groups = 8;
    load.input_units = 1.;
  }
  // Flat owners use q3 and q2 respectively. Only q4 XOR q5 can be
  // shared without splitting a pair or leaving one node idle.
  const pauli_orbit::Mask pair{(1ull << 4) | (1ull << 5), 0, 0, true};
  const auto place = [&](const ClusterTopology& topology, pauli_orbit::Mask second) {
    NativePlanLimits limits{};
    limits.topology = std::make_shared<ClusterTopology>(topology);
    p.stage_decisions = pauli_orbit::build_stage_decisions(
        p, {pair, second}, 2, ExecutorPolicy::kRoundRobin, AliasMode::kFull, limits.topology);
    return schedule_cost::placement_path(p, loads, limits);
  };
  const auto two_nodes = ClusterTopology::from_rank_nodes({0, 1});
  const auto path = place(two_nodes, pair);
  REQUIRE(path.size() == 2);
  for (std::size_t i = 0; i < path.size(); ++i) {
    REQUIRE(path[i].pair);
    const BlockGroupIterator groups(p.layout, p.stages[i].inner);
    for (BlockId b = 0; b < p.layout.num_blocks(); ++b) {
      const int node = ((b >> 2) ^ (b >> 3)) & 1;
      CHECK(path[i].executor(groups.locate(b).group) == node);
    }
  }
  CHECK(place(two_nodes, {1ull << 5, 0, 0, true}).empty());
  CHECK(place(ClusterTopology::single_node(2), pair).empty());
}

TEST_CASE("overlapping stage frontiers preserve every wire and phase", "[planner]") {
  Circuit c;
  c.num_qubits = 8;
  c.global_phase = .37;
  for (unsigned layer = 0; layer < 3; ++layer) {
    for (unsigned q = 0; q < c.num_qubits; ++q) {
      c.ops.push_back({GateType::RY, {q}, {.3 * (q + 1) + layer}});
      c.ops.push_back({GateType::RZ, {q}, {.14 * q}});
    }
    if (layer != 2)
      for (unsigned q = 7; q; --q)
        c.ops.push_back({GateType::CX, {q - 1, q}});
  }
  bool changed = false;
  for (const auto& sets : layer_candidates(c, 2, 5, 1)) {
    auto order = schedule_layers(c, 2, sets);
    if (!order) continue;
    std::vector<std::size_t> prev(c.num_qubits);
    for (std::size_t i = 0; i < c.ops.size(); ++i) {
      auto j = order->source_indices[i];
      REQUIRE(j < c.ops.size());
      changed |= i != j;
      for (auto q : c.ops[j].qubits) {
        REQUIRE(prev[q] <= j);
        prev[q] = j + 1;
      }
    }
    test::require_amplitudes_close(test::reference_statevector(c),
                                   test::reference_statevector(order->circuit));
  }
  CHECK(changed);
}

}  // namespace
