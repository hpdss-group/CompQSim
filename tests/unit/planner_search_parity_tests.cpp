#include "planner_test_fixture.hpp"

TEST_CASE("plan narrows below kDefaultGroupQubits when wider cuts are infeasible",
          "[planner]") {
  // Regression (C7B, CPU-only): when 22q is infeasible (+inf), plan() must keep
  // shrinking cap below kDefaultGroupQubits (22) down toward minimum.
  compqsim::CircuitBuilder cb(24);
  for (std::uint32_t q = 0; q < 24; ++q) cb.h(q);
  const auto circuit = cb.build();
  compqsim::Options opts;
  opts.block_qubits = 16;
  opts.group_qubits = 0;
  const auto p = compqsim::plan(
      circuit, opts, 1,
      [](const compqsim::ExecutionPlan& candidate) -> double {
        unsigned peak = candidate.config.block_qubits;
        for (const auto& s : candidate.stages) {
          peak = std::max<unsigned>(
              peak, candidate.config.block_qubits + static_cast<unsigned>(s.inner.size()));
        }
        return peak >= compqsim::kDefaultGroupQubits
                   ? std::numeric_limits<double>::infinity()
                   : static_cast<double>(candidate.stages.size());
      },
      22);
  REQUIRE_FALSE(p.stages.empty());
  unsigned peak = p.config.block_qubits;
  for (const auto& s : p.stages) {
    peak = std::max<unsigned>(peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
  }
  CHECK(peak < compqsim::kDefaultGroupQubits);

  // ClusterTopology::valid rejects non-strictly-increasing offsets and bad bijections.
  compqsim::ClusterTopology bad_offsets = compqsim::ClusterTopology::from_rank_nodes({0, 1});
  bad_offsets.node_offsets = {0, 0, 2};
  CHECK_FALSE(bad_offsets.valid());

  compqsim::ClusterTopology bad_map = compqsim::ClusterTopology::single_node(2);
  bad_map.slot_to_rank = {0, 0};
  CHECK_FALSE(bad_map.valid());
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("Balanced workspace planning can trade one extra stage for smaller banks",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 30;
  CircuitBuilder cb(n);
  for (unsigned q = 0; q < n; ++q) cb.ry(.21 + .01 * q, q);
  for (unsigned q = 1; q < n; ++q) cb.cnot(q - 1, q);
  for (unsigned q = 0; q < n; ++q) cb.ry(.37 - .01 * q, q);
  const auto c = cb.build();
  Options options;
  options.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 3156, 56};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::single_node(1));
  auto sel = select_native_layout(c, options, 1, limits);
  consider_layers(c, options, 1, limits, sel);
  auto& p = sel.plan;
  auto& revised = sel.reordered;
  REQUIRE(p.stages.size() == 2);
  const auto peak = compqsim::workspace_shape(p).qubits;
  const auto storage = scratch_units(p);
  SECTION("An explicit width preserves the requested geometry") {
    options.group_qubits = peak;
    consider_balanced_cut(c, options, 1, limits, sel);
    CHECK(p.stages.size() == 2);
    CHECK(compqsim::workspace_shape(p).qubits == peak);
  }
  SECTION("Automatic search keeps complete coverage in a narrower plan") {
    consider_balanced_cut(c, options, 1, limits, sel);
    REQUIRE(revised.has_value());
    validate_plan_for_execute(p, p.layout, options);
    validate_plan_against_circuit(*revised, p);
    CHECK(p.stages.size() == 3);
    CHECK(scratch_units(p) < storage);
    CHECK(p.layout.block_qubits == 16);
    CHECK(compqsim::workspace_shape(p).qubits < peak);
    REQUIRE(p.source_indices.size() == c.ops.size());
    auto indices = p.source_indices;
    std::sort(indices.begin(), indices.end());
    for (std::size_t i = 0; i < indices.size(); ++i) CHECK(indices[i] == i);
  }
}

TEST_CASE("Distributed beam search can widen one bit to reach a balanced cut",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 34;
  CircuitBuilder cb(n);
  std::vector<std::uint32_t> wires;
  for (unsigned q = 0; q < n; ++q) wires.push_back(q);
  for (unsigned q = 0; q < n - 1; ++q) cb.h(q);
  cb.x(n - 1).h(n - 1).barrier(wires);
  for (unsigned q = 0; q < n; ++q) cb.h(q);
  cb.x(n - 1);
  const auto c = cb.build();

  Options options;
  options.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 3156, 56};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));
  auto sel = select_native_layout(c, options, 8, limits);
  auto& p = sel.plan;
  // The initial peak is one bit below the balanced split of 18 high bits.
  REQUIRE(compqsim::workspace_shape(p).qubits == 24);
  REQUIRE(p.stages.size() == 5);
  consider_layers(c, options, 8, limits, sel);
  CHECK(compqsim::workspace_shape(p).qubits == 25);
  CHECK(p.stages.size() == 3);
  validate_plan_for_execute(p, p.layout, options);
  validate_plan_against_circuit(sel.effective_circuit(c), p);
}

TEST_CASE("Distributed layer planning can extend a promising frontier within the rank cap",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 32;
  constexpr int ranks = 8;
  CircuitBuilder cb(n);
  for (unsigned layer = 0; layer <= 6; ++layer) {
    for (unsigned q = 0; q < n; ++q) cb.ry(.2, q).rz(.31, q);
    if (layer < 6)
      for (unsigned q = n - 1; q; --q) cb.cnot(q - 1, q);
  }
  const auto circuit = cb.build();
  Options opts;
  opts.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));

  auto sel = select_native_layout(circuit, opts, ranks, limits);
  auto& p = sel.plan;
  const auto peak = compqsim::workspace_shape(p).qubits;
  REQUIRE(p.stages.size() >= 4);
  consider_layers(circuit, opts, ranks, limits, sel);
  REQUIRE(sel.reordered.has_value());
  validate_plan_against_circuit(sel.effective_circuit(circuit), p);
  CHECK(p.stages.size() <= 3);
  CHECK(compqsim::workspace_shape(p).qubits <= peak + 2);
  CHECK(compqsim::workspace_shape(p).qubits <= n - 3);
  CHECK(compqsim::workspace_shape(p).qubits <= limits.group_cap());

  // An explicit width must bypass the entire automatic search.
  opts.group_qubits = peak;
  auto fixed_sel = select_native_layout(circuit, opts, ranks, limits);
  const auto count = fixed_sel.plan.stages.size();
  consider_layers(circuit, opts, ranks, limits, fixed_sel);
  CHECK_FALSE(fixed_sel.reordered.has_value());
  CHECK(fixed_sel.plan.stages.size() == count);
}

TEST_CASE("first-touch planning narrows the last stage of a paired ring",
          "[planner][schedule-cost][hierarchical]") {
  using namespace compqsim::schedule_cost;
  constexpr unsigned n = 27;
  constexpr int ranks = 8;
  CircuitBuilder cb(n);
  for (unsigned q = 0; q < n; ++q) cb.h(q);
  for (unsigned layer = 0; layer < 2; ++layer) {
    for (unsigned q = 0; q < n; ++q) {
      const auto target = (q + n - 1) % n;
      cb.cnot(q, target).rz(.2, target).cnot(q, target);
    }
    for (unsigned q = 0; q < n; ++q) cb.rx(.3, q);
  }
  const auto circuit = cb.build();
  Options opts;
  opts.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  limits.topology = std::make_shared<compqsim::ClusterTopology>(
      compqsim::ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));

  // Stop immediately before the first-touch search to isolate its effect.
  auto base_sel = select_native_layout(circuit, opts, ranks, limits);
  consider_layers(circuit, opts, ranks, limits, base_sel);
  consider_pairable_width(circuit, opts, ranks, limits, base_sel);
  const auto best_sel = select_native(circuit, opts, ranks, limits);
  const auto& base = base_sel.plan;
  const auto& best = best_sel.plan;
  REQUIRE(base_sel.reordered.has_value());
  REQUIRE(best_sel.reordered.has_value());
  validate_plan_against_circuit(best_sel.effective_circuit(circuit), best);
  validate_plan_for_execute(best, best.layout, opts);
  // Charging the payload evenly over both visits misses this cut.
  // The last boundary moves, but the already reordered gates stay intact.
  REQUIRE_FALSE(base.stages.empty());
  REQUIRE(best.stages.size() == base.stages.size());
  CHECK(best.stages.back().inner.size() < base.stages.back().inner.size());
  CHECK(best.source_indices == base.source_indices);
  CHECK(compqsim::test::circuits_exactly_equal(*base_sel.reordered, *best_sel.reordered));
  TrafficCache prev_cache(*base_sel.reordered), next_cache(*best_sel.reordered);
  const auto prev = estimate(*base_sel.reordered, base, limits, opts, ranks, prev_cache, true);
  const auto now = estimate(*best_sel.reordered, best, limits, opts, ranks, next_cache, true);
  CHECK(now.remote[1] <= prev.remote[1]);
  for (unsigned k : {0u, 1u}) CHECK(now.movement[k] <= prev.movement[k]);

  // The same profitable rewrite must stay disabled under a caller's quota.
  opts.window_host_budget_mb = 65536;
  auto keep_sel = base_sel;
  consider_first_touch(circuit, opts, ranks, limits, keep_sel);
  REQUIRE(keep_sel.plan.stages.size() == base.stages.size());
  CHECK(keep_sel.plan.stages.back().first_op == base.stages.back().first_op);
}

TEST_CASE("schedule_cost::select handles wide native blocks and tight device budgets",
          "[planner][schedule-cost]") {
  using namespace compqsim::schedule_cost;
  {  // Regression (C7A): wide native b=26, n=28, automatic group_qubits=0 with H(27)
    // must not throw before reaching wide cuts up to ceiling=28.
    compqsim::CircuitBuilder cb(28);
    cb.h(27);
    const auto circuit = cb.build();
    compqsim::Options opts;
    opts.codec = "native";
    opts.block_qubits = 26;
    opts.group_qubits = 0;
    compqsim::NativePlanLimits limits{std::uint64_t{32} << 30, 1024};  // ceiling = 28
    const auto p = select(circuit, opts, 1, limits);
    CHECK(p.config.block_qubits == 26);
    CHECK(p.config.group_qubits >= 27);
    CHECK(p.stages.size() == 1);
  }

  {  // Regression (C7B): tight device budget where 22q workspace (32 MiB) cannot fit
    // must narrow below kDefaultGroupQubits (22) to find a feasible plan.
    compqsim::CircuitBuilder cb(24);
    for (std::uint32_t q = 0; q < 24; ++q) cb.h(q);
    const auto circuit = cb.build();
    compqsim::Options opts;
    opts.codec = "native";
    opts.block_qubits = 16;
    opts.group_qubits = 0;
    compqsim::NativePlanLimits limits{std::uint64_t{20} << 20, 1024};  // 20 MiB: fits 20q, rejects 22q
    const auto p = select(circuit, opts, 1, limits);
    REQUIRE_FALSE(p.stages.empty());
    unsigned peak = p.config.block_qubits;
    for (const auto& s : p.stages) {
      peak = std::max<unsigned>(peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
    }
    CHECK(peak < compqsim::kDefaultGroupQubits);
  }
}

TEST_CASE("schedule_cost::select single-layer execution-priced narrow search",
          "[planner][schedule-cost][hierarchical]") {
  using compqsim::ClusterTopology;
  using namespace compqsim::schedule_cost;

  // 32-qubit circuit (b=16) with a heavy sparse prefix on 9 high qubits 16..24
  // before initializing 25..31, followed by 2 sweeps over 16..31 (48 high-qubit
  // touches total). At 2N x 8 (ranks=16), auto-plan at cap=28 packs into 4
  // single-window stages (groups=16 <= ranks=16) and prunes 6-stage plans;
  // probing actual_peak - 1 = 27 admits a 6-stage multi-window plan with
  // strictly lower execution price.
  CircuitBuilder cb(32);
  for (std::uint32_t q = 0; q < 16; ++q) cb.h(q);
  // Block 0 (12 high qubits 16..27): heavy sparse prefix on 16..23 before
  // touching 24..27, then touch 16..27 twice so width=27 cannot pack into 1 stage.
  for (std::uint32_t q = 16; q < 24; ++q) cb.h(q);
  for (int rep = 0; rep < 30; ++rep) {
    for (std::uint32_t q = 16; q < 23; ++q) {
      cb.cnot(q, q + 1).rz(0.35, q + 1).cnot(q, q + 1);
    }
    for (std::uint32_t q = 16; q < 24; ++q) cb.rx(0.41, q);
  }
  for (std::uint32_t q = 24; q < 28; ++q) cb.h(q);
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.21, q);

  // Block 1 (12 high qubits 20..31): touched twice -> 1 stage at 28, 2 at 27.
  for (std::uint32_t q = 28; q < 32; ++q) cb.h(q);
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.23, q);
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.25, q);

  // Block 2 (12 high qubits 16..27): touched twice -> 1 stage at 28, 2 at 27.
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.27, q);
  for (std::uint32_t q = 16; q < 28; ++q) cb.rx(0.29, q);

  // Block 3 (12 high qubits 20..31): 1 stage at 28.
  for (std::uint32_t q = 20; q < 32; ++q) cb.rx(0.31, q);
  const Circuit circuit = cb.build();

  Options opts;
  opts.codec = "native";
  opts.block_qubits = 16;
  opts.group_qubits = 0;
  opts.fidelity_error_budget = 1e-3;

  const auto topo_2n = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes(
          {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}));
  const auto topo_1n = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(16));

  compqsim::NativePlanLimits limits_2n{std::uint64_t{60} << 30, 32};
  limits_2n.topology = topo_2n;
  compqsim::NativePlanLimits limits_1n{std::uint64_t{60} << 30, 32};
  limits_1n.topology = topo_1n;

  const auto peak_width = [](const ExecutionPlan& p) {
    unsigned peak = p.config.block_qubits;
    for (const auto& s : p.stages) {
      peak = std::max<unsigned>(
          peak, p.config.block_qubits + static_cast<unsigned>(s.inner.size()));
    }
    return peak;
  };

  // (1) Explicit group_qubits=28 must NOT trigger the narrow branch.
  Options forced_opts = opts;
  forced_opts.group_qubits = 28;
  const auto forced_2n = select(circuit, forced_opts, 16, limits_2n);
  REQUIRE_FALSE(forced_2n.stages.empty());
  CHECK(peak_width(forced_2n) == 28);

  // (2) 2N multi-node auto-plan triggers the narrow branch and selects a
  // narrower multi-stage plan with strictly lower execution price.
  const auto auto_2n = select(circuit, opts, 16, limits_2n);
  REQUIRE_FALSE(auto_2n.stages.empty());
  CHECK(peak_width(auto_2n) < peak_width(forced_2n));
  CHECK(auto_2n.stages.size() > forced_2n.stages.size());
  {
    TrafficCache q_cur(circuit), q_alt(circuit);
    const auto cur_cost = estimate(circuit, forced_2n, limits_2n, opts, 16, q_cur);
    const auto alt_cost = estimate(circuit, auto_2n, limits_2n, opts, 16, q_alt);
    CHECK(price(alt_cost) < price(cur_cost));
  }

  // (3) 1N single-node topology uses the same unified single-layer search and
  // must achieve execution price <= the explicit cap=28 baseline.
  const auto forced_1n = select(circuit, forced_opts, 16, limits_1n);
  const auto auto_1n = select(circuit, opts, 16, limits_1n);
  REQUIRE_FALSE(auto_1n.stages.empty());
  {
    TrafficCache q_f1(circuit), q_a1(circuit);
    const auto f1_cost = estimate(circuit, forced_1n, limits_1n, opts, 16, q_f1);
    const auto a1_cost = estimate(circuit, auto_1n, limits_1n, opts, 16, q_a1);
    CHECK(price(a1_cost) <= price(f1_cost) + 1e-6);
  }

  // (4) Guard: actual_peak == min_gate_width with single-window exchange
  // must safely skip the narrow probe without throwing or underflowing.
  {
    CircuitBuilder cb_min(26);
    cb_min.cnot(22, 23).h(23).cnot(24, 25).h(25);
    const Circuit c_min = cb_min.build();
    Options min_opts;
    min_opts.codec = "native";
    min_opts.block_qubits = 22;
    min_opts.group_qubits = 0;
    // group_cap() == 24 (200 MiB -> cap 24), while each CNOT/H touches only 1
    // high mixing qubit (min_gate_width == 23). This yields 2 stages of width
    // 23 == min_gate_width with groups = 8 <= ranks = 16.
    compqsim::NativePlanLimits tight_2n{std::uint64_t{200} << 20, 32};
    tight_2n.topology = topo_2n;
    REQUIRE(tight_2n.group_cap() == 24);
    const auto p_min = select(c_min, min_opts, 16, tight_2n);
    REQUIRE(p_min.stages.size() == 2);
    CHECK(peak_width(p_min) == 23);
  }
}
#endif

TEST_CASE("Parity orientation preserves P and RZ phases and respects closed runs",
          "[planner][parity-orientation]") {
  using compqsim::orient_parity_phases;
  for (bool rz : {false, true}) {
    CircuitBuilder cb(4, 1);
    cb.cnot(0, 3);
    if (rz) cb.rz(.73, 3);
    else cb.p(-.51, 3);
    cb.cnot(0, 3).barrier({0, 3}).measure(3, 0);
    auto c = cb.build();
    c.global_phase = .32;
    auto alt = orient_parity_phases(c, 2);
    REQUIRE(alt);
    CHECK(alt->global_phase == c.global_phase);
    CHECK(alt->readout.at(0).qubit == 3);
    CHECK(alt->barriers.at(0).before_op_index == 3);
    CHECK(alt->ops.at(0).qubits.at(1) == 0);
    CHECK(c.ops.at(0).qubits.at(1) == 3);
    for (unsigned bits = 0; bits < 16; ++bits) {
      unsigned state = bits;
      std::complex<double> phase{1., 0.};
      for (const auto& op : alt->ops) {
        const auto bit = (state >> op.qubits.at(0)) & 1u;
        if (op.type == GateType::CX) state ^= bit << op.qubits.at(1);
        else phase *= bit ? compqsim::diagonal_factor_hi(op) : compqsim::diagonal_factor_lo(op);
      }
      const auto parity = (bits ^ (bits >> 3)) & 1u;
      const double angle = rz ? .73 * (double(parity) - .5) : -.51 * parity;
      CHECK(state == bits);
      CHECK(std::abs(phase - std::polar(1., angle)) < 1.e-14);
    }
  }
  const auto fence = CircuitBuilder(4).cnot(0, 3).barrier({3}).p(.3, 3).cnot(0, 3).build();
  const auto wrong = CircuitBuilder(4).cnot(0, 3).p(.3, 0).cnot(0, 3).build();
  const auto open = CircuitBuilder(4).cnot(0, 3).rz(.3, 3).cnot(1, 3).build();
  const auto mixed = CircuitBuilder(4).cnot(0, 3).rx(.3, 3).cnot(0, 3).build();
  const auto local = CircuitBuilder(4).cnot(3, 0).p(.3, 0).cnot(3, 0).build();
  for (const auto* c : {&fence, &wrong, &open, &mixed, &local})
    CHECK_FALSE(orient_parity_phases(*c, 2));
}

TEST_CASE("Parity orientation requires fewer stages and savings without extra traffic or scratch",
          "[planner][parity-orientation]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan base;
  base.layout = compqsim::StateLayout(32, 16);
  base.config.workspace = compqsim::WorkspaceMode::kSingle;
  base.stages.resize(2);
  base.stages[0].inner.resize(8);
  auto trial = base;
  Cost before, after;
  before.work = 100.;
  after.work = 80.;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  trial.stages.pop_back();
  CHECK(prefer_orientation(trial, after, base, before));
  after.work = 97.;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.work = 80.;
  after.movement[0] = .01;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.movement[0] = 0.;
  after.exchange[1] = .01;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  after.exchange[1] = 0.;
  trial.config.workspace = compqsim::WorkspaceMode::kPipeline;
  CHECK_FALSE(prefer_orientation(trial, after, base, before));
  trial.stages[0].inner.resize(7);
  CHECK(prefer_orientation(trial, after, base, before));
}

TEST_CASE("Wide block search respects fixed geometry, codec and budgets",
          "[planner][block-choice]") {
  using namespace compqsim;
  using namespace compqsim::schedule_cost;
  Options o;
  ExecutionPlan p;
  p.layout = StateLayout(36, 16);
  p.config.alias_mode = AliasMode::kOff;
  p.stages.resize(2);
  for (int ranks : {1, 2, 4, 8, 64}) CHECK(allow_block_search(o, ranks, p));
  for (int ranks : {-2, 0, 3, 6}) CHECK_FALSE(allow_block_search(o, ranks, p));
  SECTION("explicit block") { o.block_qubits = 16; }
  SECTION("explicit workspace") { o.group_qubits = 25; }
  SECTION("bounded host") { o.host_memory_budget_mb = 4096; }
  SECTION("bounded window") { o.window_host_budget_mb = 128; }
  SECTION("planar") { o.fidelity_layout = FidelityLayout::kPlanar; }
  SECTION("exact") { o.fidelity_error_budget = 0.; }
  SECTION("raw") { o.codec = "raw"; }
  SECTION("alias") { p.config.alias_mode = AliasMode::kWithinGroupOnly; }
  SECTION("small directory") { p.layout = StateLayout(35, 16); }
  SECTION("single stage") { p.stages.resize(1); }
  CHECK_FALSE(allow_block_search(o, 8, p));
}

TEST_CASE("A coarser cut must save work without moving it into traffic",
          "[planner][block-choice]") {
  using namespace compqsim::schedule_cost;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Cost next{}, base{};
  REQUIRE(cheaper_block(next, 90.0, base, 100.0));  // exactly 10% cheaper
  REQUIRE_FALSE(cheaper_block(next, 91.0, base, 100.0));
  for (double v : {0.0, -1.0, nan, inf})
    REQUIRE_FALSE(cheaper_block(next, v, base, 100.0));
  for (double o : {0.0, -100.0, nan, inf})
    REQUIRE_FALSE(cheaper_block(next, 80.0, base, o));
  SECTION("traffic and gate passes do not increase") {
    Cost n{}, b{};
    n.movement[1] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.exchange[0] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.remote[1] = 1.0;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n = Cost{};
    n.remote[0] = nan;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    b.gate_passes = 2;
    n = Cost{};
    n.gate_passes = 3;
    REQUIRE_FALSE(cheaper_block(n, 80.0, b, 100.0));
    n.gate_passes = 2;
    b.remote = {2.0, 3.0};
    n.remote = {2.0, 1.0};
    REQUIRE(cheaper_block(n, 80.0, b, 100.0));
  }
}

TEST_CASE("Projected work counts input support at each stage cut",
          "[planner][block-choice]") {
  using compqsim::schedule_cost::active_state_passes;
  ExecutionPlan p;
  p.layout = compqsim::StateLayout(36, 16);
  p.stages.resize(2);
  p.stages[0].inner = {31};
  p.stages[1].first_op = 1;
  p.stages[1].inner = {30};
  const auto c = CircuitBuilder(36).h(31).build();
  // First group from |0>, then two groups when q31 is outside the workspace.
  const double one_group = std::ldexp(1., -19);
  CHECK(active_state_passes(c, p) == 3 * one_group);
  p.stages[1].inner = {31};
  CHECK(active_state_passes(c, p) == 2 * one_group);
}

TEST_CASE("Balanced cuts must earn their extra stage without shifting work to the network",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Cost base{};
  base.exchange = {2., 2.};
  auto next = base;
  CHECK(prefer_balanced(next, 95., base, 100.));
  CHECK_FALSE(prefer_balanced(next, 95.000001, base, 100.));
  CHECK_FALSE(prefer_balanced(next, 0., base, 100.));
  CHECK_FALSE(prefer_balanced(next, nan, base, 100.));
  CHECK_FALSE(prefer_balanced(next, 90., base, nan));
  CHECK_FALSE(prefer_balanced(next, 90., base, inf));
  CHECK_FALSE(prefer_balanced(next, inf, base, inf));
  next.exchange = {3., 1.};
  CHECK(prefer_balanced(next, 90., base, 100.));
  next.exchange = {1., 3.};
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  next.exchange = {4., 1.};
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  for (unsigned i : {0u, 1u}) {
    next = base;
    next.movement[i] = 1.;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
    next = base;
    next.remote[i] = 1.;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
    next = base;
    next.exchange[i] = nan;
    CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
  }
  next = base;
  next.gate_passes = 1.;
  CHECK_FALSE(prefer_balanced(next, 90., base, 100.));
}

TEST_CASE("TrafficCache lifecycle enforces immutable circuit binding and rebuild",
          "[planner][traffic-cache-lifecycle]") {
  using namespace compqsim::schedule_cost;
  static_assert(!std::is_default_constructible_v<TrafficCache>);
  static_assert(!std::is_constructible_v<TrafficCache, compqsim::Circuit&&>);
  static_assert(!std::is_copy_constructible_v<TrafficCache>);
  static_assert(!std::is_copy_assignable_v<TrafficCache>);
  static_assert(!std::is_move_constructible_v<TrafficCache>);
  static_assert(!std::is_move_assignable_v<TrafficCache>);

  compqsim::CircuitBuilder b1(8);
  for (std::uint32_t q = 0; q < 8; ++q) b1.h(q);
  for (int r = 0; r < 12; ++r) {
    for (std::uint32_t q = 0; q + 1 < 8; ++q) b1.cnot(q, q + 1);
    b1.rx(0.25, static_cast<std::uint32_t>(r % 8));
  }
  const compqsim::Circuit c1 = b1.build();
  const compqsim::Circuit c2 = c1;  // 独立实例(即使门序列等价也不允许跨实例混用)

  compqsim::Options opt;
  opt.block_qubits = 4;
  opt.group_qubits = 6;
  const auto p_a = compqsim::plan(c1, opt, 2);
  opt.group_qubits = 5;
  const auto p_b = compqsim::plan(c1, opt, 2);

  // 同一不可变电路的不同切分复用 mask_checkpoints / support_checkpoints。
  TrafficCache cache(c1);
  CHECK(cache.bound_to(c1));
  CHECK_FALSE(cache.bound_to(c2));
  const auto masks_a = cache.stage_masks(p_a);
  const auto sup_mid = cache.support_at(c1.ops.size() / 2);
  const std::size_t mask_cps = cache.mask_checkpoints().size();
  const std::size_t sup_cps = cache.support_checkpoints().size();
  REQUIRE(mask_cps > 1);
  REQUIRE(sup_cps > 1);
  const auto* mask_data = cache.mask_checkpoints().data();
  const auto* sup_data = cache.support_checkpoints().data();

  const auto masks_b = cache.stage_masks(p_b);
  (void)cache.support_at(c1.ops.size());
  CHECK(cache.mask_checkpoints().size() == mask_cps);
  CHECK(cache.support_checkpoints().size() == sup_cps);
  CHECK(cache.mask_checkpoints().data() == mask_data);
  CHECK(cache.support_checkpoints().data() == sup_data);

  // 跨电路实例混用必须快速失败(禁止静默 reset 掩盖生命周期错误)。
  CHECK_THROWS_AS(cache.assert_bound(c2), std::logic_error);

  // 对新电路实例重建独立缓存后结果完全一致。
  TrafficCache rebuilt(c2);
  const auto rebuilt_masks_a = rebuilt.stage_masks(p_a);
  const auto rebuilt_masks_b = rebuilt.stage_masks(p_b);
  REQUIRE(rebuilt_masks_a.size() == masks_a.size());
  REQUIRE(rebuilt_masks_b.size() == masks_b.size());
  for (std::size_t i = 0; i < masks_a.size(); ++i) {
    CHECK(rebuilt_masks_a[i].known == masks_a[i].known);
    CHECK(rebuilt_masks_a[i].flip == masks_a[i].flip);
    CHECK(rebuilt_masks_a[i].parity == masks_a[i].parity);
    CHECK(rebuilt_masks_a[i].phase == masks_a[i].phase);
  }
  CHECK(rebuilt.support_at(c2.ops.size() / 2).projected_bits(0) == sup_mid.projected_bits(0));

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
  const compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  const auto cost_a = estimate(c1, p_a, limits, opt, 2, cache);
  const auto cost_b = estimate(c1, p_b, limits, opt, 2, cache);
  CHECK_THROWS_AS(estimate(c2, p_a, limits, opt, 2, cache), std::logic_error);
  const auto rebuilt_a = estimate(c2, p_a, limits, opt, 2, rebuilt);
  const auto rebuilt_b = estimate(c2, p_b, limits, opt, 2, rebuilt);
  CHECK(price(rebuilt_a) == price(cost_a));
  CHECK(price(rebuilt_b) == price(cost_b));
#endif
}

TEST_CASE("SelectedPlan is move-safe and avoids copying when not reordered",
          "[planner][selected-plan-binding]") {
  using compqsim::schedule_cost::SelectedPlan;
  static_assert(std::is_move_constructible_v<SelectedPlan>);
  static_assert(std::is_move_assignable_v<SelectedPlan>);

  compqsim::CircuitBuilder cb(6);
  for (std::uint32_t q = 0; q < 6; ++q) cb.h(q);
  cb.cnot(0, 1).rz(0.2, 1).cnot(0, 1);
  const compqsim::Circuit orig = cb.build();
  compqsim::Options opt;
  opt.block_qubits = 4;
  opt.group_qubits = 5;

  SelectedPlan plain{compqsim::plan(orig, opt, 1), std::nullopt};
  CHECK_FALSE(plain.reordered.has_value());
  CHECK(&plain.effective_circuit(orig) == &orig);
  SelectedPlan moved_plain = std::move(plain);
  CHECK(&moved_plain.effective_circuit(orig) == &orig);

  SelectedPlan with_reordered{compqsim::plan(orig, opt, 1), orig};
  REQUIRE(with_reordered.reordered.has_value());
  const auto* ops_before_move = with_reordered.reordered->ops.data();
  SelectedPlan moved_reordered = std::move(with_reordered);
  REQUIRE(moved_reordered.reordered.has_value());
  CHECK(&moved_reordered.effective_circuit(orig) == &*moved_reordered.reordered);
  CHECK(moved_reordered.reordered->ops.data() == ops_before_move);
}

namespace {
template <class SP, class C, class = void>
struct CanCallEffectiveCircuit : std::false_type {};

template <class SP, class C>
struct CanCallEffectiveCircuit<
    SP, C, std::void_t<decltype(std::declval<SP>().effective_circuit(std::declval<C>()))>>
    : std::true_type {};
}  // namespace

TEST_CASE("SelectedPlan rejects rvalue receiver or rvalue original circuit at compile time",
          "[planner][selected-plan][lifetime]") {
  using compqsim::Circuit;
  using compqsim::schedule_cost::SelectedPlan;
  using compqsim::schedule_cost::TrafficCache;

  static_assert(CanCallEffectiveCircuit<const SelectedPlan&, const Circuit&>::value,
                "lvalue SelectedPlan + lvalue Circuit must compile");
  static_assert(!CanCallEffectiveCircuit<SelectedPlan&&, const Circuit&>::value,
                "rvalue SelectedPlan must not return dangling reference");
  static_assert(!CanCallEffectiveCircuit<const SelectedPlan&&, const Circuit&>::value,
                "const rvalue SelectedPlan must not return dangling reference");
  static_assert(!CanCallEffectiveCircuit<const SelectedPlan&, Circuit&&>::value,
                "rvalue original Circuit must not return dangling reference");
  static_assert(!CanCallEffectiveCircuit<const SelectedPlan&, const Circuit&&>::value,
                "const rvalue original Circuit must not return dangling reference");

  static_assert(!std::is_default_constructible_v<TrafficCache>);
  static_assert(!std::is_copy_constructible_v<TrafficCache>);
  static_assert(!std::is_move_constructible_v<TrafficCache>);
  static_assert(!std::is_constructible_v<TrafficCache, Circuit&&>);
  SUCCEED();
}

TEST_CASE("TrafficCache detects post-bind Circuit mutation under Contract checks",
          "[planner][traffic-cache][lifetime]") {
  compqsim::CircuitBuilder b(4);
  b.h(0);
  b.cnot(0, 1);
  compqsim::Circuit c = b.build();

  compqsim::schedule_cost::TrafficCache cache(c);
  (void)cache.mask_at(c.ops.size());
  (void)cache.support_at(c.ops.size());

  c.ops.push_back(c.ops.front());
  if constexpr (compqsim::kContractChecks) {
    CHECK_THROWS_AS(cache.mask_at(0), std::logic_error);
    CHECK_THROWS_AS(cache.support_at(0), std::logic_error);
    CHECK_THROWS_AS(cache.assert_bound(c), std::logic_error);
  } else {
    CHECK(cache.bound_to(c));
  }
}
