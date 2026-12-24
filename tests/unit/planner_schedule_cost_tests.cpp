#include "planner_test_fixture.hpp"

TEST_CASE("Width alternatives must save scratch without introducing transfers or stages",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan base;
  base.layout = compqsim::StateLayout(32, 16);
  base.config.workspace = compqsim::WorkspaceMode::kSingle;
  base.stages.resize(2);
  base.stages[0].inner.resize(8);
  base.stages[1].inner.resize(11);
  auto trial = base;
  trial.stages[1].inner.resize(8);
  Cost before, after;
  before.work = 4096.;
  after.work = 4130.;
  before.gate_passes = after.gate_passes = 500.;
  CHECK(probe_narrower(base));
  CHECK_FALSE(probe_narrower(trial));
  CHECK(prefer_narrower(trial, after, base, before));
  after.exchange[1] = 1.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.exchange[1] = 0.;
  after.movement[0] = 1.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.movement[0] = 0.;
  after.gate_passes = 900.;
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
  after.gate_passes = 500.;
  trial.stages.pop_back();
  CHECK_FALSE(prefer_narrower(trial, after, base, before));
}

TEST_CASE("A split must repay its extra passes and cannot buy scratch savings with spill",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  ExecutionPlan full;
  full.layout = compqsim::StateLayout(32, 16);
  full.config.workspace = compqsim::WorkspaceMode::kSingle;
  full.stages.resize(1);
  full.stages[0].inner.resize(16);
  auto split = full;
  split.config.workspace = compqsim::WorkspaceMode::kPipeline;
  split.stages[0].inner.resize(8);
  split.stages.resize(4, split.stages.front());
  Cost wide, small;
  wide.work = 55000.;
  wide.gate_passes = 41000.;
  small.work = 83000.;
  small.gate_passes = 27000.;
  CHECK(scratch_units(full) == 2048.);
  CHECK(scratch_units(split) == 16.);
  CHECK(prefer_split(split, small, full, wide));
  small.movement[1] = 1.;
  CHECK_FALSE(prefer_split(split, small, full, wide));
  small.movement[1] = 0.;
  small.work = 104000.;
  CHECK_FALSE(prefer_split(split, small, full, wide));
  small.work = 83000.;
  small.gate_passes = wide.gate_passes;
  CHECK_FALSE(prefer_split(split, small, full, wide));
}

TEST_CASE("Remote alias tie-break needs material savings with no extra pressure",
          "[planner][alias]") {
  using compqsim::schedule_cost::Cost;
  using compqsim::schedule_cost::prefer_remote_savings;
  Cost base, trial;
  base.work = 1000.;
  trial.work = 1100.;
  base.remote = {4., 5.};
  trial.remote = {2., 5.};
  base.exchange = {16., 20.};
  trial.exchange = {8., 20.};
  CHECK(prefer_remote_savings(trial, base));
  auto worse = trial;
  worse.work += 100.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.remote[1] += 1.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.movement[0] += .1;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  worse = trial;
  worse.remote[0] = 3.;
  CHECK_FALSE(prefer_remote_savings(worse, base));
  trial.remote[0] = .25;
  base.remote[0] = .5;
  CHECK_FALSE(prefer_remote_savings(trial, base));
}

TEST_CASE("Pipeline choice counts useful successors per rank, not global state size",
          "[planner][workspace-choice]") {
  using compqsim::schedule_cost::PipelineReuse;
  using compqsim::schedule_cost::Cost;
  PipelineReuse reuse;
  // Many tiny groups and many isolated runs both fail to hide a handoff.
  reuse.observe(1024., 1024., 2.);
  reuse.observe(512., 1., 64.);
  CHECK(reuse.transitions == 0.);
  reuse.observe(32., 2., 8.);
  CHECK(reuse.transitions == 16.);
  Cost single, dual;
  single.work = 2000.;
  dual.work = 100.;
  CHECK_FALSE(reuse.worthwhile(single, dual, 8.));
  reuse.observe(2., 2., 8.);
  CHECK(reuse.worthwhile(single, dual, 8.));
  // A wide peak can erase the exact same useful overlap.
  CHECK_FALSE(reuse.worthwhile(single, dual, 128.));
  for (unsigned k : {0u, 1u}) {
    dual.movement[k] = 1.;
    CHECK_FALSE(reuse.worthwhile(single, dual, 8.));
    dual.movement[k] = 0.;
  }
}

TEST_CASE("First-run pipeline exposes the producer handoff and the last drain") {
  using compqsim::schedule_cost::pipeline_cost;
  CHECK(pipeline_cost(1, 2, 10, 8, true) == 20);
  CHECK(pipeline_cost(4, 2, 10, 8, true) == 68);
  CHECK(pipeline_cost(4, 2, 1, 8, true) == 39.5);
  CHECK(pipeline_cost(4, 2, 1, 8, false) == 42.5);
  using compqsim::schedule_cost::active_run;
  CHECK(active_run(0b1101, 0b1100, 0) == 1);
  CHECK(active_run(0b1101, 0b1001, 0) == 2);
  CHECK(active_run(0b1101, 0b1001, 0b1001) == 4);
  CHECK(active_run(0b1101, 0b1101, 0) == 8);
}

TEST_CASE("Unaffordable cuts do not prune admissible multi-stage plans", "[planner]") {
  CircuitBuilder cb(31);
  for (unsigned layer = 0; layer < 3; ++layer)
    for (unsigned i = 0; i < 31; ++i) cb.ry(.12, i);
  const auto circuit = cb.build();
  const auto p = plan(circuit, Options{}, 1, [](const ExecutionPlan& candidate) {
    return compqsim::workspace_shape(candidate).qubits > 24
               ? std::numeric_limits<double>::infinity() : double(candidate.stages.size());
  }, 31);
  CHECK(compqsim::workspace_shape(p).qubits <= 24);
  CHECK(p.stages.size() > 2);
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("Repacking at the rank limit restores orbit pairs after a layer rewrite",
          "[planner][workspace-choice]") {
  using namespace compqsim::schedule_cost;
  constexpr int ranks = 8;
  CircuitBuilder cb(27);
  for (unsigned layer = 0; layer < 3; ++layer) {
    for (unsigned q = 0; q < 27; ++q) {
      if (layer == 0) {
        cb.h(q);
      } else {
        cb.rx(.31, q);
      }
      if (q >= 4) cb.cnot(q - 4, q).rz(.2, q).cnot(q - 4, q);
    }
  }
  for (unsigned q = 0; q < 27; ++q) cb.rx(.44, q);
  const auto c = cb.build();
  Options o;
  o.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
  using compqsim::ClusterTopology;
  limits.topology = std::make_shared<ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1}));
  auto before_sel = select_native_layout(c, o, ranks, limits);
  consider_layers(c, o, ranks, limits, before_sel);
  auto& before = before_sel.plan;
  auto& rewritten = before_sel.reordered;
  REQUIRE(rewritten.has_value());
  REQUIRE(compqsim::workspace_shape(before).qubits == 24);
  REQUIRE(before.config.alias_mode == compqsim::AliasMode::kOff);

  SECTION("Automatic search can pair groups without starving any rank") {
    auto after_sel = select_native(c, o, ranks, limits);
    const auto& after = after_sel.plan;
    const auto& replacement = after_sel.reordered;
    REQUIRE(replacement.has_value());
    validate_plan_against_circuit(after_sel.effective_circuit(c), after);
    CHECK(compqsim::workspace_shape(after).qubits == 23);
    CHECK(after.stages.size() <= before.stages.size() + 1);
    CHECK(after.config.alias_mode == compqsim::AliasMode::kFull);
    unsigned paired = 0;
    for (const auto& d : after.stage_decisions) {
      if (!d.schedule.pair) continue;
      ++paired;
      CHECK(d.trial_active);
      CHECK(d.schedule.pairs() >= ranks);
    }
    CHECK(paired > 0);
    TrafficCache base(*rewritten), trial(*replacement);
    const auto prev = estimate(*rewritten, before, limits, o, ranks, base, true);
    const auto next = estimate(*replacement, after, limits, o, ranks, trial, true);
    CHECK(next.remote[0] + 1. <= prev.remote[0]);
    CHECK(next.remote[1] <= prev.remote[1]);
  }
  SECTION("Explicit width disables the same repack opportunity") {
    auto keep_sel = before_sel;
    o.group_qubits = 24;
    consider_pairable_width(c, o, ranks, limits, keep_sel);
    const auto& keep = keep_sel.plan;
    CHECK(compqsim::workspace_shape(keep).qubits == 24);
    CHECK(keep.config.alias_mode == before.config.alias_mode);
    CHECK(keep.source_indices == before.source_indices);
    REQUIRE(rewritten.has_value());
    validate_plan_against_circuit(*rewritten, keep);
  }
}

TEST_CASE("Final native cut only uses a second bank for sustained overlap",
          "[planner][workspace-choice]") {
  using compqsim::WorkspaceMode;
  const auto choose = [](unsigned n, unsigned width, unsigned ranks, unsigned actual) {
    CircuitBuilder cb(n);
    for (unsigned layer = 0; layer < 3; ++layer)
      for (unsigned q = 0; q < n; ++q) cb.ry(.27, q);
    const auto circuit = cb.build();
    Options options;
    options.group_qubits = width;
    auto p = compqsim::schedule_cost::select(circuit, options, ranks, {60ull << 30, 32, 16});
    compqsim::validate_plan_against_circuit(circuit, p);
    REQUIRE(p.config.group_qubits == width);
    REQUIRE(compqsim::workspace_shape(p).qubits == actual);
    return p.config.workspace;
  };
  // Same qubits, different per-rank opportunities and scratch costs.
  CHECK(choose(32, 22, 2, 22) == WorkspaceMode::kSingle);
  CHECK(choose(32, 24, 2, 24) == WorkspaceMode::kPipeline);
  // A 30-bit cap gives a 28-bit bank here. More ranks split the
  // same groups into shorter local runs, so the decision can change.
  CHECK(choose(32, 30, 2, 28) == WorkspaceMode::kPipeline);
  CHECK(choose(32, 30, 4, 28) == WorkspaceMode::kSingle);
}

TEST_CASE("Only the final bank choice is revised for a costly handoff",
          "[planner][workspace-choice]") {
  CircuitBuilder cb(32);
  for (unsigned layer = 0; layer < 3; ++layer)
    for (unsigned q = 0; q < 32; ++q) cb.ry(.27, q);
  const auto circuit = cb.build();
  Options options;
  options.group_qubits = 24;
  const auto check = [&](int ranks, double exchange, compqsim::WorkspaceMode expected) {
    compqsim::NativePlanLimits limits{60ull << 30, 32, 16};
    limits.exchange_multiplier = exchange;
    const auto before = compqsim::schedule_cost::select(circuit, options, ranks, limits);
    REQUIRE(before.config.workspace == compqsim::WorkspaceMode::kPipeline);
    auto chosen_sel = compqsim::schedule_cost::select_native(circuit, options, ranks, limits);
    const auto& chosen = chosen_sel.plan;
    CHECK_FALSE(chosen_sel.reordered.has_value());
    CHECK(&chosen_sel.effective_circuit(circuit) == &circuit);
    CHECK(chosen.config.workspace == expected);
    CHECK(chosen.config.alias_mode == before.config.alias_mode);
    CHECK(chosen.config.codec_batch_cap == before.config.codec_batch_cap);
    REQUIRE(chosen.stages.size() == before.stages.size());
    for (std::size_t i = 0; i < chosen.stages.size(); ++i) {
      CHECK(chosen.stages[i].first_op == before.stages[i].first_op);
      CHECK(chosen.stages[i].last_op == before.stages[i].last_op);
      CHECK(chosen.stages[i].inner == before.stages[i].inner);
    }
    validate_plan_against_circuit(circuit, chosen);
  };
  check(1, 100., compqsim::WorkspaceMode::kPipeline);
  check(2, 1., compqsim::WorkspaceMode::kPipeline);
  check(4, 1., compqsim::WorkspaceMode::kPipeline);
  check(4, 100., compqsim::WorkspaceMode::kSingle);
  check(8, 1., compqsim::WorkspaceMode::kSingle);
}

TEST_CASE("Compact codec scratch requires small support at every stage", "[planner][compact]") {
  using compqsim::schedule_cost::select;
  Options o;
  o.group_qubits = 22;
  const auto choose = [&](const compqsim::Circuit& c) {
    return select(c, o, 1, {8ull << 30, 32});
  };
  const auto small = CircuitBuilder(28).h(0).h(1).h(2).build();
  const auto p = choose(small);
  REQUIRE(p.config.workspace == compqsim::WorkspaceMode::kSingle);
  CHECK(p.config.codec_batch_cap == 8);
  CHECK(choose(CircuitBuilder(28).h(0).h(1).h(2).h(3).build()).config.codec_batch_cap == 0);

  // Expand and uncompute. Even though the final state is |0>, an earlier
  // stage must persist a wide superposition.
  CircuitBuilder cb(28);
  for (unsigned q = 0; q < 28; ++q) cb.h(q);
  for (unsigned q = 0; q < 28; ++q) cb.h(q);
  const auto expanded = choose(cb.build());
  REQUIRE(expanded.stages.size() > 1);
  CHECK(expanded.config.codec_batch_cap == 0);
  o.fidelity_error_budget = 0.;
  CHECK(choose(small).config.codec_batch_cap == 0);
}

TEST_CASE("Tight scratch and exact persistence use one shared scheduling decision", "[planner]") {
  CircuitBuilder cb(24);
  cb.h(0);
  const auto circuit = cb.build();
  Options o;
  o.group_qubits = 22;
  const auto forced = compqsim::schedule_cost::select(circuit, o, 3, {0, 0});
  CHECK(forced.config.workspace == compqsim::WorkspaceMode::kSingle);
  o.fidelity_error_budget = 1e-14;
  const auto p = plan(circuit, o, 1);
  compqsim::schedule_cost::TrafficCache quotes(circuit);
  const auto bank = std::uint64_t{8} << compqsim::workspace_shape(p).qubits;
  const auto cost = compqsim::schedule_cost::estimate(circuit, p, {bank, 0}, o, 1, quotes);
  CHECK(cost.workspace == compqsim::WorkspaceMode::kSingle);
  // The only two nonzero amplitudes do not exempt any block from Raw persistence.
  CHECK(cost.movement[0] == 8.);
  CHECK(cost.movement[1] == 8.);
}

TEST_CASE("Resident plans use one bank and agree on the execution mode", "[planner]") {
  CircuitBuilder cb(27);
  for (unsigned i = 0; i < 27; ++i) cb.ry(.38, i);
  const auto circuit = cb.build();
  const Options o;
  auto p = compqsim::schedule_cost::select(circuit, o, 1, {8ull << 30, 32});
  REQUIRE(p.stages.size() == 1);
  CHECK(p.config.workspace == compqsim::WorkspaceMode::kSingle);
  p.config.workspace = static_cast<compqsim::WorkspaceMode>(255);
  CHECK_THROWS_AS(compqsim::validate_plan_for_execute(p, p.layout, o), std::invalid_argument);
}

TEST_CASE("Native search compares resident and streamed plans within per-rank memory", "[planner]") {
  for (unsigned n : {26u, 31u, 32u, 35u}) {
    CircuitBuilder cb(n);
    for (unsigned layer = 0; layer < 4; ++layer)
      for (unsigned i = 0; i < n; ++i) cb.ry(.12, i);
    const auto circuit = cb.build();
    const auto bank = std::uint64_t{8} << n;
    const auto choose = [&](std::uint64_t bytes, int ranks) {
      auto p = compqsim::schedule_cost::select(circuit, Options{}, ranks, {bytes, 32});
      compqsim::validate_plan_against_circuit(circuit, p);
      return compqsim::workspace_shape(p).qubits;
    };
    CHECK(choose(bank * 3 / 2, 1) == n);
    CHECK(choose(bank - 1, 1) < n);
    CHECK(choose(bank * 2, 2) <= n - 1);
    CHECK(choose(bank * 2, 3) <= n - 2);
  }
}

TEST_CASE("Single-bank plans cannot claim overlap even with consecutive active groups", "[planner]") {
  CircuitBuilder cb(32);
  for (unsigned i = 0; i < 32; ++i) cb.ry(0.313, i);
  // Fill both stages to peak width so the second bank cannot be folded
  // before dense output is produced.
  for (unsigned i = 16; i < 28; ++i) cb.ry(0.23, i);
  const auto circuit = cb.build();
  Options options;
  options.group_qubits = 30;
  for (unsigned ranks : {1u, 2u, 3u}) {
    const auto p = plan(circuit, options, ranks);
    const auto bank = std::uint64_t{8} << compqsim::workspace_shape(p).qubits;
    compqsim::schedule_cost::TrafficCache quotes(circuit);
    const auto estimate = [&](std::uint64_t room) {
      return compqsim::schedule_cost::estimate(circuit, p, {room, 0}, options, ranks, quotes);
    };
    CHECK_FALSE(std::isfinite(estimate(bank - 1).work));
    CHECK(std::isfinite(estimate(bank).work));
    CHECK(estimate(2 * bank - 1).workspace == compqsim::WorkspaceMode::kSingle);
    const auto dual = estimate(2 * bank + (std::uint64_t{8} << 32));
    CHECK(dual.workspace == compqsim::WorkspaceMode::kPipeline);
    CHECK(estimate(2 * bank - 1).work > dual.work);
    // Two workspaces physically fit but leave no room for dense packets.
    CAPTURE(ranks);
    CHECK(estimate(2 * bank).workspace == compqsim::WorkspaceMode::kSingle);
  }
}
#endif

TEST_CASE("Local aliases span multiple grid rows without reserving an entire wide owner", "[planner]") {
  using namespace compqsim::pauli_orbit;
  for (unsigned inner : {15u, 16u, 17u, 20u}) {
    ExecutionPlan p;
    p.layout = compqsim::StateLayout(17 + inner, 16);
    p.stages.resize(2);
    p.stages.front().inner = {16};
    auto& wide = p.stages.back().inner;
    for (unsigned q = 16; q < 16 + inner; ++q) wide.push_back(q);
    const auto flip = std::uint64_t{1} << (15 + inner);
    const std::vector<Mask> masks{{flip, 0, 0, true}, {flip, 0, 0, true}};
    for (int ranks : {1, 2, 3}) {
      const auto decision = decide_stage_schedule(
          p.layout, wide, masks.back(), ranks, compqsim::ExecutorPolicy::kRoundRobin,
          compqsim::AliasMode::kFull);
      CHECK(decision.trial_active);
      CHECK_FALSE(decision.schedule.pair);
      CHECK(decision.slot_xor == (flip >> 16));
      p.stage_decisions = build_stage_decisions(p, masks, ranks,
                                                compqsim::ExecutorPolicy::kRoundRobin,
                                                compqsim::AliasMode::kFull);
      const auto req = alias_workspace_requirement(p, p.stage_decisions,
                                                   compqsim::workspace_shape(p));
      const auto groups0 = std::uint64_t{1} << inner;
      const auto pairs0 = groups0 / 2;
      const bool stage0_pairs = pairs0 >= static_cast<std::uint64_t>(ranks);
      CHECK(req.slots == (std::size_t{1} << inner));
      CHECK(req.owner_snapshot == stage0_pairs);
      CHECK(req.storage_blocks == (stage0_pairs ? 2u : 1u));
      CHECK(req.reload_blocks == (stage0_pairs ? req.slots : 0u));
    }
  }
}

TEST_CASE("Alias admission reserves owners and only later reloads across ranks", "[planner]") {
  using namespace compqsim::pauli_orbit;
  ExecutionPlan p;
  p.layout = compqsim::StateLayout(22, 16);
  p.stages.resize(3);
  p.stages[0].inner = {16};
  p.stages[1].inner = {16, 17, 18};
  p.stages[2].inner = {16, 17, 18, 19};
  const auto workspace = compqsim::workspace_shape(p);
  std::vector<Mask> masks{{1u << 18, 0, 0, true}, {1u << 16, 0, 0, true}};
  const auto requirement_for = [&](int ranks, const std::vector<Mask>& ms) {
    p.stage_decisions = build_stage_decisions(p, ms, ranks,
                                              compqsim::ExecutorPolicy::kRoundRobin,
                                              compqsim::AliasMode::kFull);
    return alias_workspace_requirement(p, p.stage_decisions, workspace);
  };
  const auto single = requirement_for(1, masks);
  CHECK(single.slots == 8);
  CHECK(single.owner_snapshot);
  CHECK(single.storage_blocks == 2);
  CHECK(single.reload_blocks == 16);
  for (unsigned ranks : {2, 3, 5}) {
    const auto remote = requirement_for(static_cast<int>(ranks), masks);
    // Stage 0 has 32 groups (16 pairs >= ranks): all ranks pair on stage 0
    // (not limited by ceil(groups/R)), while Stage 1 always has in-group
    // local pairs (storage = 1).
    const bool stage0_pairs = 16u >= ranks;
    CHECK(remote.slots == 8);
    CHECK(remote.owner_snapshot == stage0_pairs);
    CHECK(remote.storage_blocks == (stage0_pairs ? 2u : 1u));
    CHECK(remote.reload_blocks == 16);
  }
  const std::vector<Mask> cross_only{{1u << 18, 0, 0, true}, {}};
  for (unsigned ranks : {2, 3, 5}) {
    const auto remote = requirement_for(static_cast<int>(ranks), cross_only);
    const bool stage0_pairs = 16u >= ranks;
    CHECK(remote.slots == (stage0_pairs ? 2u : 0u));
    CHECK(remote.owner_snapshot == stage0_pairs);
    CHECK(remote.storage_blocks == (stage0_pairs ? 2u : 0u));
    CHECK(remote.reload_blocks == (stage0_pairs ? 16u : 0u));
  }
  masks = {{}, {}, {1u << 17, 0, 0, true}};
  const auto last = requirement_for(2, masks);
  CHECK(last.slots == 16);
  CHECK_FALSE(last.owner_snapshot);
  CHECK(last.storage_blocks == 1);
  CHECK(last.reload_blocks == 0);
}

TEST_CASE("First-run scheduling prices movement and work on one scale") {
  using namespace compqsim::schedule_cost;
  CHECK(price({100, {0, 0}}) == 100.);
  CHECK(price({100, {1, 2}}) == 130.);
  CHECK(price({120, {0, 0}}) < price({100, {1, 2}}));
  CHECK(price({100, {0, 0}, 0., compqsim::WorkspaceMode::kAuto, {1, 2}}) == 130.);
  CHECK(wide_price({80., {}, 40., compqsim::WorkspaceMode::kAuto, {1., 1.}}, {100., {}, 30.}) >
        price({100., {}, 30.}));
}

TEST_CASE("Wide cuts must pay for extra gate traffic on newly active groups", "[planner]") {
  using namespace compqsim::schedule_cost;
  const Cost streamed{100., {}, 30.};
  CHECK(wide_price({96., {}, 40.}, streamed) > price(streamed));
  CHECK(wide_price({93., {}, 40.}, streamed) < price(streamed));
  CHECK(wide_price({80., {}, 40.}, streamed) < price(streamed));
  CHECK(wide_price({99., {}, 25.}, streamed) == 99.);
  CHECK(wide_price({80., {1., 1.}, 40.}, streamed) > price(streamed));
}

TEST_CASE("Capacity counts scratch separately and spills are paid on transfer", "[planner]") {
  const compqsim::NativePlanLimits small{0, 32}, full{64ull << 30, 32};
  CHECK(small.group_cap() == 22);
  CHECK(full.group_cap() == 33);
  for (unsigned width : {24u, 29u, 31u, 32u, 35u, 60u}) {
    const auto bytes = std::uint64_t{8} << width;
    const compqsim::NativePlanLimits exact{bytes, 32}, short_one{bytes - 1, 32};
    CHECK(exact.group_cap() == width);
    CHECK(short_one.group_cap() == width - 1);
  }
  compqsim::schedule_cost::Residency pool;
  CHECK(pool.advance(8, 2, 10, 0) == 0);
  CHECK(pool.advance(8, 2, 10, 0) == 0);
  CHECK(pool.advance(8, 2, 8, 0) == 2);
  CHECK(pool.advance(0, 0, 12, 0) == 2);
  CHECK(pool.advance(0, 0, 12, 16) == 4);
  CHECK(pool.on_host == 0);
}

TEST_CASE("First-run support projects affine constraints onto storage blocks") {
  using namespace compqsim::schedule_cost;
  Support state(32);
  const auto feed = [&](const Circuit& c) {
    for (const auto& g : c.ops) state.apply(g);
    return state.shape(16);
  };
  const auto pair = feed(CircuitBuilder(32).h(0).cnot(0, 17).cnot(17, 31).build());
  CHECK(pair.block_bits == 1);
  CHECK(pair.within_bits == 0);
  CHECK(pair.real);
  CHECK(state.projected_bits(1ull | (1ull << 17)) == 1);
  CHECK(state.projected_bits(1ull | (1ull << 17) | (1ull << 31)) == 0);
  const double pi = std::acos(-1.);
  const auto reset = feed(CircuitBuilder(32).cnot(17, 31).cnot(0, 17).u3(pi/2, 0., pi, 0).build());
  CHECK(reset.block_bits + reset.within_bits == 0);
  const auto rotation = feed(CircuitBuilder(32).ry(0.31, 1).swap(1, 21).build());
  CHECK(rotation.block_bits == 1);
  CHECK(rotation.within_bits == 0);
  CHECK(rotation.log_variance > 0.);
  CHECK(rotation.real);
  const auto phased = feed(CircuitBuilder(32).rz(0.7, 21).build());
  CHECK_FALSE(phased.real);
  CHECK(phased.block_bits == 1);
  Support broadcast(32);
  for (const auto& op : CircuitBuilder(32).h(0).h(1).cnot(0, 1).build().ops)
    broadcast.apply(op);
  CHECK(broadcast.shape(2).constant);
  CHECK_FALSE(broadcast.shape(3).constant);
}

TEST_CASE("Packet pages account for rank ownership, workspace and pool reuse", "[planner]") {
  const compqsim::schedule_cost::PacketModel model{.001};
  const auto slot = static_cast<std::uint64_t>(model.estimate({0, 16, true}, 16, false, false, true).group);
  const auto room = 8 * slot;
  CHECK(model.allow_pages({0, room}, 0, 8));
  CHECK(model.allow_pages({room, room}, room, 8));
  CHECK_FALSE(model.allow_pages({room, room}, room - 1, 8));
  CHECK_FALSE(model.allow_pages({0, room}, 0, 16));
  CHECK_FALSE(model.allow_pages({room, room - 1}, 0, 1));
}

TEST_CASE("First-run footprint separates slots and replaceable packets") {
  using namespace compqsim::schedule_cost;
  const PacketModel model{1e-4};
  const auto one = model.estimate({0, 0, true}, 27, false, false, false);
  CHECK(one.resident > 0.);
  CHECK(one.temporary == 0.);
  CHECK(model.estimate({1, 0, true}, 27, true, true, true).temporary > 0.);
  const auto dense = model.estimate({16, 16, false}, 27, false, false, false);
  const auto real = model.estimate({16, 16, true}, 27, false, false, false);
  const auto paired = model.estimate({16, 16, false}, 27, true, true, false);
  CHECK(real.resident < dense.resident);
  CHECK(paired.resident * 2 == dense.resident);
}

TEST_CASE("A plan objective can move a cut within an unchanged width") {
  Options opts;
  opts.block_qubits = 16;
  opts.group_qubits = 24;
  CircuitBuilder cb(32);
  for (unsigned q = 16; q < 32; ++q) cb.h(q).rz(.125, 0);
  const auto input = cb.build();
  const auto pick = [&](std::size_t target) {
    return plan(input, opts, 1, [=](const ExecutionPlan& candidate) {
      return candidate.stages.size() == 2 && candidate.stages.front().last_op == target ? 0. : 1.;
    });
  };
  CHECK(pick(15).stages.front().last_op == 15);
  CHECK(pick(16).stages.front().last_op == 16);
}

TEST_CASE("Large native plans balance the tail at fixed stage count", "[planner]") {
  Options opt;
  opt.block_qubits = 16;
  opt.group_qubits = 30;
  CircuitBuilder builder(34);
  builder.rz(0.1, 33);
  for (unsigned q = 16; q < 34; ++q) builder.h(q);
  const auto circuit = builder.cnot(33, 0).build();
  const auto score = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto balanced = plan(circuit, opt, 1, score);
  REQUIRE(balanced.stages.size() == 2);
  CHECK(balanced.stages[0].inner.size() == 9);
  CHECK(balanced.stages[1].inner.size() == 9);
  CHECK(balanced.stages[0].first_op == 0);
  CHECK(balanced.stages.back().last_op == circuit.ops.size());
  CHECK(plan(CircuitBuilder(34).z(32).build(), opt, 1, score).stages.size() == 1);
  CHECK(plan(CircuitBuilder(34).id(33).build(), opt, 1, score).stages.empty());
  const auto greedy = plan(circuit, opt, 2);
  REQUIRE(greedy.stages.size() == 2);
  CHECK(greedy.stages.front().inner.size() == 14);
  CHECK(greedy.stages.back().inner.size() == 4);
}

TEST_CASE("Native group planning depends on the workspace, not the full-state bit count", "[planner]") {
  Options opt;
  opt.block_qubits = 16;
  opt.group_qubits = 30;
  for (unsigned n : {35u, 36u, 40u, 48u, 60u, 63u}) {
    CircuitBuilder builder(n);
    for (unsigned q = n - 18; q < n; ++q) builder.h(q);
    const auto p = plan(builder.build(), opt, 1, [](const ExecutionPlan&) { return 1.; });
    REQUIRE(p.stages.size() == 2);
    for (const auto& stage : p.stages) {
      REQUIRE(stage.inner.size() == 9);
      const compqsim::BlockGroupIterator it(p.layout, stage.inner);
      const auto last = it.block_id(it.group_count() - 1, it.blocks_per_group() - 1);
      CHECK(last == p.layout.num_blocks() - 1);
    }
    CHECK(p.stages.back().inner.back() == n - 1);
  }
}


TEST_CASE("An in-memory plan can split when sparse groups cost less", "[planner]") {
  CircuitBuilder builder(27);
  for (unsigned q = 16; q < 27; ++q) builder.h(q);
  builder.barrier({16, 26});
  for (unsigned q = 16; q < 27; ++q) builder.h(q);
  const auto c = builder.build();
  Options opt;
  const auto sparse = [](const ExecutionPlan& p) {
    return p.stages.size() == 4 ? 0. : 1.;
  };
  const auto dense = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto one = plan(c, opt, 1, dense, 30);
  REQUIRE(one.stages.size() == 1);
  CHECK(one.stages.front().inner.size() == 11);
  const auto split = plan(c, opt, 1, sparse, 30);
  REQUIRE(split.stages.size() == 4);
  for (const auto& s : split.stages) CHECK(s.inner.size() < 11);
  const auto capped = plan(c, opt, 1, dense, 23);
  for (const auto& s : capped.stages) CHECK(s.inner.size() <= 7);
  opt.group_qubits = 27;
  CHECK(plan(c, opt, 1, sparse, 30).stages.size() == 1);
}

TEST_CASE("Adaptive widths leave enough groups for peers without changing explicit caps",
          "[planner][distributed]") {
  CircuitBuilder cb(32);
  for (unsigned q = 16; q < 32; ++q) cb.h(q);
  const auto c = cb.build();
  Options opt;
  const auto score = [](const ExecutionPlan& p) { return double(p.stages.size()); };
  const auto p = plan(c, opt, 5, score, 30);
  CHECK(p.config.group_qubits == 29);
  for (const auto& stage : p.stages)
    CHECK(compqsim::BlockGroupIterator(p.layout, stage.inner).group_count() >= 5);
  CHECK(plan(c, opt, 5, score, 25).config.group_qubits == 25);
  opt.group_qubits = 23;
  CHECK(plan(c, opt, 5, score, 30).config.group_qubits == 23);
}

