#include "planner_test_fixture.hpp"

TEST_CASE("Traffic forecast follows the round-robin owner across cuts", "[planner][distributed]") {
  using compqsim::schedule_cost::moved_fraction;
  // Compare the bit formula to actual owner changes, including short groups.
  for (unsigned ranks : {1u, 2u, 4u, 8u})
    for (unsigned a = 0; a < 16; ++a)
      for (unsigned b = 0; b < 16; ++b) {
        const auto owner = [&](unsigned mask, unsigned id) {
          unsigned group = 0;
          for (unsigned bit = 1; mask; bit <<= 1, mask &= mask - 1)
            if (id & (mask & -mask)) group |= bit;
          return group % ranks;
        };
        unsigned moved = 0;
        for (unsigned id = 0; id < 16; ++id) moved += owner(a, id) != owner(b, id);
        CHECK(moved_fraction(a, b, ranks) == moved / 16.);
      }
}

TEST_CASE("TrafficCache checkpoints and prior-keyed quotes match uncached evaluation",
          "[planner]") {
  using namespace compqsim::schedule_cost;
  CircuitBuilder builder(8);
  builder.h(2);
  // Six-gate cycle returning the Pauli mask on qubits {0,1} to its start
  // state, so H/CNOT/RY keep the mask known across every checkpoint.
  const auto filler = [&builder](unsigned cycles) {
    for (unsigned i = 0; i < cycles; ++i)
      builder.h(0).cnot(0, 1).ry(0.21, 0).ry(0.37, 1).cnot(0, 1).h(0);
  };
  filler(100);
  builder.h(3).cnot(5, 0);
  filler(5);
  builder.h(4);
  filler(5);
  const Circuit circuit = builder.build();
  REQUIRE(circuit.ops.size() == 664);

  Options opts;
  opts.block_qubits = 2;
  opts.group_qubits = 3;
  const ExecutionPlan p = plan(circuit, opts, 1);
  REQUIRE(p.stages.size() == 3);
  CHECK(p.stages[0].inner == std::vector<std::uint32_t>({2}));
  CHECK(p.stages[1].inner == std::vector<std::uint32_t>({3}));
  CHECK(p.stages[1].first_op == 601);
  CHECK(p.stages[1].last_op == 633);
  CHECK(p.stages[2].inner == std::vector<std::uint32_t>({4}));

  TrafficCache quotes(circuit);
  const auto cached_masks = quotes.stage_masks(circuit, p);
  const auto reference_masks = compqsim::pauli_orbit::stage_masks(circuit, p);
  REQUIRE(cached_masks.size() == reference_masks.size());
  for (std::size_t i = 0; i < cached_masks.size(); ++i) {
    CHECK(cached_masks[i].flip == reference_masks[i].flip);
    CHECK(cached_masks[i].parity == reference_masks[i].parity);
    CHECK(cached_masks[i].phase == reference_masks[i].phase);
    CHECK(cached_masks[i].known == reference_masks[i].known);
  }

  for (std::size_t at :
       {std::size_t{0}, std::size_t{63}, std::size_t{64}, std::size_t{255}, std::size_t{256},
        std::size_t{400}, std::size_t{650}}) {
    Support reference(static_cast<unsigned>(circuit.num_qubits));
    for (std::size_t i = 0; i < at; ++i) reference.apply(circuit.ops[i]);
    const Support cached = quotes.support_at(circuit, at);
    const auto cached_shape = cached.shape(p.layout.block_qubits);
    const auto reference_shape = reference.shape(p.layout.block_qubits);
    CHECK(cached_shape.block_bits == reference_shape.block_bits);
    CHECK(cached_shape.within_bits == reference_shape.within_bits);
    CHECK(cached_shape.real == reference_shape.real);
    CHECK(cached_shape.constant == reference_shape.constant);
    CHECK(cached_shape.log_mean == reference_shape.log_mean);
    CHECK(cached_shape.log_variance == reference_shape.log_variance);
    for (const std::uint64_t hidden :
         std::vector<std::uint64_t>{std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                                    std::uint64_t{3},
                                    (std::uint64_t{1} << 2) | (std::uint64_t{1} << 3) |
                                        (std::uint64_t{1} << 5),
                                    (std::uint64_t{1} << 8) - 1}) {
      unsigned cached_total = 0;
      unsigned reference_total = 0;
      CHECK(cached.projected_bits(hidden, &cached_total) ==
            reference.projected_bits(hidden, &reference_total));
      CHECK(cached_total == reference_total);
    }
  }

#if COMPQSIM_TESTS_HAS_HIP
  // The shared stage [601, 633) selects on qubit 5. In p the preceding
  // inner mask is {2}; inserting an empty inner-{5} stage before it makes
  // plan_b's preceding mask {2, 5}, so the quote for that stage must not
  // be reused across the two plans.
  ExecutionPlan plan_b = p;
  Stage preceding;
  preceding.first_op = p.stages[1].first_op;
  preceding.last_op = p.stages[1].first_op;
  preceding.inner = {5};
  plan_b.stages.insert(plan_b.stages.begin() + 1, preceding);
  REQUIRE(plan_b.stages.size() == 4);
  CHECK(plan_b.stages[2].first_op == p.stages[1].first_op);
  CHECK(plan_b.stages[2].last_op == p.stages[1].last_op);
  CHECK(plan_b.stages[2].inner == p.stages[1].inner);

  Options estimate_options = opts;
  estimate_options.fidelity_error_budget = 1e-12;
  const compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  const auto shared_a = estimate(circuit, p, limits, estimate_options, 1, quotes);
  const auto shared_b = estimate(circuit, plan_b, limits, estimate_options, 1, quotes);
  TrafficCache fresh_a_quotes(circuit);
  const auto fresh_a = estimate(circuit, p, limits, estimate_options, 1, fresh_a_quotes);
  TrafficCache fresh_b_quotes(circuit);
  const auto fresh_b = estimate(circuit, plan_b, limits, estimate_options, 1, fresh_b_quotes);

  const auto check_same = [](const Cost& actual, const Cost& expected) {
    CHECK(actual.work == expected.work);
    CHECK(actual.gate_passes == expected.gate_passes);
    CHECK(actual.movement[0] == expected.movement[0]);
    CHECK(actual.movement[1] == expected.movement[1]);
    CHECK(actual.exchange[0] == expected.exchange[0]);
    CHECK(actual.exchange[1] == expected.exchange[1]);
    CHECK(actual.workspace == expected.workspace);
  };
  check_same(shared_a, fresh_a);
  check_same(shared_b, fresh_b);

  const std::uint64_t shared_inner = std::uint64_t{1} << 3;
  CHECK(quotes.quotes.count(TrafficKey{601, 633, shared_inner, std::uint64_t{1} << 2}) == 1);
  CHECK(quotes.quotes.count(TrafficKey{601, 633, shared_inner,
                                       (std::uint64_t{1} << 2) | (std::uint64_t{1} << 5)}) == 1);
#endif
}

TEST_CASE("placement selection requires the top outer bits in prior inner",
          "[planner][hierarchical]") {
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const std::uint64_t all = ~std::uint64_t{0};
  const std::uint64_t outer = bit(5) | bit(3) | bit(1);

  // Rank-contiguous selection is topology-independent: with all top outer
  // bits already touched it wins even without a topology.
  CHECK(compqsim::select_stage_placement(outer, all, 8, nullptr) ==
        PlacementMode::kRankContiguous);
  const auto single = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(8));
  CHECK(compqsim::select_stage_placement(outer, all, 8, single.get()) ==
        PlacementMode::kRankContiguous);

  {  // Two nodes, 8 ranks: rank branch needs {5,3,1}, node branch only {5}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
    REQUIRE(topo->multi_node());
    CHECK(compqsim::select_stage_placement(outer, 0, 8, topo.get()) == PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(3) | bit(1), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5), 8, topo.get()) ==
          PlacementMode::kNodeContiguous);
    CHECK(compqsim::select_stage_placement(outer, all, 8, topo.get()) ==
          PlacementMode::kRankContiguous);
  }
  {  // Three nodes, 6 ranks: rank branch needs 3 outer bits, node branch {5,3}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 0, 1, 1, 1, 2}));
    REQUIRE(topo->multi_node());
    CHECK(compqsim::select_stage_placement(outer, 0, 6, topo.get()) == PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5), 6, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(3) | bit(1), 6, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 6, topo.get()) ==
          PlacementMode::kNodeContiguous);
    // Fewer outer bits than either branch needs can never cover the top bits.
    CHECK(compqsim::select_stage_placement(bit(5), all, 6, topo.get()) ==
          PlacementMode::kFlat);
  }
  {  // Four nodes, 8 ranks: node branch needs top two outer bits {6,4}.
    const auto topo = std::make_shared<const ClusterTopology>(
        ClusterTopology::from_rank_nodes({0, 0, 1, 1, 2, 2, 3, 3}));
    REQUIRE(topo->multi_node());
    const std::uint64_t outer4 = bit(6) | bit(4) | bit(2);
    CHECK(compqsim::select_stage_placement(outer4, bit(6), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer4, bit(4) | bit(2), 8, topo.get()) ==
          PlacementMode::kFlat);
    CHECK(compqsim::select_stage_placement(outer4, bit(6) | bit(4), 8, topo.get()) ==
          PlacementMode::kNodeContiguous);
  }
}

TEST_CASE("moved_fractions splits intra-node and inter-node movement",
          "[planner][hierarchical]") {
  using namespace compqsim::schedule_cost;
  using compqsim::ClusterTopology;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };

  // Without a multi-node topology every fraction is the flat moved_fraction.
  const ClusterTopology single = ClusterTopology::single_node(8);
  for (const unsigned ranks : {1u, 2u, 4u, 8u}) {
    for (const std::uint64_t a :
         {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
          std::uint64_t{5}, std::uint64_t{8}, std::uint64_t{15}, std::uint64_t{16},
          std::uint64_t{31}, std::uint64_t{41}, std::uint64_t{43}}) {
      for (const std::uint64_t b :
           {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
            std::uint64_t{5}, std::uint64_t{8}, std::uint64_t{15}, std::uint64_t{16},
            std::uint64_t{31}, std::uint64_t{42}, std::uint64_t{39}}) {
        for (const bool before_hier : {false, true}) {
          for (const bool after_hier : {false, true}) {
            const auto expected = moved_fraction(a, b, ranks);
            const auto from_null =
                moved_fractions(a, b, before_hier, after_hier, ranks, nullptr);
            CHECK(from_null.intra == expected);
            CHECK(from_null.inter == 0.);
            const auto from_single =
                moved_fractions(a, b, before_hier, after_hier, ranks, &single);
            CHECK(from_single.intra == expected);
            CHECK(from_single.inter == 0.);
          }
        }
      }
    }
  }

  // Homogeneous 2x4 cluster: node bits are the top m=1 outer bit, the low
  // l=2 set bits are intra-node bits.
  const ClusterTopology topo2x4 =
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1});
  REQUIRE(topo2x4.multi_node());
  REQUIRE(topo2x4.homogeneous());

  {  // Only a low bit moves and the top outer bit is preserved: no inter-node
    // movement, and intra matches the flat fraction for this change.
    const std::uint64_t before = bit(5) | bit(3) | bit(0);
    const std::uint64_t after = bit(5) | bit(3) | bit(1);
    const auto moved = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(moved.inter == 0.);
    CHECK(moved.intra == moved_fraction(before, after, 8));
    CHECK(moved.intra == 0.5);
  }
  {  // The top node bit itself moves (5 -> 4): inter-node movement appears.
    const std::uint64_t before = bit(5) | bit(3) | bit(0);
    const std::uint64_t after = bit(4) | bit(3) | bit(0);
    const auto moved = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(moved.inter > 0.);
    CHECK(moved.inter == 0.5);
    CHECK(moved.intra == 0.);
  }
  {  // Flat cyclic placement charges inter-node movement for changing the
    // mid bit in [l, l+m) (bit 3 -> 2 here); hierarchical keeps it local.
    const std::uint64_t before = bit(5) | bit(3) | bit(1) | bit(0);
    const std::uint64_t after = bit(5) | bit(2) | bit(1) | bit(0);
    const auto hier = moved_fractions(before, after, true, true, 8, &topo2x4);
    CHECK(hier.inter == 0.);
    CHECK(hier.intra == 0.);
    const auto flat = moved_fractions(before, after, false, false, 8, &topo2x4);
    CHECK(flat.inter > 0.);
    CHECK(flat.inter == 0.5);
    CHECK(flat.intra == 0.);
  }
  {  // Switching hierarchical placement on/off moves 1 - 1/nodes across nodes.
    const auto moved =
        moved_fractions(bit(5) | bit(3), bit(5) | bit(2), true, false, 8, &topo2x4);
    CHECK(moved.inter == 0.5);
    CHECK(moved.intra == 0.375);
  }
}

#if COMPQSIM_TESTS_HAS_HIP
TEST_CASE("hierarchical topology charges less exchange when the top node bit is invariant",
          "[planner][hierarchical]") {
  using compqsim::ClusterTopology;
  const auto topo = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
  REQUIRE(topo->multi_node());
  compqsim::NativePlanLimits limits{std::uint64_t{1} << 20, 32};
  limits.topology = topo;
  limits.exchange_multiplier = 1.;
  limits.inter_node_exchange_multiplier = 4.;

  // b=2 over 8 qubits; stage 0 touches bit 7 and stage 1 (inner {2}) is
  // hierarchical with top outer bit 7. Stage 2 keeps that top bit (inner
  // {3}) in one plan and drops it (inner {7}) in the other; both plans
  // share every earlier stage, circuit prefix and stage-1 packet.
  const Circuit circuit = CircuitBuilder(8).h(0).h(0).h(0).build();
  Options options;
  options.fidelity_error_budget = 0.;  // exact/Raw pricing path
  const auto make_plan = [](std::vector<std::uint32_t> last_inner) {
    ExecutionPlan p;
    p.layout = compqsim::StateLayout(8, 2);
    p.stages.resize(3);
    p.stages[0].first_op = 0;
    p.stages[0].last_op = 1;
    p.stages[0].inner = {7};
    p.stages[1].first_op = 1;
    p.stages[1].last_op = 2;
    p.stages[1].inner = {2};
    p.stages[2].first_op = 2;
    p.stages[2].last_op = 3;
    p.stages[2].inner = std::move(last_inner);
    return p;
  };

  compqsim::schedule_cost::TrafficCache quotes_invariant(circuit);
  const auto invariant = compqsim::schedule_cost::estimate(
      circuit, make_plan({3}), limits, options, 8, quotes_invariant);
  compqsim::schedule_cost::TrafficCache quotes_migrating(circuit);
  const auto migrating = compqsim::schedule_cost::estimate(
      circuit, make_plan({7}), limits, options, 8, quotes_migrating);

  const double exchange_invariant = invariant.exchange[0] + invariant.exchange[1];
  const double exchange_migrating = migrating.exchange[0] + migrating.exchange[1];
  REQUIRE(std::isfinite(exchange_invariant));
  REQUIRE(std::isfinite(exchange_migrating));
  CHECK(exchange_migrating > 0.);
  CHECK(exchange_invariant < exchange_migrating);
}
#endif

TEST_CASE("select_stage_placement chooses rank- then node-contiguous by covered top bits",
          "[planner][placement]") {
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const std::uint64_t all = ~std::uint64_t{0};
  const std::uint64_t outer = bit(5) | bit(3) | bit(1);

  // Single rank: always flat.
  CHECK(compqsim::select_stage_placement(outer, all, 1, nullptr) == PlacementMode::kFlat);

  // Single node, four ranks: r_bits = 2, so only the top two outer bits
  // (5 and 3) in the prior inner mask can select rank-contiguous placement.
  CHECK(compqsim::select_stage_placement(outer, 0, 4, nullptr) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5), 4, nullptr) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 4, nullptr) ==
        PlacementMode::kRankContiguous);
  CHECK(compqsim::select_stage_placement(outer, all, 4, nullptr) ==
        PlacementMode::kRankContiguous);
  const auto single = std::make_shared<const ClusterTopology>(
      ClusterTopology::single_node(4));
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 4, single.get()) ==
        PlacementMode::kRankContiguous);

  // Multi-node 2x4: m_bits = 1 selects node-contiguous, r_bits = 3 selects
  // rank-contiguous.
  const auto topo = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
  REQUIRE(topo->multi_node());
  CHECK(compqsim::select_stage_placement(outer, 0, 8, topo.get()) == PlacementMode::kFlat);
  CHECK(compqsim::select_stage_placement(outer, bit(5), 8, topo.get()) ==
        PlacementMode::kNodeContiguous);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3), 8, topo.get()) ==
        PlacementMode::kNodeContiguous);
  CHECK(compqsim::select_stage_placement(outer, bit(5) | bit(3) | bit(1), 8, topo.get()) ==
        PlacementMode::kRankContiguous);
  CHECK(compqsim::select_stage_placement(outer, all, 8, topo.get()) ==
        PlacementMode::kRankContiguous);
}

TEST_CASE("moved_fractions placement overload prices rank-contiguous locality",
          "[planner][placement]") {
  using namespace compqsim::schedule_cost;
  using compqsim::ClusterTopology;
  using compqsim::PlacementMode;
  const auto bit = [](unsigned b) { return std::uint64_t{1} << b; };
  const PlacementMode rank_contiguous = PlacementMode::kRankContiguous;

  {  // Single node, R = 4: the top two outer bits alone decide movement.
    const ClusterTopology single = ClusterTopology::single_node(4);
    const std::uint64_t before = bit(5) | bit(4) | bit(2) | bit(0);
    const std::uint64_t same_top = bit(5) | bit(4) | bit(3) | bit(1);
    const std::uint64_t one_top_changed = bit(5) | bit(3) | bit(2) | bit(0);
    for (const ClusterTopology* topology :
         {static_cast<const ClusterTopology*>(nullptr), &single}) {
      const auto kept = moved_fractions(before, same_top, rank_contiguous,
                                        rank_contiguous, 4, topology);
      CHECK(kept.intra == 0.);
      CHECK(kept.inter == 0.);
      const auto changed = moved_fractions(before, one_top_changed, rank_contiguous,
                                           rank_contiguous, 4, topology);
      CHECK(changed.intra == 0.5);
      CHECK(changed.inter == 0.);
    }
  }

  {  // Multi-node 2x4, R = 8: the top bit is the node bit and the next two
    // outer bits are the local rank bits.
    const ClusterTopology topo2x4 =
        ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1});
    REQUIRE(topo2x4.multi_node());
    REQUIRE(topo2x4.homogeneous());
    const std::uint64_t before = bit(5) | bit(4) | bit(3) | bit(0);
    const std::uint64_t same_top3 = bit(5) | bit(4) | bit(3) | bit(1);
    const std::uint64_t same_top1 = bit(5) | bit(2) | bit(1) | bit(0);
    const std::uint64_t top_changed = bit(4) | bit(3) | bit(0);

    const auto kept = moved_fractions(before, same_top3, rank_contiguous,
                                      rank_contiguous, 8, &topo2x4);
    CHECK(kept.intra == 0.);
    CHECK(kept.inter == 0.);

    const auto local_only = moved_fractions(before, same_top1, rank_contiguous,
                                            rank_contiguous, 8, &topo2x4);
    CHECK(local_only.inter == 0.);
    CHECK(local_only.intra > 0.);

    const auto moved_node = moved_fractions(before, top_changed, rank_contiguous,
                                            rank_contiguous, 8, &topo2x4);
    CHECK(moved_node.inter > 0.);

    // kNodeContiguous <-> kRankContiguous on same node (d_node == 0) prices
    // intra-node reshuffle by 1 - 1/per_node (0.75), not 1 - 1/ranks (0.875).
    const auto mode_switch_same_node = moved_fractions(
        before, before, PlacementMode::kNodeContiguous, rank_contiguous, 8, &topo2x4);
    CHECK(mode_switch_same_node.inter == 0.);
    CHECK(std::abs(mode_switch_same_node.intra - 0.75) < 1e-12);
  }

  {  // Non-power-of-two multi-node 2x3 (R = 6): switching kNodeContiguous <->
    // kRankContiguous with identical outer mask moves intra-node (not 0), and
    // low-bit changes under kRankContiguous cross rank boundaries (not 0).
    const ClusterTopology topo2x3 =
        ClusterTopology::from_rank_nodes({0, 0, 0, 1, 1, 1});
    REQUIRE(topo2x3.multi_node());
    REQUIRE(topo2x3.homogeneous());
    const std::uint64_t before = bit(5) | bit(4) | bit(3) | bit(0);
    const std::uint64_t low_flip = bit(5) | bit(4) | bit(3) | bit(1);
    const auto switch_same_mask = moved_fractions(
        before, before, PlacementMode::kNodeContiguous, rank_contiguous, 6, &topo2x3);
    CHECK(switch_same_mask.inter == 0.);
    CHECK(std::abs(switch_same_mask.intra - (2.0 / 3.0)) < 1e-12);

    const auto rc_low_flip = moved_fractions(
        before, low_flip, rank_contiguous, rank_contiguous, 6, &topo2x3);
    CHECK(rc_low_flip.intra + rc_low_flip.inter > 0.);
  }
}

