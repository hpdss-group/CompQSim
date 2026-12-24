// Stage product-prior propagation: every gate's record update is
// checked against an independent FP64 reference statevector. A present
// prior must reproduce each block of the reference state exactly (up
// to one complex coefficient per block) through the plan's Product
// parametrization; absent priors are conservative rejections.
#include <catch2/catch_test_macros.hpp>

#include <complex>
#include <random>
#include <vector>

#include "compqsim/circuit.hpp"
#include "planner/execution_plan.hpp"
#include "planner/product_prior.hpp"
#include "support/reference_sim.hpp"

namespace {

using compqsim::Circuit;
using compqsim::ExecutionPlan;
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::Stage;
using compqsim::StageProductPrior;

GateOp op(GateType type, std::vector<std::uint32_t> qubits, double p0 = 0.0, double p1 = 0.0,
          double p2 = 0.0) {
  GateOp gate;
  gate.type = type;
  gate.qubits = std::move(qubits);
  gate.params[0] = p0;
  gate.params[1] = p1;
  gate.params[2] = p2;
  return gate;
}

ExecutionPlan plan_with_stages(std::size_t n, std::uint32_t b,
                               const std::vector<std::size_t>& cuts) {
  ExecutionPlan plan;
  plan.layout = compqsim::StateLayout(n, b);
  std::size_t first = 0;
  for (const std::size_t cut : cuts) {
    Stage stage;
    stage.first_op = first;
    stage.last_op = cut;
    plan.stages.push_back(stage);
    first = cut;
  }
  return plan;
}

Circuit prefix(const Circuit& circuit, std::size_t ops) {
  Circuit out;
  out.num_qubits = circuit.num_qubits;
  out.ops.assign(circuit.ops.begin(), circuit.ops.begin() + static_cast<long>(ops));
  return out;
}

bool odd_parity(std::uint64_t value) {
  bool parity = false;
  while (value) {
    parity = !parity;
    value &= value - 1;
  }
  return parity;
}

// Verify one present prior against the reference block amplitudes:
// exists a coefficient c per block with x_i = c * u_i for every local
// index i (u from the plan's bounded parametrization, computed here in
// FP64 directly from the frozen records).
void require_prior_matches(const StageProductPrior& prior,
                           const std::vector<std::complex<double>>& state, std::size_t n) {
  REQUIRE(prior.present);
  const std::uint32_t b = prior.block_qubits;
  const std::size_t blocks = std::size_t{1} << (n - b);
  const std::size_t amps = std::size_t{1} << b;
  for (std::size_t block = 0; block < blocks; ++block) {
    struct Factor {
      unsigned bit;
      unsigned pivot_bit;
      std::complex<double> ratio;
    };
    std::vector<Factor> factors;
    std::uint64_t pivot_index = prior.support_value;
    const std::uint64_t high = std::uint64_t(block) << b;
    for (unsigned j = 0; j < b; ++j) {
      if (!(prior.free_mask & (std::uint64_t{1} << j))) continue;
      const auto& row = prior.bits[j];
      REQUIRE(row.valid);
      const std::complex<double> d =
          odd_parity(row.mask & (high | prior.support_value)) ? -row.b : row.b;
      unsigned pivot_bit = 0;
      std::complex<double> ratio;
      if (std::abs(row.a) >= std::abs(d)) {
        ratio = d / row.a;
      } else {
        pivot_bit = 1;
        ratio = row.a / d;
      }
      if (pivot_bit) pivot_index |= std::uint64_t{1} << j;
      factors.push_back({j, pivot_bit, ratio});
    }
    const auto basis = [&](std::size_t local) {
      if ((local & prior.support_mask) != prior.support_value) return std::complex<double>{};
      std::complex<double> u{1.0, 0.0};
      for (const auto& factor : factors)
        if (static_cast<unsigned>((local >> factor.bit) & 1u) != factor.pivot_bit)
          u *= factor.ratio;
      return u;
    };
    const std::complex<double> coefficient = state[block * amps + pivot_index];
    for (std::size_t local = 0; local < amps; ++local) {
      const std::complex<double> expected = coefficient * basis(local);
      const std::complex<double> actual = state[block * amps + local];
      CAPTURE(block, local);
      CHECK(std::abs(actual - expected) <= 1e-12);
    }
  }
}

void require_circuit_priors(const Circuit& circuit, const ExecutionPlan& plan) {
  const auto priors = compqsim::build_stage_product_priors(circuit, plan);
  REQUIRE(priors.size() == plan.stages.size());
  for (std::size_t s = 0; s < priors.size(); ++s) {
    if (!priors[s].present) continue;
    const auto state =
        compqsim::test::reference_statevector(prefix(circuit, plan.stages[s].last_op));
    require_prior_matches(priors[s], state, circuit.num_qubits);
  }
}

}  // namespace

TEST_CASE("product prior follows every gate against the FP64 reference",
          "[product-prior]") {
  constexpr std::size_t n = 4;
  const auto plan = plan_with_stages(n, 4, {0});
  const auto priors_for = [&](const std::vector<GateOp>& ops) {
    Circuit circuit;
    circuit.num_qubits = n;
    circuit.ops = ops;
    auto staged = plan;
    staged.stages[0].last_op = ops.size();
    return compqsim::build_stage_product_priors(circuit, staged)[0];
  };
  const auto requires_present = [&](const std::vector<GateOp>& ops) {
    Circuit circuit;
    circuit.num_qubits = n;
    circuit.ops = ops;
    require_circuit_priors(circuit, [&] {
      auto staged = plan_with_stages(n, 4, {ops.size()});
      return staged;
    }());
    const auto prior = priors_for(ops);
    REQUIRE(prior.present);
  };

  requires_present({op(GateType::I, {0})});
  requires_present({op(GateType::H, {0}), op(GateType::I, {1})});
  for (const GateType diagonal :
       {GateType::Z, GateType::S, GateType::SDG, GateType::T, GateType::TDG}) {
    requires_present({op(GateType::H, {0}), op(GateType::H, {1}), op(diagonal, {0})});
  }
  requires_present({op(GateType::H, {0}), op(GateType::P, {0}, 0.7)});
  requires_present({op(GateType::H, {0}), op(GateType::RZ, {0}, -1.3)});
  requires_present({op(GateType::H, {0}), op(GateType::X, {0}), op(GateType::Y, {1}),
                    op(GateType::X, {2})});
  requires_present({op(GateType::H, {0}), op(GateType::Y, {0})});
  requires_present({op(GateType::RX, {0}, 0.9), op(GateType::RY, {1}, -2.1),
                    op(GateType::H, {2})});
  requires_present({op(GateType::U3, {0}, 1.1, -0.6, 2.0), op(GateType::H, {1})});
  // Extreme ratios stay finite through the stable normalization.
  requires_present({op(GateType::RY, {0}, 3.141592653589793), op(GateType::RX, {0}, 1e-9),
                    op(GateType::H, {1})});
  // CZ with a fixed-0 side never fires; with a fixed-1 side it is a Z.
  requires_present({op(GateType::H, {0}), op(GateType::CZ, {0, 1})});
  requires_present({op(GateType::X, {1}), op(GateType::H, {0}), op(GateType::CZ, {0, 1})});
  // CX with a fixed control is a skip or an X; both stay separable here.
  requires_present({op(GateType::H, {1}), op(GateType::CX, {0, 1})});
  requires_present({op(GateType::X, {0}), op(GateType::H, {1}), op(GateType::CX, {0, 1})});
  requires_present({op(GateType::H, {0}), op(GateType::SWAP, {0, 2})});

  // Free-free CZ and unknown-control CX revoke the prior outright.
  CHECK_FALSE(priors_for({op(GateType::H, {0}), op(GateType::H, {1}),
                           op(GateType::CZ, {0, 1})})
                  .present);
  CHECK_FALSE(priors_for({op(GateType::H, {0}), op(GateType::H, {1}),
                           op(GateType::CX, {0, 1})})
                  .present);
  // A repeated CZ cancels its conditional dependency again.
  requires_present({op(GateType::H, {0}), op(GateType::H, {1}), op(GateType::CZ, {0, 1}),
                    op(GateType::CZ, {0, 1})});
}

TEST_CASE("product prior cross-block signs and SWAP column exchange",
          "[product-prior]") {
  constexpr std::size_t n = 5;
  Circuit circuit;
  circuit.num_qubits = n;
  circuit.ops = {op(GateType::H, {0}), op(GateType::H, {1}), op(GateType::H, {2}),
                 op(GateType::H, {3}), op(GateType::CZ, {0, 3})};
  // Stage 1 ends after the cross-boundary CZ: the low prior is present
  // (the dependency bit 3 is high) and per-block signs specialize it.
  circuit.ops.push_back(op(GateType::SWAP, {3, 1}));
  const auto plan = plan_with_stages(n, 3, {5, 6});
  const auto priors = compqsim::build_stage_product_priors(circuit, plan);
  REQUIRE(priors.size() == 2);
  REQUIRE(priors[0].present);
  require_prior_matches(priors[0],
                        compqsim::test::reference_statevector(prefix(circuit, 5)), n);
  // After the SWAP the dependency column lands on low bit 1: absent.
  CHECK_FALSE(priors[1].present);
  require_circuit_priors(circuit, plan);
}

TEST_CASE("product prior matches random circuits at every stage cut",
          "[product-prior]") {
  constexpr std::size_t n = 5;
  std::size_t present_priors = 0;
  std::size_t total_priors = 0;
  for (const std::uint32_t seed : {1u, 2u, 3u, 4u}) {
    std::mt19937 rng(seed * 7919u);
    Circuit circuit;
    circuit.num_qubits = n;
    const auto random_angle = [&]() {
      return std::uniform_real_distribution<double>(-3.141592653589793, 3.141592653589793)(rng);
    };
    for (unsigned k = 0; k < 48; ++k) {
      const auto type = static_cast<GateType>(rng() % 17u);
      const auto qubit = [&]() { return std::uint32_t(rng() % n); };
      std::uint32_t a = qubit();
      std::uint32_t b = qubit();
      while (b == a) b = qubit();
      switch (type) {
        case GateType::CX:
        case GateType::CZ:
        case GateType::SWAP:
          circuit.ops.push_back(op(type, {a, b}));
          break;
        case GateType::RX:
        case GateType::RY:
        case GateType::RZ:
        case GateType::P:
          circuit.ops.push_back(op(type, {a}, random_angle()));
          break;
        case GateType::U3:
          circuit.ops.push_back(op(type, {a}, random_angle(), random_angle(), random_angle()));
          break;
        default:
          circuit.ops.push_back(op(type, {a}));
          break;
      }
    }
    const auto plan = plan_with_stages(n, 3, {16, 32, 48});
    const auto priors = compqsim::build_stage_product_priors(circuit, plan);
    for (const auto& prior : priors) {
      ++total_priors;
      present_priors += prior.present ? 1u : 0u;
    }
    require_circuit_priors(circuit, plan);
  }
  CHECK(total_priors == 12);
  CHECK(present_priors > 0);
}

TEST_CASE("product prior rejects inconsistent geometry and stage cuts",
          "[product-prior]") {
  Circuit circuit;
  circuit.num_qubits = 4;
  circuit.ops = {op(GateType::H, {0})};
  CHECK_THROWS_AS(compqsim::build_stage_product_priors(circuit, plan_with_stages(5, 3, {1})),
                  std::invalid_argument);
  CHECK_THROWS_AS(compqsim::build_stage_product_priors(circuit, plan_with_stages(4, 4, {2})),
                  std::invalid_argument);
  Circuit bad = circuit;
  bad.ops = {op(GateType::H, {4})};
  CHECK_THROWS_AS(compqsim::build_stage_product_priors(bad, plan_with_stages(4, 4, {1})),
                  std::invalid_argument);
}
