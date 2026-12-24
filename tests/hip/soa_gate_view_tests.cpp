#include <catch2/catch_test_macros.hpp>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/gate/cross_program.hpp"
#include "backend/hip/gate/permutation_program.hpp"
#include "backend/hip/gate/reflected_program.hpp"
#include "backend/hip/gate/phase_program.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {
using namespace compqsim;
using backend::hip::ComplexView;
using test::DeviceTestBuffer;
using C = std::complex<double>;

GateOp gate(GateType type, std::vector<std::uint32_t> qubits) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  if (type == GateType::U3) {
    op.params[0] = .731; op.params[1] = -1.217; op.params[2] = .419;
  } else if (type == GateType::RX || type == GateType::RY ||
             type == GateType::RZ || type == GateType::P) op.params[0] = .731;
  return op;
}

void compare(unsigned n, const std::vector<GateOp>& ops, hipStream_t stream, bool sparse = false,
             std::size_t guard = 7, const std::vector<PreparedGate>* program = nullptr) {
  const std::size_t dim = std::size_t{1} << n, extent = dim + 13 + 2 * guard;
  const float sentinel = -937.125f;
  std::vector<float2> aos(extent, make_float2(sentinel, sentinel));
  std::vector<float> re(extent, sentinel), im(extent, sentinel);
  std::vector<C> initial(dim);
  for (std::size_t i = 0; i < dim; ++i) {
    float x = i % 17 ? float(int(i % 31) - 15) / 64 : -0.0f;
    float y = i % 19 ? float(int(i % 23) - 11) / 32 : -0.0f;
    if (sparse && i != 3 && i != dim - 2) {
      x = (i & 1) ? 0.0f : -0.0f;
      y = (i & 2) ? 0.0f : -0.0f;
    }
    aos[guard + i] = make_float2(x, y);
    re[guard + i] = x;
    im[guard + i] = y;
    initial[i] = C(x, y);
  }
  DeviceTestBuffer<float2> interleaved(extent);
  DeviceTestBuffer<float> real(extent), imaginary(extent);
  interleaved.upload(aos, stream); real.upload(re, stream); imaginary.upload(im, stream);
  const auto prepared = program ? *program : prepare_gates(ops, n);
  backend::hip::apply_gates(interleaved.pointer + guard, dim,
      prepared.data(), prepared.size(), stream);
  backend::hip::apply_gates({nullptr, real.pointer + guard, imaginary.pointer + guard},
      dim, prepared.data(), prepared.size(), stream, WorkspaceLayout::kSoA);
  const auto actual = interleaved.read(stream);
  const auto out_re = real.read(stream), out_im = imaginary.read(stream);
  if (prepared.size() > 1 || program) {
    interleaved.upload(aos, stream);
    for (const auto& op : prepared) {
      if (op.workspace_scale) {
        backend::hip::scale_state({interleaved.pointer + guard, nullptr, nullptr}, dim,
            {coeff_phase_re(op), coeff_phase_im(op)}, stream, WorkspaceLayout::kAoS);
      } else {
        backend::hip::apply_gates(interleaved.pointer + guard, dim, &op, 1, stream);
      }
    }
    const auto single = interleaved.read(stream);
    REQUIRE(std::memcmp(actual.data(), single.data(), extent * sizeof(float2)) == 0);
  }
  std::vector<C> values(dim);
  for (std::size_t i = 0; i < extent; ++i) {
    const float2 planar = make_float2(out_re[i], out_im[i]);
    REQUIRE(std::memcmp(&actual[i], &planar, sizeof(planar)) == 0);
    if (i < guard || i >= guard + dim) {
      REQUIRE(std::memcmp(&actual[i], &aos[i], sizeof(float2)) == 0);
    } else values[i - guard] = C(actual[i].x, actual[i].y);
  }
  if (n == 4 && !program) {
    Circuit circuit;
    circuit.num_qubits = n; circuit.ops = ops;
    test::require_amplitudes_close(values, test::reference_statevector(circuit, initial), 1e-6, 1e-5);
  }
}
}  // namespace

TEST_CASE("Fusion traffic follows mask capacity across wide workspaces",
          "[hip][executor][fusion]") {
  using G = GateType;
  // The planner runs on the host. No state allocation is needed for these widths.
  const auto traffic = [](const std::vector<GateOp>& ops, unsigned width) {
    const auto gates = prepare_gates(ops, width);
    return backend::hip::fused_gate_traffic(gates.data(), gates.size(), width);
  };
  // The unused partner bit doubles as polarity, even when bit 31 is read.
  std::vector<GateOp> phases(9, gate(G::P, {2}));
  phases.push_back(gate(G::H, {30}));
  CHECK(traffic(phases, 31) == 4);
  CHECK(traffic(phases, 32) == 4);
  phases.front() = gate(G::P, {31});
  CHECK(traffic(phases, 32) == 4);
  CHECK(traffic(phases, 33) == 8);
  // An eight-term prefix still fits one phase-mix pass without packing.
  phases.pop_back();
  phases.back() = gate(G::H, {32});
  CHECK(traffic(phases, 33) == 4);

  // Counted rotations have a full 32-bit control mask. Wider groups split
  // the controlled phase and its rotation from the two trailing rotations.
  const auto cx = gate(G::CX, {31, 6});
  const std::vector<GateOp> counted{gate(G::H, {6}), cx, gate(G::P, {6}), cx,
                                    gate(G::H, {7}), gate(G::H, {8})};
  CHECK(traffic(counted, 32) == 4);
  CHECK(traffic(counted, 33) == 8);

  // A five-edge ladder uses two passes or five separate half-state CXs.
  std::vector<GateOp> ladder;
  for (unsigned i = 26; i < 31; ++i) ladder.push_back(gate(G::CX, {i, i + 1}));
  CHECK(traffic(ladder, 32) == 8);
  CHECK(traffic(ladder, 33) == 10);
}

TEST_CASE("Adjacent XOR gates preserve a closed phase suffix", "[hip][executor][fusion]") {
  test::HipContext context;
  using G = GateType;
  const auto check = [&](const std::vector<GateOp>& ops, std::uint64_t traffic) {
    const auto prepared = prepare_gates(ops, 4);
    CHECK(backend::hip::fused_gate_traffic(prepared.data(), prepared.size(), 4) == traffic);
    compare(4, ops, context.stream());
    compare(4, ops, context.stream(), true, 8);
  };
  const auto a = gate(G::CX, {0, 3});
  const auto b = gate(G::CX, {1, 2});
  const auto c = gate(G::CX, {0, 2});
  const auto rz = gate(G::RZ, {2});
  // A single CX costs half a pass. The closed parity phases share one full pass.
  check({a, b, rz, b}, 6);
  check({a, b, rz, b, c, rz, c}, 6);
  // With no closing CX the leading X and CX must still fuse (one pass + half a P).
  check({gate(G::X, {0}), b, gate(G::P, {2})}, 6);
}

TEST_CASE("Workspace scales preserve outer phases and their FP32 rounding",
          "[hip][executor][scale]") {
  test::HipContext context;
  using G = GateType;
  for (unsigned n : {4u, 12u}) {
    const auto gates = prepare_gates({gate(G::X, {1}), gate(G::P, {1}), gate(G::H, {2}),
                                      gate(G::RZ, {3}), gate(G::P, {0})}, n);
    const auto a = prepare_scale(.713, -.571), b = prepare_scale(-1., 0.);
    const auto check = [&](const std::vector<PreparedGate>& seq) {
      compare(n, {}, context.stream(), false, 0, &seq);
      compare(n, {}, context.stream(), true, 7, &seq);
    };
    check({a});
    check({a, b});
    check({a, gates[0], gates[1], b, gates[0], gates[1], a});
    check({a, gates[3], gates[4], gates[2], gates[1], b, a});
    check({gates[2], a, gates[1], b, gates[2], a, b, gates[1]});
    check(std::vector<PreparedGate>(backend::hip::PhaseProgram::capacity + 2, a));
  }
}

TEST_CASE("SoA gates preserve FP32 bits and guarded plane boundaries",
          "[hip][executor][soa-workspace]") {
  test::HipContext context;
  for (const unsigned n : {4u, 10u}) {
    for (const auto type : {GateType::H, GateType::X, GateType::Y, GateType::Z,
         GateType::S, GateType::SDG, GateType::T, GateType::TDG, GateType::RX,
         GateType::RY, GateType::RZ, GateType::P, GateType::U3})
      for (const unsigned q : {0u, 1u, n - 1}) {
        CAPTURE(n, int(type), q);
        compare(n, {gate(type, {q})}, context.stream());
      }
    for (const auto type : {GateType::CX, GateType::CZ, GateType::SWAP}) {
      compare(n, {gate(type, {0, 1})}, context.stream());
      compare(n, {gate(type, {1, 0})}, context.stream());
      compare(n, {gate(type, {0, n - 1})}, context.stream());
      compare(n, {gate(type, {n - 1, 0})}, context.stream());
      compare(n, {gate(type, {n - 2, n - 1})}, context.stream());
    }
    compare(n, {gate(GateType::RX, {0}), gate(GateType::U3, {n - 1}),
                gate(GateType::CX, {0, n - 1}), gate(GateType::RY, {1}),
                gate(GateType::SWAP, {1, n - 1})}, context.stream());
  }
}

TEST_CASE("Mixed rotations preserve wire order and leave other fusion runs intact",
          "[hip][executor][mix]") {
  test::HipContext context;
  using backend::hip::MixProgram;
  using backend::hip::prepare_mix_prefix;
  const auto check = [&](const std::vector<GateOp>& ops, std::size_t consumed) {
    const auto gates = prepare_gates(ops, 4);
    MixProgram p{};
    REQUIRE(prepare_mix_prefix(gates.data(), gates.size(), p) == consumed);
    compare(4, ops, context.stream());
    compare(4, ops, context.stream(), true);
  };
  check({gate(GateType::RX, {3}), gate(GateType::RY, {0}),
         gate(GateType::U3, {2}), gate(GateType::H, {1})}, MixProgram::max_width);
  check({gate(GateType::U3, {3}), gate(GateType::RZ, {3}),
         gate(GateType::H, {0}), gate(GateType::T, {0})}, 4);
  check({gate(GateType::RY, {1}), gate(GateType::P, {1})}, 2);
  const auto h = gate(GateType::H, {0});
  check({h, h}, 2);
  check({h, h, h}, 2);
  check({h, h, gate(GateType::P, {0}), gate(GateType::H, {3}), gate(GateType::H, {3})}, 5);
  check({gate(GateType::RX, {2}), gate(GateType::P, {0})}, 0);
  check({gate(GateType::H, {3}), gate(GateType::U3, {3}), gate(GateType::RY, {1})}, 0);
  check({gate(GateType::RX, {3}), gate(GateType::RY, {1}), gate(GateType::S, {1}),
         gate(GateType::T, {0}), gate(GateType::RZ, {2})}, 2);
  check({gate(GateType::RY, {3}), gate(GateType::H, {0}), gate(GateType::CX, {0, 1}),
         gate(GateType::CX, {0, 2}), gate(GateType::CX, {0, 3})}, 2);
  compare(12, {gate(GateType::U3, {9}), gate(GateType::RX, {1}),
               gate(GateType::H, {11}), gate(GateType::RY, {4})}, context.stream());
}

TEST_CASE("Cross fusion plans never cut an existing program or assume changing controls are fixed",
          "[hip][executor][cross]") {
  using namespace backend::hip;
  using G = GateType;
  const auto length = [](const std::vector<GateOp>& ops) {
    const auto gates = prepare_gates(ops, 12);
    std::size_t emitted = 0;
    const auto n = select_mix(gates.data(), gates.size(), nullptr,
                              [&](const auto&, std::size_t used) { emitted += used; }, 7, 1u << 12);
    REQUIRE(emitted == n);
    return n;
  };
  const auto m = gate(G::H, {6}), x = gate(G::X, {6});
  const auto a = gate(G::CX, {6, 8}), b = gate(G::CX, {1, 8});
  CHECK(length({a, m}) == 0);
  CHECK(length({a, m, gate(G::H, {8})}) == 0);
  CHECK(length({a, gate(G::H, {8}), m}) == 3);
  CHECK(length({x, m, gate(G::U3, {0})}) == 3);
  CHECK(length({m, a, x, a}) == 0);
  CHECK(length({m, x, b, gate(G::X, {10})}) == 0);
  CHECK(length({m, x, b}) == 3);
  CHECK(length({gate(G::CX, {3, 0}), gate(G::H, {0})}) == 2);
  CHECK(length({m, b, gate(G::T, {8}), b}) == 4);
  const auto c = gate(G::CX, {6, 9}), d = gate(G::RZ, {9});
  CHECK(length({m, c, d, c, gate(G::RY, {9}), c, d, c}) == 8);
  CHECK(length({m, c, d, c, m, c, d, c}) == 4);
  CHECK(length({m, c, d, c, gate(G::RY, {9}), gate(G::RX, {8})}) == 4);
  // The term cap applies to the entire tile. A rejected extension must
  // leave the first rotation and its phase suffix intact.
  const auto phase = gate(G::P, {1});
  std::vector<GateOp> two{m, phase, phase, phase, phase, gate(G::RX, {9}), phase, phase, phase, phase};
  CHECK(length(two) == two.size());
  two.push_back(phase);
  CHECK(length(two) == 5);
  std::vector<GateOp> ops(PhaseMix::capacity, phase);
  ops.insert(ops.begin(), m);
  CHECK(length(ops) == PhaseMix::capacity + 1);
  ops.push_back(gate(G::P, {2}));
  CHECK(length(ops) == 0);
}

TEST_CASE("Adaptive cuts preserve all gates, including repeated rotations and local phases",
          "[hip][executor][fusion]") {
  using namespace backend::hip;
  using G = GateType;
  test::HipContext context;
  const auto check = [&](const std::vector<GateOp>& ops) {
    compare(12, ops, context.stream());
    compare(12, ops, context.stream(), true, 8);
  };
  for (auto type : {G::RX, G::RY}) {
    const auto first = gate(type, {0});
    auto second = first;
    second.params[0] = -.318;
    std::vector<GateOp> ops{first, second, gate(G::RZ, {0})};
    for (unsigned i = 1; i < 6; ++i) ops.push_back(gate(G::H, {i}));
    const auto batch = prepare_gates(ops, 12);
    const auto used = select_mix(batch.data(), batch.size(), nullptr, [](const auto&, std::size_t) {}, 7, 1u << 12);
    CHECK(used == 4);  // Two axes, including both rotations and the RZ on axis zero.
    check(ops);
    ops.insert(ops.begin(), gate(G::CX, {1, 0}));
    check(ops);
  }
  // A rank-three chain has a representable two-gate prefix.
  const std::vector<GateOp> chain{gate(G::CX, {0, 2}), gate(G::CX, {1, 3}), gate(G::CX, {3, 4})};
  const auto xs = prepare_gates(chain, 12);
  PermutationProgram perm{};
  CHECK(permutation_prefix(xs.data(), xs.size(), perm) == 2);
  check(chain);
  // Inverted predicate on the target, and a predicate independent of it.
  std::vector<GateOp> phases{gate(G::X, {5}), gate(G::P, {5}), gate(G::X, {5}),
                            gate(G::TDG, {7}), gate(G::T, {2}), gate(G::RX, {5})};
  check(phases);
  for (unsigned i = 3; i < PhaseMix::capacity; ++i) phases.push_back(gate(G::S, {4}));
  check(phases);
  phases.push_back(gate(G::P, {1}));
  check(phases);
}

TEST_CASE("Rotations and closed phases preserve both sides of every pair",
          "[hip][executor][phase-mix]") {
  test::HipContext context;
  using G = GateType;
  const auto check = [&](const std::vector<GateOp>& ops) {
    compare(12, ops, context.stream());
    compare(12, ops, context.stream(), true, 8);
  };
  for (auto type : {G::H, G::RX, G::RY, G::U3}) {
    CAPTURE(int(type));
    const auto m = gate(type, {6});
    // Phase predicates straddle both written wires, in both axis orders.
    for (std::uint32_t target : {0u, 9u}) {
      const auto cx = gate(G::CX, {target, 6});
      check({m, cx, gate(G::P, {6}), cx, gate(G::RY, {target}), cx, gate(G::RZ, {6}), cx});
    }
    // Opposite polarity and distinct phases on the two endpoints.
    check({gate(G::X, {6}), gate(G::P, {6}), gate(G::X, {6}), m});
    check({m, gate(G::CX, {6, 0}), gate(G::T, {0}), gate(G::CX, {6, 0})});
    // A four-term prefix and a suffix independent of the target.
    check({gate(G::CX, {1, 6}), gate(G::RZ, {6}), gate(G::CX, {1, 6}),
           gate(G::P, {2}), gate(G::TDG, {4}), gate(G::T, {0}), m});
    check({m, gate(G::S, {7}), gate(G::P, {2}), gate(G::RZ, {9})});
  }
  check({gate(G::RZ, {11}), gate(G::S, {7}), gate(G::P, {0}), gate(G::U3, {11}),
         gate(G::X, {8}), gate(G::TDG, {8}), gate(G::X, {8}), gate(G::RY, {8}),
         gate(G::CX, {2, 8}), gate(G::RZ, {8}), gate(G::CX, {2, 8})});
  // Longer phases, adjacent rotations and a non-closing affine suffix.
  check({gate(G::P, {0}), gate(G::S, {3}), gate(G::RZ, {5}), gate(G::Z, {6}),
         gate(G::T, {7}), gate(G::RX, {6}), gate(G::U3, {9}), gate(G::H, {5}),
         gate(G::CX, {5, 7}), gate(G::P, {7}), gate(G::X, {5})});
}

TEST_CASE("Mixed predicates and changing rotation axes preserve each FP32 step",
          "[hip][executor][fusion]") {
  test::HipContext context;
  using namespace backend::hip;
  using G = GateType;
  const auto check = [&](const std::vector<GateOp>& ops) {
    compare(12, ops, context.stream(), false, 0);
    compare(12, ops, context.stream(), true);
  };
  // Inverted polarity, both axes in a predicate, and an external control.
  const auto a = gate(G::CX, {9, 6}), b = gate(G::CX, {1, 9});
  check({gate(G::RX, {6}), a, gate(G::T, {6}), a, gate(G::RY, {9}),
         gate(G::X, {9}), gate(G::S, {9}), gate(G::X, {9}), b, gate(G::P, {9}), b});
  // 32 original terms. Four are two-sided. The fifth forces the general path.
  std::vector<GateOp> long_run(PhaseProgram::capacity, gate(G::P, {2}));
  for (unsigned i = 0; i < 4; ++i) long_run[7 * i] = gate(G::RZ, {3});
  check(long_run);
  long_run.back() = gate(G::T, {0});
  check(long_run);
  // Take a lone same-axis phase without taking one out of a closed program.
  std::vector<GateOp> tail{gate(G::RY, {1}), gate(G::RX, {6}), gate(G::S, {6}), a};
  MixProgram p{};
  const auto consumed = [&] {
    const auto ops = prepare_gates(tail, 12);
    return prepare_mix_prefix(ops.data(), ops.size(), p);
  };
  CHECK(consumed() == 3);
  check(tail);
  tail.push_back(gate(G::P, {6}));
  tail.push_back(a);
  CHECK(consumed() == 2);
  check(tail);
}

TEST_CASE("Equal-factor counting respects controls, polarity and factor changes",
          "[hip][executor][fusion]") {
  test::HipContext context;
  using namespace backend::hip;
  using G = GateType;
  const auto a = gate(G::CX, {9, 6}), b = gate(G::CX, {6, 9}), c = gate(G::CX, {9, 7});
  const auto x = gate(G::X, {9});
  std::vector<GateOp> ops{gate(G::RX, {6}), a, gate(G::P, {6}), a, gate(G::P, {6}),
                          gate(G::H, {9}), x, b, gate(G::S, {9}), b, gate(G::S, {9}), x,
                          gate(G::U3, {7}), c, gate(G::T, {7}), c};
  const auto check = [&](bool eligible) {
    const auto gates = prepare_gates(ops, 12);
    CountedMix p{};
    CHECK(prepare_counted(gates.data(), gates.size(), p) == (eligible ? ops.size() : 0));
    compare(12, ops, context.stream(), true);
    compare(12, ops, context.stream());
  };
  check(true);
  ops[4].params[0] *= -1;
  check(false);
  ops[4].params[0] *= -1;
  ops.insert(ops.begin() + 5, {a, gate(G::P, {6}), a});
  check(false);
}

TEST_CASE("Phase programs only consume closed affine prefixes", "[hip][executor][phase]") {
  test::HipContext context;
  using backend::hip::PhaseProgram;
  using backend::hip::prepare_phase_prefix;
  PhaseProgram program{};
  const std::vector<GateOp> ops{
      gate(GateType::CX, {0, 2}), gate(GateType::X, {2}), gate(GateType::CX, {2, 1}),
      gate(GateType::RZ, {1}), gate(GateType::P, {0}), gate(GateType::CX, {2, 1}),
      gate(GateType::X, {2}), gate(GateType::CX, {0, 2}),
      gate(GateType::CX, {1, 3}), gate(GateType::T, {3})};
  const auto gates = prepare_gates(ops, 4);
  CHECK(prepare_phase_prefix(gates.data(), 7, program) == 0);
  REQUIRE(prepare_phase_prefix(gates.data(), gates.size(), program) == 8);
  REQUIRE(program.size == 2);
  CHECK(program.terms[0].mask == 7);
  CHECK(program.terms[0].lo.y == coeff_phase_hi_im(gates[3]));
  CHECK(program.terms[1].mask == 1);
  compare(4, ops, context.stream());
  compare(4, {gate(GateType::P, {1}), gate(GateType::T, {2}),
              gate(GateType::Z, {3})}, context.stream());
  compare(10, {gate(GateType::X, {9}), gate(GateType::TDG, {9}),
               gate(GateType::X, {9}), gate(GateType::CX, {0, 8}),
               gate(GateType::RZ, {8}), gate(GateType::CX, {0, 8})}, context.stream());

  // Exercise packed and scalar sparse programs with both parity polarities.
  for (const auto guard : {7u, 8u}) {
    compare(12, {gate(GateType::X, {5}), gate(GateType::P, {5}), gate(GateType::X, {5}),
                 gate(GateType::T, {4}), gate(GateType::S, {2}), gate(GateType::T, {7}),
                 gate(GateType::P, {1}), gate(GateType::TDG, {8})}, context.stream(), true, guard);
  }
  std::vector<GateOp> phases(PhaseProgram::capacity + 3, gate(GateType::S, {1}));
  phases.push_back(gate(GateType::H, {1}));
  phases.push_back(gate(GateType::SDG, {1}));
  const auto full = prepare_gates(phases, 4);
  REQUIRE(prepare_phase_prefix(full.data(), full.size(), program) == PhaseProgram::capacity);
  CHECK(program.skip_lo == ~std::uint32_t{0});
  CHECK(prepare_phase_prefix(full.data() + PhaseProgram::capacity, 5, program) == 3);
  compare(4, phases, context.stream());
  // Both shared-phase widths, including two nonadjacent holes in the index.
  compare(10, {gate(GateType::P, {2}), gate(GateType::RZ, {8}),
               gate(GateType::S, {1})}, context.stream());
  compare(10, {gate(GateType::P, {2}), gate(GateType::RZ, {8}),
               gate(GateType::T, {0}), gate(GateType::S, {1}),
               gate(GateType::RZ, {3}), gate(GateType::SDG, {5})}, context.stream());

  const auto wide = prepare_gates({gate(GateType::CX, {33, 0}), gate(GateType::TDG, {0}),
                                   gate(GateType::CX, {33, 0})}, 34);
  REQUIRE(prepare_phase_prefix(wide.data(), wide.size(), program) == 3);
  CHECK(program.terms[0].mask == ((std::uint64_t{1} << 33) | 1));
}

TEST_CASE("A rotation and its adjacent permutation preserve operation order",
          "[hip][executor][perm-mix]") {
  test::HipContext context;
  using G = GateType;
  const auto check = [&](const std::vector<GateOp>& ops) {
    compare(12, ops, context.stream());
    compare(12, ops, context.stream(), true, 8);
  };
  const auto a = gate(G::CX, {0, 8}), b = gate(G::CX, {1, 6}), x = gate(G::X, {8});
  for (auto type : {G::H, G::RX, G::RY, G::U3}) {
    CAPTURE(int(type));
    const auto m = gate(type, {8});
    // One or two written axes, independent controls and an affine offset.
    check({a, m}); check({m, b}); check({x, m}); check({m, x});
    check({a, b, x, m}); check({m, x, b, a});
    check({a, gate(G::CX, {4, 8}), x, m});
  }
  const auto h = gate(G::H, {8});
  check({a, h, h, gate(G::H, {0}), gate(G::RY, {5}), gate(G::RX, {7})});
  check({a, gate(G::U3, {8}), gate(G::RY, {4})});
  check({a, gate(G::RX, {8}), gate(G::U3, {0})});
  check({x, h, gate(G::RY, {0}), gate(G::RX, {3}), gate(G::U3, {2})});
  const auto u = gate(G::U3, {8});
  // The first flip reads a future rotation axis. The next reads its output.
  const std::vector<GateOp> axial{
      u, a, x, gate(G::CX, {6, 8}), gate(G::RY, {6}), gate(G::CX, {8, 6}), b,
      gate(G::RX, {4}), gate(G::CX, {6, 4}), gate(G::H, {2}), gate(G::CX, {4, 2})};
  const auto prepared = prepare_gates(axial, 12);
  backend::hip::AxialMix run{};
  CHECK(backend::hip::prepare_axial(prepared.data(), prepared.size(), run) ==
        3 + 2 * backend::hip::AxialMix::capacity);
  check(axial);
  // First rotation reads a later control; both flips touch wire 9.
  const auto r = gate(G::RY, {6}), c = gate(G::CX, {6, 9});
  check({u, a, c, r, gate(G::CX, {8, 6}), gate(G::X, {9})});
  check({u, a, c, c, r, gate(G::CX, {8, 6})});
  // A read/write inversion on 9 or a stale control on 8 must block the split.
  check({u, gate(G::CX, {9, 8}), c, r, b});
  check({u, a, c, r, b, gate(G::CX, {8, 9})});
  check({h, a, a, gate(G::RY, {6}), b});
  check({h, a, gate(G::RY, {6}), b, gate(G::RZ, {6}), b});
  // Never assume invariant controls or span a third axis or a phase run.
  check({gate(G::CX, {8, 6}), u});
  check({u, a, gate(G::CX, {8, 6}), b});
  check({u, b, gate(G::CX, {3, 11}), gate(G::X, {6})});
  check({a, gate(G::RZ, {8}), a, u});
}

TEST_CASE("Reflected permutations handle shears, swaps and translations",
          "[hip][executor][permutation]") {
  using namespace backend::hip;
  using G = GateType;
  test::HipContext context;
  const auto check = [&](unsigned width, const std::vector<GateOp>& ops, unsigned layers) {
    const auto batch = prepare_gates(ops, width);
    ReflectedPass passes[2];
    CHECK(prepare_reflected(batch.data(), batch.size(), passes) == layers);
    compare(width, ops, context.stream(), false, 0);
    compare(width, ops, context.stream(), true);
  };
  for (unsigned last : {5u, 11u}) {
    std::vector<GateOp> ops;
    for (unsigned i = 0; i < 3; ++i) {
      ops.push_back(gate(G::CX, {i, last - i}));
      ops.push_back(gate(G::CX, {last - i, i}));
    }
    check(last + 1, ops, 2);
    for (unsigned i = 0; i < 3; ++i) ops.push_back(gate(G::CX, {i, last - i}));
    check(last + 1, ops, 1);
    ops.push_back(gate(G::X, {0}));
    check(last + 1, ops, 0);
    ops.push_back(gate(G::X, {last}));
    check(last + 1, ops, 1);
    ops.push_back(gate(G::CX, {0, 2}));
    check(last + 1, ops, 0);
  }
  std::vector<GateOp> ops;
  for (unsigned i = 0; i < 6; ++i) ops.push_back(gate(G::CX, {11 - i, i}));
  check(12, ops, 1);
}

TEST_CASE("Wide reflection scheduling preserves affine bit maps", "[hip][executor][permutation]") {
  using namespace backend::hip;
  const auto check = [](ReflectedPass p, unsigned expected) {
    ReflectedPass parts[3];
    const auto count = schedule_reflected(p, parts);
    REQUIRE(count == expected);
    const auto apply = [](ReflectedPass pass, std::uint32_t x) {
      auto y = (x & pass.self) ^ pass.flip;
      for (unsigned i = 0; i < 32; ++i)
        if ((pass.other >> i) & 1u) y ^= ((x >> (31 - pass.shift - i)) & 1u) << i;
      return y;
    };
    // Zero and the unit vectors determine the entire affine map.
    for (unsigned bit = 0; bit <= 32; ++bit) {
      const auto x = bit == 32 ? 0u : 1u << bit;
      auto y = x;
      for (unsigned j = 0; j < count; ++j) {
        CHECK(apply(parts[j], apply(parts[j], x)) == x);
        y = apply(parts[j], y);
      }
      CHECK(y == apply(p, x));
    }
  };
  check({0, ~0u, 0x81000081u, 0}, 3);
  check({~0u, 0x0fff0000u, 0x08400000u, 4}, 2);
  check({~0u, 0x07fc0000u, 0, 4}, 1);
  check({~0u, 0x800f0000u, 0, 0}, 1);
  check({~0u, 0xfffc0000u, 0, -1}, 1);
}

TEST_CASE("A narrow rotation tile can beat a single scattered pass", "[hip][executor][fusion]") {
  using namespace backend::hip;
  std::vector<GateOp> ops;
  for (unsigned i = 0; i < 4; ++i) ops.push_back(gate(GateType::H, {i}));
  const auto batch = prepare_gates(ops, 22);
  const auto n = select_mix(batch.data(), batch.size(), nullptr, [](const auto&, std::size_t) {},
                            7, 1u << 22);
  CHECK(n == 2);
  test::HipContext context;
  compare(10, ops, context.stream());
  compare(10, ops, context.stream(), true);
}

TEST_CASE("Affine writeback handles one or two tiles without reading a future control",
          "[hip][executor][fusion]") {
  using namespace backend::hip;
  using G = GateType;
  test::HipContext context;
  const auto check = [&](const std::vector<GateOp>& ops, unsigned mapped, unsigned counted = 0) {
    const auto batch = prepare_gates(ops, 12);
    unsigned maps = 0, counts = 0;
    std::size_t total = 0;
    const auto n = select_mix(batch.data(), batch.size(), nullptr, [&](const auto& p, std::size_t k) {
      using T = std::decay_t<decltype(p)>;
      maps += std::is_same_v<T, MappedMix>;
      counts += std::is_same_v<T, CountedMix>;
      total += k;
    }, 7, 1u << 12);
    CHECK(maps == mapped);
    CHECK(counts == counted);
    CHECK(total == n);
    if (mapped || counted) CHECK(n == ops.size());
    compare(12, ops, context.stream(), false, 0);
    compare(12, ops, context.stream(), true);
  };
  std::vector<GateOp> ops;
  for (unsigned i = 6; i < 12; ++i) {
    ops.push_back(gate(G::RY, {i}));
    ops.push_back(gate(G::RZ, {i}));
  }
  const auto rotations = ops.size();
  for (unsigned i = 11; i > 6; --i) ops.push_back(gate(G::CX, {i - 1, i}));
  ops.push_back(gate(G::X, {8}));
  ops.push_back(gate(G::CX, {5, 7}));
  check(ops, 2);
  ops[rotations] = gate(G::CX, {11, 6});
  check(ops, 0);
  check({gate(G::H, {7}), gate(G::U3, {8}), gate(G::CX, {8, 7}),
         gate(G::X, {8}), gate(G::CX, {3, 8})}, 1);
  check({gate(G::H, {6}), gate(G::RX, {7}), gate(G::CX, {6, 7}),
         gate(G::P, {7}), gate(G::CX, {6, 7}), gate(G::RY, {8})}, 0, 1);
}

TEST_CASE("Permutation programs preserve each amplitude in place", "[hip][executor][permutation]") {
  test::HipContext context;
  using backend::hip::PermutationProgram;
  using backend::hip::prepare_permutation;
  const auto check = [&](const std::vector<GateOp>& ops, int rank) {
    const auto gates = prepare_gates(ops, 4);
    PermutationProgram p{};
    const bool ok = prepare_permutation(gates.data(), gates.size(), p);
    REQUIRE(ok == (rank >= 0));
    if (ok) CHECK(int(p.target[0] != 0) + int(p.target[1] != 0) == rank);
    compare(4, ops, context.stream());
  };
  check({gate(GateType::X, {0}), gate(GateType::X, {1}),
         gate(GateType::X, {0}), gate(GateType::X, {1})}, 0);
  check({gate(GateType::CX, {0, 1}), gate(GateType::CX, {1, 0}),
         gate(GateType::CX, {0, 1})}, 1);
  check({gate(GateType::CX, {0, 2}), gate(GateType::CX, {1, 2}),
         gate(GateType::CX, {0, 3}), gate(GateType::X, {3})}, 2);
  check({gate(GateType::CX, {0, 1}), gate(GateType::CX, {1, 2}),
         gate(GateType::CX, {2, 3})}, -1);
  // The trailing control participates in a closed phase run.
  compare(4, {gate(GateType::X, {3}), gate(GateType::X, {2}), gate(GateType::CX, {0, 1}),
              gate(GateType::T, {1}), gate(GateType::CX, {0, 1})}, context.stream());

  for (const bool descending : {false, true}) {
    for (const bool reverse : {false, true}) {
      std::vector<GateOp> ops;
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned j = reverse ? 7 - i : i;
        ops.push_back(descending ? gate(GateType::CX, {9 - j, 8 - j})
                                 : gate(GateType::CX, {1 + j, 2 + j}));
      }
      if (reverse) ops.push_back(gate(GateType::X, {descending ? 9u : 1u}));
      const auto gates = prepare_gates(ops, 10);
      backend::hip::LadderPass passes[2];
      REQUIRE(backend::hip::prepare_cx_ladder(gates.data(), gates.size(), passes) == ops.size());
      compare(10, ops, context.stream());
    }
  }
}

TEST_CASE("SoA validates the whole sequence before submitting gates",
          "[hip][executor][soa-workspace]") {
  test::HipContext context;
  DeviceTestBuffer<float> re(16), im(16);
  std::vector<float> sentinel(16);
  for (std::size_t i = 0; i < sentinel.size(); ++i) sentinel[i] = float(i) / 32;
  re.upload(sentinel, context.stream()); im.upload(sentinel, context.stream());
  const auto valid = prepare_gates({gate(GateType::X, {0})}, 4);
  for (const ComplexView view : {ComplexView{nullptr, re.pointer, nullptr},
                                ComplexView{nullptr, re.pointer, re.pointer}})
    CHECK_THROWS_AS(backend::hip::apply_gates(view, 16, valid.data(), valid.size(),
        context.stream(), WorkspaceLayout::kSoA), std::invalid_argument);
  auto invalid = valid;
  invalid.push_back(valid.front()); invalid.back().mask0 = 0;
  CHECK_THROWS_AS(backend::hip::apply_gates({nullptr, re.pointer, im.pointer}, 16,
      invalid.data(), invalid.size(), context.stream(), WorkspaceLayout::kSoA), std::invalid_argument);
  CHECK(re.read(context.stream()) == sentinel);
  CHECK(im.read(context.stream()) == sentinel);
}

TEST_CASE("empty gate sequences ignore workspace pointers in either layout", "[executor][empty-gates]") {
  CHECK_NOTHROW(backend::hip::apply_gates(nullptr, 0, nullptr, 0, nullptr));
  for (const auto layout : {WorkspaceLayout::kAoS, WorkspaceLayout::kSoA})
    CHECK_NOTHROW(backend::hip::apply_gates({}, 0, nullptr, 0, nullptr, layout));
}
