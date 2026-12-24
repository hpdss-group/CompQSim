#include "planner/product_prior.hpp"

#include <cmath>

#include "core/errors.hpp"
#include "frontend/gate_catalog.hpp"
#include "planner/gate_semantics.hpp"

namespace compqsim {
namespace {

using Row = ProductBitPrior;

bool is_zero_branch(const std::complex<double>& v) { return v.real() == 0.0 && v.imag() == 0.0; }

std::uint64_t bit_of(std::uint32_t q) { return std::uint64_t{1} << q; }

// Fixed means valid with exactly one zero branch; value is the surviving
// branch index (1 when the bit-0 branch vanishes).
bool fixed_value(const Row& row, bool& value) {
  if (!row.valid) return false;
  const bool az = is_zero_branch(row.a);
  const bool bz = is_zero_branch(row.b);
  if (az == bz) return false;
  value = az;
  return true;
}

struct Propagator {
  std::vector<Row> rows;

  Row& at(std::uint32_t q) { return rows[q]; }

  void negate_dependents(std::uint32_t k) {
    const std::uint64_t bit = bit_of(k);
    for (std::uint32_t j = 0; j < rows.size(); ++j) {
      if (j == k) continue;
      Row& row = rows[j];
      if (row.valid && (row.mask & bit)) row.b = -row.b;
    }
  }

  // X (is_y=false) or Y (is_y=true) on qubit k. The flipped row swaps
  // (Y: (b,-a), the common phase is absorbed by the fit coefficient);
  // every other row depending on k flips its b sign, even when row k
  // itself is unknown.
  void apply_flip(std::uint32_t k, bool is_y) {
    Row& row = at(k);
    if (row.valid) {
      if (is_y) {
        const std::complex<double> na = row.b;
        const std::complex<double> nb = -row.a;
        row.a = na;
        row.b = nb;
      } else {
        std::swap(row.a, row.b);
      }
    }
    negate_dependents(k);
  }

  void apply_diagonal(std::uint32_t k, const std::complex<double>& lo,
                      const std::complex<double>& hi) {
    Row& row = at(k);
    if (!row.valid) return;
    row.a *= lo;
    row.b *= hi;
  }

  void apply_z(std::uint32_t k) {
    apply_diagonal(k, {1.0, 0.0}, {-1.0, 0.0});
  }

  // 2x2 mixing gate on k. Rows depending on k are revoked; row k itself
  // is updated only when valid and free of any conditional dependency,
  // and is renormalized to unit maximum branch magnitude.
  void apply_mixing(std::uint32_t k, const std::complex<double>& m00,
                    const std::complex<double>& m01, const std::complex<double>& m10,
                    const std::complex<double>& m11) {
    const std::uint64_t bit = bit_of(k);
    for (std::uint32_t j = 0; j < rows.size(); ++j) {
      if (j == k) continue;
      Row& row = rows[j];
      if (row.valid && (row.mask & bit)) row.valid = false;
    }
    Row& row = at(k);
    if (!row.valid || row.mask != 0) {
      row.valid = false;
      return;
    }
    const std::complex<double> na = m00 * row.a + m01 * row.b;
    const std::complex<double> nb = m10 * row.a + m11 * row.b;
    const double scale = std::max(std::abs(na), std::abs(nb));
    if (!(scale > 0.0) || !std::isfinite(scale) || !std::isfinite(na.real()) ||
        !std::isfinite(na.imag()) || !std::isfinite(nb.real()) || !std::isfinite(nb.imag())) {
      row.valid = false;
      return;
    }
    row.a = na / scale;
    row.b = nb / scale;
  }

  void apply_cz(std::uint32_t p, std::uint32_t q) {
    bool vp = false, vq = false;
    const bool fp = fixed_value(at(p), vp);
    const bool fq = fixed_value(at(q), vq);
    if ((fp && !vp) || (fq && !vq)) return;  // one side fixed 0: CZ never fires
    if (fp && vp) {
      apply_z(q);
      return;
    }
    if (fq && vq) {
      apply_z(p);
      return;
    }
    if (at(p).valid) at(p).mask ^= bit_of(q);
    if (at(q).valid) at(q).mask ^= bit_of(p);
  }

  void apply_cx(std::uint32_t control, std::uint32_t target) {
    bool vc = false;
    if (fixed_value(at(control), vc)) {
      if (!vc) return;  // control fixed 0: gate never fires
      apply_flip(target, false);
      return;
    }
    const std::uint64_t bits = bit_of(control) | bit_of(target);
    for (Row& row : rows) {
      if (row.valid && (row.mask & bits)) row.valid = false;
    }
    at(control).valid = false;
    at(target).valid = false;
  }

  void apply_swap(std::uint32_t p, std::uint32_t q) {
    std::swap(at(p), at(q));
    const std::uint64_t bp = bit_of(p), bq = bit_of(q);
    for (Row& row : rows) {
      const bool has_p = (row.mask & bp) != 0;
      const bool has_q = (row.mask & bq) != 0;
      if (has_p == has_q) continue;
      row.mask ^= (bp | bq);
    }
  }

  void apply_gate(const GateOp& op, std::size_t num_qubits) {
    frontend::check_gate_arity(op);
    for (const std::uint32_t q : op.qubits) {
      if (q >= num_qubits) throw_invalid("product prior: qubit index out of range");
    }
    switch (op.type) {
      case GateType::I:
        return;
      case GateType::X:
        apply_flip(op.qubits[0], false);
        return;
      case GateType::Y:
        apply_flip(op.qubits[0], true);
        return;
      case GateType::Z:
      case GateType::S:
      case GateType::SDG:
      case GateType::T:
      case GateType::TDG:
      case GateType::P:
      case GateType::RZ:
        apply_diagonal(op.qubits[0], diagonal_factor_lo(op), diagonal_factor_hi(op));
        return;
      case GateType::H: {
        const double inv = 1.0 / std::sqrt(2.0);
        apply_mixing(op.qubits[0], {inv, 0.0}, {inv, 0.0}, {inv, 0.0}, {-inv, 0.0});
        return;
      }
      case GateType::RX:
      case GateType::RY: {
        const double c = std::cos(op.params[0] / 2.0);
        const double s = std::sin(op.params[0] / 2.0);
        if (op.type == GateType::RX) {
          apply_mixing(op.qubits[0], {c, 0.0}, {0.0, -s}, {0.0, -s}, {c, 0.0});
        } else {
          apply_mixing(op.qubits[0], {c, 0.0}, {-s, 0.0}, {s, 0.0}, {c, 0.0});
        }
        return;
      }
      case GateType::U3: {
        const double c = std::cos(op.params[0] / 2.0);
        const double s = std::sin(op.params[0] / 2.0);
        const std::complex<double> phi = std::polar(1.0, op.params[1]);
        const std::complex<double> lambda = std::polar(1.0, op.params[2]);
        apply_mixing(op.qubits[0], {c, 0.0}, -lambda * s, phi * s, phi * lambda * c);
        return;
      }
      case GateType::CZ:
        apply_cz(op.qubits[0], op.qubits[1]);
        return;
      case GateType::CX:
        apply_cx(op.qubits[0], op.qubits[1]);
        return;
      case GateType::SWAP:
        apply_swap(op.qubits[0], op.qubits[1]);
        return;
    }
    throw_invalid("product prior: unknown gate type");
  }

  StageProductPrior freeze(std::uint32_t block_qubits) const {
    StageProductPrior prior;
    prior.block_qubits = block_qubits;
    const std::uint64_t low_mask =
        block_qubits >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << block_qubits) - 1);
    std::uint64_t support = 0, support_value = 0;
    for (std::uint32_t j = 0; j < block_qubits; ++j) {
      const Row& row = rows[j];
      if (!row.valid) return prior;
      if (!std::isfinite(row.a.real()) || !std::isfinite(row.a.imag()) ||
          !std::isfinite(row.b.real()) || !std::isfinite(row.b.imag()))
        return prior;
      const bool az = is_zero_branch(row.a);
      const bool bz = is_zero_branch(row.b);
      if (az && bz) return prior;
      if (az != bz) {
        support |= bit_of(j);
        if (az) support_value |= bit_of(j);
      }
    }
    const std::uint64_t free_mask = low_mask & ~support;
    for (std::uint32_t j = 0; j < block_qubits; ++j) {
      if ((free_mask & bit_of(j)) && (rows[j].mask & free_mask)) return prior;
    }
    prior.present = true;
    prior.support_mask = support;
    prior.support_value = support_value;
    prior.free_mask = free_mask;
    prior.bits.resize(block_qubits);
    for (std::uint32_t j = 0; j < block_qubits; ++j) {
      prior.bits[j] = rows[j];
    }
    return prior;
  }
};

}  // namespace

std::vector<StageProductPrior> build_stage_product_priors(const Circuit& effective_circuit,
                                                          const ExecutionPlan& plan) {
  const std::size_t n = plan.layout.num_qubits;
  if (n == 0 || n > kMaxQubits || effective_circuit.num_qubits != n)
    throw_invalid("product prior: circuit/plan qubit counts disagree or exceed the supported width");
  const std::uint32_t b = plan.layout.block_qubits;
  if (b == 0 || b > n) throw_invalid("product prior: block width outside the circuit");
  std::vector<StageProductPrior> out;
  out.reserve(plan.stages.size());
  if (plan.stages.empty()) return out;
  Propagator prop;
  prop.rows.assign(n, Row{true, {1.0, 0.0}, {0.0, 0.0}, 0});
  std::size_t next_op = 0;
  for (const Stage& stage : plan.stages) {
    if (stage.last_op < next_op || stage.last_op > effective_circuit.ops.size())
      throw_invalid("product prior: stage cuts are not increasing within the circuit");
    for (; next_op < stage.last_op; ++next_op) {
      prop.apply_gate(effective_circuit.ops[next_op], n);
    }
    out.push_back(prop.freeze(b));
  }
  return out;
}

}  // namespace compqsim
