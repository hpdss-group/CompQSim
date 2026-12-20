// Startup configuration checks that must agree across every rank before any
// compression path branches. Pure host code: no MPI, no HIP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace compqsim::compression {

// Single registry of retired experiment switches (formerly-default paths are
// now compiled in; setting any of these is a startup error, not a silent
// no-op). Shared by compression_env validation and the HIP execution
// context, which enforces the same list at construction. Order is part of
// the startup digest canonical form: append new retirements at the end.
inline constexpr const char* kRetiredEnvVars[] = {
    "COMPQSIM_UNIFIED_CERTIFIED_COMMIT", "COMPQSIM_UNIFIED_CERTIFIED_RETIRE",
    "COMPQSIM_UNIFIED_GUARDED", "COMPQSIM_UNIFIED_AFFINE",
    "COMPQSIM_UNIFIED_WINDOW_BUDGET", "COMPQSIM_COMPARE_TRIANGLE",
    "COMPQSIM_PROOF_STAGE_GAIN", "COMPQSIM_PROOF_REAL_DITHER",
    "COMPQSIM_PROOF_REAL_DITHER_RECODE", "COMPQSIM_PROOF_REAL_DITHER_FAST_RATE",
    "COMPQSIM_PROOF_REAL_DITHER_FUSE_RELOAD", "COMPQSIM_PROOF_SHARED_QUANT",
    "COMPQSIM_ORBIT_ALIAS", "COMPQSIM_ORBIT_GROUP_ORDER", "COMPQSIM_UNIFIED_ORBIT_RESERVE",
    "COMPQSIM_DITHER_GRID", "COMPQSIM_DITHER_MOMENT_NOMINATION",
    "COMPQSIM_REAL_WIRE", "COMPQSIM_INDEX_TEMPLATE", "COMPQSIM_TEMPLATE_SCREEN",
    "COMPQSIM_PFPL_TEMPLATE_BUDGET_SCREEN", "COMPQSIM_PFPL_RICE",
    "COMPQSIM_PFPL_PREDICT", "COMPQSIM_PFPL_ABS_RATE_MASS",
    "COMPQSIM_TEMPLATE_HINTS",
    // Fast-path A/B switches retired: the formerly-default path is the only
    // path; setting any of these is a startup error, not a silent no-op.
    "COMPQSIM_PFPL_BUCKET_RELOAD", "COMPQSIM_PFPL_BUDGET_FAST_PIPELINE",
    "COMPQSIM_PFPL_BUDGET_FAST_RELOAD", "COMPQSIM_PFPL_BUDGET_FUSED_CHECKS",
    "COMPQSIM_PFPL_BUDGET_REUSE_DENSITY", "COMPQSIM_PFPL_DIRECT_INPUT",
    "COMPQSIM_PROOF_REAL_DITHER_FAST_MATH", "COMPQSIM_PROOF_REAL_DITHER_FAST_RELOAD",
    "COMPQSIM_S3_PIPELINE",
    // MPI-ready handshake experiments (formerly in the HIP execution context).
    "COMPQSIM_S3_MPI_READY_RETRY", "COMPQSIM_S3_GATE_BEFORE_ADMIT",
    "COMPQSIM_S3_RECEIVE_READY", "COMPQSIM_MPI_READY_TRACE",
    "COMPQSIM_TEMPLATE_SUBTYPE_ABLATION", "COMPQSIM_SHADOW_DEBIT",
    "COMPQSIM_PROOF_REAL_RECEIPTS"};

// One effective-compression-configuration table shared by the MPI startup
// digest and the experiment identity. `in_digest` entries must agree across
// ranks; `in_identity` entries are pinned in a benchmark run manifest and its
// per-run records. The two sets intentionally differ: e.g. deterministic key
// replay changes compression results (identity) but need not agree across
// ranks, while a per-rank trace path is neither. Retired entries are listed
// for diagnostics; their presence is a startup failure.
struct CompressionEnvEntry {
  std::string name;
  std::string value;
  bool retired = false;
  bool in_digest = false;
  bool in_identity = false;
};

struct CompressionEnvironmentDescription {
  bool ok = true;
  std::string error;
  std::string retired_present;
  std::uint64_t digest = 0;
  std::uint64_t identity_digest = 0;
  std::vector<CompressionEnvEntry> entries;
};

// Builds the table above from the current environment, capturing every
// variable exactly once: digest, identity and the runtime switches derived
// below all come from this single read. When a retired switch is set,
// ok=false and digests stay zero.
CompressionEnvironmentDescription describe_compression_environment();

struct TemplateHintPhase {
  std::uint64_t mask = 0;
  double turn = 0.0;
};

struct TemplateHintTerm {
  std::uint64_t support_mask = 0;
  std::uint64_t support_value = 0;
  std::vector<TemplateHintPhase> phases;
};

struct TemplateHintRecipe {
  std::uint32_t qubits = 0;
  std::vector<TemplateHintTerm> terms;
};

// The one separability rule shared by hint parsing and template
// specialization: within a block of the given width, the phase bits that
// are neither fixed by the term's support mask nor by the block index are
// "free". A phase is separable (representable as one per-bit rotation)
// exactly when it has at most one free bit; specialization formerly took
// only the lowest free bit, silently dropping the others.
inline std::uint64_t template_phase_vary_mask(std::uint64_t mask,
                                              std::uint64_t support_mask,
                                              std::size_t block_qubits) {
  if (block_qubits >= 64) return mask & ~support_mask;
  const std::uint64_t local_mask =
      block_qubits == 0 ? 0 : ((std::uint64_t{1} << block_qubits) - 1);
  return mask & local_mask & ~support_mask;
}

struct TemplateHintsParse {
  bool ok = true;
  std::string error;
  std::uint64_t content_hash = 0;
  std::vector<TemplateHintRecipe> recipes;
};

// The single hints parser in the tree. Empty path is valid and means no
// hints. Otherwise the file must exist, describe exactly one recipe per
// stage (stage_cuts[i] = stage i's last_op from the execution plan), use
// only bits within both the recipe qubit space and the circuit, and consume
// the whole file (a trailing partial record is an error). All masks are
// uint64_t, covering every layout up to kMaxQubits (63) without shift UB. Phase
// separability is judged at the actual block width (block_qubits, threaded
// from the execution plan by the production caller; the historical default
// of 16 is retained only for geometry-free callers).
// The trailing-argument and geometry-first overloads share one parser.
TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        const std::vector<std::size_t>& stage_cuts,
                                        std::size_t block_qubits = 16);
// Geometry-first overload with the same contract.
TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        std::size_t block_qubits,
                                        const std::vector<std::size_t>& stage_cuts);

std::uint64_t combine_startup_digest(std::uint64_t a, std::uint64_t b);

// Per-simulate runtime switches the execution path needs, derived from the
// one captured CompressionEnvironmentDescription (see describe_ above):
// the startup digest, the experiment identity and this snapshot therefore
// always describe the same environment read. trace_path is rank-local
// (excluded from the startup digest by design); norm_audit is
// digest-covered; dither_key_replay changes compression results
// (identity-covered, digest-local; covers both kReal and kQuantized
// dither keys — replay makes either path byte-reproducible). The owning string keeps the trace
// path alive for the whole run; later environment changes do not affect it.
struct RuntimeSwitches {
  bool norm_audit = false;
  bool dither_key_replay = false;
  std::optional<std::string> trace_path;
};
RuntimeSwitches runtime_switches(const CompressionEnvironmentDescription& description);

}  // namespace compqsim::compression
