// Startup configuration checks that must agree across every rank before any
// compression path branches. Pure host code: no MPI, no HIP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace compqsim::compression {

struct StartupCheck {
  bool ok = true;
  std::string error;
  std::uint64_t digest = 0;
};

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
    "COMPQSIM_S3_RECEIVE_READY", "COMPQSIM_MPI_READY_TRACE"};

// Rejects retired production switches (now compiled in), validates the values
// of the remaining performance/diagnostic variables and returns a stable digest
// of their normalized state.
StartupCheck validate_compression_environment();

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

// Builds the table above from the current environment. When a retired switch
// is set, ok=false and digests stay zero (same contract as the startup check).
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
  std::size_t cut = 0;
  std::uint32_t qubits = 0;
  std::vector<TemplateHintTerm> terms;
};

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
// uint64_t, so a 32-qubit recipe cannot shift out of range.
TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        const std::vector<std::size_t>& stage_cuts);

std::uint64_t combine_startup_digest(std::uint64_t a, std::uint64_t b);

// Diagnostic stage norm audit; default off and included in the startup
// digest. Pure environment read (describe stays read-only); the driver
// resolves it once per simulate and threads it through the stage config.
bool norm_audit_enabled();

// Per-simulate snapshot of the runtime switches the execution path needs.
// trace_path is rank-local (excluded from the startup digest by design);
// norm_audit is digest-covered. The owning string keeps the trace path
// alive for the whole run; later environment changes do not affect it.
struct RuntimeSwitches {
  bool norm_audit = false;
  std::optional<std::string> trace_path;
};
RuntimeSwitches snapshot_runtime_switches();

}  // namespace compqsim::compression
