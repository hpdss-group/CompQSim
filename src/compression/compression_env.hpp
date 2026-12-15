// Startup configuration checks that must agree across every rank before any
// compression path branches. Pure host code: no MPI, no HIP.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace compqsim::compression {

struct StartupCheck {
  bool ok = true;
  std::string error;
  std::uint64_t digest = 0;
};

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

// Diagnostic stage norm audit; default off and included in the startup digest.
bool norm_audit_enabled();

}  // namespace compqsim::compression
