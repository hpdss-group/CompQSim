# CompQSim

## Scope and evidence

- Inspect the relevant source, diff, failure or document first. Check assumptions against evidence.
- Read the applicable `.agents/skills/<name>/SKILL.md` before acting on a matching task.
  Use explicitly requested skills. Load supporting references only as needed.
  If no skill applies, continue with the relevant project files.
- Prefer the simplest correct change. Follow local conventions and preserve user edits,
  failure records and unrelated files.
- For complex or risky work, state material assumptions, a short plan and verification criteria.
  Ask only when a missing decision materially affects the result.
- Get explicit maintainer approval before architectural refactoring or creating or changing skills.
  Treat redesigns of public contracts, block protocols or cross-module ownership as architectural changes.
  For issues outside scope, report the impact, proposed fix, benefits, risks and affected modules.

## Project contracts

- See `docs/architecture.md` for ownership and execution. Persist encoded blocks.
  Materialize dense amplitudes only in temporary device workspaces. Exchange encoded block
  payloads via RCCL with MPI coordination.
- Use one MPI rank per device and the same SPMD path for single and multiple ranks.
  Call collective queries with identical arguments in the same order on every rank.
  `stats()` and `num_qubits()` are local reads. See `include/compqsim/result.hpp`.
- Preserve the distinction between coordinated configuration errors and execution failures
  that require a rank-local diagnostic and `MPI_Abort(42)`.
- Keep device allocation out of planner and gate indexing and codec algorithms out of runtime.
  Keep HIP and MPI types out of public headers and core. Use C++17 and target-scoped CMake settings.
  Check dependency changes with `bash scripts/check_deps.sh`.
- For builds and tests, use the current sections of `docs/development.md` and `tests/COVERAGE.md`.
  Verify presets and commands against `CMakePresets.json`, `scripts/run_tests.sh` and the test
  registrations in `CMakeLists.txt` or the CMake files it includes.
  Flag discrepancies between intended contracts and actual behavior.

## Verification and resources

- Use `qsim-test` for test selection, bug fixes and behavior changes. Reproduce bugs when practical.
  Configure the preset if needed. For broad CPU feedback use `bash scripts/run_tests.sh fast`.
  Production simulation requires HIP and MPI. For documentation edits check affected links and examples.
- For codec changes consult `docs/fidelity-profiles.md`. Never weaken independent references,
  thresholds or golden data to make a test pass. Check path activation and retained output when
  claiming codec coverage.
- Use `qsim-performance-benchmark` for performance comparisons and multicard acceptance.
  Use device-specific skills for matching toolchain, communication or kernel tasks.
- Follow the project GPU locking procedure. Before any benchmark, check workloads on all target
  nodes with `bash scripts/check_nodes_idle.sh`, passing remote hosts as additional arguments.
  Keep the log and verify active jobs. Use only idle nodes. If uncertain, defer measurement.
  Never stop other workloads.
- Verify the affected behavior and report actual results and remaining gaps. Empty selections
  and skipped tests cannot establish a pass. Continue independent work if hardware is unavailable.
