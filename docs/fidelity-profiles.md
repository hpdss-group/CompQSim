# Four accepted fidelity profiles

One implementation and one binary expose exactly four PFPLRaw fidelity profiles.

| Profile | Angular ledger | Scalar layout | Final-stage behavior |
| --- | --- | --- | --- |
| triangle-aos | Sum of measured angles | Interleaved real/imaginary | One bounded packet refinement, under the frozen admission conditions |
| triangle-soa | Sum of measured angles | Two scalar planes | Same triangle policy |
| rss-aos | Root sum of squared measured angles | Interleaved real/imaginary | Retarget an existing feasible gain toward modeled raw H |
| rss-soa | Root sum of squared measured angles | Two scalar planes | Same RSS policy |

The policies retain their accepted angle allowances, two independent measured response models, dynamic lambda, norm gain and its FP32 rounding bounds, invalid-candidate recovery, stable residual evaluation, and exact fallback. The triangle strategy also preserves its first-terminal-retry rule. These choices belong to the strategy rather than independently combinable research switches.

## Parameters and execution

Select a profile with --fidelity-profile triangle-aos, triangle-soa, rss-aos, or rss-soa. The shared --abs-budget defaults to 0.001, sets H_target = 1 - budget, and converts the dimensionless budget into the physical initial ABS tolerance using circuit width. All retired codec, mode, fixed-ABS, RMS, proposal, predictor and independent H selectors are rejected, including an explicit --codec pfpl_raw. The default is triangle-aos. A zero budget requests the existing H=1 exact-fallback boundary; a nonzero budget too small to represent H below1 is rejected by the CLI.

The accepted first-packet repair is generic for single-stage fidelity/ABS runs. It uses the available angular budget to seed the first physical tolerance. Multi-stage runs retain their frozen initial proposal. It does not recognize particular bit counts or circuit names.

The candidate is always computed from the committed input. Native packets are decoded and measured before selection. Raw and compensated candidates pass the same controller before a selected candidate debits the ledger. Rejected candidates cannot change the input state or consume accepted budget. Norm gain is stored with its state, charged once in complete serialized bytes, and applied before later gates.

Independent reference states are used only for offline acceptance, never as input to the controller. The triangle inequality motivates the additive angle ledger. Floating-point measurement intervals and gate roundoff have not been certified end to end, so an empirical H pass is not labeled a strict numerical guarantee. RSS remains an empirical accumulation model.

Public Options retains only FidelityStrategy, FidelityLayout and fidelity_error_budget. Its fidelity_target() derives 1-budget without a second stored target. The original budget double is used directly by budget * exp2(-.5 * double(n)); it is never reconstructed from rounded H. Raw/Zero remain internal exact storage, fallback and reference machinery; they are not another selectable compression mode. Fixed ABS, bare RMS, PlaneRMS proposals, baseline prediction and other compressor APIs are retired from the active implementation.

The scalar packet and gate workspace layout match: AoS profiles use one interleaved stream, SoA profiles use two planes. The old AoS-workspace-to-Planar adapter is removed. Canonical Raw/query packing remains required at external storage/query boundaries.

## Production code inventory

| Area | Purpose and production callers | Verification |
| --- | --- | --- |
| fidelity_policy.hpp | Shares the angle expressions used by ErrorController and modeled terminal overlap | Bitwise frozen/new synthetic and real-ledger replay |
| error_control.cpp/.hpp | Quality construction, ledger acceptance, proposal budget, bounded retry, exact fallback, initial single-stage seed | CPU control/budget tests; real-candidate replay; targeted GPU A/B |
| dynamic_lambda.hpp | Independent raw/projective response slopes and measured feedback; proposes tolerance without deciding acceptance | Bitwise raw/projective replay; controller tests |
| compensated_response.hpp | Constructs gain-aware quality and selects the next measured response | Response-path tests; GPU gain/retry cases |
| norm_gain.hpp | Constructs representable gain, norm interval, and multiplication roundoff allowance | Numeric boundary tests; gain-carry tests |
| invalid_recovery.hpp | Rejects invalid measurements and recovers a supported ABS anchor before exact fallback | Failure-recovery tests; inverse-QFT A/B |
| compensated_sum.hpp | Triangle on-demand stable stage reduction when ordinary compensation is invalid | Stable-quality tests and frozen trajectory preservation |
| terminal_gain_target.hpp | RSS final-stage gain retargeting without recompressing its payload | Terminal-gain unit tests; GPU RSS cases |
| window_driver.cpp | Coordinates candidate measurement, accepted state commit and whole-stage replay | Single/two-rank integration tests; complete A/B traces |
| backend/hip/planar_codec.* | AoS/SoA packet construction, Zero/Raw/native choice, decode and measured moments | Native numeric checks; packet tests; actual FP32 tolerance/bytes A/B |
| backend/hip/execution_context.hip | Owns codec workspace, candidate summaries, and applies retained gain | GPU codec/gain/transaction tests |
| block_format.* and wire_format.* | Current packet validation and complete storage/transport byte contracts | CPU malformed-packet/wire tests; GPU round trips |
| options, plan_digest, circuit_bench | Exactly four strategy/layout combinations, one original budget double, reproducible identity and H/bytes/timing evidence | CPU options/digest/benchmark helper tests |
| cmake/hippfpl.cmake | Pins the Raw FP32 SDK main revision and links hippfpl::raw_fp32 | Exact revision/dirty-source guards; HIP build |

No gate grouping, block partition, or execution-plan algorithm was changed.

## Retired mechanisms

The active implementation also removes fixed ABS, bare RMS, PlaneRMS proposals, baseline prediction, direct hipSZ/PFPL/pcodec alternatives, and their dedicated fields/tests. It removes subtractive dither and PTD1/PTD2 packets; dither participation counts; calibration/mixed RMS proposals; gate-count budget experiments; two-tolerance plane proposals; old low-response probes and recalibration; first-growth research caps; always-normalized proposal variants; arbitrary gentle/final-search combinations; and abandoned async-thread/fused-decode prototypes. The historical research runner directory is removed. Old research CMake cache options and removed CLI selectors fail explicitly.

PTD and PQG1/PQG2 historical packets remain readable by archived old programs. Current decoders reject these versions. This integration explicitly rolls back the two native quantization/grid repairs and retains the original PFPL Raw arithmetic and normal 16-byte packet header. Actual decoded ABS checking and the existing exact fallback remain unchanged; no new tolerance or control mechanism is added. Historical four-profile results stay archived under their original dependency and do not establish results for this rollback.

## Archive and restoration

The closeout archive is /workspace/recovery-20261031/four-profiles-closeout-20261105/archive. It contains the two Git bundles, exact four source tar files, working/index patches and untracked files, evidence path mapping, historical ignored results/configuration/binaries, and the plotting tool/inputs.

The original hipSZ ABS source is restored by 104 per-file SHA256 values under original-hipsz-abs-source. Its historical HEAD alone is not a source identity. The plot restoration regenerated all three SVGs and reproduced all three TSV tables exactly.

The oracles directory outside this repository preserves each historical version plus only the accepted single-stage seed and shared ABS/H repairs. Their source patches, compiler cache, native dependency, and binaries are sealed independently of the refactored implementation.

The user canceled the proposed four-profile 103-case rerun. Final acceptance uses a small representative A/B set, CPU tests, existing candidate ledgers, and single/two-rank GPU checks. Prepared full-run tooling is archive-only and has never been launched or queued.

## Existing RSS H counterexample found during closeout

Expanded canonical-profile coverage on 2026-11-05 found a 14-qubit, 141-gate, 16-stage complex workload with raw H=0.9988739956560143 in both RSS layouts. The frozen 6fcc binary and the refactored implementation produce identical H, FP32 tolerances, gains, complete bytes and candidate traces (AoS 8023 bytes; SoA 7971 bytes). This is an existing model limitation, not a refactoring regression. The hard H>=0.999 assertions and failure artifacts remain; the test suite is not fully green. No threshold or algorithm was changed to conceal it.

Evidence: /workspace/recovery-20261031/four-only-refactor-20261105/rss-complex-ab/attempt2/result.json. The user stopped further testing; no full n28 rerun or pending GPU queue remains.
