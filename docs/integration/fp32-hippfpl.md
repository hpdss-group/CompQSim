# AoS FP32 and hipPFPL integration

Work branch: `dev_ztx`. State storage, working sets, prepared gate coefficients,
gate arithmetic and codec inputs/outputs use FP32 AoS (8 bytes per amplitude).
Public angles/results and independent reference calculations remain FP64;
probability/norm products promote components before multiplication. SoA is deferred.

## Milestone 1: FP32 substrate

HIP Release builds with DTK 26.04, gfx936, MPI and pinned hipSZ
`edaa03ffb5f8bfaea8190ea84d8c359ae0a8c1de`. Wire and block format version 2
reject version 1 in Release as well as Debug. No FP64 production toggle.

Validation on 2026-10-28, visible card 1 / PCI 0000:09:00.0:

- HIP Release CPU/CLI tier: 161/161 CTest entries passed.
- HIP smoke, all gate kernel cases, blocked runtime core: passed.
- CPU-only core build passed; 161/162 tests passed. The CLI simulation entry
  requires MPI and failed in this intentionally MPI-disabled build. Its full
  HIP+MPI run passed above.
- MQT corpus: initially not configured, so the all-skipped run is NOT a pass.
  Independent golden generation and rerun remain pending.
- Native hipSZ FP32 strict ABS probes: 5/8 cases passed; 3 cases failed with
  8 failed assertions (including n=64/eb=1e-9 and n=1000 sine/eb=1e-6).
  The adapter must add true roundtrip validation and exact Raw fallback before
  this integration can claim strict ABS. Bounds, seeds and inputs are preserved.

Local logs: `build/hip-fast-test.log`, `build/hip-fp32-test.log`,
`build/cpu-test.log`, dependency pins in `build/dependencies/manifest.json`.
These are intermediate results, not final codec/controller acceptance.

## Remaining milestones

1. Integrate pinned hipPFPL source `207fc1b30f973162fddc18ccfc54a8ded9a2c9de`
   with four selectable algorithms: pfpl, pfpl_raw, pfpl_xor, pcodec. No profiles.
2. Add per-component FP32 streams at the codec boundary, native preflight,
   true ABS validation, exact fallbacks, versioned metadata and admitted scratch.
3. Add RMS and basic fidelity_model acceptance at actual planner stage boundaries,
   with isolated candidates and rollback; preserve existing gate/order/window mapping.
4. Validate native use, retries, resource boundaries, independent FP64 final H,
   single-rank and distributed execution. Default becomes pfpl_raw with H >= .999.
