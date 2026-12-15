# Multicard native-compression regression corpus

Source: the reviewer's isolated validation session on HPDPS-6 (2026-12-14),
produced by `compqsim_reference_export` from the committed qasm files. The
qasm, hints and reference metadata (`*.ref-info`) are committed; the FP64
reference payloads (`*.ref`) are not (4–64 MiB each). Regenerate them with:

    compqsim_reference_export --qasm <file>.qasm --out <file>.ref

and verify the SHA-256 in `SHA256SUMS`. A mismatch means the reference or the
circuit changed; investigate instead of accepting a different oracle.

| circuit | geometry | purpose |
| --- | --- | --- |
| `synth.qasm` | 20q / 180 ops | same input as the 180-run multicard experiment; b=16/g=18 gives 12 stages |
| `h17/h18/h19.qasm` | 17/18/19q all-H | analytic all-H states; bpg 1/2/4 |
| `low.qasm` | 18q, H on 16 qubits | zero-block + interleaved path |
| `real.qasm` | 20q RY + X | Real-projection trigger |
| `phase.qasm`, `phase.hints` | 20q | Phase-template trigger (hints use a 28-bit mask with zero high bits) |
| `alias.qasm` | 20q H + CX + X | Orbit-alias trigger |
| `sparse.qasm` | 20q, 4 H | sparse-template trigger |
| `flat.qasm` | 20q, shifted RY | flat/constant-template trigger |
| `wide.qasm` | 22q / 182 ops | wide geometry and n>16 groups |
| `h.qasm` | 20q, 20 H | uniform-superposition baseline |

`*.ref-info` records the reference geometry and `reference_norm_squared`; the
export used `--state-format binary-fp64` and the default block/group geometry
listed inside each file.
