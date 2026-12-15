# DCU stage-gain baseline

The source commit that introduces this record matches every regular source file in the native 28-qubit DCU-2 stage-gain pilot. The source package was assembled from CompQSim `ec99285` and the integration snapshot `4c4cbe2` with the V7 guarded budget, subtractive dither, pre-key Real routing and stage-wide gain. This commit materializes the combined sources.

- Source archive SHA-256 `09ae795107e54d6b41f4d61f6c2626969670cc70ddb8b333035090b777061878`
- Native pilot binary SHA-256 `681e50306ea2bc40815fb2797e423ae0684aa64e58c7e453d4369959fe03677f`
- Native dependency hipPFPL `69747ea2b44abcbef19ddd1b3e369e6d91655228`
- Pilot profile RSS, AoS, 28 qubits, block size 16 qubits, group size 22 qubits, target H 0.999, one rank
- Pilot coverage inverse product QFT, dense QAOA, SU2 VQE and TwoLocal VQE. Independent H was disabled.

Retired: the pilot's environment file, codec and switches no longer exist in
the current tree (the loader rejects them). This record is provenance for the
archived pilot binaries only; reproduce those results with the archived
sources named above, not with the current build.
