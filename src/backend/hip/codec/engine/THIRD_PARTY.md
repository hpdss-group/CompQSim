# FP32 device codec attribution

The files in `primitives/`, the QABS kernels in `raw_primitives.hpp`, and
the packed-chunk copy in `decode.hip` derive from hipPFPL at
`69747ea2b44abcbef19ddd1b3e369e6d91655228`. They are used under the BSD
3-Clause license in `LICENSE.hipPFPL`. Imported LC Framework code retains
its file-level notices, including the original contributor list and full
BSD 3-Clause terms.

The source inputs were `src/include/{hip_warp32,prefix_sum}.h`,
`src/components/d_{BIT_4,RZE_1}.h` and the three RZE dependencies in
`src/components/include/`. The QABS and copy functions are taken from
`src/f32_abs_comp_gpu.hip` and `src/f32_abs_decomp_gpu.hip`.

The bounded Raw batch context derives from hipPFPL's FP32 batch context
with CompQSim's rate-probe, dither, and Rice overlays. These additions and
their device workspace are owned and built by CompQSim.
