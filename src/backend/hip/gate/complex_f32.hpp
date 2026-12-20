// HIP-free 复数单精度值类型(布局与 float2 逐位一致:两个 float)。
// 门融合规划头(phase/mix/axial/cross/tile_cost)只以它声明系数,
// 从而脱离 <hip/hip_runtime.h> 可在 CPU 单测;设备侧经到 float2 的
// 隐式转换进入既有核函数(转换仅 HIP 编译可见,普通编译无此成员)。
#pragma once

namespace compqsim::backend::hip {

// 注意:成员不得带类内默认初始化——那会使类型非平凡,改变含其结构
// 的 kernel by-value 参数传递路径(实测 executor 融合核结果漂移)。
struct ComplexF32 {
  float x;
  float y;
#ifdef __HIP__
  __host__ __device__ operator float2() const { return make_float2(x, y); }
#endif
};

}  // namespace compqsim::backend::hip
