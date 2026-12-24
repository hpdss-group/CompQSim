// HIP-free 复数单精度值类型(布局与 float2 逐位一致:两个 float、8B 对齐)。
// 门融合规划头(phase/mix/axial/cross/tile_cost)只以它声明系数,
// 从而脱离 <hip/hip_runtime.h> 可在 CPU 单测;设备侧经自由函数 to_float2
// 显式转换进入既有核函数(转换仅 HIP 编译可见,普通编译无此定义)。
#pragma once

#include <cstddef>
#include <type_traits>

namespace compqsim::backend::hip {

// 注意:成员不得带类内默认初始化——那会使类型非平凡,改变含其结构
// 的 kernel by-value 参数传递路径(实测 executor 融合核结果漂移)。
struct alignas(8) ComplexF32 {
  float x;
  float y;
};

static_assert(sizeof(ComplexF32) == 2 * sizeof(float), "ComplexF32 size mismatch");
static_assert(alignof(ComplexF32) == 8, "ComplexF32 must match float2 alignment");
static_assert(std::is_trivial_v<ComplexF32>, "ComplexF32 must stay trivial");
static_assert(std::is_standard_layout_v<ComplexF32>, "ComplexF32 must stay standard layout");
static_assert(offsetof(ComplexF32, x) == 0, "ComplexF32 x offset mismatch");
static_assert(offsetof(ComplexF32, y) == sizeof(float), "ComplexF32 y offset mismatch");

#ifdef __HIP__
__host__ __device__ inline float2 to_float2(ComplexF32 value) {
  return make_float2(value.x, value.y);
}
#endif

}  // namespace compqsim::backend::hip
