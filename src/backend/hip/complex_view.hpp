#pragma once

#include <cstddef>
#include <hip/hip_runtime.h>

#include "backend/workspace_layout.hpp"

namespace compqsim::backend::hip {

// Non-owning logical complex spans. Only the pointers for the selected layout
// are populated; SoA plane origins/offsets are set by the workspace owner.
struct ComplexView {
  float2* aos = nullptr;
  float* real = nullptr;
  float* imaginary = nullptr;
};
struct ConstComplexView {
  const float2* aos = nullptr;
  const float* real = nullptr;
  const float* imaginary = nullptr;
};

__host__ __device__ inline ConstComplexView as_const(ComplexView view) {
  return {view.aos, view.real, view.imaginary};
}
__host__ __device__ inline ComplexView offset_view(ComplexView view, std::size_t offset) {
  return {view.aos ? view.aos + offset : nullptr,
          view.real ? view.real + offset : nullptr,
          view.imaginary ? view.imaginary + offset : nullptr};
}
__host__ __device__ inline ConstComplexView offset_view(ConstComplexView view, std::size_t offset) {
  return {view.aos ? view.aos + offset : nullptr,
          view.real ? view.real + offset : nullptr,
          view.imaginary ? view.imaginary + offset : nullptr};
}

template <WorkspaceLayout Layout>
__device__ __forceinline__ float2 load(ConstComplexView view, std::size_t i) {
  if constexpr (Layout == WorkspaceLayout::kAoS) return view.aos[i];
  else return make_float2(view.real[i], view.imaginary[i]);
}
template <WorkspaceLayout Layout>
__device__ __forceinline__ float2 load(ComplexView view, std::size_t i) {
  return load<Layout>(as_const(view), i);
}
template <WorkspaceLayout Layout>
__device__ __forceinline__ void store(ComplexView view, std::size_t i, float2 value) {
  if constexpr (Layout == WorkspaceLayout::kAoS) view.aos[i] = value;
  else {
    view.real[i] = value.x;
    view.imaginary[i] = value.y;
  }
  return;
}

}  // namespace compqsim::backend::hip
