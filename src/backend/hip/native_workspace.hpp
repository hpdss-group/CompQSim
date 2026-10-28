// Construction-free workspace accounting for hipPFPL at the pinned revision.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace compqsim::backend::hip {

// values is the number of FP32 scalars in one plane. Returns native device
// allocations only; input/output, trial buffers, runtime overhead and Pcodec's
// 16-byte pinned host readback are separate budget entries. Unsupported codec
// names or geometry throw. Select the construction device before calling:
// Pcodec queries hipCUB scratch size on its default stream without allocating
// buffers, launching kernels, or constructing a native context.
std::uint64_t hippfpl_native_workspace_bytes(const std::string& codec_name,
                                            std::size_t values);

}  // namespace compqsim::backend::hip
