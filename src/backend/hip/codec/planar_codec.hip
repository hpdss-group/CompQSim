#include "compression/unified_window_budget.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "compression/native_packet.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"
#include "backend/hip/codec/planar_native_batch.hpp"
#include "backend/hip/codec/planar_native_reload.hpp"
#include "backend/hip/codec/planar_reduction.hpp"
#include "backend/hip/codec/planar_quality.hpp"
#include "backend/hip/codec/planar_selection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>
#include <utility>

#include "backend/hip/codec/engine/batch_codec.hpp"
#include "backend/hip/codec/engine/dither_grid.hpp"
#include "backend/hip/codec/engine/rate_probe.hpp"

namespace compqsim::backend::hip {

namespace {
using compression::BlockQuality;
#include "backend/hip/codec/planar_kernels.inc"

}  // namespace

struct PlanarCodec::Impl {
#include "backend/hip/codec/planar_impl_prepare.inc"
#include "backend/hip/codec/planar_impl_nominate.inc"
#include "backend/hip/codec/planar_impl_encode.inc"
};

#include "backend/hip/codec/planar_public.inc"
}  // namespace compqsim::backend::hip
