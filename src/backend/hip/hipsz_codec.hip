// hipSZ 设备编解码实现(仅 COMPQSIM_WITH_HIPSZ=ON 编入)。
#include "backend/hip/hipsz_codec.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include <hipSZ.h>

namespace compqsim::backend::hip {
namespace {

constexpr unsigned kReduceThreads = 256;

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

// 单块归约:grid-stride 扫描 + 共享内存两级归约;fmax 忽略 NaN,
// 非有限检测走独立标志位。
__global__ void maxabs_kernel(const double2* amps, std::uint64_t n, double* out_max,
                              int* out_nonfinite) {
  __shared__ double shared_max[kReduceThreads];
  __shared__ int shared_nonfinite[kReduceThreads];
  const std::uint64_t tid = threadIdx.x;
  double local_max = 0.0;
  int local_nonfinite = 0;
  for (std::uint64_t i = tid; i < n; i += kReduceThreads) {
    const double2 v = amps[i];
    if (!isfinite(v.x) || !isfinite(v.y)) {
      local_nonfinite = 1;
    }
    local_max = fmax(local_max, fmax(fabs(v.x), fabs(v.y)));
  }
  shared_max[threadIdx.x] = local_max;
  shared_nonfinite[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (unsigned stride = kReduceThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
      shared_nonfinite[threadIdx.x] |= shared_nonfinite[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *out_max = shared_max[0];
    *out_nonfinite = shared_nonfinite[0];
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

}  // namespace

MaxAbsScanner::MaxAbsScanner() {
  // 一个 16B 设备块同时承载 double 输出与 int 标志:单次分配,失败即
  // 抛出,无部分初始化需要回滚。
  void* block = nullptr;
  hip_check(hipMalloc(&block, sizeof(double) + sizeof(int)), "hipMalloc(maxabs out)");
  out_max_ = static_cast<double*>(block);
  out_nonfinite_ = reinterpret_cast<int*>(static_cast<std::byte*>(block) +
                                         sizeof(double));
}

MaxAbsScanner::~MaxAbsScanner() {
  if (out_max_ != nullptr) {
    static_cast<void>(hipFree(out_max_));
  }
}

MaxAbsResult MaxAbsScanner::scan(const void* amps_double2, std::uint64_t num_amps,
                                 hipStream_t stream) {
  hipLaunchKernelGGL(maxabs_kernel, dim3(1), dim3(kReduceThreads), 0, stream,
                     static_cast<const double2*>(amps_double2), num_amps, out_max_,
                     out_nonfinite_);
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP maxabs kernel launch failed: ") +
                             hipGetErrorString(err));
  }
  MaxAbsResult result;
  hip_check(hipMemcpyAsync(&result.max_abs, out_max_, sizeof(double),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(maxabs)");
  hip_check(hipMemcpyAsync(&result.nonfinite, out_nonfinite_, sizeof(int),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(maxabs nf)");
  hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(maxabs)");
  return result;
}

bool hipsz_quantization_safe(double max_abs, double error_bound) {
  if (!(error_bound > 0.0) || !std::isfinite(error_bound) ||
      !std::isfinite(max_abs) || max_abs < 0.0) {
    return false;
  }
  const double max_quant = max_abs / (2.0 * error_bound) + 1.0;
  return max_quant <= std::numeric_limits<int>::max() / 4.0;
}

void hipsz_compress(const void* ws_slot_double2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream) {
  // 专用 f64 接口:errorBound 为 true double(通用接口经 float 截断,弃用)。
  hipSZ_compress_plain_f64(
      const_cast<double*>(static_cast<const double*>(ws_slot_double2)), out_dev, nb_ele,
      cmp_size, error_bound, stream);
  // 库入口返回 void:启动类失败只能经 per-thread 错误位捕获(异步运行
  // 错误随后续流同步 surfaced)。
  hip_check(hipGetLastError(), "hipSZ compress");
}

void hipsz_decompress(void* ws_slot_double2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream) {
  hipSZ_decompress_plain_f64(static_cast<double*>(ws_slot_double2),
                             const_cast<unsigned char*>(in_dev), nb_ele, cmp_size,
                             error_bound, stream);
  hip_check(hipGetLastError(), "hipSZ decompress");
}

}  // namespace compqsim::backend::hip
