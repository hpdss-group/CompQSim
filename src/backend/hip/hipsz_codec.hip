// hipSZ 设备编解码实现(仅 COMPQSIM_WITH_HIPSZ=ON 编入)。
#include "backend/hip/hipsz_codec.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

// 直接使用 hipSZ 公共内核头重实现压缩/解压入口(third-party 源码零改动):
// scratch 常驻于调用方、每轮 memset 重建必要初始化;线程几何与库入口
// 逐参数一致(32 线程/1024 chunk,确定性由同一 kernel + 同一几何保证)。
#include <hipSZ/hipSZ_kernels_f64.h>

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

namespace {

// 与库入口 hipSZ_finalize_cmp_size_f64 同式(字节级一致的前提)。
std::size_t finalize_cmp_size(const unsigned int* d_cmp_offset,
                              const unsigned int* d_loc_offset, int cmp_off_size,
                              std::size_t nb_ele) {
  unsigned int glob_sync = 0;
  hip_check(hipMemcpy(&glob_sync, d_cmp_offset + cmp_off_size - 1, sizeof(unsigned int),
                      hipMemcpyDeviceToHost),
            "hipMemcpy(cmp size)");
  if (glob_sync == 0) {
    unsigned int local_tail = 0;
    hip_check(hipMemcpy(&local_tail, d_loc_offset + cmp_off_size - 1,
                        sizeof(unsigned int), hipMemcpyDeviceToHost),
              "hipMemcpy(cmp size tail)");
    glob_sync = local_tail;
  }
  return static_cast<std::size_t>(glob_sync) +
         (nb_ele + 32u * 1024u - 1) / (32u * 1024u) * (32u * 1024u) / 32u;
}

}  // namespace

HipSZCodecScratch::~HipSZCodecScratch() {
  if (cmp_offset != nullptr) {
    static_cast<void>(hipFree(cmp_offset));
  }
  if (loc_offset != nullptr) {
    static_cast<void>(hipFree(loc_offset));
  }
  if (flag != nullptr) {
    static_cast<void>(hipFree(flag));
  }
}

void HipSZCodecScratch::ensure(std::size_t off_size, hipStream_t stream) {
  if (off_capacity_ >= off_size) {
    return;
  }
  // 增长:先同步流(旧缓冲可能仍被在途 kernel 引用)再释放重配。
  hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(scratch grow)");
  if (cmp_offset != nullptr) {
    static_cast<void>(hipFree(cmp_offset));
    static_cast<void>(hipFree(loc_offset));
    static_cast<void>(hipFree(flag));
  }
  const std::size_t bytes = off_size * sizeof(unsigned int);
  hip_check(hipMalloc(reinterpret_cast<void**>(&cmp_offset), bytes), "hipMalloc(scratch)");
  hip_check(hipMalloc(reinterpret_cast<void**>(&loc_offset), bytes), "hipMalloc(scratch)");
  hip_check(hipMalloc(reinterpret_cast<void**>(&flag), off_size * sizeof(int)),
            "hipMalloc(scratch)");
  off_capacity_ = off_size;
}

void hipsz_compress(const void* ws_slot_double2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream, HipSZCodecScratch& scratch) {
  const std::size_t gsize = (nb_ele + 32u * 1024u - 1) / (32u * 1024u);
  const std::size_t off_size = gsize + 1;
  scratch.ensure(off_size, stream);
  // 每轮必要初始化(与库入口逐字节同构;rate-0 路径依赖零初值)。
  hip_check(hipMemsetAsync(scratch.cmp_offset, 0, off_size * sizeof(unsigned int), stream),
            "hipMemsetAsync(scratch)");
  hip_check(hipMemsetAsync(scratch.loc_offset, 0, off_size * sizeof(unsigned int), stream),
            "hipMemsetAsync(scratch)");
  hip_check(hipMemsetAsync(scratch.flag, 0, off_size * sizeof(int), stream),
            "hipMemsetAsync(scratch)");
  hipLaunchKernelGGL(hipSZ_compress_kernel_plain_f64, dim3(static_cast<unsigned>(gsize)),
                     dim3(32), 2 * sizeof(unsigned int), stream,
                     static_cast<const double*>(ws_slot_double2), out_dev,
                     scratch.cmp_offset, scratch.loc_offset, scratch.flag, error_bound,
                     nb_ele);
  hip_check(hipGetLastError(), "hipSZ compress launch");
  // ② 同步取长度(与库入口同构);④ 改 pinned 目标 + 事件异步读回。
  hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(compress)");
  *cmp_size = finalize_cmp_size(scratch.cmp_offset, scratch.loc_offset,
                                static_cast<int>(off_size), nb_ele);
  hip_check(hipGetLastError(), "hipSZ compress");
}

void hipsz_decompress(void* ws_slot_double2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream, HipSZCodecScratch& scratch) {
  static_cast<void>(cmp_size);
  const std::size_t gsize = (nb_ele + 32u * 1024u - 1) / (32u * 1024u);
  const std::size_t off_size = gsize + 1;
  scratch.ensure(off_size, stream);
  hip_check(hipMemsetAsync(scratch.cmp_offset, 0, off_size * sizeof(unsigned int), stream),
            "hipMemsetAsync(scratch)");
  hip_check(hipMemsetAsync(scratch.loc_offset, 0, off_size * sizeof(unsigned int), stream),
            "hipMemsetAsync(scratch)");
  hip_check(hipMemsetAsync(scratch.flag, 0, off_size * sizeof(int), stream),
            "hipMemsetAsync(scratch)");
  hipLaunchKernelGGL(hipSZ_decompress_kernel_plain_f64, dim3(static_cast<unsigned>(gsize)),
                     dim3(32), 2 * sizeof(unsigned int), stream,
                     static_cast<double*>(ws_slot_double2),
                     const_cast<unsigned char*>(in_dev), scratch.cmp_offset,
                     scratch.loc_offset, scratch.flag, error_bound, nb_ele);
  hip_check(hipGetLastError(), "hipSZ decompress launch");
  hip_check(hipGetLastError(), "hipSZ decompress");
}

}  // namespace compqsim::backend::hip
