// hipSZ 设备编解码实现(仅 COMPQSIM_WITH_HIPSZ=ON 编入)。
#include "backend/hip/hipsz_codec.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

// 直接使用 hipSZ 公共内核头重实现压缩/解压入口(third-party 源码零改动):
// scratch 常驻于调用方、每轮 memset 重建必要初始化;线程几何与库入口
// 逐参数一致(32 线程/1024 chunk,确定性由同一 kernel + 同一几何保证)。
#include <hipSZ/hipSZ_kernels_f32.h>

namespace compqsim::backend::hip {
namespace {

constexpr unsigned kReduceThreads = 256;

// 两段归约的部分归约块数上界(中间产物数组容量)。原单 CTA 实现在大块
//(b>=20,>=8MiB)下受单线程块带宽限制,是编码守护的主导成本。
constexpr unsigned kMaxabsPartialBlocks = 512;
// 部分归约的每线程目标元素数(2 的幂;块数 = ceil(n/(threads*此值)) 截断)。
constexpr std::uint64_t kMaxabsAmpsPerThread = 8;

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

// 部分归约:grid-stride 扫描 + 共享内存两级归约,每块写部分最大/非有限
// 标志。fmax 忽略 NaN,非有限检测走独立标志位。
__global__ void maxabs_partial_kernel(const float2* amps, std::uint64_t n,
                                      double* partial_max, int* partial_nonfinite) {
  __shared__ double shared_max[kReduceThreads];
  __shared__ int shared_nonfinite[kReduceThreads];
  const std::uint64_t tid = threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * kReduceThreads;
  double local_max = 0.0;
  int local_nonfinite = 0;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * kReduceThreads + tid;
       i < n; i += stride) {
    const float2 v = amps[i];
    if (!isfinite(v.x) || !isfinite(v.y)) {
      local_nonfinite = 1;
    }
    local_max = fmax(local_max, fmax(fabs(double(v.x)), fabs(double(v.y))));
  }
  shared_max[threadIdx.x] = local_max;
  shared_nonfinite[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (unsigned s = kReduceThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
      shared_nonfinite[threadIdx.x] |= shared_nonfinite[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partial_max[blockIdx.x] = shared_max[0];
    partial_nonfinite[blockIdx.x] = shared_nonfinite[0];
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

// 终归约:单 CTA 归约部分产物(元素数 <= kMaxabsPartialBlocks),写出
// 最终 12B 结果。
__global__ void maxabs_final_kernel(const double* partial_max,
                                    const int* partial_nonfinite,
                                    unsigned partial_count, double* out_max,
                                    int* out_nonfinite) {
  __shared__ double shared_max[kReduceThreads];
  __shared__ int shared_nonfinite[kReduceThreads];
  double local_max = 0.0;
  int local_nonfinite = 0;
  for (unsigned i = threadIdx.x; i < partial_count; i += kReduceThreads) {
    local_max = fmax(local_max, partial_max[i]);
    local_nonfinite |= partial_nonfinite[i];
  }
  shared_max[threadIdx.x] = local_max;
  shared_nonfinite[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (unsigned s = kReduceThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      shared_max[threadIdx.x] = fmax(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
      shared_nonfinite[threadIdx.x] |= shared_nonfinite[threadIdx.x + s];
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
  try {
    // 一个 16B 设备块同时承载 double 输出与 int 标志:单次分配,失败即
    // 抛出,无部分初始化需要回滚。④:pinned 读回目标 + 完成事件。
    void* block = nullptr;
    hip_check(hipMalloc(&block, sizeof(double) + sizeof(int)), "hipMalloc(maxabs out)");
    out_max_ = static_cast<double*>(block);
    out_nonfinite_ = reinterpret_cast<int*>(static_cast<std::byte*>(block) +
                                           sizeof(double));
    // 两段归约中间产物(单一分配,定容 kMaxabsPartialBlocks)。
    void* partials = nullptr;
    hip_check(hipMalloc(&partials,
                        kMaxabsPartialBlocks * (sizeof(double) + sizeof(int))),
              "hipMalloc(maxabs partials)");
    partial_max_ = static_cast<double*>(partials);
    partial_nonfinite_ = reinterpret_cast<int*>(
        static_cast<std::byte*>(partials) + kMaxabsPartialBlocks * sizeof(double));
    void* pinned = nullptr;
    hip_check(hipHostMalloc(&pinned, sizeof(GuardReadback), hipHostMallocDefault),
              "hipHostMalloc(maxabs pinned)");
    pinned_ = static_cast<GuardReadback*>(pinned);
    hip_check(hipEventCreateWithFlags(&done_, hipEventDisableTiming),
              "hipEventCreate(maxabs done)");
  } catch (...) {
    // A throwing constructor has no destructor: release each allocation that
    // was already obtained before a later allocation/event creation failed.
    if (done_) static_cast<void>(hipEventDestroy(done_));
    if (pinned_) static_cast<void>(hipHostFree(pinned_));
    if (partial_max_) static_cast<void>(hipFree(partial_max_));
    if (out_max_) static_cast<void>(hipFree(out_max_));
    throw;
  }
}

MaxAbsScanner::~MaxAbsScanner() {
  if (done_ != nullptr) {
    static_cast<void>(hipEventSynchronize(done_));
    static_cast<void>(hipEventDestroy(done_));
  }
  if (pinned_ != nullptr) {
    static_cast<void>(hipHostFree(pinned_));
  }
  if (partial_max_ != nullptr) {
    static_cast<void>(hipFree(partial_max_));  // 背衬为单一分配
  }
  if (out_max_ != nullptr) {
    static_cast<void>(hipFree(out_max_));
  }
}

std::uint64_t MaxAbsScanner::device_bytes() const noexcept {
  return (kMaxabsPartialBlocks + 1) * (sizeof(double) + sizeof(int));
}

void MaxAbsScanner::scan_async(const void* amps_float2, std::uint64_t num_amps,
                               hipStream_t stream) {
  // 块数:覆盖每线程 kMaxabsAmpsPerThread 个元素,截断到中间产物容量;
  // 下界 1(空输入也写出确定结果 0/无标志)。
  std::uint64_t blocks = (num_amps + kReduceThreads * kMaxabsAmpsPerThread - 1) /
                         (kReduceThreads * kMaxabsAmpsPerThread);
  if (blocks > kMaxabsPartialBlocks) {
    blocks = kMaxabsPartialBlocks;
  }
  if (blocks == 0) {
    blocks = 1;
  }
  hipLaunchKernelGGL(maxabs_partial_kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kReduceThreads), 0, stream,
                     static_cast<const float2*>(amps_float2), num_amps,
                     partial_max_, partial_nonfinite_);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP maxabs partial launch failed: ") +
                             hipGetErrorString(err));
  }
  hipLaunchKernelGGL(maxabs_final_kernel, dim3(1), dim3(kReduceThreads), 0, stream,
                     partial_max_, partial_nonfinite_,
                     static_cast<unsigned>(blocks), out_max_, out_nonfinite_);
  err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP maxabs final launch failed: ") +
                             hipGetErrorString(err));
  }
  // 异步读回 pinned 目标:两段式(8B double + 4B int,与 ② 同构 ——
  // 12B 联合拷贝在本 DTK 上报 invalid argument)。
  hip_check(hipMemcpyAsync(&pinned_->max_abs, out_max_, sizeof(double),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(maxabs pinned)");
  hip_check(hipMemcpyAsync(&pinned_->nonfinite, out_nonfinite_, sizeof(int),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(maxabs pinned nf)");
  hip_check(hipEventRecord(done_, stream), "hipEventRecord(maxabs)");
  in_flight_ = true;
}

bool MaxAbsScanner::poll_scan(MaxAbsResult& out) {
  if (!in_flight_) {
    return false;
  }
  const hipError_t state = hipEventQuery(done_);
  if (state == hipErrorNotReady) {
    return false;
  }
  hip_check(state, "hipEventQuery(maxabs)");
  out.max_abs = pinned_->max_abs;                 // 事件完成 → 可读
  out.nonfinite = pinned_->nonfinite != 0;         // int → bool 转换
  in_flight_ = false;
  return true;
}

MaxAbsResult MaxAbsScanner::scan(const void* amps_float2, std::uint64_t num_amps,
                                hipStream_t stream) {
  // 同步封装(查询上下文等安全点路径):异步提交 + 事件等待 + 推进。
  scan_async(amps_float2, num_amps, stream);
  hip_check(hipEventSynchronize(done_), "hipEventSynchronize(maxabs)");
  MaxAbsResult result;
  poll_scan(result);
  return result;
}

bool hipsz_effective_bound(double requested, float& effective) noexcept {
  if (!(requested > 0.0) || !std::isfinite(requested) ||
      requested > double(std::numeric_limits<float>::max())) {
    return false;
  }
  float bound = static_cast<float>(requested);
  if (double(bound) > requested) {
    bound = std::nextafter(bound, 0.0f);
  }
  if (bound < std::numeric_limits<float>::min() ||
      !std::isfinite(2.0f * bound) || !std::isfinite(0.5f / bound)) {
    return false;
  }
  effective = bound;
  return true;
}

bool hipsz_quantization_safe(double max_abs, double error_bound) {
  float bound = 0.0f;
  if (!hipsz_effective_bound(error_bound, bound) || !std::isfinite(max_abs) ||
      max_abs < 0.0 || max_abs > double(std::numeric_limits<float>::max())) {
    return false;
  }
  // 扫描器返回精确提升的 float 最大幅值。其它调用者的上界向上取整,
  // 再复现厂商 f32 的 reciprocal/product,避免用 double 商低估实际量化值。
  float upper = static_cast<float>(max_abs);
  if (double(upper) < max_abs) {
    upper = std::nextafter(upper, std::numeric_limits<float>::infinity());
  }
  const float inverse = 0.5f / bound;
  const float scaled = upper * inverse;
  const double max_quant = double(scaled) + 1.0;
  return std::isfinite(scaled) && max_quant <= std::numeric_limits<int>::max() / 4.0;
}

HipSZCodecScratch::~HipSZCodecScratch() {
  if (len_done != nullptr) {
    static_cast<void>(hipEventSynchronize(len_done));
    static_cast<void>(hipEventDestroy(len_done));
  }
  if (pinned_len != nullptr) {
    static_cast<void>(hipHostFree(pinned_len));
  }
  if (backing_ != nullptr) {
    static_cast<void>(hipFree(backing_));  // 三数组共用背衬:一次释放
  }
}

void HipSZCodecScratch::ensure_len_readback() {
  if (len_done != nullptr) {
    return;
  }
  hip_check(hipHostMalloc(reinterpret_cast<void**>(&pinned_len), sizeof(unsigned int),
                          hipHostMallocDefault),
            "hipHostMalloc(cmp pinned)");
  hip_check(hipEventCreateWithFlags(&len_done, hipEventDisableTiming),
            "hipEventCreate(cmp done)");
}

void HipSZCodecScratch::ensure(std::size_t off_size, hipStream_t stream) {
  if (off_capacity_ >= off_size) {
    return;
  }
  // 增长:先同步流(旧缓冲可能仍被在途 kernel 引用)再释放重配。三组
  // 偏移/标志数组合并为单一背衬分段(256B 对齐边界),每轮必要初始化
  // 由 clear_async 一次 memset 覆盖整个背衬 —— 与三次独立 memset 逐
  // 字节等价(rate-0 路径依赖零初值)。
  hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(scratch grow)");
  if (backing_ != nullptr) {
    static_cast<void>(hipFree(backing_));
    cmp_offset = nullptr;
    loc_offset = nullptr;
    flag = nullptr;
    backing_ = nullptr;
    backing_bytes_ = 0;
    off_capacity_ = 0;
  }
  const auto align256 = [](std::size_t bytes) {
    return (bytes + 255) & ~static_cast<std::size_t>(255);
  };
  const std::size_t cmp_bytes = align256(off_size * sizeof(unsigned int));
  const std::size_t loc_bytes = align256(off_size * sizeof(unsigned int));
  const std::size_t flag_bytes = align256(off_size * sizeof(int));
  backing_bytes_ = cmp_bytes + loc_bytes + flag_bytes;
  unsigned char* p = nullptr;
  hip_check(hipMalloc(reinterpret_cast<void**>(&p), backing_bytes_),
            "hipMalloc(scratch)");
  backing_ = p;
  cmp_offset = reinterpret_cast<unsigned int*>(p);
  loc_offset = reinterpret_cast<unsigned int*>(p + cmp_bytes);
  flag = reinterpret_cast<int*>(p + cmp_bytes + loc_bytes);
  off_capacity_ = off_size;
}

void HipSZCodecScratch::clear_async(hipStream_t stream) {
  // 三段位于 256B 对齐偏移:必须覆盖整个背衬(含段间填充)才能保证三
  // 数组有效段全部清零;段外多清的字节无副作用。
  hip_check(hipMemsetAsync(backing_, 0, backing_bytes_, stream),
            "hipMemsetAsync(scratch)");
}

void hipsz_compress_async(const void* ws_slot_float2, unsigned char* out_dev,
                          std::size_t nb_ele, double error_bound,
                          hipStream_t stream, HipSZCodecScratch& scratch) {
  float effective_bound = 0.0f;
  if (!hipsz_effective_bound(error_bound, effective_bound)) {
    throw std::invalid_argument("compqsim: hipSZ bound is outside the supported FP32 domain");
  }
  scratch.ensure_len_readback();
  hipEvent_t const done = scratch.len_done;
  const std::size_t gsize = (nb_ele + 32u * 1024u - 1) / (32u * 1024u);
  const std::size_t off_size = gsize + 1;
  scratch.ensure(off_size, stream);
  // 每轮必要初始化(与库入口逐字节同构;rate-0 路径依赖零初值)。
  scratch.clear_async(stream);
  hipLaunchKernelGGL(hipSZ_compress_kernel_plain_f32, dim3(static_cast<unsigned>(gsize)),
                     dim3(32), 2 * sizeof(unsigned int), stream,
                     static_cast<const float*>(ws_slot_float2), out_dev,
                     scratch.cmp_offset, scratch.loc_offset, scratch.flag, effective_bound,
                     nb_ele);
  hip_check(hipGetLastError(), "hipSZ compress launch");
  // ④:尾部偏移元素(4B)异步读回 pinned + 完成事件 —— 不再流同步/
  // 阻塞 D2H。poll_compress 经事件判定后按库同式推得最终长度。
  hip_check(hipMemcpyAsync(scratch.pinned_len,
                           scratch.cmp_offset + (off_size - 1), sizeof(unsigned int),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync(cmp size pinned)");
  hip_check(hipEventRecord(done, stream), "hipEventRecord(compress)");
}

bool poll_compress(std::size_t* cmp_size, hipStream_t stream,
                   HipSZCodecScratch& scratch, std::size_t nb_ele) {
  static_cast<void>(stream);
  const hipError_t state = hipEventQuery(scratch.len_done);
  if (state == hipErrorNotReady) {
    return false;
  }
  hip_check(state, "hipEventQuery(compress)");
  // 与库 finalize 同式。事件完成即保证压缩 kernel 与 4B 异步读回都已
  // 落地:pinned 值就是 cmp 尾部偏移元素,直接取用,省一次同步
  // hipMemcpy 往返;仅 rate-0(glob 为 0)时按库同式取 loc 尾部(事件
  // 已就绪,读回即返回,无等待)。
  const std::size_t gsize = (nb_ele + 32u * 1024u - 1) / (32u * 1024u);
  const int off_size = static_cast<int>(gsize + 1);
  unsigned int glob_sync = *scratch.pinned_len;
  if (glob_sync == 0) {
    unsigned int local_tail = 0;
    hip_check(hipMemcpy(&local_tail, scratch.loc_offset + off_size - 1,
                        sizeof(unsigned int), hipMemcpyDeviceToHost),
              "hipMemcpy(cmp tail loc)");
    glob_sync = local_tail;
  }
  *cmp_size = static_cast<std::size_t>(glob_sync) +
              (nb_ele + 32u * 1024u - 1) / (32u * 1024u) * (32u * 1024u) / 32u;
  return true;
}

void hipsz_compress(const void* ws_slot_float2, unsigned char* out_dev,
                    std::size_t nb_ele, double error_bound, std::size_t* cmp_size,
                    hipStream_t stream, HipSZCodecScratch& scratch) {
  // 同步封装(安全点路径):异步提交 + 事件等待 + 推进。
  hipsz_compress_async(ws_slot_float2, out_dev, nb_ele, error_bound, stream, scratch);
  hip_check(hipEventSynchronize(scratch.len_done), "hipEventSynchronize(compress)");
  while (!poll_compress(cmp_size, stream, scratch, nb_ele)) {
  }
}

void hipsz_decompress(void* ws_slot_float2, const unsigned char* in_dev,
                      std::size_t nb_ele, std::size_t cmp_size, double error_bound,
                      hipStream_t stream, HipSZCodecScratch& scratch) {
  static_cast<void>(cmp_size);
  float effective_bound = 0.0f;
  if (!hipsz_effective_bound(error_bound, effective_bound)) {
    throw std::invalid_argument("compqsim: hipSZ decode bound is outside the supported FP32 domain");
  }
  const std::size_t gsize = (nb_ele + 32u * 1024u - 1) / (32u * 1024u);
  const std::size_t off_size = gsize + 1;
  scratch.ensure(off_size, stream);
  scratch.clear_async(stream);
  hipLaunchKernelGGL(hipSZ_decompress_kernel_plain_f32, dim3(static_cast<unsigned>(gsize)),
                     dim3(32), 2 * sizeof(unsigned int), stream,
                     static_cast<float*>(ws_slot_float2),
                     const_cast<unsigned char*>(in_dev), scratch.cmp_offset,
                     scratch.loc_offset, scratch.flag, effective_bound, nb_ele);
  hip_check(hipGetLastError(), "hipSZ decompress launch");
  hip_check(hipGetLastError(), "hipSZ decompress");
}

}  // namespace compqsim::backend::hip
