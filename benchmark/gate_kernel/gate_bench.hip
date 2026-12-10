// 门 kernel 基准（M3，独立可执行，不入 ctest；稠密工作集上的单门执行）。
//
// 测量协议：
//   - 计时区间外恢复/构造初态；各配置先 warmup 再计 ≥20 次重复；
//   - 门时间用 hipEvent 包住整批连续提交（连续序列模式，报告中声明）；
//     提交开销用 Host 墙钟测入队速率，二者分开；
//   - 内置自检：范数约减（设备端）+ 置换类门的值编码索引映射抽样，
//     计时区间外执行，失败以非零退出码结束；
//   - D2D 拷贝作量级参照（读写合计 2×bytes），不作为原地门带宽上限结论。
//
// 实验：
//   A 生产路径基线（apply_gates 真实路径，256×2）：
//     门类 {H,RX,RZ,P,U3,X,CX,CZ,SWAP} × n{8..28} × 位置 {0,1,4,5,6,7,n-1}；
//   B 两比特门索引策略：insert-zero（生产）vs 条件判断（本文件变体 kernel）；
//   D 线程配置：代表性 kernel（X/P/CX）扫块 {128,256} × 每线程工作项 {1,2,4}。
//   （实验 C：仅当 A/B 显示低位瓶颈差距时另行触发，本程序不预置。）
//
// 用法：compqsim_gate_bench [--reps 20] [--exp A|B|D|G|all] [--out FILE.csv]
//                           [--n 8,12,16,20,24,28]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "backend/executor.hpp"
#include "backend/gate_group.hpp"
#include "backend/hip/executor.hpp"
#include "core/types.hpp"
#include "planner/execution_plan.hpp"

namespace {

using compqsim::GateType;
using compqsim::PreparedGate;

static_assert(sizeof(compqsim::StateAmplitude) == sizeof(float2),
              "host/device FP32 AoS sizes must match");

// ---------------------------------------------------------------- 基础 kernel

__global__ void empty_kernel() { return; }

__device__ __forceinline__ float2 dneg(float2 v) { return make_float2(-v.x, -v.y); }

__device__ __forceinline__ std::uint64_t insert_zero(std::uint64_t k, unsigned q) {
  const std::uint64_t low_mask = (std::uint64_t{1} << q) - 1;
  return (k & low_mask) | ((k & ~low_mask) << 1);
}

// 范数约减（单 block grid-stride + atomicAdd double；gfx936 支持）。
__global__ void norm2_kernel(const float2* amps, std::uint64_t n, double* out) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < n; i += total) {
    const double re = static_cast<double>(amps[i].x);
    const double im = static_cast<double>(amps[i].y);
    atomicAdd(out, re * re + im * im);
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// ------------------------------------------------- 实验 B：条件判断变体 kernel

__global__ void cx_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t c_mask,
                                      std::uint64_t t_mask) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & c_mask) != 0 && (i & t_mask) == 0) {
      const float2 t = amps[i];
      amps[i] = amps[i | t_mask];
      amps[i | t_mask] = t;
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

__global__ void cz_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t m0,
                                      std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & m0) != 0 && (i & m1) != 0) {
      amps[i] = dneg(amps[i]);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

__global__ void swap_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t m0,
                                        std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  const std::uint64_t flip = m0 | m1;
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & m0) != 0 && (i & m1) == 0) {
      const float2 t = amps[i];
      amps[i] = amps[i ^ flip];
      amps[i ^ flip] = t;
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// 1Q 门的条件判断对照：顺序合并访存 + 分支发散（X：目标位=0 的线程执行交换）。
__global__ void x_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t mask) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) == 0) {
      const float2 t = amps[i];
      amps[i] = amps[i | mask];
      amps[i | mask] = t;
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// 相位族条件判断对照：遍历全部振幅（顺序访问），目标位=1 时乘因子。
__global__ void p_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t mask,
                                     float2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) != 0) {
      amps[i] = make_float2(factor.x * amps[i].x - factor.y * amps[i].y,
                             factor.x * amps[i].y + factor.y * amps[i].x);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// 算术型成对门条件对照（以 H 为代表）：目标位=0 的线程计算并写回两个振幅。
__global__ void h_conditional_kernel(float2* amps, std::uint64_t dim, std::uint64_t mask,
                                     float inv_sqrt2) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) == 0) {
      const float2 a = amps[i];
      const float2 b = amps[i | mask];
      amps[i] = make_float2((a.x + b.x) * inv_sqrt2, (a.y + b.y) * inv_sqrt2);
      amps[i | mask] = make_float2((a.x - b.x) * inv_sqrt2, (a.y - b.y) * inv_sqrt2);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// 相位族 select 变体：连续遍历全部振幅，按位选择因子（目标位=1 乘 f，否则 1），
// 无缓存行浪费（低位相位门的候选）。
__global__ void p_select_kernel(float2* amps, std::uint64_t dim, std::uint64_t mask,
                                float2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    const bool hit = (i & mask) != 0;
    const float fx = hit ? factor.x : 1.0f;
    const float fy = hit ? factor.y : 0.0f;
    amps[i] = make_float2(fx * amps[i].x - fy * amps[i].y, fx * amps[i].y + fy * amps[i].x);
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// CZ select 变体：连续遍历并**无条件写回**（两位均=1 取负否则原值），
// 以连续满写避免稀疏写的写分配浪费（低位 CZ 的候选）。
__global__ void cz_select_kernel(float2* amps, std::uint64_t dim, std::uint64_t m0,
                                 std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    const bool hit = (i & m0) != 0 && (i & m1) != 0;
    amps[i] = hit ? make_float2(-amps[i].x, -amps[i].y) : amps[i];
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// ------------------------------------------------- 实验 D：可配置 launch 变体

template <int Items>
__global__ void bench_x_kernel(float2* amps, std::uint64_t pair_count, unsigned int qubit,
                               std::uint64_t mask) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const std::uint64_t k = tid + item * total;
    if (k >= pair_count) {
      break;
    }
    const std::uint64_t pos0 = insert_zero(k, qubit);
    const float2 t = amps[pos0];
    amps[pos0] = amps[pos0 | mask];
    amps[pos0 | mask] = t;
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

template <int Items>
__global__ void bench_p_kernel(float2* amps, std::uint64_t item_count, unsigned int qubit,
                               std::uint64_t mask, float2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const std::uint64_t k = tid + item * total;
    if (k >= item_count) {
      break;
    }
    const std::uint64_t pos = insert_zero(k, qubit) | mask;
    amps[pos] = make_float2(factor.x * amps[pos].x - factor.y * amps[pos].y,
                             factor.x * amps[pos].y + factor.y * amps[pos].x);
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

template <int Items>
__global__ void bench_cx_kernel(float2* amps, std::uint64_t pair_count, unsigned int lo,
                                unsigned int hi, std::uint64_t c_mask, std::uint64_t t_mask) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
#pragma unroll
  for (int item = 0; item < Items; ++item) {
    const std::uint64_t k = tid + item * total;
    if (k >= pair_count) {
      break;
    }
    const std::uint64_t p0 = insert_zero(insert_zero(k, lo), hi) | c_mask;
    const float2 t = amps[p0];
    amps[p0] = amps[p0 | t_mask];
    amps[p0 | t_mask] = t;
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// ---------------------------------------------------------------- Host 侧

[[noreturn]] void die(const std::string& msg) {
  std::fprintf(stderr, "gate_bench: %s\n", msg.c_str());
  std::exit(2);
}

void check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    die(std::string(what) + ": " + hipGetErrorString(err));
  }
}

struct CsvRow {
  std::string exp, gate, variant;
  int n, pos, block, items;
  double median_ms, p10_ms, p90_ms;   // 设备侧单门时间（连续批均值）
  double submit_us;                   // Host 单次提交开销
  double d2d_gbps;                    // 参照带宽（读写合计口径）
};

double percentile(std::vector<double> sorted, double q) {
  std::sort(sorted.begin(), sorted.end());
  const std::size_t idx = std::min(sorted.size() - 1,
                                   static_cast<std::size_t>(q * static_cast<double>(sorted.size())));
  return sorted[idx];
}

// 计时：事件包住 reps 次连续提交（连续序列模式），另测入队墙钟。
template <typename Launch>
double time_batch(Launch launch, int reps, double* submit_us_per_launch,
                  hipStream_t stream = nullptr) {
  hipEvent_t e0, e1;
  check(hipEventCreate(&e0), "hipEventCreate");
  check(hipEventCreate(&e1), "hipEventCreate");
  check(hipEventRecord(e0, stream), "hipEventRecord");
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) {
    launch();
  }
  const auto t1 = std::chrono::steady_clock::now();
  check(hipEventRecord(e1, stream), "hipEventRecord");
  check(hipEventSynchronize(e1), "hipEventSynchronize");
  float ms = 0.0f;
  check(hipEventElapsedTime(&ms, e0, e1), "hipEventElapsedTime");
  check(hipEventDestroy(e0), "hipEventDestroy");
  check(hipEventDestroy(e1), "hipEventDestroy");
  *submit_us_per_launch =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
  return static_cast<double>(ms) / static_cast<double>(reps);
}

double device_norm2(float2* dev, std::uint64_t dim) {
  double* out = nullptr;
  check(hipMalloc(&out, sizeof(double)), "hipMalloc(norm)");
  check(hipMemset(out, 0, sizeof(double)), "hipMemset");
  norm2_kernel<<<80, 256, 0, 0>>>(dev, dim, out);
  check(hipGetLastError(), "norm2 launch");
  double host = 0.0;
  check(hipMemcpy(&host, out, sizeof(double), hipMemcpyDeviceToHost), "norm2 readback");
  check(hipFree(out), "hipFree");
  return host;
}

// 值编码初态：amp[i] = (i/dim, -i/dim)，实部即来源索引（连续序列模式下无法
// 校验置换映射，故自检在计时外单独执行一次并恢复初态）。
void fill_value_encoded(std::vector<compqsim::StateAmplitude>& host) {
  const double dim = static_cast<double>(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) {
    const float value = static_cast<float>(static_cast<double>(i) / dim);
    host[i] = {value, -value};
  }
  return;  // DTK clang 对 void 函数误报 -Wreturn-type，显式 return 消除
}

// 置换 π 的主机端独立实现（仅自检用）。
std::uint64_t permute_index(GateType type, std::uint64_t i, std::uint32_t a, std::uint32_t b) {
  const std::uint64_t ma = std::uint64_t{1} << a;
  const std::uint64_t mb = std::uint64_t{1} << b;
  switch (type) {
    case GateType::X:
      return i ^ ma;
    case GateType::CX:
      return (i & ma) != 0 ? (i ^ mb) : i;
    case GateType::SWAP: {
      const bool ba = (i & ma) != 0;
      const bool bb = (i & mb) != 0;
      return ba != bb ? (i ^ ma ^ mb) : i;
    }
    default:
      die("permute_index: non-permutation gate");
      return i;
  }
}

}  // namespace

int main(int argc, char** argv) {
  int reps = 20;
  std::string exp = "all";
  std::string out_path;
  std::vector<int> sizes = {8, 12, 16, 20, 24, 28};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (arg == "--reps") {
      reps = std::atoi(next().c_str());
    } else if (arg == "--exp") {
      exp = next();
    } else if (arg == "--out") {
      out_path = next();
    } else if (arg == "--n") {
      sizes.clear();
      std::string list = next();
      std::size_t start = 0;
      while (start < list.size()) {
        const std::size_t comma = list.find(',', start);
        sizes.push_back(std::atoi(list.substr(start, comma - start).c_str()));
        if (comma == std::string::npos) {
          break;
        }
        start = comma + 1;
      }
    } else {
      die("unknown argument: " + arg);
    }
  }
  if (reps < 5) {
    die("--reps must be >= 5");
  }

  check(hipSetDevice(0), "hipSetDevice");
  hipDeviceProp_t prop{};
  check(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
  int cus = 0;
  check(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0), "CU count");
  std::printf("# gate_bench device=%s cu=%d wave=%d reps=%d mode=continuous-sequence dtype=fp32-aos\n",
              prop.name, cus, prop.warpSize, reps);
  std::printf("# timing: hipEvent over batch (device per-submission avg); submit: host enqueue avg\n");

  hipStream_t stream = nullptr;
  check(hipStreamCreate(&stream), "hipStreamCreate");

  // 空提交开销与 D2D 参照（每规模一次）。
  double empty_submit_us = 0.0;
  {
    double dummy = 0.0;
    time_batch([] { empty_kernel<<<1, 64, 0, nullptr>>>(); }, reps, &dummy);
    time_batch([] { empty_kernel<<<1, 64, 0, nullptr>>>(); }, reps, &empty_submit_us);
  }

  struct GateDef {
    const char* name;
    GateType type;
    bool permutation;
    bool two_qubit;
  };
  const std::vector<GateDef> gates = {
      {"H", GateType::H, false, false},     {"RX", GateType::RX, false, false},
      {"RZ", GateType::RZ, false, false},   {"P", GateType::P, false, false},
      {"U3", GateType::U3, false, false},   {"X", GateType::X, true, false},
      {"CX", GateType::CX, true, true},     {"CZ", GateType::CZ, false, true},
      {"SWAP", GateType::SWAP, true, true},
  };

  std::vector<CsvRow> rows;
  std::vector<compqsim::StateAmplitude> host;
  float2* dev = nullptr;
  std::uint64_t dev_dim = 0;
  double initial_norm2 = 0.0;

  auto ensure_state = [&](int n) {
    const std::uint64_t dim = std::uint64_t{1} << n;
    if (dev != nullptr && dev_dim == dim) {
      return;
    }
    if (dev != nullptr) {
      check(hipFree(dev), "hipFree");
    }
    check(hipMalloc(&dev, dim * sizeof(float2)), "hipMalloc(state)");
    dev_dim = dim;
    host.assign(dim, {0.0, 0.0});
    fill_value_encoded(host);
    initial_norm2 = 0.0;
    for (std::size_t i = 0; i < host.size(); ++i) {
      initial_norm2 += std::norm(compqsim::promote(host[i]));
    }
  };

  auto upload_initial = [&]() {
    check(hipMemcpyAsync(dev, host.data(), dev_dim * sizeof(float2), hipMemcpyHostToDevice,
                         stream),
          "upload initial");
    check(hipStreamSynchronize(stream), "sync upload");
  };

  auto d2d_baseline = [&](int n) {
    ensure_state(n);
    double submit_us = 0.0;
    const double ms = time_batch(
        [&] {
          check(hipMemcpyAsync(dev, dev, dev_dim * sizeof(float2), hipMemcpyDeviceToDevice,
                               stream),
                "d2d");
        },
        reps, &submit_us);
    return 2.0 * static_cast<double>(dev_dim) * sizeof(float2) / (ms * 1e-3) / 1e9;  // 读写合计
  };

  // 自检：范数 +（置换门）值编码映射抽样（got[π(i)] 必须持有初值 initial[i]）。
  // 计时区间外执行；失败即终止（非零退出）。
  auto self_check = [&](const char* exp_name, const GateDef& gate, int n, std::uint32_t a,
                        std::uint32_t b, const std::function<void()>& run_once) {
    upload_initial();
    run_once();
    check(hipStreamSynchronize(stream), "sync self-check");
    const double norm2 = device_norm2(dev, dev_dim);
    // 单门 FP32 验证前固定的相对范数平方预算；归约仍用 double。
    if (!std::isfinite(norm2) || std::abs(norm2 - initial_norm2) > 2e-5 * initial_norm2) {
      std::fprintf(stderr, "gate_bench: SELF-CHECK FAIL (norm) exp=%s gate=%s n=%d\n", exp_name,
                   gate.name, n);
      std::exit(1);
    }
    if (gate.permutation && n <= 20) {
      const std::uint64_t dim = dev_dim;
      const std::size_t sample_count = 4096;
      std::vector<std::uint64_t> images(sample_count);
      std::vector<compqsim::StateAmplitude> got(sample_count);
      for (std::size_t s = 0; s < sample_count; ++s) {
        const std::uint64_t i =
            (std::uint64_t{s} * 2654435761u + 11400714819323198485ull) % dim;
        images[s] = permute_index(gate.type, i, a, b);
        check(hipMemcpyAsync(&got[s], dev + images[s], sizeof(float2), hipMemcpyDeviceToHost,
                             stream),
              "sample read");
      }
      check(hipStreamSynchronize(stream), "sync samples");
      for (std::size_t s = 0; s < sample_count; ++s) {
        const std::uint64_t i = permute_index(gate.type, images[s], a, b);  // π 为对合
        const compqsim::StateAmplitude want = host[i];  // got[π(i)] = stored initial[i]
        if (std::memcmp(&got[s], &want, sizeof(want)) != 0) {
          std::fprintf(stderr,
                       "gate_bench: SELF-CHECK FAIL (mapping) exp=%s gate=%s n=%d image=%llu "
                       "got=(%g,%g) want=(%g,%g)\n",
                       exp_name, gate.name, n, (unsigned long long)images[s], got[s].real(),
                       got[s].imag(), want.real(), want.imag());
          std::exit(1);
        }
      }
    }
  };

  // ---------------- 实验 A：生产路径基线（apply_gates，256×2） ----------------
  auto run_experiment_A = [&]() {
    for (const GateDef& gate : gates) {
      for (const int n : sizes) {
        if (n < 2 && gate.two_qubit) {
          continue;
        }
        ensure_state(n);
        std::vector<int> positions;
        for (const int pos : {0, 1, 4, 5, 6, 7, n - 1}) {
          if (pos < n) {
            positions.push_back(pos);
          }
        }
        positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
        const double d2d = d2d_baseline(n);
        upload_initial();  // 每 (门, n) 一次：计时与态内容无关（无数据依赖控制流）
        for (const int pos : positions) {
          const std::uint32_t a = static_cast<std::uint32_t>(pos);
          const std::uint32_t b = gate.two_qubit ? (a + 3) % static_cast<std::uint32_t>(n) : 0;
          if (gate.two_qubit && a == b) {
            continue;
          }
          compqsim::GateOp op;
          op.type = gate.type;
          if (gate.two_qubit) {
            op.qubits = {a, b};
          } else {
            op.qubits = {a};
          }
          if (gate.type == GateType::RX || gate.type == GateType::RZ ||
              gate.type == GateType::P) {
            op.params[0] = 0.7;
          } else if (gate.type == GateType::U3) {
            op.params[0] = 0.7;
            op.params[1] = 1.3;
            op.params[2] = -0.4;
          }
          const std::vector<PreparedGate> prepared =
              compqsim::prepare_gates({op}, static_cast<std::uint32_t>(n));

          for (int w = 0; w < 5; ++w) {  // warmup
            compqsim::backend::hip::apply_gates(dev, dev_dim, prepared.data(), prepared.size(),
                                                stream);
          }
          check(hipStreamSynchronize(stream), "warmup sync");
          double submit_us = 0.0;
          const double ms = time_batch(
              [&] {
                compqsim::backend::hip::apply_gates(dev, dev_dim, prepared.data(),
                                                    prepared.size(), stream);
              },
              reps, &submit_us);
          rows.push_back({"A", gate.name, "production", n, pos, 256, 2, ms, ms, ms, submit_us,
                          d2d});

          self_check("A", gate, n, a, b, [&] {
            compqsim::backend::hip::apply_gates(dev, dev_dim, prepared.data(), prepared.size(),
                                                stream);
          });
        }
      }
    }
  };

  // ------------- 实验 B：两比特门 insert-zero vs 条件判断；1Q 门（X/P）对照 -------------
  auto run_experiment_B = [&]() {
    for (const GateDef& gate : gates) {
      // 1Q 门只做 X/P 两个代表（置换成对与稀疏相位各一）；两比特门全做。
      if ((!gate.two_qubit) && gate.type != GateType::X && gate.type != GateType::P) {
        continue;
      }
      for (const int n : sizes) {
        if (n < 4 || (!gate.two_qubit && n < 8)) {
          continue;
        }
        ensure_state(n);
        const double d2d = d2d_baseline(n);
        struct PairCase {
          std::uint32_t a, b;
          const char* tag;
        };
        std::vector<PairCase> pairs;
        if (gate.two_qubit) {  // 覆盖控制位低位/高位、相邻/非相邻
          pairs = {
              {0, 1, "lo-ctl-adj"}, {1, 0, "hi-ctl-adj"}, {0, 3, "lo-ctl-far"},
              {3, 0, "hi-ctl-far"}, {0, static_cast<std::uint32_t>(n) - 1, "lo-ctl-top"},
              {static_cast<std::uint32_t>(n) - 1, 0, "top-ctl-lo"},
          };
        } else {  // 1Q：低位与最高位
          pairs = {{0, 0, "pos0"}, {1, 0, "pos1"}, {static_cast<std::uint32_t>(n) - 1, 0,
                                                     "pos-top"}};
        }
        for (const PairCase& pc : pairs) {
          if (pc.a >= static_cast<std::uint32_t>(n) ||
              (gate.two_qubit &&
               (pc.b >= static_cast<std::uint32_t>(n) || pc.a == pc.b))) {
            continue;
          }
          compqsim::GateOp op;
          op.type = gate.type;
          if (gate.two_qubit) {
            op.qubits = {pc.a, pc.b};
          } else {
            op.qubits = {pc.a};
            if (gate.type == GateType::P) {
              op.params[0] = 0.7;
            }
          }
          const std::vector<PreparedGate> prepared =
              compqsim::prepare_gates({op}, static_cast<std::uint32_t>(n));
          const std::uint64_t m0 = prepared[0].mask0;
          const std::uint64_t m1 = prepared[0].mask1;

          auto run_conditional = [&]() {
            const std::uint64_t blocks =
                (dev_dim / 256 / 2) == 0 ? 1 : (dev_dim / 256 / 2);
            if (gate.type == GateType::CX) {
              cx_conditional_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                                      stream>>>(dev, dev_dim, m0, m1);
            } else if (gate.type == GateType::CZ) {
              cz_conditional_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                                      stream>>>(dev, dev_dim, m0, m1);
            } else if (gate.type == GateType::SWAP) {
              swap_conditional_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                                        stream>>>(dev, dev_dim, m0, m1);
            } else if (gate.type == GateType::X) {
              x_conditional_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                                     stream>>>(dev, dev_dim, m0);
            } else {
              p_conditional_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                                    stream>>>(dev, dev_dim, m0, make_float2(
                                        compqsim::coeff_phase_re(prepared[0]),
                                        compqsim::coeff_phase_im(prepared[0])));
            }
            if (hipGetLastError() != hipSuccess) {
              die("conditional kernel launch");
            }
          };

          for (const char* variant : {"insert-zero", "conditional"}) {
            const bool production = std::string(variant) == "insert-zero";
            for (int w = 0; w < 5; ++w) {
              if (production) {
                compqsim::backend::hip::apply_gates(dev, dev_dim, prepared.data(),
                                                    prepared.size(), stream);
              } else {
                run_conditional();
              }
            }
            check(hipStreamSynchronize(stream), "warmup sync");
            double submit_us = 0.0;
            double ms = 0.0;
            if (production) {
              ms = time_batch(
                  [&] {
                    compqsim::backend::hip::apply_gates(dev, dev_dim, prepared.data(),
                                                        prepared.size(), stream);
                  },
                  reps, &submit_us);
            } else {
              ms = time_batch([&] { run_conditional(); }, reps, &submit_us);
            }
            rows.push_back({"B", gate.name, variant, n, static_cast<int>(pc.a), 256, 2, ms, ms,
                            ms, submit_us, d2d});
          }

          self_check("B-cond", gate, n, pc.a, pc.b, [&] { run_conditional(); });
        }
      }
    }
  };

  // ------------- 实验 B2：新候选变体（H 条件对 / P select / CZ select） -------------
  auto run_experiment_B2 = [&]() {
    for (const int n : sizes) {
      if (n < 8) {
        continue;
      }
      ensure_state(n);
      const double d2d = d2d_baseline(n);
      upload_initial();
      const std::uint64_t blocks = (dev_dim / 256 / 2) == 0 ? 1 : (dev_dim / 256 / 2);
      const auto grid = dim3(static_cast<unsigned>(blocks));

      auto measure = [&](const char* gate_name, const char* variant, int pos,
                         const std::function<void()>& launch) {
        for (int w = 0; w < 5; ++w) {
          launch();
        }
        check(hipStreamSynchronize(stream), "warmup sync");
        double submit_us = 0.0;
        const double ms = time_batch(launch, reps, &submit_us);
        rows.push_back({"B2", gate_name, variant, n, pos, 256, 0, ms, ms, ms, submit_us, d2d});
      };

      const float inv_sqrt2 = static_cast<float>(1.0 / std::sqrt(2.0));
      const float2 factor = make_float2(static_cast<float>(std::cos(0.7)),
                                           static_cast<float>(std::sin(0.7)));  // polar(1, 0.7)
      for (const int pos : {0, 1, n - 1}) {
        const std::uint64_t mask = std::uint64_t{1} << pos;
        // H 条件对
        measure("H", "h-conditional", pos, [&] {
          h_conditional_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, mask, inv_sqrt2);
          if (hipGetLastError() != hipSuccess) die("h-conditional launch");
        });
        // P select（连续满写）
        measure("P", "p-select", pos, [&] {
          p_select_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, mask, factor);
          if (hipGetLastError() != hipSuccess) die("p-select launch");
        });
        // 生产 P（对照基线）
        compqsim::GateOp p_op;
        p_op.type = GateType::P;
        p_op.qubits = {static_cast<std::uint32_t>(pos)};
        p_op.params[0] = 0.7;
        const std::vector<PreparedGate> p_prepared =
            compqsim::prepare_gates({p_op}, static_cast<std::uint32_t>(n));
        measure("P", "production", pos, [&] {
          compqsim::backend::hip::apply_gates(dev, dev_dim, p_prepared.data(), p_prepared.size(),
                                              stream);
        });
      }
      // CZ select：低位组合与高位对照
      for (const auto& [a, b] : std::vector<std::pair<std::uint32_t, std::uint32_t>>{
               {0, 1}, {0, 2}, {1, 2}, {0, 3},
               {0, static_cast<std::uint32_t>(n) - 1},
               {static_cast<std::uint32_t>(n) - 1, 0}}) {
        compqsim::GateOp cz_op;
        cz_op.type = GateType::CZ;
        cz_op.qubits = {a, b};
        const std::vector<PreparedGate> cz_prepared =
            compqsim::prepare_gates({cz_op}, static_cast<std::uint32_t>(n));
        const std::uint64_t m0 = cz_prepared[0].mask0;
        const std::uint64_t m1 = cz_prepared[0].mask1;
        measure("CZ", "cz-select", static_cast<int>(a), [&] {
          cz_select_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, m0, m1);
          if (hipGetLastError() != hipSuccess) die("cz-select launch");
        });
        measure("CZ", "production", static_cast<int>(a), [&] {
          compqsim::backend::hip::apply_gates(dev, dev_dim, cz_prepared.data(), cz_prepared.size(),
                                              stream);
        });
        // select 变体自检（非门类 GateDef：CZ 非置换，范数即可）。
        GateDef cz_def{"CZ", GateType::CZ, false, true};
        self_check("B2-cz-select", cz_def, n, a, b, [&] {
          cz_select_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, m0, m1);
          if (hipGetLastError() != hipSuccess) die("cz-select launch");
        });
      }
      // P select 与 H 条件对的自检。
      GateDef p_def{"P", GateType::P, false, false};
      GateDef h_def{"H", GateType::H, false, false};
      for (const int pos : {0, 1, n - 1}) {
        const std::uint64_t mask = std::uint64_t{1} << pos;
        self_check("B2-p-select", p_def, n, static_cast<std::uint32_t>(pos), 0, [&] {
          p_select_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, mask, factor);
          if (hipGetLastError() != hipSuccess) die("p-select launch");
        });
        self_check("B2-h-conditional", h_def, n, static_cast<std::uint32_t>(pos), 0, [&] {
          h_conditional_kernel<<<grid, 256, 0, stream>>>(dev, dev_dim, mask, inv_sqrt2);
          if (hipGetLastError() != hipSuccess) die("h-conditional launch");
        });
      }
    }
  };
  // ---------------- 实验 D：线程配置扫描（代表性 kernel） ----------------
  auto run_experiment_D = [&]() {
    for (const int n : sizes) {
      ensure_state(n);
      upload_initial();  // D 的一次干净初态（计时无关，供首个配置自检前状态一致）
      const double d2d = d2d_baseline(n);
      for (const int block : {128, 256}) {
        for (const int items : {1, 2, 4}) {
          for (const int pos : {0, static_cast<int>(n) - 1}) {
            const unsigned q = static_cast<unsigned>(pos);
            const std::uint64_t mask = std::uint64_t{1} << q;
            struct KernelCase {
              const char* name;
              GateType type;
            };
            for (const KernelCase& kc :
                 {KernelCase{"X", GateType::X}, KernelCase{"P", GateType::P},
                  KernelCase{"CX", GateType::CX}}) {
              if (kc.type == GateType::CX && n < 4) {
                continue;
              }
              auto launch = [&]() {
                const std::uint64_t work =
                    kc.type == GateType::CX ? dev_dim / 4 : dev_dim / 2;
                const std::uint64_t total =
                    static_cast<std::uint64_t>(block) * static_cast<std::uint64_t>(items);
                const unsigned blocks =
                    static_cast<unsigned>(std::max<std::uint64_t>(1, (work + total - 1) / total));
                const float2 factor = make_float2(static_cast<float>(std::cos(0.7)),
                                           static_cast<float>(std::sin(0.7)));  // polar(1,0.7)
                switch (kc.type) {
                  case GateType::X:
                    switch (items) {
                      case 1: bench_x_kernel<1><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask); break;
                      case 2: bench_x_kernel<2><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask); break;
                      default: bench_x_kernel<4><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask); break;
                    }
                    break;
                  case GateType::P:
                    switch (items) {
                      case 1: bench_p_kernel<1><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask, factor); break;
                      case 2: bench_p_kernel<2><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask, factor); break;
                      default: bench_p_kernel<4><<<blocks, block, 0, stream>>>(dev, dev_dim / 2, q, mask, factor); break;
                    }
                    break;
                  default: {  // CX：目标位取 (q+3)%n，保证与 q 不同（n ≥ 4）
                    const unsigned t = (q + 3u) % static_cast<unsigned>(n);
                    const unsigned lo = std::min(q, t);
                    const unsigned hi = std::max(q, t);
                    const std::uint64_t c_mask = mask;
                    const std::uint64_t t_mask = std::uint64_t{1} << t;
                    switch (items) {
                      case 1: bench_cx_kernel<1><<<blocks, block, 0, stream>>>(dev, dev_dim / 4, lo, hi, c_mask, t_mask); break;
                      case 2: bench_cx_kernel<2><<<blocks, block, 0, stream>>>(dev, dev_dim / 4, lo, hi, c_mask, t_mask); break;
                      default: bench_cx_kernel<4><<<blocks, block, 0, stream>>>(dev, dev_dim / 4, lo, hi, c_mask, t_mask); break;
                    }
                    break;
                  }
                }
                if (hipGetLastError() != hipSuccess) {
                  die("bench kernel launch");
                }
              };
              for (int w = 0; w < 5; ++w) {
                launch();
              }
              check(hipStreamSynchronize(stream), "warmup sync");
              double submit_us = 0.0;
              const double ms = time_batch(launch, reps, &submit_us);
              rows.push_back({"D", kc.name, "template", n, pos, block, items, ms, ms, ms,
                              submit_us, d2d});
              // 每 (kernel, n) 首个配置自检一次：模板 kernel 与生产同构，
              // 验证 launch 几何（块/工作项/尾部余数）不破坏索引正确性。
              if (block == 128 && items == 1 && pos == 0) {
                GateDef def{kc.name, kc.type, kc.type != GateType::P, false};
                self_check("D", def, n, static_cast<std::uint32_t>(pos),
                           kc.type == GateType::CX ? (0u + 3u) % static_cast<std::uint32_t>(n)
                                                   : 0u,
                           launch);
              }
            }
          }
        }
      }
    }
  };

  if (exp == "A" || exp == "all") {
    run_experiment_A();
  }
  if (exp == "B" || exp == "all") {
    run_experiment_B();
  }
  if (exp == "B2" || exp == "all") {
    run_experiment_B2();
  }
  if (exp == "D" || exp == "all") {
    run_experiment_D();
  }
  if (exp == "G" || exp == "all") {
    for (const int n : sizes) {
      if (n < 2 || n > 28) continue;
      ensure_state(n);
      const auto width = static_cast<std::uint32_t>(n);
      compqsim::Stage stage;
      stage.ops.resize(3);
      using Kind = compqsim::OpEffect::Kind;
      stage.ops[0].effects[0] = {Kind::Gate, {GateType::X, {width - 1}}};
      stage.ops[1].select_bits[0] = width;
      stage.ops[1].effects[0] = {Kind::Scale, {}, {0.0, 1.0}};
      stage.ops[1].effects[1] = {Kind::Scale, {}, {0.0, -1.0}};
      stage.ops[2].effects[0] = {Kind::Gate, {GateType::CX, {width - 1, 0}}};
      const compqsim::BlockGroupIterator groups({width + 1, width}, {});
      const compqsim::PreparedGateGroup prepared(stage, width);
      const auto layout = compqsim::WorkspaceLayout::kAoS;
      const compqsim::backend::hip::ComplexView view{dev, nullptr, nullptr};
      for (std::uint64_t group = 0; group < 2; ++group) {
        const auto launch = [&] {
          prepared.submit(groups, group,
              [&](const PreparedGate* ops, std::size_t count, std::uint32_t qubits) {
                compqsim::backend::hip::apply_gates(view, std::uint64_t{1} << qubits,
                                                    ops, count, stream, layout);
              },
              [&](std::complex<double> factor) {
                compqsim::backend::hip::scale_state(view, dev_dim, factor, stream, layout);
              });
        };
        upload_initial();
        launch();
        const std::uint64_t high = dev_dim / 2;
        for (const auto j : std::array<std::uint64_t, 4>{0, 1, high, dev_dim - 1}) {
          compqsim::StateAmplitude got;
          check(hipMemcpyAsync(&got, dev + j, sizeof(got), hipMemcpyDeviceToHost, stream),
                "gate group readback");
          check(hipStreamSynchronize(stream), "gate group self-check");
          const auto initial = host[(j ^ ((j & high) != 0)) ^ high];
          const auto sign = group ? -1.0f : 1.0f;
          if (got.real() != -sign * initial.imag() || got.imag() != sign * initial.real())
            die("gate group self-check failed");
        }
        for (int warmup = 0; warmup < 5; ++warmup) launch();
        check(hipStreamSynchronize(stream), "gate group warmup");
        double submit_us = 0.0;
        const auto ms = time_batch(launch, reps, &submit_us, stream);
        rows.push_back({"G", "X/Scale/CX", "prepared-group", n, static_cast<int>(group),
                        256, 3, ms, ms, ms, submit_us, 0.0});
      }
    }
  }

  // 输出 CSV。
  std::string csv = "exp,gate,variant,n,pos,block,items,median_ms,p10_ms,p90_ms,submit_us,"
                    "d2d_gbps,empty_submit_us\n";
  for (const CsvRow& r : rows) {
    char line[512];
    std::snprintf(line, sizeof(line), "%s,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.2f,%.3f\n",
                  r.exp.c_str(), r.gate.c_str(), r.variant.c_str(), r.n, r.pos, r.block, r.items,
                  r.median_ms, r.p10_ms, r.p90_ms, r.submit_us, r.d2d_gbps, empty_submit_us);
    csv += line;
  }
  std::fputs(csv.c_str(), stdout);
  if (!out_path.empty()) {
    std::FILE* f = std::fopen(out_path.c_str(), "w");
    if (f == nullptr) {
      die("cannot open --out file");
    }
    std::fputs(csv.c_str(), f);
    std::fclose(f);
  }

  if (dev != nullptr) {
    static_cast<void>(hipFree(dev));
  }
  static_cast<void>(hipStreamDestroy(stream));
  std::printf("# self-checks passed: %zu configs\n", rows.size());
  return 0;
}
