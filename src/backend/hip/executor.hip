// HIP 稠密门执行：Host 分派 + kernel 同文件（体量显著增长后再议拆分）。
//
// 布局契约：设备缓冲为 double2（re=x, im=y），与 Host Amplitude 同为 16 字节、
// 同一 AoS 振幅顺序；对齐各自满足自身类型要求（Amplitude 8 / double2 16，
// 字节拷贝不要求相等）。kernel 只依赖 double2，不使用 std::complex。
//
// 索引策略（M3 实测定案，证据见 docs/decisions/0004 附录与 benchmark/）：
//   - 全部门采用"顺序合并访存 + 条件判断"骨架：grid-stride 连续遍历，命中的
//     线程执行计算——在 BW1000 上稳定快于按有效索引稀疏枚举（8–18%），代价
//     是部分线程空转；
//   - 相位族目标位 q0==0 时改用 select 变体（连续满写，按位选择因子）：
//     奇数 16B 槽位跨 32B sector 的错对齐使稀疏路径损失 ~1.7×；
//   - CZ 当 mask0|mask1 <= 5（{0,1}/{0,2} 类组合）时用 select 变体（同因）。
//   - 控制位(或操作数)=0 的 CX/SWAP 且伙伴位 ≤8 时走 lx 变体（LDS 片上交换，
//     见下）：奇 16B 槽位触及 N 个振幅的 1/4 行利用病理（~363 GiB/s 档）无法
//     用旁观者满写修复（仍被钉在 ~680 GiB/s 档），唯一满速形状是"每 lane 单
//     32B sector 自包含读写 + 伙伴值经 shared memory 交换"（~1145 GiB/s 档）。
// Host 端 switch(GateType) 分派，设备端无 17 门 switch。
#include "backend/hip/executor.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {
namespace {

static_assert(sizeof(double2) == 16, "double2 must be 16 bytes (re + im doubles)");
static_assert(offsetof(double2, y) == sizeof(double), "double2.y must follow double2.x");

constexpr unsigned kBlockThreads = 256;  // M3 实验 D 定案（块 128/256 差异在噪声内）

__device__ __forceinline__ double2 dadd(double2 a, double2 b) {
  return make_double2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ double2 dmul(double2 a, double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// ---- 每门 Op 计算函数（成对门原地更新两个振幅） ----

struct U3Op {
  double2 m00, m01, m10, m11;
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = dadd(dmul(m00, ra), dmul(m01, rb));
    b = dadd(dmul(m10, ra), dmul(m11, rb));
  }
};

struct HOp {
  double inv_sqrt2;
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = make_double2((ra.x + rb.x) * inv_sqrt2, (ra.y + rb.y) * inv_sqrt2);
    b = make_double2((ra.x - rb.x) * inv_sqrt2, (ra.y - rb.y) * inv_sqrt2);
  }
};

// RX：a' = c·a − i·s·b，b' = −i·s·a + c·b（c=cos(θ/2)，s=sin(θ/2)）。
struct RXOp {
  double c, s;
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = make_double2(c * ra.x + s * rb.y, c * ra.y - s * rb.x);
    b = make_double2(c * rb.x + s * ra.y, c * rb.y - s * ra.x);
  }
};

// RY：a' = c·a − s·b，b' = s·a + c·b（无虚数因子）。
struct RYOp {
  double c, s;
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = make_double2(c * ra.x - s * rb.x, c * ra.y - s * rb.y);
    b = make_double2(s * ra.x + c * rb.x, s * ra.y + c * rb.y);
  }
};

struct XOp {
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 t = a;
    a = b;
    b = t;
  }
};

// Y（带相位的置换，非纯交换）：a' = −i·b = (b.y, −b.x)，b' = i·a = (−a.y, a.x)。
struct YOp {
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = make_double2(rb.y, -rb.x);
    b = make_double2(-ra.y, ra.x);
  }
};

// RZ：两分支分别乘 e^{∓iθ/2}。
struct RZOp {
  double2 lo, hi;
  __device__ __forceinline__ void operator()(double2& a, double2& b) const {
    const double2 ra = a;
    const double2 rb = b;
    a = dmul(lo, ra);
    b = dmul(hi, rb);
  }
};

// ---- 遍历骨架：grid-stride 连续遍历 + 条件判断（命中线程计算） ----

template <typename Op>
__global__ void pair_kernel(double2* amps, std::uint64_t dim, std::uint64_t mask, Op op) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) == 0) {  // 每对 (i, i|mask) 只在目标位=0 的线程处理一次
      op(amps[i], amps[i | mask]);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type，显式 return 消除
}

// 相位族（Z/S/SDG/T/TDG/P）稀疏条件版：目标位=1 时乘因子。
__global__ void phase_kernel(double2* amps, std::uint64_t dim, std::uint64_t mask,
                             double2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & mask) != 0) {
      amps[i] = dmul(factor, amps[i]);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// 相位族 select 版（目标位 q0==0 专用）：连续无条件写回，按位选择因子；
// 未命中振幅逐位不变（乘 (1,0) 的恒等映射按位精确）。
__global__ void phase_select_kernel(double2* amps, std::uint64_t dim, std::uint64_t mask,
                                    double2 factor) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    const bool hit = (i & mask) != 0;
    const double fx = hit ? factor.x : 1.0;
    const double fy = hit ? factor.y : 0.0;
    amps[i] = make_double2(fx * amps[i].x - fy * amps[i].y, fx * amps[i].y + fy * amps[i].x);
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// CX：控制位=1 且目标位=0 的线程交换 (i, i|t_mask)。
__global__ void cx_kernel(double2* amps, std::uint64_t dim, std::uint64_t c_mask,
                          std::uint64_t t_mask) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & c_mask) != 0 && (i & t_mask) == 0) {
      const double2 t = amps[i];
      amps[i] = amps[i | t_mask];
      amps[i | t_mask] = t;
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// CZ 稀疏条件版：两位均=1 时取负。
__global__ void cz_kernel(double2* amps, std::uint64_t dim, std::uint64_t m0, std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & m0) != 0 && (i & m1) != 0) {
      amps[i] = make_double2(-amps[i].x, -amps[i].y);
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// CZ select 版（{0,1}/{0,2} 类低掩码组合专用）：连续无条件写回。
__global__ void cz_select_kernel(double2* amps, std::uint64_t dim, std::uint64_t m0,
                                 std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  for (std::uint64_t i = tid; i < dim; i += total) {
    const bool hit = (i & m0) != 0 && (i & m1) != 0;
    amps[i] = hit ? make_double2(-amps[i].x, -amps[i].y) : amps[i];
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// SWAP：两作用位相异的线程交换 (i, i^(m0|m1))；第一版真实交换数据。
__global__ void swap_kernel(double2* amps, std::uint64_t dim, std::uint64_t m0,
                            std::uint64_t m1) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint64_t>(blockDim.x);
  const std::uint64_t tid =
      static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  const std::uint64_t flip = m0 | m1;
  for (std::uint64_t i = tid; i < dim; i += total) {
    if ((i & m0) != 0 && (i & m1) == 0) {
      const double2 t = amps[i];
      amps[i] = amps[i ^ flip];
      amps[i ^ flip] = t;
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// ---- lx 变体：控制位/操作数=0 的 CX/SWAP，LDS 片上交换（M3 实验 C2） ----
//
// 病理与形状结论（BW1000 实测，证据见 docs/decisions/0004 附录实验 C2）：
//   - 条件骨架下 CX(控制=0)/SWAP(含 0) 触及 N 个奇 16B 槽（64B 行的 1/4 利用），
//     ~11.2 ms@n=28；旁观者满写变体（chunk/整行/向量/grid 扫描）无法逃离
//     ~680 GiB/s 档——lane 需同时触及两个分离访存区域是其共性上限；
//   - 唯一实测满速（~1145 GiB/s，6.99 ms@n=28）形状：每 lane 负责单个 32B
//     sector（连续两振幅，读+写自包含），伙伴值经 block 级 shared memory 交换
//     ——与 qsim ApplyGateL（控制位 <5 走 LDS 路线）同思路；
//   - store 值上的三元数据选择（v_cndmask 数据路径）实测使吞吐减半（11.9 对
//     6.7 ms），SWAP 的命中/旁观槽改用分支 store：两槽条件互补，每 lane 恰走
//     一支，无数据选择。
//
// 覆盖范围：伙伴 XOR 距离 < block span（512 振幅），即另一操作数位 ≤ 8；超出
// 回退条件骨架（远距低位门仍为已知损失，见 ADR 0004 遗留）。

constexpr std::uint64_t kLxSpanAmps = 512;  // kBlockThreads × 每 lane 2 振幅
constexpr unsigned kLxMaxPartnerBit = 8;    // 2^8 = 256 < kLxSpanAmps

// CX(控制=0, 目标=t≥1)：奇成员 (i0+1) 与 (i0+1)^t_mask 交换；偶成员照抄。
// 全部 lane 满写（控制位=0 时每个 sector 恰有一个奇成员参与，无旁观 sector）。
__global__ void cx_lx_kernel(double2* amps, std::uint64_t dim, std::uint64_t t_mask) {
  __shared__ double2 buf[kLxSpanAmps];
  const std::uint64_t base = static_cast<std::uint64_t>(blockIdx.x) * kLxSpanAmps;
  const unsigned l = threadIdx.x;  // lane ↔ sector base+2l..+1
  const std::uint64_t i0 = base + 2 * l;
  const bool ok = i0 + 1 < dim;  // 尾块守卫（dim < span 或非整块时部分 lane 空转）
  if (ok) {
    buf[2 * l] = amps[i0];
    buf[2 * l + 1] = amps[i0 + 1];
  }
  __syncthreads();  // 无条件抵达：不放进 ok 分支（发散 barrier 未定义）
  if (ok) {
    // 自值从 LDS 回读而非跨 barrier 保活寄存器：实测编译器会对跨 barrier 的
    // 存活值改用重复全局加载（多出第三次 global_load）。
    amps[i0] = buf[2 * l];
    amps[i0 + 1] = buf[((i0 + 1) ^ t_mask) - base];
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// SWAP(0, j≥1)：偶成员 (0,j=1) 与 (i0)^(1|j_mask) 交换、奇成员 (1,j=0) 与
// (i0+1)^(1|j_mask) 交换；同 sector 两槽条件互补（bit j 相同、bit0 相反），
// 分支 store 无数据选择。全部 lane 满写。
__global__ void swap_lx_kernel(double2* amps, std::uint64_t dim, std::uint64_t j_mask) {
  __shared__ double2 buf[kLxSpanAmps];
  const std::uint64_t base = static_cast<std::uint64_t>(blockIdx.x) * kLxSpanAmps;
  const unsigned l = threadIdx.x;
  const std::uint64_t i0 = base + 2 * l;
  const std::uint64_t flip = 1 | j_mask;
  const bool ok = i0 + 1 < dim;
  if (ok) {
    buf[2 * l] = amps[i0];
    buf[2 * l + 1] = amps[i0 + 1];
  }
  __syncthreads();
  if (ok) {
    if (i0 & j_mask) {
      amps[i0] = buf[(i0 ^ flip) - base];
      amps[i0 + 1] = buf[2 * l + 1];
    } else {
      amps[i0] = buf[2 * l];
      amps[i0 + 1] = buf[((i0 + 1) ^ flip) - base];
    }
  }
  return;  // DTK clang 对 void kernel 误报 -Wreturn-type
}

// ---- Host 侧 launch ----

unsigned int full_blocks(std::uint64_t dim) {
  // 平均每线程约 2 个振幅：总线程 = dim/2。
  const std::uint64_t blocks = dim / (2 * kBlockThreads);
  return static_cast<unsigned int>(blocks == 0 ? 1 : blocks);
}

void check_launch(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

template <typename Op>
void launch_pair(double2* amps, std::size_t dim, const PreparedGate& g, Op op, const char* what,
                 hipStream_t stream) {
  pair_kernel<Op><<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                             op);
  check_launch(hipGetLastError(), what);
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

void launch_phase(double2* amps, std::size_t dim, const PreparedGate& g, hipStream_t stream) {
  const double2 factor =
      make_double2(compqsim::coeff_phase_re(g), compqsim::coeff_phase_im(g));
  if (g.q0 == 0) {
    phase_select_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, g.mask0, factor);
    check_launch(hipGetLastError(), "phase-select kernel launch");
  } else {
    phase_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
        amps, dim, g.mask0, factor);
    check_launch(hipGetLastError(), "phase kernel launch");
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

unsigned int lx_blocks(std::uint64_t dim) {
  return static_cast<unsigned int>((dim + kLxSpanAmps - 1) / kLxSpanAmps);
}

void launch_two_bit(double2* amps, std::size_t dim, const PreparedGate& g, hipStream_t stream) {
  if (g.type == GateType::CX) {
    if (g.q0 == 0 && g.q1 <= kLxMaxPartnerBit) {
      // 控制位=0：奇 16B 槽病理（~3.2×），LDS 交换恢复满速档（实验 C2）。
      cx_lx_kernel<<<dim3(lx_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask1);
      check_launch(hipGetLastError(), "CX-lx kernel launch");
    } else {
      cx_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                          g.mask1);
      check_launch(hipGetLastError(), "CX kernel launch");
    }
  } else if (g.type == GateType::CZ) {
    if ((g.mask0 | g.mask1) <= 5) {  // {0,1}/{0,2} 类：奇 16B 槽错对齐，select 快 1.4–1.6×
      cz_select_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.mask0, g.mask1);
      check_launch(hipGetLastError(), "CZ-select kernel launch");
    } else {
      cz_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                           g.mask1);
      check_launch(hipGetLastError(), "CZ kernel launch");
    }
  } else {
    const unsigned other = g.q0 == 0 ? g.q1 : g.q0;  // 非零操作数（SWAP 无控制/目标之分）
    if ((g.q0 == 0 || g.q1 == 0) && other <= kLxMaxPartnerBit) {
      // 含 bit0 操作数：奇 16B 槽病理（~3.2×），LDS 交换恢复满速档（实验 C2）。
      swap_lx_kernel<<<dim3(lx_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(
          amps, dim, g.q0 == 0 ? g.mask1 : g.mask0);
      check_launch(hipGetLastError(), "SWAP-lx kernel launch");
    } else {
      swap_kernel<<<dim3(full_blocks(dim)), dim3(kBlockThreads), 0, stream>>>(amps, dim, g.mask0,
                                                                           g.mask1);
      check_launch(hipGetLastError(), "SWAP kernel launch");
    }
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

}  // namespace

void apply_gates(double2* amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream) {
  check_apply_args(amps, dim, gates, count);
  if (count == 0) {
    return;
  }
  for (std::size_t i = 0; i < count; ++i) {
    const PreparedGate& g = gates[i];
    switch (g.type) {
      case GateType::U3:
        launch_pair(amps, dim, g,
                    U3Op{make_double2(compqsim::coeff_matrix_re(g, 0, 0),
                                      compqsim::coeff_matrix_im(g, 0, 0)),
                         make_double2(compqsim::coeff_matrix_re(g, 0, 1),
                                      compqsim::coeff_matrix_im(g, 0, 1)),
                         make_double2(compqsim::coeff_matrix_re(g, 1, 0),
                                      compqsim::coeff_matrix_im(g, 1, 0)),
                         make_double2(compqsim::coeff_matrix_re(g, 1, 1),
                                      compqsim::coeff_matrix_im(g, 1, 1))},
                    "U3 kernel launch", stream);
        break;
      case GateType::H:
        launch_pair(amps, dim, g, HOp{compqsim::coeff_half_c(g)}, "H kernel launch", stream);
        break;
      case GateType::RX:
        launch_pair(amps, dim, g,
                    RXOp{compqsim::coeff_half_c(g), compqsim::coeff_half_s(g)},
                    "RX kernel launch", stream);
        break;
      case GateType::RY:
        launch_pair(amps, dim, g,
                    RYOp{compqsim::coeff_half_c(g), compqsim::coeff_half_s(g)},
                    "RY kernel launch", stream);
        break;
      case GateType::X:
        launch_pair(amps, dim, g, XOp{}, "X kernel launch", stream);
        break;
      case GateType::Y:
        launch_pair(amps, dim, g, YOp{}, "Y kernel launch", stream);
        break;
      case GateType::RZ:
        launch_pair(amps, dim, g,
                    RZOp{make_double2(compqsim::coeff_phase_lo_re(g),
                                      compqsim::coeff_phase_lo_im(g)),
                         make_double2(compqsim::coeff_phase_hi_re(g),
                                      compqsim::coeff_phase_hi_im(g))},
                    "RZ kernel launch", stream);
        break;
      case GateType::Z:
      case GateType::S:
      case GateType::SDG:
      case GateType::T:
      case GateType::TDG:
      case GateType::P:
        launch_phase(amps, dim, g, stream);
        break;
      case GateType::CX:
      case GateType::CZ:
      case GateType::SWAP:
        launch_two_bit(amps, dim, g, stream);
        break;
      case GateType::I:
        break;  // check_apply_args 已拒绝含 I 的序列，此处不可达
    }
  }
}

}  // namespace compqsim::backend::hip
