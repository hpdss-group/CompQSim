// 电路级端到端基准:统一入口(R2),输入为冻结的 MQT 电路 QASM + 元数据,
// 经生产 simulate() 集体入口执行。每个进程只运行一个 实例×模式×精度
// 配置;批量扫描/超时/失败分类由外层 benchmark/circuit/scripts/sweep.py 承担
//(执行类失败在 simulate 内走 MPI_Abort,本进程无法就地落盘,由外层按
// 退出码与 stderr 分类补记)。
//
// 对照模式(R3):
//   dense-raw      b=g=n 单块 raw(仅真实预算允许时由配置显式给出;
//                  大规模禁止默认先试 dense)
//   blocked-raw    分块 raw(与压缩模式相同的 b/g/rank/预算/布局,
//                  隔离压缩净收益;narrow/wide = 同 b 不同 g 的两条配置)
//   blocked-hipsz  分块 hipSZ(扫描 --epsilon;质量经验证档判定)
//
// 计时协议(R4):
//   - session 初始化、QASM 读取/广播、解析各自单独计时,不混入 simulate;
//   - 每次重复:全体 rank barrier 对齐 → 各自测 simulate() 墙钟 → 取 max
//     为该次作业墙钟;新鲜初态(每轮新 SimulationResult,旧结果与载荷在
//     下一轮计时区间外析构);
//   - 预热轮(默认 1)不计入;正式轮(默认 5)报告 median/IQR/min/max 与
//     全部原值;查询与数值校验在计时区间之外;
//   - 三时间并列(墙钟 / host_submit / device):压缩器内部存在同步,
//     局部耗时不可相加;后两者仅统计构建(COMPQSIM_ENABLE_PROFILING)
//     可用,否则为 null(不以零值冒充,RunStats.performance_collected)。
//
// 数值验证(§5.2 分层;全部为集体查询,各 rank 成对调用):
//   none            不验证(正式结论不得只依赖该档)
//   light           范数 + 预先指定的 Z/ZZ 可观测量 + 抽样振幅
//                   (大规模一般电路:状态=部分验证,由汇总层标注)
//   ref             全振幅参考态(二进制单rank<=32q,文本<=24q,--state-file):
//                   归一化 fidelity、范数偏差、相位对齐后 L2;分块批量
//                   流式累积,不将全态一次聚合到单点
//   analytic:ghz    GHZ 解析参考(两个非零振幅;大规模可用的流式 overlap)
//   analytic:w      W 态解析参考(n 个单激发振幅)
//   阈值:--fidelity-min(未设=只报告不判失败)、--norm-tol(默认 1e-3);
//   超阈值 → status=accuracy_failed,退出码 3(记录仍完整落盘)。
//
// 输出(R6):rank 0 追加一行 JSON(JSONL)到 --out 并打印到 stdout;
// 人类可读进度走 stderr。QASM 以 SHA-256 冻结,与 meta 中 qasm_sha256
// 核对,不一致 = config_error;统计不可用时字段为 null,缺失不填 0。
//
// 退出码:0 成功;2 参数/输入/不支持(配置类,全部 rank 一致);3 数值
// 验证未过;1 罕见的非集合统一 runtime 错误;执行类失败经 MPI_Abort(42)
// 由外层脚本按退出码与 stderr 分类。
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"
#include "compqsim/circuit.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/qasm.hpp"
#include "compqsim/result.hpp"
#include "compqsim/simulator.hpp"
#include "compqsim/version.hpp"
#include "compression/invalid_recovery.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"

// 静态归档链接契约:compqsim_hip.a 先于 compqsim.a 被扫描,本 TU 若不
// 引用任何 compqsim_hip 符号,工厂实现所在成员不会被提取。
namespace {
volatile bool kForceLinkNever = false;
void force_backend_link() {
  if (kForceLinkNever) {
    compqsim::Options options;
    compqsim::ExecutionPlan plan;
    static_cast<void>(compqsim::create_execution_context(options, plan));
  }
}
}  // namespace

namespace compqsim_bench {
namespace {

// ---------------------------------------------------------------------------
// SHA-256(FIPS 180-4;自包含实现,冻结输入身份用,不引入依赖)。
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    h_[0] = 0x6a09e667; h_[1] = 0xbb67ae85; h_[2] = 0x3c6ef372; h_[3] = 0xa54ff53a;
    h_[4] = 0x510e527f; h_[5] = 0x9b05688c; h_[6] = 0x1f83d9ab; h_[7] = 0x5be0cd19;
    total_bits_ = 0;
    buf_len_ = 0;
  }
  void update(const std::uint8_t* data, std::size_t len) {
    total_bits_ += static_cast<std::uint64_t>(len) * 8;
    while (len > 0) {
      const std::size_t take = std::min(len, sizeof(buf_) - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take;
      data += take;
      len -= take;
      if (buf_len_ == sizeof(buf_)) {
        process_block(buf_);
        buf_len_ = 0;
      }
    }
  }
  void final(std::uint8_t out[32]) {
    const std::uint8_t pad = 0x80;
    const std::uint64_t bits_before_pad = total_bits_;
    update(&pad, 1);
    const std::uint8_t zero = 0x00;
    while (buf_len_ != 56) {
      update(&zero, 1);
    }
    // 长度字段 = 填充前的比特数(update 已推进计数,此处手写避免二次累计)。
    std::uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
      len_bytes[i] = static_cast<std::uint8_t>(bits_before_pad >> (56 - 8 * i));
    }
    std::memcpy(buf_ + 56, len_bytes, 8);
    buf_len_ = 0;
    process_block(buf_);
    for (int i = 0; i < 8; ++i) {
      out[4 * i + 0] = static_cast<std::uint8_t>(h_[i] >> 24);
      out[4 * i + 1] = static_cast<std::uint8_t>(h_[i] >> 16);
      out[4 * i + 2] = static_cast<std::uint8_t>(h_[i] >> 8);
      out[4 * i + 3] = static_cast<std::uint8_t>(h_[i]);
    }
  }
  static std::string hex_of(const std::vector<std::byte>& bytes) {
    Sha256 sha;
    sha.update(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    return sha.final_hex();
  }
  std::string final_hex() {
    static const char* digits = "0123456789abcdef";
    std::uint8_t digest[32];
    final(digest);
    std::string out;
    out.reserve(64);
    for (const std::uint8_t b : digest) {
      out += digits[b >> 4];
      out += digits[b & 0xF];
    }
    return out;
  }

 private:
  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void process_block(const std::uint8_t* p) {
    static const std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(p[4 * i]) << 24) |
             (static_cast<std::uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<std::uint32_t>(p[4 * i + 2]) << 8) |
             static_cast<std::uint32_t>(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    std::uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }
  std::uint32_t h_[8];
  std::uint64_t total_bits_ = 0;
  std::uint8_t buf_[64];
  std::size_t buf_len_ = 0;
};

// ---------------------------------------------------------------------------
// 小工具。
double steady_ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

std::string utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  gmtime_r(&now, &tm_buf);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
  return buf;
}

std::string fmt_g(double v) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

std::string fmt_u64(std::uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
  return buf;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

std::string json_quoted(std::string_view s) { return "\"" + json_escape(s) + "\""; }

// JSON 字段拼接器:只负责逗号分隔与转义,大括号由调用方显式添加
//(避免 RAII 析构补括号在拷贝/嵌套时产生的作用域陷阱)。
class JsonFields {
 public:
  explicit JsonFields(std::string& sink) : sink_(&sink) {}
  JsonFields(const JsonFields&) = delete;
  JsonFields& operator=(const JsonFields&) = delete;

  void str(const std::string& key, std::string_view value) {
    sep();
    *sink_ += json_quoted(key) + ":" + json_quoted(value);
  }
  void num(const std::string& key, double value) {
    sep();
    *sink_ += json_quoted(key) + ":" + (std::isfinite(value) ? fmt_g(value) : "null");
  }
  void u64(const std::string& key, std::uint64_t value) {
    sep();
    *sink_ += json_quoted(key) + ":" + fmt_u64(value);
  }
  void i64(const std::string& key, std::int64_t value) {
    sep();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(value));
    *sink_ += json_quoted(key) + ":" + buf;
  }
  void boolean(const std::string& key, bool value) {
    sep();
    *sink_ += json_quoted(key) + ":" + (value ? "true" : "false");
  }
  void null(const std::string& key) {
    sep();
    *sink_ += json_quoted(key) + ":null";
  }
  void raw(const std::string& key, std::string_view raw_json) {
    sep();
    *sink_ += json_quoted(key);
    *sink_ += ":";
    *sink_ += raw_json;
  }

 private:
  void sep() {
    if (!first_) {
      *sink_ += ",";
    }
    first_ = false;
  }
  std::string* sink_;
  bool first_ = true;
};

// 分节构造:"{" + fields + "}"(fields 在对象存活期内写入)。
template <typename Fill>
std::string json_section(Fill&& fill) {
  std::string s = "{";
  JsonFields f(s);
  fill(f);
  s += "}";
  return s;
}

// meta 文件:"key: value" 文本行(与 utils/generate_*_corpus.py 约定一致)。
std::vector<std::pair<std::string, std::string>> parse_meta_text(std::string_view text) {
  std::vector<std::pair<std::string, std::string>> entries;
  auto trim = [](std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) {
      s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
      s.remove_suffix(1);
    }
    return std::string(s);
  };
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t eol = text.find('\n', pos);
    const std::string_view line =
        text.substr(pos, eol == std::string_view::npos ? text.size() - pos : eol - pos);
    pos = eol == std::string_view::npos ? text.size() : eol + 1;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      continue;
    }
    const std::string key = trim(line.substr(0, colon));
    const std::string value = trim(line.substr(colon + 1));
    if (!key.empty()) {
      entries.emplace_back(key, value);
    }
  }
  return entries;
}

const std::string* meta_get(const std::vector<std::pair<std::string, std::string>>& meta,
                            const std::string& key) {
  for (const auto& kv : meta) {
    if (kv.first == key) {
      return &kv.second;
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// 命令行。
struct Args {
  std::string qasm;
  std::string meta;
  std::string mode = "blocked";
  std::string codec = "pfpl_raw";
  compqsim::HipSZLayout hipsz_layout = compqsim::HipSZLayout::kInterleaved;
  compqsim::ErrorControl error_control = compqsim::ErrorControl::kFidelity;
  double rms_tolerance = 1e-3;
  double fidelity_target = 0.999;
  compqsim::FidelitySearch fidelity_search = compqsim::FidelitySearch::kBaseline;
  compqsim::FidelityProposal fidelity_proposal = compqsim::FidelityProposal::kPlaneRms;
  compqsim::FidelityLayout fidelity_layout = compqsim::FidelityLayout::kPlanar;
  compqsim::FidelityPredictor fidelity_predictor = compqsim::FidelityPredictor::kBaseline;
  double fidelity_abs_error_bound = 0.0;
  bool pfpl_dither = false;
  bool pfpl_dither_preserve_zero = false;
  double pfpl_dither_zero_threshold = -1.0;
  std::uint64_t pfpl_dither_seed = 0;
  std::size_t block_qubits = 0;  // 0 = 默认(min(n,16));dense 模式固定 n
  std::size_t group_qubits = 0;
  double epsilon = 0.0;
  int device_id = -1;
  std::size_t device_budget_mb = 0;
  std::size_t host_budget_mb = 0;
  std::size_t window_budget_mb = 0;
  std::size_t aggregate_blocks = compqsim::Options{}.aggregate_blocks;
  std::uint64_t aggregate_bytes = compqsim::Options{}.aggregate_bytes;
  unsigned warmup = 1;
  unsigned repeats = 5;
  unsigned queries = 0;
  std::string verify = "none";  // none|light|ref|ref-h|analytic:ghz|analytic:w
  std::string state_file;
  std::string state_format = "text";
  double h_min = 0.999;
  double fidelity_min = 0.0;    // 0 = 只报告不判失败
  double norm_tol = 1e-3;
  std::string label;
  std::string out;  // JSONL 追加目标;空 = 仅 stdout
};

void print_usage() {
  std::fprintf(stderr,
      "compqsim_circuit_bench - frozen-circuit end-to-end benchmark (one instance per process)\n"
      "\n"
      "Usage:\n"
      "  compqsim_circuit_bench --qasm <file> [--meta <file>] [options]\n"
      "\n"
      "Modes (--mode):\n"
      "  blocked         configurable codec/control (default pfpl_raw, fidelity .999)\n"
      "  dense-raw       b=g=n, codec=raw (single block; only when budget truly allows)\n"
      "  blocked-raw     codec=raw with --block-qubits/--group-qubits (0 = planner default)\n"
      "  blocked-hipsz   alias for blocked --codec hipsz\n"
      "\n"
      "Options:\n"
      "  --block-qubits <b>       persistent block width (b<=g<=n; not with dense-raw)\n"
      "  --group-qubits <g>       working-set width cap\n"
      "  --codec <name>           raw|hipsz|pfpl|pfpl_raw|pfpl_xor|pcodec\n"
      "  --hipsz-layout <layout> interleaved|planar for hipSZ ABS (default interleaved)\n"
      "  --error-control <mode>   abs|rms|fidelity (default fidelity)\n"
      "  --abs-error-bound <e>    ABS bound; --epsilon is a compatibility alias\n"
      "  --rms-tolerance <t>      RMS relative L2 target (default .001)\n"
      "  --fidelity-target <h>    cumulative H target (default .999)\n"
      "  --fidelity-search <s>    baseline|gentle|final-search|combined (experimental)\n"
      "  --fidelity-proposal <p>  rms|abs (default rms)\n"
      "  --fidelity-layout <l>   planar|interleaved (default planar)\n"
      "  --fidelity-predictor <p> baseline|feedback|calibrated (default baseline)\n"
      "  --fidelity-abs-bound <e> initial uniform ABS proposal; H acceptance stays active\n"
      "  --pfpl-dither <mode>     off|subtractive|subtractive-zero (experimental; PFPLraw interleaved H)\n"
      "  --pfpl-dither-seed <u64>  reproducible logical counter key (default 0)\n"
      "  --pfpl-dither-zero-threshold <fraction>  -1 off; [0,1] selects zero-preserving packets\n"
      "  ABS parameters select abs unless another explicit control conflicts.\n"
      "  --device <id>            device id (-1 = auto)\n"
      "  --device-budget-mb <m>   device memory budget (0 = default)\n"
      "  --host-budget-mb <m>     host memory budget (0 = no check)\n"
      "  --window-budget-mb <m>   window host buffer budget (0 = unlimited)\n"
      "  --aggregate-blocks <k>   comm packing threshold (blocks)\n"
      "  --aggregate-bytes <b>    comm packing threshold (bytes)\n"
      "  --warmup <k>             untimed warmup runs (default 1)\n"
      "  --repeats <k>            timed runs (default 5; median/IQR reported)\n"
      "  --queries <k>            cold/warm/batch query timing (k indices)\n"
      "  --verify <mode>          none | light | ref | ref-h | analytic:ghz | analytic:w\n"
      "  --state-file <f>         reference statevector: streamed binary single-rank <=32q, text <=24q\n"
      "  --state-format <mode>    text | binary-fp64 (headerless LE re/im doubles)\n"
      "  --h-min <h>              ref-h final independent H gate (default .999)\n"
      "  --fidelity-min <f>       accuracy gate (0 = report only)\n"
      "  --norm-tol <t>           |norm-1| tolerance (default 1e-3)\n"
      "  --label <s>              run label recorded in JSONL\n"
      "  --out <file>             append JSONL record here (rank 0 only)\n"
      "\n"
      "Exit codes: 0 success; 2 config/unsupported; 3 accuracy_failed;\n"
      "execution failures abort MPI (42) and are classified by the sweep driver.\n");
}

const char* control_name(compqsim::ErrorControl mode) {
  switch (mode) {
    case compqsim::ErrorControl::kAbsolute: return "abs";
    case compqsim::ErrorControl::kRms: return "rms";
    case compqsim::ErrorControl::kFidelity: return "fidelity";
  }
  return "unknown";
}

bool parse_args(int argc, char** argv, Args& args, std::string& error) {
  bool explicit_codec = false, explicit_control = false, explicit_abs = false;
  auto finite_number = [](const std::string& value, double& number) {
    char* end = nullptr;
    number = std::strtod(value.c_str(), &end);
    return !value.empty() && end == value.c_str() + value.size() && std::isfinite(number);
  };
  auto value_of = [&](int& i) -> std::string {
    return i + 1 < argc ? std::string(argv[++i]) : std::string();
  };
  auto fail = [&](const std::string& msg) {
    error = msg;
    return false;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) {
      return fail("missing value for " + flag);
    }
    const std::string value = value_of(i);
    if (flag == "--qasm") {
      args.qasm = value;
    } else if (flag == "--meta") {
      args.meta = value;
    } else if (flag == "--mode") {
      args.mode = value;
    } else if (flag == "--block-qubits") {
      args.block_qubits = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--group-qubits") {
      args.group_qubits = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--codec") {
      explicit_codec = true;
      args.codec = value;
    } else if (flag == "--hipsz-layout") {
      if (value == "interleaved") args.hipsz_layout = compqsim::HipSZLayout::kInterleaved;
      else if (value == "planar") args.hipsz_layout = compqsim::HipSZLayout::kPlanar;
      else return fail("unknown --hipsz-layout '" + value + "'");
    } else if (flag == "--error-control") {
      explicit_control = true;
      if (value == "abs") args.error_control = compqsim::ErrorControl::kAbsolute;
      else if (value == "rms") args.error_control = compqsim::ErrorControl::kRms;
      else if (value == "fidelity") args.error_control = compqsim::ErrorControl::kFidelity;
      else return fail("unknown --error-control '" + value + "'");
    } else if (flag == "--epsilon" || flag == "--abs-error-bound") {
      explicit_abs = true;
      if (!finite_number(value, args.epsilon)) return fail("invalid number for " + flag);
    } else if (flag == "--rms-tolerance") {
      if (!finite_number(value, args.rms_tolerance)) return fail("invalid number for " + flag);
    } else if (flag == "--fidelity-target") {
      if (!finite_number(value, args.fidelity_target)) return fail("invalid number for " + flag);
    } else if (flag == "--fidelity-search") {
      if (value == "baseline") args.fidelity_search = compqsim::FidelitySearch::kBaseline;
      else if (value == "gentle") args.fidelity_search = compqsim::FidelitySearch::kGentle;
      else if (value == "final-search") args.fidelity_search = compqsim::FidelitySearch::kFinalSearch;
      else if (value == "combined") args.fidelity_search = compqsim::FidelitySearch::kCombined;
      else return fail("unknown --fidelity-search '" + value + "'");
    } else if (flag == "--fidelity-proposal") {
      if (value == "rms") args.fidelity_proposal = compqsim::FidelityProposal::kPlaneRms;
      else if (value == "abs") args.fidelity_proposal = compqsim::FidelityProposal::kAbsolute;
      else return fail("unknown --fidelity-proposal '" + value + "'");
    } else if (flag == "--fidelity-layout") {
      if (value == "planar") args.fidelity_layout = compqsim::FidelityLayout::kPlanar;
      else if (value == "interleaved") args.fidelity_layout = compqsim::FidelityLayout::kInterleaved;
      else return fail("unknown --fidelity-layout '" + value + "'");
    } else if (flag == "--fidelity-predictor") {
      if (value == "baseline") args.fidelity_predictor = compqsim::FidelityPredictor::kBaseline;
      else if (value == "feedback") args.fidelity_predictor = compqsim::FidelityPredictor::kFeedback;
      else if (value == "calibrated") args.fidelity_predictor = compqsim::FidelityPredictor::kCalibrated;
      else return fail("unknown --fidelity-predictor '" + value + "'");
    } else if (flag == "--fidelity-abs-bound") {
      if (!finite_number(value, args.fidelity_abs_error_bound)) return fail("invalid number for " + flag);
    } else if (flag == "--pfpl-dither") {
      if (value == "off" || value == "subtractive" || value == "subtractive-zero") {
        args.pfpl_dither = value != "off";
        args.pfpl_dither_preserve_zero = value == "subtractive-zero";
      }
      else return fail("unknown --pfpl-dither '" + value + "'");
    } else if (flag == "--pfpl-dither-zero-threshold") {
      char* end = nullptr;
      args.pfpl_dither_zero_threshold = std::strtod(value.c_str(), &end);
      if (value.empty() || end != value.c_str() + value.size() ||
          !std::isfinite(args.pfpl_dither_zero_threshold)) return fail("invalid fraction for " + flag);
    } else if (flag == "--pfpl-dither-seed") {
      const auto parsed = std::from_chars(value.data(), value.data() + value.size(),
                                           args.pfpl_dither_seed);
      if (value.empty() || parsed.ec != std::errc{} ||
          parsed.ptr != value.data() + value.size()) return fail("invalid uint64 for " + flag);
    } else if (flag == "--device") {
      args.device_id = static_cast<int>(std::strtol(value.c_str(), nullptr, 10));
    } else if (flag == "--device-budget-mb") {
      args.device_budget_mb = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--host-budget-mb") {
      args.host_budget_mb = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--window-budget-mb") {
      args.window_budget_mb = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--aggregate-blocks") {
      args.aggregate_blocks = static_cast<std::size_t>(std::strtoull(value.c_str(), nullptr, 10));
    } else if (flag == "--aggregate-bytes") {
      args.aggregate_bytes = std::strtoull(value.c_str(), nullptr, 10);
    } else if (flag == "--warmup") {
      args.warmup = static_cast<unsigned>(std::strtoul(value.c_str(), nullptr, 10));
    } else if (flag == "--repeats") {
      args.repeats = static_cast<unsigned>(std::strtoul(value.c_str(), nullptr, 10));
    } else if (flag == "--queries") {
      args.queries = static_cast<unsigned>(std::strtoul(value.c_str(), nullptr, 10));
    } else if (flag == "--verify") {
      args.verify = value;
    } else if (flag == "--state-file") {
      args.state_file = value;
    } else if (flag == "--state-format") {
      args.state_format = value;
    } else if (flag == "--h-min") {
      if (!finite_number(value, args.h_min)) return fail("invalid number for " + flag);
    } else if (flag == "--fidelity-min") {
      args.fidelity_min = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--norm-tol") {
      args.norm_tol = std::strtod(value.c_str(), nullptr);
    } else if (flag == "--label") {
      args.label = value;
    } else if (flag == "--out") {
      args.out = value;
    } else {
      return fail("unknown option '" + flag + "'");
    }
  }
  if (args.qasm.empty()) {
    return fail("--qasm is required");
  }
  if (args.mode != "blocked" && args.mode != "dense-raw" && args.mode != "blocked-raw" && args.mode != "blocked-hipsz") {
    return fail("unknown --mode '" + args.mode + "' (blocked|dense-raw|blocked-raw|blocked-hipsz)");
  }
  if (args.mode != "blocked") {
    const std::string mode_codec = args.mode == "blocked-hipsz" ? "hipsz" : "raw";
    if (explicit_codec && args.codec != mode_codec) return fail("--codec conflicts with --mode");
    args.codec = mode_codec;
  }
  if (explicit_abs) {
    if (explicit_control && args.error_control != compqsim::ErrorControl::kAbsolute)
      return fail("--abs-error-bound/--epsilon conflicts with --error-control rms/fidelity");
    args.error_control = compqsim::ErrorControl::kAbsolute;
  }
  if (args.codec == "raw" && !explicit_control) {
    args.error_control = compqsim::ErrorControl::kAbsolute;
  }
  compqsim::Options controls;
  controls.codec = args.codec;
  controls.hipsz_layout = args.hipsz_layout;
  controls.error_control = args.error_control;
  controls.abs_error_bound = args.epsilon;
  controls.rms_tolerance = args.rms_tolerance;
  controls.fidelity_target = args.fidelity_target;
  controls.fidelity_search = args.fidelity_search;
  controls.fidelity_proposal = args.fidelity_proposal;
  controls.fidelity_layout = args.fidelity_layout;
  controls.fidelity_predictor = args.fidelity_predictor;
  controls.fidelity_abs_error_bound = args.fidelity_abs_error_bound;
  controls.pfpl_dither = args.pfpl_dither;
  controls.pfpl_dither_preserve_zero = args.pfpl_dither_preserve_zero;
  controls.pfpl_dither_zero_threshold = args.pfpl_dither_zero_threshold;
  controls.pfpl_dither_seed = args.pfpl_dither_seed;
  try {
    controls.validate();
  } catch (const std::invalid_argument& e) {
    return fail(e.what());
  }
  if (args.verify != "none" && args.verify != "light" && args.verify != "ref" && args.verify != "ref-h" &&
      args.verify != "analytic:ghz" && args.verify != "analytic:w") {
    return fail("unknown --verify '" + args.verify + "'");
  }
  if (args.repeats < 1) {
    return fail("--repeats must be >= 1");
  }
  if (args.state_format != "text" && args.state_format != "binary-fp64")
    return fail("--state-format must be text or binary-fp64");
  if (!(args.h_min > 0.0 && args.h_min <= 1.0))
    return fail("--h-min must be in (0,1]");
  if (args.warmup > std::numeric_limits<unsigned>::max() - args.repeats)
    return fail("warmup + repeats overflow");
  if (args.error_control == compqsim::ErrorControl::kFidelity && args.verify == "light") {
    return fail("fidelity verification requires ref or analytic verification; light cannot measure H");
  }
  return true;
}

// ---------------------------------------------------------------------------
// 计时与验证产物。
// 每 rank 本地诊断(不同于主 JSONL 的全局归约值):单次 simulate 前后的
// 计量快照差值,不继承进程累计;由每个 rank 各自追加到 <out>.rank<r>。
// retained_watermark 为采集时点的进程内保留水位(自分配器挂载起单调,
// 同构重复下 ≈ 单轮峰值,跨轮不可差分)。
struct RunDiag {
  bool warmup = false;
  double wall_ms = 0.0;  // 本 rank 局部墙钟(未归约)
  std::uint64_t oom_events = 0;
  std::uint64_t oom_recovered = 0;
  std::uint64_t oom_spilled = 0;
  std::uint64_t device_spills = 0;
  std::uint64_t device_spilled_bytes = 0;
  std::uint64_t device_pool_allocs = 0;
  std::uint64_t device_reuse_hits = 0;
  std::uint64_t device_retained_now_bytes = 0;
  std::uint64_t device_retained_watermark_bytes = 0;
};

struct QueryTimings {
  bool ran = false;
  unsigned k = 0;
  double cold_ms = 0.0;
  double warm_ms = 0.0;
  double batch_ms = 0.0;
  double sink = 0.0;
};

struct VerifyResult {
  std::string mode = "none";
  bool ran = false;
  bool evaluated = false;  // 是否有阈值判定(none = 未评估)
  bool passed = false;
  std::string fail_reason;
  double wall_ms = 0.0;
  double norm = -1.0;             // result.norm()(集体流式)
  double fidelity = -1.0;         // 归一化 |<ref|psi>|^2(<0 = 不适用)
  double l2_phase_aligned = -1.0; // sqrt(|psi|^2+|ref|^2-2|overlap|)
  double ref_norm = -1.0;
  double overlap_abs = -1.0;
  double phase = 0.0;  // arg(overlap)
  std::vector<double> z_single;
  std::vector<double> z_pair;
  std::vector<std::string> samples;  // "re im"
};

struct RepRecord {
  double wall_ms = 0.0;  // Global max of simulate() walls, excluding all queries.
  bool has_stats = false;
  double host_submit_ms = 0.0;
  double device_ms = 0.0;
  double init_ms = 0.0;
  double execute_ms = 0.0;
  compqsim::StorageSummary storage;
  compqsim::RunStats codec_stats;
  VerifyResult verification;
};

void enforce_h_target(VerifyResult& result, double target) {
  const double g = result.overlap_abs;
  const double h = 1.0 - std::abs(g * g - 1.0);
  if (!result.ran || !result.evaluated || !(g >= 0.0) || !std::isfinite(h) || h < target) {
    result.passed = false;
    result.evaluated = true;
    if (!result.fail_reason.empty()) result.fail_reason += "; ";
    result.fail_reason += !(g >= 0.0) || !std::isfinite(h)
                              ? "independent H measurement unavailable"
                              : "H " + fmt_g(h) + " < " + fmt_g(target);
  }
}

// 查询计时(cold/warm/batch 三档,最慢 rank 归约;在最后一次重复的
// 结果上、数值验证之前执行 —— 保持"simulate 后首个单块查询必为冷"
// 的语义)。
QueryTimings time_queries(compqsim::SimulationResult& result, std::size_t n, std::size_t b,
                          unsigned k) {
  QueryTimings t;
  t.ran = true;
  t.k = k;
  const std::uint64_t block_amps = std::uint64_t{1} << b;
  const std::uint64_t num_blocks = std::uint64_t{1} << (n - b);
  std::vector<std::uint64_t> batch_idx(k);
  for (unsigned i = 0; i < k; ++i) {
    batch_idx[i] = ((i * 7ULL) % num_blocks) * block_amps + (i % block_amps);
  }
  const std::uint64_t probe = block_amps - 1;
  const auto t0 = std::chrono::steady_clock::now();
  const std::complex<double> cold = result.amplitude(probe);
  const auto t1 = std::chrono::steady_clock::now();
  t.sink += std::abs(cold);
  result.amplitude(probe);  // 计时区间外预热目标块
  const auto t2 = std::chrono::steady_clock::now();
  for (unsigned i = 0; i < k; ++i) {
    t.sink -= std::abs(result.amplitude(probe)) * 1e-30;  // 防优化
  }
  const auto t3 = std::chrono::steady_clock::now();
  const auto batch = result.amplitudes(batch_idx);
  const auto t4 = std::chrono::steady_clock::now();
  t.sink += static_cast<double>(batch.size()) * 1e-30;
  // 最慢 rank(归约在计时区间之外)。
  t.cold_ms = compqsim::communication::allreduce_max_f64(
      std::chrono::duration<double, std::milli>(t1 - t0).count());
  t.warm_ms = compqsim::communication::allreduce_max_f64(
      std::chrono::duration<double, std::milli>(t3 - t2).count());
  t.batch_ms = compqsim::communication::allreduce_max_f64(
      std::chrono::duration<double, std::milli>(t4 - t3).count());
  return t;
}

constexpr std::size_t kReferenceBatchAmplitudes = 65536;

std::uint64_t binary_reference_extent(std::size_t n) {
  if (n > 32 || std::numeric_limits<std::streamoff>::max() < (std::uint64_t{16} << n))
    throw std::invalid_argument("streamed binary-fp64 reference requires <=32q and 64-bit file offsets");
  return std::uint64_t{16} << n;
}

// Sequential little-endian FP64 input, bounded to one amplitude batch. The
// preflight hashes and validates in the same pass; later verification passes
// retain finite/extent checks without loading or rehashing the complete state.
class BinaryReferenceReader {
 public:
  BinaryReferenceReader(const std::string& path, std::size_t n, bool hash = false)
      : file_(path, std::ios::binary | std::ios::ate), hash_(hash) {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "binary-fp64 requires IEEE-754 binary64");
    const auto expected = binary_reference_extent(n);
    if (!file_) throw std::invalid_argument("cannot open binary-fp64 reference");
    const auto length = file_.tellg();
    if (length < 0 || static_cast<std::uint64_t>(length) != expected)
      throw std::invalid_argument("binary-fp64 reference: expected exactly " +
                                  std::to_string(expected) + " bytes");
    file_.seekg(0);
    if (!file_) throw std::invalid_argument("cannot seek binary-fp64 reference");
    remaining_ = expected / 16;
    bytes_.resize(std::min<std::uint64_t>(remaining_, kReferenceBatchAmplitudes) * 16);
  }

  std::uint64_t remaining() const { return remaining_; }
  std::size_t buffer_bytes() const { return bytes_.size(); }
  void read(std::size_t count, std::vector<std::complex<double>>& out) {
    if (count == 0 || count > kReferenceBatchAmplitudes || count > remaining_)
      throw std::invalid_argument("binary-fp64 reference: invalid sequential batch");
    const auto size = static_cast<std::streamsize>(count * 16);
    file_.read(reinterpret_cast<char*>(bytes_.data()), size);
    if (file_.gcount() != size || !file_)
      throw std::invalid_argument("binary-fp64 reference: truncated batch or read error");
    if (hash_) sha_.update(reinterpret_cast<const std::uint8_t*>(bytes_.data()), count * 16);
    const auto component = [&](std::size_t offset) {
      std::uint64_t bits = 0;
      for (unsigned k = 0; k < 8; ++k)
        bits |= std::uint64_t(std::to_integer<unsigned char>(bytes_[offset + k])) << (8 * k);
      double value = 0;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    };
    out.resize(count);
    for (std::size_t j = 0; j < count; ++j) {
      out[j] = {component(j * 16), component(j * 16 + 8)};
      if (!std::isfinite(out[j].real()) || !std::isfinite(out[j].imag()))
        throw std::invalid_argument("binary-fp64 reference: nonfinite component");
      nonzero_ = nonzero_ || out[j] != std::complex<double>{};
    }
    remaining_ -= count;
  }

  std::string finish() {
    if (remaining_ != 0) throw std::invalid_argument("binary-fp64 reference: unread amplitudes");
    if (file_.peek() != std::char_traits<char>::eof() || file_.bad())
      throw std::invalid_argument("binary-fp64 reference: trailing data or read error");
    if (!nonzero_) throw std::invalid_argument("binary-fp64 reference: zero state");
    return hash_ ? sha_.final_hex() : std::string{};
  }

 private:
  std::ifstream file_;
  bool hash_ = false, nonzero_ = false;
  std::uint64_t remaining_ = 0;
  std::vector<std::byte> bytes_;
  Sha256 sha_;
};

std::string inspect_binary_reference(const std::string& path, std::size_t n) {
  BinaryReferenceReader reader(path, n, true);
  std::vector<std::complex<double>> batch;
  while (reader.remaining())
    reader.read(static_cast<std::size_t>(std::min<std::uint64_t>(
        reader.remaining(), kReferenceBatchAmplitudes)), batch);
  return reader.finish();
}

// Legacy text / small multi-rank input, decoded outside simulate() timers.
std::vector<std::complex<double>> parse_reference(
    const std::vector<std::byte>& bytes, std::size_t n, const std::string& format) {
  if (n > 28 || (n > 24 && format != "binary-fp64"))
    throw std::invalid_argument("reference state supports binary-fp64 <=28q and text <=24q");
  const std::size_t amps = std::size_t{1} << n;
  // Check binary extent before allocating a potentially 4 GiB reference.
  if (format == "binary-fp64" && bytes.size() != amps * 16)
    throw std::invalid_argument("binary-fp64 reference: expected exactly " +
                                std::to_string(amps * 16) + " bytes");
  std::vector<std::complex<double>> ref(amps);
  if (format == "binary-fp64") {
    static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                  "binary-fp64 requires IEEE-754 binary64");
    auto component = [&](std::size_t offset) {
      std::uint64_t bits = 0;
      for (unsigned k = 0; k < 8; ++k)
        bits |= std::uint64_t(std::to_integer<unsigned char>(bytes[offset + k])) << (8 * k);
      double value = 0;
      std::memcpy(&value, &bits, sizeof(value));
      return value;
    };
    for (std::size_t i = 0; i < amps; ++i)
      ref[i] = {component(16 * i), component(16 * i + 8)};
  } else {
    // Own a terminator: strtod must never read beyond the file buffer.
    const std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const char* cursor = text.c_str();
    for (std::size_t i = 0; i < amps; ++i) {
      char* end = nullptr;
      const double re = std::strtod(cursor, &end);
      if (end == cursor) throw std::invalid_argument("reference state: missing real component at " + std::to_string(i));
      cursor = end;
      const double im = std::strtod(cursor, &end);
      if (end == cursor) throw std::invalid_argument("reference state: missing imaginary component at " + std::to_string(i));
      cursor = end;
      ref[i] = {re, im};
    }
    while (*cursor && std::isspace(static_cast<unsigned char>(*cursor))) ++cursor;
    if (cursor != text.c_str() + text.size())
      throw std::invalid_argument("reference state: trailing data");
  }
  bool nonzero = false;
  for (const auto& value : ref) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
      throw std::invalid_argument("reference state: nonfinite component");
    nonzero = nonzero || value != std::complex<double>{};
  }
  if (!nonzero) throw std::invalid_argument("reference state: zero state");
  return ref;
}

// Full-amplitude independent comparison. Providers change input storage only;
// preserve the old base/j traversal and long-double accumulation order exactly.
template <class ReadReference, class QueryAmplitudes, class QueryNorm, class FinishReference>
VerifyResult verify_ref_batches(std::size_t n, ReadReference read_reference,
                               QueryAmplitudes query_amplitudes, QueryNorm query_norm,
                               FinishReference finish_reference, double fidelity_min,
                               double norm_tol, bool h_only, double h_min) {
  if (n > 32) throw std::invalid_argument("full reference verification supports <=32q");
  VerifyResult vr;
  vr.mode = h_only ? "ref-h" : "ref";
  vr.ran = true;
  vr.evaluated = true;
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint64_t amps = std::uint64_t{1} << n;
  long double sum_re = 0.0L, sum_im = 0.0L;  // overlap = Σ conj(ref)·psi
  long double psi_sq = 0.0L, ref_sq = 0.0L;
  const std::uint64_t batch = n > 24 ? kReferenceBatchAmplitudes : 4096;
  std::vector<std::uint64_t> idx;
  std::vector<std::complex<double>> ref;
  idx.reserve(batch);
  for (std::uint64_t base = 0; base < amps; base += batch) {
    idx.clear();
    for (std::uint64_t j = base; j < std::min(base + batch, amps); ++j) {
      idx.push_back(j);
    }
    read_reference(base, idx.size(), ref);
    const std::vector<std::complex<double>> vals = query_amplitudes(idx);
    if (vals.size() != idx.size() || ref.size() != idx.size())
      throw std::invalid_argument("reference verification: batch dimension mismatch");
    for (std::size_t j = 0; j < idx.size(); ++j) {
      const std::complex<double> psi = vals[j];
      const std::complex<double> r = ref[j];
      if (!std::isfinite(psi.real()) || !std::isfinite(psi.imag())) {
        vr.fail_reason = "nonfinite output amplitude at " + std::to_string(idx[j]);
        vr.wall_ms = steady_ms_since(t0);
        return vr;
      }
      sum_re += static_cast<long double>(r.real()) * psi.real() +
                static_cast<long double>(r.imag()) * psi.imag();
      sum_im += static_cast<long double>(r.real()) * psi.imag() -
                static_cast<long double>(r.imag()) * psi.real();
      psi_sq += static_cast<long double>(psi.real()) * psi.real() +
                static_cast<long double>(psi.imag()) * psi.imag();
      ref_sq += static_cast<long double>(r.real()) * r.real() +
                static_cast<long double>(r.imag()) * r.imag();
    }
  }
  finish_reference();
  const std::complex<long double> overlap(sum_re, sum_im);
  const double overlap_abs = static_cast<double>(std::abs(overlap));
  const double psi_norm = static_cast<double>(std::sqrt(psi_sq));
  const double ref_norm = static_cast<double>(std::sqrt(ref_sq));
  vr.overlap_abs = overlap_abs;
  vr.phase = static_cast<double>(std::arg(overlap));
  vr.ref_norm = ref_norm;
  if (!std::isfinite(overlap_abs) || !std::isfinite(psi_norm) || !std::isfinite(ref_norm)) {
    vr.fail_reason = "nonfinite overlap or norm";
    vr.wall_ms = steady_ms_since(t0);
    return vr;
  }
  if (h_only) {
    // Already accumulated in the independent reference pass; diagnostics only.
    vr.norm = psi_norm;
    vr.passed = true;
    enforce_h_target(vr, h_min);
    vr.wall_ms = steady_ms_since(t0);
    return vr;
  }
  vr.norm = query_norm();
  const double denom = psi_norm * ref_norm;
  vr.fidelity = denom > 0.0 ? (overlap_abs * overlap_abs) / (denom * denom) : 0.0;
  vr.l2_phase_aligned =
      std::sqrt(std::max(0.0, psi_norm * psi_norm + ref_norm * ref_norm - 2.0 * overlap_abs));
  vr.passed = true;
  if (fidelity_min > 0.0 && vr.fidelity < fidelity_min) {
    vr.passed = false;
    vr.fail_reason = "fidelity " + fmt_g(vr.fidelity) + " < " + fmt_g(fidelity_min);
  }
  if (std::fabs(vr.norm - 1.0) > norm_tol) {
    vr.passed = false;
    vr.fail_reason += (vr.fail_reason.empty() ? std::string() : std::string("; ")) +
                      "norm dev " + fmt_g(std::fabs(vr.norm - 1.0)) + " > " +
                      fmt_g(norm_tol);
  }
  vr.wall_ms = steady_ms_since(t0);
  return vr;
}

VerifyResult verify_ref(compqsim::SimulationResult& result, std::size_t n,
                        const std::vector<std::complex<double>>& ref, double fidelity_min,
                        double norm_tol, bool h_only, double h_min) {
  if (n > 28 || ref.size() != (std::uint64_t{1} << n))
    throw std::invalid_argument("reference state: dimension mismatch");
  return verify_ref_batches(n,
      [&](std::uint64_t base, std::size_t count, std::vector<std::complex<double>>& out) {
        out.assign(ref.begin() + base, ref.begin() + base + count);
      }, [&](const auto& idx) { return result.amplitudes(idx); },
      [&]() { return result.norm(); }, []() {}, fidelity_min, norm_tol, h_only, h_min);
}

VerifyResult verify_ref_binary(compqsim::SimulationResult& result, std::size_t n,
                               const std::string& path, double fidelity_min,
                               double norm_tol, bool h_only, double h_min) {
  const auto started = std::chrono::steady_clock::now();
  VerifyResult verification;
  try {
    BinaryReferenceReader reader(path, n);
    verification = verify_ref_batches(n,
        [&](std::uint64_t, std::size_t count, std::vector<std::complex<double>>& out) {
          reader.read(count, out);
        }, [&](const auto& idx) { return result.amplitudes(idx); },
        [&]() { return result.norm(); }, [&]() { reader.finish(); },
        fidelity_min, norm_tol, h_only, h_min);
  } catch (const std::exception& error) {
    verification.mode = h_only ? "ref-h" : "ref";
    verification.ran = verification.evaluated = true;
    verification.passed = false;
    verification.fail_reason = std::string("streamed reference: ") + error.what();
  }
  verification.wall_ms = steady_ms_since(started);
  return verification;
}

// 解析参考(GHZ / W):O(n) 次振幅查询即得 overlap,大规模 fidelity
// 验证成本与 n 线性(§5.2 第 4 条)。
VerifyResult verify_analytic(compqsim::SimulationResult& result, std::size_t n, bool ghz,
                             double fidelity_min, double norm_tol) {
  VerifyResult vr;
  vr.mode = ghz ? "analytic:ghz" : "analytic:w";
  vr.ran = true;
  vr.evaluated = true;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::uint64_t> idx;
  std::vector<std::complex<double>> ref;
  if (ghz) {
    idx = {0, (std::uint64_t{1} << n) - 1};
    const double a = 1.0 / std::sqrt(2.0);
    ref = {std::complex<double>(a, 0.0), std::complex<double>(a, 0.0)};
  } else {
    const double a = 1.0 / std::sqrt(static_cast<double>(n));
    for (std::size_t k = 0; k < n; ++k) {
      idx.push_back(std::uint64_t{1} << k);
      ref.emplace_back(a, 0.0);
    }
  }
  const std::vector<std::complex<double>> psi = result.amplitudes(idx);
  long double sum_re = 0.0L, sum_im = 0.0L;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    sum_re += static_cast<long double>(ref[i].real()) * psi[i].real() +
              static_cast<long double>(ref[i].imag()) * psi[i].imag();
    sum_im += static_cast<long double>(ref[i].real()) * psi[i].imag() -
              static_cast<long double>(ref[i].imag()) * psi[i].real();
  }
  const std::complex<long double> overlap(sum_re, sum_im);
  const double overlap_abs = static_cast<double>(std::abs(overlap));
  vr.overlap_abs = overlap_abs;
  vr.phase = static_cast<double>(std::arg(overlap));
  vr.ref_norm = 1.0;
  vr.norm = result.norm();
  vr.fidelity = vr.norm > 0.0 ? (overlap_abs * overlap_abs) / (vr.norm * vr.norm) : 0.0;
  vr.l2_phase_aligned =
      std::sqrt(std::max(0.0, vr.norm * vr.norm + 1.0 - 2.0 * overlap_abs));
  vr.passed = true;
  if (fidelity_min > 0.0 && vr.fidelity < fidelity_min) {
    vr.passed = false;
    vr.fail_reason = "fidelity " + fmt_g(vr.fidelity) + " < " + fmt_g(fidelity_min);
  }
  if (std::fabs(vr.norm - 1.0) > norm_tol) {
    vr.passed = false;
    vr.fail_reason += (vr.fail_reason.empty() ? std::string() : std::string("; ")) +
                      "norm dev " + fmt_g(std::fabs(vr.norm - 1.0)) + " > " +
                      fmt_g(norm_tol);
  }
  vr.wall_ms = steady_ms_since(t0);
  return vr;
}

// 轻量档:范数 + 预先指定的 Z/ZZ 可观测量 + 抽样振幅;无参考,可观测量
// 不设阈值(范数阈值仍判定);"部分验证"状态由汇总层标注。
VerifyResult verify_light(compqsim::SimulationResult& result, std::size_t n, double norm_tol) {
  VerifyResult vr;
  vr.mode = "light";
  vr.ran = true;
  vr.evaluated = true;
  const auto t0 = std::chrono::steady_clock::now();
  vr.norm = result.norm();
  vr.z_single.push_back(result.z_expectation({0}));
  vr.z_single.push_back(result.z_expectation({static_cast<std::uint32_t>(n - 1)}));
  if (n >= 2) {
    vr.z_pair.push_back(result.z_expectation({0, 1}));
    vr.z_pair.push_back(result.z_expectation({0, static_cast<std::uint32_t>(n - 1)}));
  }
  std::vector<std::uint64_t> sample_idx = {0, std::uint64_t{1} << (n - 1),
                                           (std::uint64_t{1} << n) - 1};
  const auto samples = result.amplitudes(sample_idx);
  for (const auto& a : samples) {
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%.17g %.17g", a.real(), a.imag());
    vr.samples.emplace_back(buf);
  }
  vr.passed = std::fabs(vr.norm - 1.0) <= norm_tol;
  if (!vr.passed) {
    vr.fail_reason = "norm dev " + fmt_g(std::fabs(vr.norm - 1.0)) + " > " + fmt_g(norm_tol);
  }
  vr.wall_ms = steady_ms_since(t0);
  return vr;
}

// ---------------------------------------------------------------------------
// JSONL 记录(单对象;分节拼装)。
std::string verification_json(const VerifyResult& v) {
  return json_section([&](JsonFields& f) {
      f.str("mode", v.mode);
      f.boolean("ran", v.ran);
      f.boolean("evaluated", v.evaluated);
      f.boolean("passed", v.passed);
      if (!v.fail_reason.empty()) {
        f.str("fail_reason", v.fail_reason);
      }
      f.num("wall_ms", v.wall_ms);
      if (v.mode == "ref-h") {
        f.str("criterion", "H only; no normalized fidelity or norm threshold");
        if (v.norm >= 0.0 && std::isfinite(v.norm)) f.num("norm", v.norm);
        else f.null("norm");
        if (v.ref_norm >= 0.0 && std::isfinite(v.ref_norm)) f.num("ref_norm", v.ref_norm);
        else f.null("ref_norm");
        if (v.overlap_abs >= 0.0 && std::isfinite(v.overlap_abs)) {
          f.num("overlap_abs", v.overlap_abs);
          f.num("phase", v.phase);
        } else {
          f.null("overlap_abs");
          f.null("phase");
        }
        if (v.overlap_abs >= 0.0 && std::isfinite(v.overlap_abs))
          f.num("H", 1.0 - std::abs(v.overlap_abs * v.overlap_abs - 1.0));
        else f.null("H");
        return;
      }
      if (v.norm >= 0.0) {
        f.num("norm", v.norm);
      } else {
        f.null("norm");
      }
      if (v.fidelity >= 0.0) {
        f.num("fidelity", v.fidelity);
        f.num("F", v.fidelity);
        f.num("G", v.overlap_abs);
        f.num("H", 1.0 - std::abs(v.overlap_abs * v.overlap_abs - 1.0));
        f.num("l2_phase_aligned", v.l2_phase_aligned);
        f.num("overlap_abs", v.overlap_abs);
        f.num("phase", v.phase);
        f.num("ref_norm", v.ref_norm);
      } else {
        f.null("fidelity");
        f.null("F");
        f.null("G");
        f.null("H");
      }
      if (!v.z_single.empty()) {
        std::string arr = "[";
        for (std::size_t i = 0; i < v.z_single.size(); ++i) {
          if (i > 0) arr += ",";
          arr += fmt_g(v.z_single[i]);
        }
        arr += "]";
        f.raw("z_single", arr);
      }
      if (!v.z_pair.empty()) {
        std::string arr = "[";
        for (std::size_t i = 0; i < v.z_pair.size(); ++i) {
          if (i > 0) arr += ",";
          arr += fmt_g(v.z_pair[i]);
        }
        arr += "]";
        f.raw("z_pair", arr);
      }
      if (!v.samples.empty()) {
        std::string arr = "[";
        for (std::size_t i = 0; i < v.samples.size(); ++i) {
          if (i > 0) arr += ",";
          arr += json_quoted(v.samples[i]);
        }
        arr += "]";
        f.raw("samples", arr);
      }
  });
}

std::string storage_json(const compqsim::StorageSummary& s) {
  return json_section([&](JsonFields& f) {
    f.u64("raw_state_bytes", s.raw_state_bytes);
    f.u64("payload_bytes", s.payload_bytes);
    f.u64("serialized_state_bytes", s.serialized_state_bytes);
    f.u64("state_metadata_bytes", s.state_metadata_bytes);
    f.num("reconstruction_gain", s.reconstruction_gain);
    f.u64("block_count", s.block_count);
    f.u64("raw_blocks", s.raw_blocks);
    f.u64("zero_blocks", s.zero_blocks);
    f.u64("planar_blocks", s.planar_blocks);
    f.u64("interleaved_blocks", s.interleaved_blocks);
    f.u64("native_planes", s.native_planes);
    f.u64("raw_planes", s.raw_planes);
    f.u64("zero_planes", s.zero_planes);
    f.str("scope", "final complete state; block envelopes plus payload plus global state metadata; no message framing or capacity");
  });
}

void dither_choice_fields(JsonFields& f, const compqsim::DitherChoiceStats& d) {
  f.u64("dither_ptd1_calls", d.ptd1_calls);
  f.u64("dither_ptd2_calls", d.ptd2_calls);
  f.u64("dither_native_scalar_count", d.scalar_count);
  f.u64("dither_native_zero_count", d.zero_count);
  f.u64("dither_native_negative_zero_count", d.negative_zero_count);
  std::string histogram = "[";
  for (unsigned b = 0; b < d.zero_ratio_histogram.size(); ++b) {
    if (b) histogram += ",";
    histogram += std::to_string(d.zero_ratio_histogram[b]);
  }
  f.raw("dither_zero_ratio_histogram", histogram + "]");
  f.str("dither_zero_ratio_bins", "0;(0,0.01);[0.01,0.1);[0.1,1);1");
  f.str("dither_count_scope", "actual native dither calls; includes rejected or discarded candidates; excludes zero-marker and guard exits");
}

std::string codec_work_json(const compqsim::RunStats& st) {
  return json_section([&](JsonFields& f) {
    f.u64("encode_rounds", st.encode_round_error_bounds.size());
    f.u64("native_compress_calls", st.native_compress_calls);
    dither_choice_fields(f, st.dither);
    f.u64("native_planes_attempted", st.native_planes);
    f.u64("attempted_groups", st.attempted_groups);
    f.u64("abs_rejections", st.abs_rejections);
    std::uint64_t rejected = 0, exact = 0, probes = 0;
    for (const auto& trial : st.compression_trials) {
      rejected += !trial.feasible;
      probes += trial.search_probe != 0;
      exact += trial.accepted && trial.exact;
    }
    f.u64("rejected_trials", rejected);
    f.u64("search_probes", probes);
    f.u64("accepted_exact_trials", exact);
    f.num("compress_ms", st.codec_compress_ms);
    f.num("validation_ms", st.codec_validation_ms);
    f.num("decode_ms", st.codec_decode_ms);
    f.num("split_join_ms", st.codec_split_join_ms);
  });
}

double stage_compression_ratio_mean(const compqsim::RunStats& stats) {
  if (stats.stage_storage.empty()) return std::numeric_limits<double>::quiet_NaN();
  long double reciprocal_sum = 0;
  for (const auto& stage : stats.stage_storage) {
    if (stage.raw_bytes == 0 || stage.stored_bytes == 0)
      return std::numeric_limits<double>::quiet_NaN();
    reciprocal_sum += static_cast<long double>(stage.stored_bytes) / stage.raw_bytes;
  }
  return static_cast<double>(stats.stage_storage.size() / reciprocal_sum);
}

void stage_storage_fields(JsonFields& fields, const compqsim::RunStats& stats) {
  std::string stages = "[";
  for (std::size_t i = 0; i < stats.stage_storage.size(); ++i) {
    if (i) stages += ',';
    const auto& stage = stats.stage_storage[i];
    stages += json_section([&](JsonFields& item) {
      item.u64("stage", stage.stage);
      item.u64("raw_bytes", stage.raw_bytes);
      item.u64("stored_bytes", stage.stored_bytes);
      if (stage.raw_bytes && stage.stored_bytes)
        item.num("compression_ratio", static_cast<double>(stage.raw_bytes) / stage.stored_bytes);
      else item.null("compression_ratio");
    });
  }
  stages += ']';
  fields.raw("stage_storage", stages);
  fields.str("stage_compression_ratio_mean_method", "harmonic");
  const double mean = stage_compression_ratio_mean(stats);
  if (std::isfinite(mean)) fields.num("stage_compression_ratio_mean", mean);
  else fields.null("stage_compression_ratio_mean");
}

std::string compression_trials_json(const compqsim::RunStats& st) {
  std::string trials = "[";
  for (std::size_t i = 0; i < st.compression_trials.size(); ++i) {
    if (i) trials += ",";
    const auto& trial = st.compression_trials[i];
    trials += json_section([&](JsonFields& t) {
      t.u64("stage", trial.stage);
      t.u64("attempt", trial.attempt);
      t.boolean("accepted", trial.accepted);
      t.boolean("feasible", trial.feasible);
      t.u64("search_probe", trial.search_probe);
      t.boolean("exact", trial.exact);
      t.num("tau", trial.tau);
      t.num("factor", trial.factor);
      t.num("absolute_bound", trial.absolute_bound);
      t.boolean("compensated_response_active", trial.compensated_response_active);
      if (trial.invalid_recovery_active) {
        t.boolean("invalid_recovery_active", true);
        t.str("invalid_quality_reason", compqsim::compression::invalid_quality_reason_name(
            static_cast<compqsim::compression::InvalidQualityReason>(trial.invalid_quality_reason)));
        t.boolean("invalid_recovery_applied", trial.invalid_recovery_applied);
        t.boolean("invalid_compensation_raw_fallback", trial.invalid_compensation_raw_fallback);
        t.u64("invalid_recovery_origin", trial.invalid_recovery_origin);
        t.num("recovery_anchor_absolute_bound", trial.recovery_anchor_absolute_bound);
        t.num("recovery_invalid_ceiling", trial.recovery_invalid_ceiling);
        t.num("recovery_next_absolute_bound", trial.recovery_next_absolute_bound);
        t.boolean("raw_low_response_probe", trial.raw_low_response_probe);
        t.boolean("compensated_low_response_probe", trial.compensated_low_response_probe);
        t.boolean("raw_lambda_recalibrated", trial.raw_lambda_recalibrated);
        t.boolean("compensated_lambda_recalibrated", trial.compensated_lambda_recalibrated);
        t.num("raw_next_lambda", trial.raw_next_lambda);
        t.num("compensated_next_lambda", trial.compensated_next_lambda);
      }
      if (trial.compensated_response_active) {
        t.boolean("proposal_compensated", trial.proposal_compensated);
        t.boolean("forced_compensated", trial.forced_compensated);
        t.boolean("compensated_retry", trial.compensated_retry);
        t.boolean("next_proposal_compensated", trial.next_proposal_compensated);
        t.boolean("dynamic_response_compensated", trial.dynamic_response_compensated);
        t.num("retry_factor", trial.retry_factor);
        t.num("raw_next_factor", trial.raw_next_factor);
        t.num("compensated_next_factor", trial.compensated_next_factor);
        t.boolean("compensated_quality_valid", trial.compensated_quality_valid);
        if (trial.compensated_quality_valid) {
          t.num("compensated_angle", trial.compensated_angle);
          t.num("compensated_angle_roundoff", trial.compensated_angle_roundoff);
          t.num("compensated_log_norm_lower", trial.compensated_log_norm_lower);
          t.num("compensated_log_norm_upper", trial.compensated_log_norm_upper);
          t.num("compensated_gain", trial.compensated_gain);
        }
      }
      if (trial.dynamic_lambda_active) {
        t.boolean("dynamic_model_valid", trial.dynamic_model_valid);
        t.boolean("dynamic_budget_feedback_active", trial.dynamic_budget_feedback_active);
        t.boolean("dynamic_first_growth", trial.dynamic_first_growth);
        t.boolean("dynamic_first_growth_capped", trial.dynamic_first_growth_capped);
        t.u64("dynamic_update_reason", trial.dynamic_update_reason);
        t.num("dynamic_a", trial.dynamic_a);
        t.num("dynamic_p", trial.dynamic_p);
        t.num("dynamic_lambda_proposal", trial.dynamic_lambda_proposal);
        t.num("dynamic_lambda_before", trial.dynamic_lambda_before);
        t.num("dynamic_lambda_after", trial.dynamic_lambda_after);
        t.num("dynamic_predicted_energy", trial.dynamic_predicted_energy);
        t.num("dynamic_predicted_log_norm", trial.dynamic_predicted_log_norm);
        t.num("dynamic_observed_energy", trial.dynamic_observed_energy);
        t.num("dynamic_mismatch", trial.dynamic_mismatch);
        t.num("dynamic_energy_log_error", trial.dynamic_energy_log_error);
        t.num("dynamic_norm_budget_error", trial.dynamic_norm_budget_error);
        t.num("dynamic_lower_slack", trial.dynamic_lower_slack);
        t.num("dynamic_upper_slack", trial.dynamic_upper_slack);
        t.boolean("response_participation_active", trial.response_participation_active);
        t.boolean("response_scalars_known", trial.response_scalars_known);
        t.num("response_scalars", trial.response_scalars);
        t.num("next_participation_upper", trial.next_participation_upper);
        t.num("dynamic_participation_ratio", trial.dynamic_participation_ratio);
      }
      t.num("relative_l2", trial.relative_l2);
      t.num("angle", trial.angle);
      t.num("log_norm", trial.log_norm);
      t.boolean("terminal_norm_gain_active", trial.terminal_norm_gain_active);
      t.boolean("norm_gain_active", trial.norm_gain_active);
      if (trial.terminal_h_centered) {
        t.boolean("terminal_h_centered", true);
        t.num("terminal_h_original_gain", trial.terminal_h_original_gain);
        t.num("terminal_h_model_min_before", trial.terminal_h_model_min_before);
        t.num("terminal_h_model_min_after", trial.terminal_h_model_min_after);
      }
      t.num("input_reconstruction_gain", trial.input_reconstruction_gain);
      t.num("cumulative_log_norm_lower", trial.cumulative_log_norm_lower);
      t.num("cumulative_log_norm_upper", trial.cumulative_log_norm_upper);
      t.num("reconstruction_gain", trial.reconstruction_gain);
      t.u64("state_metadata_bytes", trial.state_metadata_bytes);
      if (trial.terminal_norm_gain_active || trial.norm_gain_active || trial.compensated_response_active) {
        t.num("unscaled_angle", trial.unscaled_angle);
        t.num("unscaled_log_norm", trial.unscaled_log_norm);
        t.num("unscaled_relative_l2", trial.unscaled_relative_l2);
        t.num("norm_gain_alpha_roundoff", trial.norm_gain_alpha_roundoff);
        t.num("norm_gain_log_norm_lower", trial.norm_gain_log_norm_lower);
        t.num("norm_gain_log_norm_upper", trial.norm_gain_log_norm_upper);
        t.num("norm_gain_relative_l2_upper", trial.norm_gain_relative_l2_upper);
      }
      t.num("certificate_lower", trial.certificate_lower);
      t.num("certificate_upper", trial.certificate_upper);
      t.u64("raw_bytes", trial.raw_bytes);
      t.u64("stored_bytes", trial.stored_bytes);
      t.u64("native_compress_calls", trial.native_compress_calls);
      dither_choice_fields(t, trial.dither);
      t.u64("native_planes", trial.native_planes);
      t.num("wall_ms", trial.wall_ms);
      t.num("compression_ms", trial.compression_ms);
      t.num("validation_ms", trial.validation_ms);
    });
  }
  trials += "]";
  return trials;
}

struct RecordCtx {
  const Args& args;
  const compqsim::ExecutionSessionInfo& session;
  const std::vector<std::pair<std::string, std::string>>& meta;
  std::string qasm_sha;
  std::uint64_t qasm_bytes = 0;
  const compqsim::Circuit* circuit = nullptr;
  const std::vector<RepRecord>* reps = nullptr;
  double session_init_ms = 0.0;
  double parse_ms = 0.0;
  double broadcast_ms = 0.0;
  const QueryTimings* queries = nullptr;
  const VerifyResult* verify = nullptr;
  const compqsim::RunStats* last_stats = nullptr;
  std::size_t effective_b = 0;
  std::size_t effective_g = 0;
  std::string reference_sha;
  double reference_parse_ms = 0.0;
};

std::string build_record(const RecordCtx& ctx, const std::string& status,
                         const std::string& fail_detail) {
  // 分节(key + JSON 对象),最终拼为单个 JSON 对象。
  std::vector<std::pair<std::string, std::string>> sections;
  auto add = [&sections](const char* key, std::string object_json) {
    sections.emplace_back(key, std::move(object_json));
  };
  add("run", json_section([&](JsonFields& f) {
    f.str("schema", "compqsim.circuit_bench.run/2");
    f.str("runner_version", COMPQSIM_VERSION);
    f.str("label", ctx.args.label);
    f.str("status", status);
    if (!fail_detail.empty()) {
      f.str("fail_detail", fail_detail);
    }
    f.str("timestamp_utc", utc_timestamp());
  }));
  add("session", json_section([&](JsonFields& f) {
    f.u64("ranks", static_cast<std::uint64_t>(ctx.session.size));
    f.u64("nodes", static_cast<std::uint64_t>(ctx.session.node_count));
    f.u64("rank", static_cast<std::uint64_t>(ctx.session.rank));
    f.u64("local_rank", static_cast<std::uint64_t>(ctx.session.local_rank));
    f.u64("local_size", static_cast<std::uint64_t>(ctx.session.local_size));
  }));
  add("source", json_section([&](JsonFields& f) {
    f.str("qasm_path", ctx.args.qasm);
    f.str("qasm_sha256", ctx.qasm_sha);
    f.u64("qasm_bytes", ctx.qasm_bytes);
    f.str("meta_path", ctx.args.meta);
    f.str("reference_path", ctx.args.state_file);
    f.str("reference_format", ctx.args.state_format);
    f.str("reference_sha256", ctx.reference_sha);
    f.str("reference_access", (ctx.args.verify == "ref" || ctx.args.verify == "ref-h")
        ? (ctx.args.state_format == "binary-fp64" && ctx.session.size == 1
            ? "streamed-binary-fp64" : "in-memory") : "none");
    std::string meta_json = "{";
    {
      JsonFields m(meta_json);
      for (const auto& kv : ctx.meta) {
        m.raw(kv.first, json_quoted(kv.second));
      }
    }
    meta_json += "}";
    f.raw("meta", meta_json);
  }));
  add("circuit", json_section([&](JsonFields& f) {
    if (ctx.circuit != nullptr) {
      f.u64("num_qubits", ctx.circuit->num_qubits);
      f.u64("num_ops", ctx.circuit->ops.size());
      f.u64("num_barriers", ctx.circuit->barriers.size());
      f.u64("num_clbits", ctx.circuit->num_clbits);
      f.num("global_phase", ctx.circuit->global_phase);
    } else {
      f.null("num_qubits");
      f.null("num_ops");
      f.null("num_barriers");
      f.null("num_clbits");
    }
  }));
  add("config", json_section([&](JsonFields& f) {
    f.str("mode", ctx.args.mode);
    f.str("codec", ctx.args.codec);
    f.str("pfpl_dither", ctx.args.pfpl_dither ? (ctx.args.pfpl_dither_preserve_zero ? "subtractive-zero" : "subtractive") : "off");
    f.u64("pfpl_dither_seed", ctx.args.pfpl_dither_seed);
    f.num("pfpl_dither_zero_threshold", ctx.args.pfpl_dither_zero_threshold);
    f.boolean("research_codec_scan_sync", COMPQSIM_RESEARCH_CODEC_SCAN_SYNC != 0);
    const bool fidelity_interleaved =
        ctx.args.error_control == compqsim::ErrorControl::kFidelity &&
        ctx.args.fidelity_layout == compqsim::FidelityLayout::kInterleaved;
    const bool interleaved = ctx.args.codec == "hipsz" &&
        ((ctx.args.error_control == compqsim::ErrorControl::kAbsolute &&
          ctx.args.hipsz_layout == compqsim::HipSZLayout::kInterleaved) || fidelity_interleaved);
    f.str("hipsz_layout", interleaved ? "interleaved" : "planar");
    f.str("error_control", control_name(ctx.args.error_control));
    f.num("rms_tolerance", ctx.args.rms_tolerance);
    f.num("fidelity_target", ctx.args.fidelity_target);
    f.num("research_fidelity_angle_usage_percent", COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT);
    f.num("research_fidelity_compensated_response", COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE);
    f.num("research_fidelity_compensated_retry_percent", COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT);
    f.boolean("research_fidelity_invalid_recovery", COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY);
    f.num("research_fidelity_low_response_policy", COMPQSIM_RESEARCH_FIDELITY_LOW_RESPONSE_POLICY);
    f.str("research_fidelity_response_selection", "norm_bottleneck_only");
    f.str("research_fidelity_terminal_gain_target",
        COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER ? "modeled_raw_H_center_existing_gain" : "legacy_norm_target");
    f.boolean("research_fidelity_angle_usage_strict", COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT < 100);
#if COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN
    f.boolean("research_fidelity_planar_stage_gain", true);
#endif
#if COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN == 1
    f.str("research_fidelity_stage_norm_gain", "rescue");
#elif COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN == 2
    f.str("research_fidelity_stage_norm_gain", "always");
#else
    f.str("research_fidelity_stage_norm_gain", "off");
#endif
#if COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN
    f.str("research_fidelity_terminal_norm_gain", "pfplraw_abs_aos_baseline_final_rescue_fp32");
#else
    f.str("research_fidelity_terminal_norm_gain", "off");
#endif
    f.num("research_fidelity_growth_cap", COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP);
    f.num("research_fidelity_first_growth_cap", COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP);
#if COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION
    f.str("research_fidelity_interpolation", "log_abs");
#else
    f.str("research_fidelity_interpolation", "linear_abs");
#endif
#if defined(COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA) && COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA
#if COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK
#if COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK
    f.str("research_fidelity_dynamic_lambda", "terminal_budget_feedback_v3");
#else
    f.str("research_fidelity_dynamic_lambda", "budget_feedback_v2");
#endif
#else
    f.str("research_fidelity_dynamic_lambda", "mismatch_ema_v1");
#endif
#else
    f.str("research_fidelity_dynamic_lambda", "off");
#endif
#if defined(COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH) && COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH
    f.str("research_fidelity_parameter_search", "budget_local_bracket");
#else
    f.str("research_fidelity_parameter_search", "fixed_growth_cap");
#endif
#if defined(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM) && COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
    f.str("fidelity_accumulation", "square_sum_research_no_guarantee");
#else
    f.str("fidelity_accumulation", "triangle");
#endif
    const char* search = ctx.args.fidelity_search == compqsim::FidelitySearch::kGentle ? "gentle"
        : ctx.args.fidelity_search == compqsim::FidelitySearch::kFinalSearch ? "final-search"
        : ctx.args.fidelity_search == compqsim::FidelitySearch::kCombined ? "combined" : "baseline";
    f.str("fidelity_search", search);
    f.str("fidelity_proposal", ctx.args.fidelity_proposal == compqsim::FidelityProposal::kAbsolute ? "abs" : "rms");
    f.str("fidelity_layout", fidelity_interleaved ? "interleaved" : "planar");
    f.str("fidelity_predictor",
          ctx.args.fidelity_predictor == compqsim::FidelityPredictor::kCalibrated ? "calibrated" :
          ctx.args.fidelity_predictor == compqsim::FidelityPredictor::kFeedback ? "feedback" : "baseline");
    f.num("fidelity_abs_error_bound", ctx.args.fidelity_abs_error_bound);
    f.u64("block_qubits", ctx.effective_b);
    f.u64("group_qubits", ctx.effective_g);
    f.u64("requested_block_qubits", ctx.args.block_qubits);
    f.u64("requested_group_qubits", ctx.args.group_qubits);
    f.num("abs_error_bound", ctx.args.epsilon);
    f.i64("device_id", static_cast<std::int64_t>(ctx.args.device_id));
    f.u64("device_memory_budget_mb", ctx.args.device_budget_mb);
    f.u64("host_memory_budget_mb", ctx.args.host_budget_mb);
    f.u64("window_host_budget_mb", ctx.args.window_budget_mb);
    f.u64("aggregate_blocks", ctx.args.aggregate_blocks);
    f.u64("aggregate_bytes", ctx.args.aggregate_bytes);
    f.u64("warmup", ctx.args.warmup);
    f.u64("repeats", ctx.args.repeats);
    f.u64("queries", ctx.args.queries);
    f.str("verify_mode", ctx.args.verify);
    f.num("h_min", ctx.args.h_min);
    if (ctx.args.verify == "ref-h") {
      f.null("fidelity_min");
      f.null("norm_tol");
    } else {
      f.num("fidelity_min", ctx.args.fidelity_min);
      f.num("norm_tol", ctx.args.norm_tol);
    }
  }));
  add("timing", json_section([&](JsonFields& f) {
    f.num("session_init_ms", ctx.session_init_ms);
    f.num("parse_ms", ctx.parse_ms);
    f.num("broadcast_ms", ctx.broadcast_ms);
    f.num("reference_parse_ms", ctx.reference_parse_ms);
    f.str("wall_scope", "simulate() including native initialization, execution and internal checks; all result queries excluded");
    if (ctx.reps != nullptr && !ctx.reps->empty()) {
      std::string reps_json = "[";
      for (std::size_t i = 0; i < ctx.reps->size(); ++i) {
        if (i > 0) {
          reps_json += ",";
        }
        reps_json += json_section([&](JsonFields& r) {
          r.u64("rep", i);
          r.num("wall_ms", (*ctx.reps)[i].wall_ms);
          r.raw("storage", storage_json((*ctx.reps)[i].storage));
          r.raw("verification", verification_json((*ctx.reps)[i].verification));
          r.raw("codec_work", codec_work_json((*ctx.reps)[i].codec_stats));
          r.raw("compression_trials", compression_trials_json((*ctx.reps)[i].codec_stats));
          stage_storage_fields(r, (*ctx.reps)[i].codec_stats);
          if ((*ctx.reps)[i].has_stats) {
            r.num("host_submit_ms", (*ctx.reps)[i].host_submit_ms);
            r.num("device_ms", (*ctx.reps)[i].device_ms);
            r.num("init_wall_ms", (*ctx.reps)[i].init_ms);
            r.num("execute_wall_ms", (*ctx.reps)[i].execute_ms);
          } else {
            r.null("host_submit_ms");
            r.null("device_ms");
            r.null("init_wall_ms");
            r.null("execute_wall_ms");
          }
        });
      }
      reps_json += "]";
      f.raw("reps", reps_json);
      std::vector<double> walls;
      walls.reserve(ctx.reps->size());
      for (const RepRecord& r : *ctx.reps) {
        walls.push_back(r.wall_ms);
      }
      std::sort(walls.begin(), walls.end());
      const std::size_t N = walls.size();
      const double median =
          N % 2 == 1 ? walls[N / 2] : 0.5 * (walls[N / 2 - 1] + walls[N / 2]);
      // 近端秩四分位(整数索引,不插值;小样本口径稳定)。
      const double q1 = walls[(N - 1) / 4];
      const double q3 = walls[3 * (N - 1) / 4];
      f.num("wall_median_ms", median);
      f.num("wall_iqr_ms", q3 - q1);
      f.num("wall_min_ms", walls.front());
      f.num("wall_max_ms", walls.back());
    } else {
      f.null("reps");
      f.null("wall_median_ms");
      f.null("wall_iqr_ms");
    }
  }));
  if (ctx.queries != nullptr && ctx.queries->ran) {
    add("queries", json_section([&](JsonFields& f) {
      f.u64("k", ctx.queries->k);
      f.num("cold_ms", ctx.queries->cold_ms);
      f.num("warm_ms", ctx.queries->warm_ms);
      f.num("batch_ms", ctx.queries->batch_ms);
    }));
  }
  if (ctx.verify != nullptr) add("verification", verification_json(*ctx.verify));
  if (ctx.reps != nullptr && !ctx.reps->empty())
    add("storage", storage_json(ctx.reps->back().storage));

  {
    // Legacy performance fields require profiling and are null otherwise.
    // Codec/trial work and encode-round bounds are collected in every build.
    const compqsim::RunStats* st = ctx.last_stats;
    add("stats", json_section([&](JsonFields& f) {
      if (st != nullptr) {
        const bool collected = st->performance_collected;
        f.boolean("performance_collected", collected);
        f.u64("encode_rounds", st->encode_round_error_bounds.size());
        std::string rounds = "[";
        for (std::size_t i = 0; i < st->encode_round_error_bounds.size(); ++i) {
          if (i > 0) rounds += ",";
          rounds += fmt_g(st->encode_round_error_bounds[i]);
        }
        rounds += "]";
        f.raw("encode_round_error_bounds", rounds);
        f.u64("native_compress_calls", st->native_compress_calls);
        dither_choice_fields(f, st->dither);
        f.u64("native_planes", st->native_planes);
        f.u64("attempted_groups", st->attempted_groups);
        f.u64("abs_rejections", st->abs_rejections);
        f.num("codec_compress_ms", st->codec_compress_ms);
        f.num("codec_validation_ms", st->codec_validation_ms);
        f.num("codec_decode_ms", st->codec_decode_ms);
        f.num("codec_split_join_ms", st->codec_split_join_ms);
        f.raw("compression_trials", compression_trials_json(*st));
        stage_storage_fields(f, *st);
        if (collected) {
          f.u64("stages", st->stages);
          f.u64("groups", st->groups);
          f.u64("blocks_materialized", st->blocks_materialized);
          f.u64("blocks_encoded", st->blocks_encoded);
          f.u64("encode_calls_raw", st->encode_calls_raw);
          f.u64("encode_calls_hipsz", st->encode_calls_hipsz);
          f.u64("raw_fallbacks", st->raw_fallbacks);
          f.u64("bytes_h2d", st->bytes_h2d);
          f.u64("bytes_d2h", st->bytes_d2h);
          f.u64("host_peak_transient_bytes", st->host_peak_transient_bytes);
          f.u64("persistent_payload_bytes", st->persistent_payload_bytes);
          f.u64("persistent_reserved_bytes", st->persistent_reserved_bytes);
          f.u64("pool_idle_retained_bytes", st->pool_idle_retained_bytes);
          f.u64("device_resident_bytes", st->device_resident_bytes);
          f.u64("device_spill_count", st->device_spill_count);
          f.u64("oom_events", st->oom_events);
          f.u64("oom_recovered", st->oom_recovered);
          f.u64("oom_spilled", st->oom_spilled);
          f.u64("device_reuse_hits", st->device_reuse_hits);
          f.u64("device_pool_peak_bytes", st->device_pool_peak_bytes);
          f.u64("async_overlap_polls", st->async_overlap_polls);
          f.str("reduction",
                "sum(payload/reserved/idle/device/spill/oom/reuse/polls)"
                "+max(times/transient/pool_peak)");
        } else {
          f.null("stages");
          f.null("groups");
          f.null("blocks_materialized");
          f.null("blocks_encoded");
          f.null("encode_calls_raw");
          f.null("encode_calls_hipsz");
          f.null("raw_fallbacks");
          f.null("bytes_h2d");
          f.null("bytes_d2h");
          f.null("host_peak_transient_bytes");
          f.null("persistent_payload_bytes");
          f.null("persistent_reserved_bytes");
          f.null("pool_idle_retained_bytes");
          f.null("device_resident_bytes");
          f.null("device_spill_count");
          f.null("oom_events");
          f.null("oom_recovered");
          f.null("oom_spilled");
          f.null("device_reuse_hits");
          f.null("device_pool_peak_bytes");
          f.null("async_overlap_polls");
          f.str("reduction", "unavailable: build without COMPQSIM_ENABLE_PROFILING");
        }
      } else {
        f.null("performance_collected");
      }
    }));
  }
  {
    // 派生指标:仅当分子分母均为有效采集时给出,否则 null(缺失不填 0)。
    add("metrics", json_section([&](JsonFields& f) {
      if (ctx.circuit != nullptr) {
        const std::uint64_t raw_bytes = (std::uint64_t{1} << ctx.circuit->num_qubits) * 8;
        f.u64("raw_state_bytes", raw_bytes);
        const compqsim::StorageSummary* storage =
            ctx.reps && !ctx.reps->empty() ? &ctx.reps->back().storage : nullptr;
        if (storage && storage->serialized_state_bytes > 0) {
          f.u64("serialized_state_bytes", storage->serialized_state_bytes);
          f.num("serialized_ratio", static_cast<double>(storage->raw_state_bytes) /
                                     static_cast<double>(storage->serialized_state_bytes));
        } else {
          f.null("serialized_state_bytes");
          f.null("serialized_ratio");
        }
        if (storage && storage->payload_bytes > 0)
          f.num("payload_ratio", static_cast<double>(raw_bytes) / storage->payload_bytes);
        else f.null("payload_ratio");
        const bool ok = ctx.last_stats != nullptr && ctx.last_stats->performance_collected;
        if (ok) {
          const double amps_per_block = static_cast<double>(std::uint64_t{1} << ctx.effective_b);
          const double total_amps =
              static_cast<double>(std::uint64_t{1} << ctx.circuit->num_qubits);
          f.num("materialization_amplification",
                static_cast<double>(ctx.last_stats->blocks_materialized) * amps_per_block /
                    total_amps);
          f.num("raw_fallback_ratio",
                ctx.last_stats->blocks_encoded == 0
                    ? 0.0
                    : static_cast<double>(ctx.last_stats->raw_fallbacks) /
                          static_cast<double>(ctx.last_stats->blocks_encoded));
        } else {
          f.null("materialization_amplification");
          f.null("raw_fallback_ratio");
        }
      } else {
        f.null("raw_state_bytes");
      }
    }));
  }
  std::string json = "{";
  for (std::size_t i = 0; i < sections.size(); ++i) {
    if (i > 0) {
      json += ",";
    }
    json += json_quoted(sections[i].first) + ":" + sections[i].second;
  }
  json += "}";
  return json;
}

void append_record(const Args& args, const std::string& json) {
  std::FILE* out = std::fopen(args.out.c_str(), "a");
  if (out == nullptr) {
    std::fprintf(stderr, "circuit_bench: cannot open --out %s (record to stdout only)\n",
                 args.out.c_str());
    return;
  }
  std::fputs(json.c_str(), out);
  std::fputc('\n', out);
  std::fclose(out);
}

bool read_file_bytes(const std::string& path, std::vector<std::byte>& bytes,
                     std::string& error) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    error = "cannot open file";
    return false;
  }
  char buf[65536];
  std::size_t got = 0;
  while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    const auto* raw = reinterpret_cast<const std::byte*>(buf);
    bytes.insert(bytes.end(), raw, raw + got);
  }
  const bool io_error = std::ferror(f) != 0;
  std::fclose(f);
  if (io_error) {
    error = "read error";
    return false;
  }
  if (bytes.empty()) {
    error = "empty file";
    return false;
  }
  return true;
}

}  // namespace
}  // namespace compqsim_bench

int main(int argc, char** argv) {
  using namespace compqsim_bench;
  Args args;
  std::string parse_error;
  if (!parse_args(argc, argv, args, parse_error)) {
    std::fprintf(stderr, "circuit_bench: %s\n\n", parse_error.c_str());
    print_usage();
    return 2;
  }
  force_backend_link();

  // ---- 会话初始化(单独计时,不计入 simulate)----
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const auto t_session0 = std::chrono::steady_clock::now();
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  const double session_init_ms = steady_ms_since(t_session0);
  const compqsim::ExecutionSessionInfo session = compqsim::execution_session_info();
  const int rank = session.rank;

  std::vector<std::pair<std::string, std::string>> meta;
  std::string qasm_sha;
  std::uint64_t qasm_bytes = 0;
  std::vector<std::byte> qasm_vec;
  std::vector<std::byte> ref_state_text;
  const bool uses_reference = args.verify == "ref" || args.verify == "ref-h";
  const bool stream_reference = uses_reference && args.state_format == "binary-fp64" &&
                                session.size == 1;

  // 统一失败出口:输入/解析/配置类错误各 rank 一致到达;rank 0 落盘记录。
  // 不能用于执行中途(此时可能已破坏集合对齐)—— 那类失败走 MPI_Abort。
  auto fail_uniform = [&](const std::string& status, const std::string& detail) -> int {
    if (rank == 0) {
      RecordCtx ctx{args, session, meta,       qasm_sha, qasm_bytes, nullptr, nullptr,
                    session_init_ms, 0.0,       0.0,      nullptr,   nullptr,  nullptr,
                    0,               0};
      const std::string json = build_record(ctx, status, detail);
      std::puts(json.c_str());
      std::fflush(stdout);
      if (!args.out.empty()) {
        append_record(args, json);
      }
    }
    compqsim::finalize_execution_session();
    return 2;
  };

  // ---- 输入获取:rank 0 读盘,先广播成败握手(失败全体一致退出,
  // 不让其余 rank 悬挂在后续广播)。----
  {
    std::string input_error;
    if (rank == 0) {
      std::string err;
      if (!read_file_bytes(args.qasm, qasm_vec, err)) {
        input_error = args.qasm + ": " + err;
      } else {
        qasm_sha = Sha256::hex_of(qasm_vec);
        qasm_bytes = qasm_vec.size();
        std::vector<std::byte> meta_bytes;
        if (!args.meta.empty()) {
          if (!read_file_bytes(args.meta, meta_bytes, err)) {
            input_error = args.meta + ": " + err;
          } else {
            meta = parse_meta_text(std::string_view(
                reinterpret_cast<const char*>(meta_bytes.data()), meta_bytes.size()));
            // 冻结身份核对:meta 声明的 sha 与实际不一致 = 配置错误。
            if (const std::string* expect = meta_get(meta, "qasm_sha256");
                expect != nullptr && *expect != qasm_sha) {
              input_error =
                  "meta qasm_sha256 mismatch: meta=" + *expect + " actual=" + qasm_sha;
            }
          }
        }
        if (input_error.empty() && uses_reference) {
          if (args.state_file.empty()) {
            input_error = "--verify ref/ref-h requires --state-file";
          } else if (!stream_reference) {
            std::error_code file_error;
            const auto extent = std::filesystem::file_size(args.state_file, file_error);
            if (file_error) {
              input_error = args.state_file + ": cannot determine reference size";
            } else if (extent >
                       (std::uint64_t{args.state_format == "binary-fp64" ? 4u : 3u} << 30)) {
              input_error = "in-memory reference exceeds binary 4 GiB or text 3 GiB limit";
            } else if (session.size > 1 && extent >
                       std::uint64_t(std::numeric_limits<int>::max())) {
              input_error = "reference larger than MPI count limit requires one rank";
            } else if (!read_file_bytes(args.state_file, ref_state_text, err)) {
              input_error = args.state_file + ": " + err;
            }
          }
        }
      }
    }
    std::vector<std::byte> handshake(1);
    handshake[0] = static_cast<std::byte>(input_error.empty() ? 0 : 1);
    compqsim::communication::broadcast_bytes(handshake, 0);
    if (handshake[0] != static_cast<std::byte>(0)) {
      std::vector<std::byte> err_bytes;
      if (rank == 0) {
        err_bytes.resize(input_error.size());
        if (!input_error.empty()) {
          std::memcpy(err_bytes.data(), input_error.data(), input_error.size());
        }
      }
      compqsim::communication::broadcast_bytes(err_bytes, 0);
      const std::string msg(reinterpret_cast<const char*>(err_bytes.data()),
                            err_bytes.size());
      return fail_uniform("config_error", "input: " + msg);
    }
    const auto t_b0 = std::chrono::steady_clock::now();
    compqsim::communication::broadcast_bytes(qasm_vec, 0);
    // The frozen broadcast API has an int count. A singleton already owns
    // every reference byte; do not truncate a 4 GiB buffer through that API.
    if (uses_reference && session.size > 1) {
      compqsim::communication::broadcast_bytes(ref_state_text, 0);
    }
    const double broadcast_ms = steady_ms_since(t_b0);
    if (rank == 0) {
      std::fprintf(stderr,
                   "[circuit_bench] qasm=%s sha256=%s bytes=%llu broadcast=%.1fms\n",
                   args.qasm.c_str(), qasm_sha.c_str(),
                   static_cast<unsigned long long>(qasm_bytes), broadcast_ms);
    }

    // ---- 解析与静态校验(各 rank 对同一字节流独立进行,确定性一致)----
    compqsim::Circuit circuit;
    const auto t_p0 = std::chrono::steady_clock::now();
    try {
      circuit = compqsim::parse_qasm2(
          std::string_view(reinterpret_cast<const char*>(qasm_vec.data()), qasm_vec.size()),
          args.qasm);
      compqsim::validate_circuit(circuit);
    } catch (const compqsim::QasmError& e) {
      return fail_uniform(e.kind() == compqsim::QasmErrorKind::Unsupported ? "unsupported"
                                                                           : "config_error",
                          std::string("qasm: ") + e.what());
    } catch (const std::invalid_argument& e) {
      return fail_uniform("config_error", std::string("circuit: ") + e.what());
    }
    const double parse_ms = steady_ms_since(t_p0);
    const std::size_t n = circuit.num_qubits;

    // ---- 模式 → Options(约束违反 = 配置错误,不静默纠正)----
    compqsim::Options options;
    if (args.mode == "dense-raw") {
      if (args.block_qubits != 0 || args.group_qubits != 0) {
        return fail_uniform("config_error",
                            "dense-raw fixes b=g=n; do not pass --block/--group-qubits");
      }
      options.block_qubits = options.group_qubits = n;
    } else {
      // Preserve production defaults. Resolve only for reporting; simulate()
      // receives the same zero/default Options as a normal application.
      options.block_qubits = args.block_qubits;
      options.group_qubits = args.group_qubits;
    }
    options.codec = args.codec;
    options.hipsz_layout = args.hipsz_layout;
    options.error_control = args.error_control;
    options.abs_error_bound = args.epsilon;
    options.rms_tolerance = args.rms_tolerance;
    options.fidelity_target = args.fidelity_target;
    options.fidelity_search = args.fidelity_search;
    options.fidelity_proposal = args.fidelity_proposal;
    options.fidelity_layout = args.fidelity_layout;
    options.fidelity_predictor = args.fidelity_predictor;
    options.fidelity_abs_error_bound = args.fidelity_abs_error_bound;
    options.pfpl_dither = args.pfpl_dither;
    options.pfpl_dither_preserve_zero = args.pfpl_dither_preserve_zero;
    options.pfpl_dither_zero_threshold = args.pfpl_dither_zero_threshold;
    options.pfpl_dither_seed = args.pfpl_dither_seed;
    options.device_id = args.device_id;
    options.device_memory_budget_mb = args.device_budget_mb;
    options.host_memory_budget_mb = args.host_budget_mb;
    options.window_host_budget_mb = args.window_budget_mb;
    options.aggregate_blocks = args.aggregate_blocks;
    options.aggregate_bytes = args.aggregate_bytes;
    compqsim::PlanConfig resolved;
    try {
      resolved = compqsim::resolve_plan_config(options, n);
    } catch (const std::invalid_argument& e) {
      return fail_uniform("config_error", std::string("options: ") + e.what());
    }
    const std::size_t effective_b = resolved.block_qubits;
    const std::size_t effective_g = resolved.group_qubits;
    if (uses_reference && (n > 32 ||
        (n > 24 && (args.state_format != "binary-fp64" || session.size != 1)))) {
      return fail_uniform("config_error",
                          "full reference requires <=32q; above 24q use streamed binary-fp64 and one rank");
    }

    std::vector<std::complex<double>> reference;
    std::string reference_sha;
    const auto ref_parse_start = std::chrono::steady_clock::now();
    if (uses_reference) {
      try {
        if (stream_reference) {
          reference_sha = inspect_binary_reference(args.state_file, n);
        } else {
          reference = parse_reference(ref_state_text, n, args.state_format);
          reference_sha = Sha256::hex_of(ref_state_text);
        }
      } catch (const std::invalid_argument& e) {
        return fail_uniform("config_error", std::string("reference: ") + e.what());
      }
    }
    const double reference_parse_ms = uses_reference ? steady_ms_since(ref_parse_start) : 0.0;
    std::vector<std::byte>().swap(ref_state_text);
    auto verify_one = [&](compqsim::SimulationResult& result) {
      VerifyResult verification;
      if (uses_reference) {
        verification = stream_reference
            ? verify_ref_binary(result, n, args.state_file, args.fidelity_min, args.norm_tol,
                                args.verify == "ref-h", args.h_min)
            : verify_ref(result, n, reference, args.fidelity_min, args.norm_tol,
                         args.verify == "ref-h", args.h_min);
      } else if (args.verify == "light") {
        verification = verify_light(result, n, args.norm_tol);
      } else if (args.verify == "analytic:ghz" || args.verify == "analytic:w") {
        verification = verify_analytic(result, n, args.verify == "analytic:ghz",
                                       args.fidelity_min, args.norm_tol);
      } else {
        verification.mode = "none";
        verification.passed = true;
      }
      if (args.verify != "none" && args.verify != "ref-h" &&
          args.error_control == compqsim::ErrorControl::kFidelity)
        enforce_h_target(verification, args.fidelity_target);
      return verification;
    };

    if (rank == 0) {
      std::fprintf(stderr,
                   "[circuit_bench] mode=%s n=%zu ops=%zu b=%zu g=%zu codec=%s "
                   "control=%s eps=%s warmup=%u repeats=%u verify=%s\n",
                   args.mode.c_str(), n, circuit.ops.size(), effective_b, effective_g,
                   options.codec.c_str(), control_name(options.error_control), fmt_g(args.epsilon).c_str(), args.warmup,
                   args.repeats, args.verify.c_str());
    }

    // ---- 计时循环:新鲜初态;barrier 对齐;每轮墙钟取全局 max。----
    std::vector<RepRecord> reps;
    std::vector<RunDiag> run_diags;
    compqsim::RunStats last_stats;
    bool have_stats = false;
    std::unique_ptr<compqsim::SimulationResult> last_result;
    VerifyResult verify_result;
    QueryTimings query_timings;
    bool accuracy_ok = true;
    std::string accuracy_failures;
    const unsigned total_runs = args.warmup + args.repeats;
    for (unsigned r = 0; r < total_runs; ++r) {
      compqsim::communication::session_barrier();  // 全体对齐后起表
      const compqsim::memory::DeviceMeters m0 =
          compqsim::memory::MemoryManager::instance().device_meters(-1);
      const auto t0 = std::chrono::steady_clock::now();
      compqsim::SimulationResult result = compqsim::simulate(circuit, options);
      const double local_wall = steady_ms_since(t0);
      const double wall = compqsim::communication::allreduce_max_f64(local_wall);
      const compqsim::memory::DeviceMeters m1 =
          compqsim::memory::MemoryManager::instance().device_meters(-1);
      const bool collected = result.stats().performance_collected;
      const bool is_last = (r + 1 == total_runs);
      // Snapshot native work before queries. Everything below is outside the
      // simulate() timer and cannot affect its compression decisions.
      const compqsim::RunStats native_stats = result.stats();
      const compqsim::StorageSummary storage = result.storage_summary();
      if (is_last && args.queries > 0)
        query_timings = time_queries(result, n, effective_b, args.queries);
      const VerifyResult verification = verify_one(result);
      if (r >= args.warmup) {
        RepRecord rec;
        rec.wall_ms = wall;
        rec.has_stats = collected;
        rec.storage = storage;
        rec.codec_stats = native_stats;
        rec.verification = verification;
        if (verification.evaluated && !verification.passed) {
          accuracy_ok = false;
          if (!accuracy_failures.empty()) accuracy_failures += "; ";
          accuracy_failures += "rep " + std::to_string(r - args.warmup) + ": " + verification.fail_reason;
        }
        if (collected) {
          rec.host_submit_ms = result.stats().host_submit_ms;
          rec.device_ms = result.stats().device_ms;
          rec.init_ms = result.stats().init_wall_ms;
          rec.execute_ms = result.stats().execute_wall_ms;
        }
        reps.push_back(rec);
      }
      {
        RunDiag diag;
        diag.warmup = r < args.warmup;
        diag.wall_ms = local_wall;
        diag.oom_events = m1.oom_events - m0.oom_events;
        diag.oom_recovered = m1.oom_recovered - m0.oom_recovered;
        diag.oom_spilled = m1.oom_spilled - m0.oom_spilled;
        diag.device_spills = m1.device_spills - m0.device_spills;
        diag.device_spilled_bytes = m1.device_spilled_bytes - m0.device_spilled_bytes;
        diag.device_pool_allocs = m1.device_pool_allocs - m0.device_pool_allocs;
        diag.device_reuse_hits = m1.device_reuse_hits - m0.device_reuse_hits;
        diag.device_retained_now_bytes = m1.device_retained_now_bytes;
        diag.device_retained_watermark_bytes = m1.device_retained_peak_bytes;
        run_diags.push_back(diag);
      }
      if (is_last) {
        last_stats = native_stats;
        verify_result = verification;
        have_stats = true;
        last_result = std::make_unique<compqsim::SimulationResult>(std::move(result));
      }
      // 非最后一轮:此处析构 result(在下一轮计时区间之外)。
      if (rank == 0) {
        std::fprintf(stderr, "[circuit_bench] run %u/%u%s wall=%.1fms%s\n", r + 1, total_runs,
                     r < args.warmup ? " (warmup)" : "", wall, collected ? "" : " [stats off]");
        if (verification.evaluated) {
          const double g = verification.overlap_abs;
          std::fprintf(stderr, "[circuit_bench] verification=%s H=%s%s\n",
                       verification.passed ? "PASS" : "FAIL",
                       g >= 0.0 ? fmt_g(1.0 - std::abs(g * g - 1.0)).c_str() : "unavailable",
                       verification.fail_reason.empty() ? "" : (" " + verification.fail_reason).c_str());
        }
      }
    }

    // ---- 每 rank 本地诊断(独立文件;<out>.rank<r>,全体 rank 各写一行;
    // 与 rank0 主记录的全局归约值分工,见 RunDiag 注释)。----
    if (!args.out.empty()) {
      std::string diag = "{";
      diag += "\"label\":" + json_quoted(args.label);
      diag += ",\"mode\":" + json_quoted(args.mode);
      diag += ",\"rank\":" + std::to_string(session.rank);
      diag += ",\"local_rank\":" + std::to_string(session.local_rank);
      diag += ",\"runs\":[";
      for (std::size_t i = 0; i < run_diags.size(); ++i) {
        const RunDiag& d = run_diags[i];
        diag += std::string(i > 0 ? "," : "") + "{\"i\":" + std::to_string(i) +
                ",\"warmup\":" + (d.warmup ? "true" : "false") +
                ",\"local_wall_ms\":" + fmt_g(d.wall_ms) +
                ",\"oom_events\":" + std::to_string(d.oom_events) +
                ",\"oom_recovered\":" + std::to_string(d.oom_recovered) +
                ",\"oom_spilled\":" + std::to_string(d.oom_spilled) +
                ",\"device_spills\":" + std::to_string(d.device_spills) +
                ",\"device_spilled_bytes\":" + std::to_string(d.device_spilled_bytes) +
                ",\"device_pool_allocs\":" + std::to_string(d.device_pool_allocs) +
                ",\"device_reuse_hits\":" + std::to_string(d.device_reuse_hits) +
                ",\"device_retained_now_bytes\":" +
                std::to_string(d.device_retained_now_bytes) +
                ",\"device_retained_watermark_bytes\":" +
                std::to_string(d.device_retained_watermark_bytes) + "}";
      }
      diag += "]}";
      const std::string path = args.out + ".rank" + std::to_string(session.rank);
      if (std::FILE* f = std::fopen(path.c_str(), "a")) {
        std::fputs(diag.c_str(), f);
        std::fputc('\n', f);
        std::fclose(f);
      } else {
        std::fprintf(stderr,
                     "[circuit_bench] rank %d: cannot open rank diag %s (skipped)\n",
                     session.rank, path.c_str());
      }
    }

    // Every timed repetition participates in the final status, not only the last.
    if (!accuracy_ok) {
      verify_result.passed = false;
      verify_result.fail_reason = accuracy_failures;
    }
    const std::string status = accuracy_ok ? "success" : "accuracy_failed";
    if (rank == 0) {
      RecordCtx ctx{args,
                    session,
                    meta,
                    qasm_sha,
                    qasm_bytes,
                    &circuit,
                    &reps,
                    session_init_ms,
                    parse_ms,
                    broadcast_ms,
                    args.queries > 0 ? &query_timings : nullptr,
                    args.verify == "none" ? nullptr : &verify_result,
                    have_stats ? &last_stats : nullptr,
                    effective_b,
                    effective_g,
                    reference_sha,
                    reference_parse_ms};
      const std::string json = build_record(ctx, status, verify_result.fail_reason);
      std::puts(json.c_str());
      std::fflush(stdout);
      if (!args.out.empty()) {
        append_record(args, json);
      }
      const double median = [&] {
        std::vector<double> walls;
        for (const RepRecord& r : reps) {
          walls.push_back(r.wall_ms);
        }
        std::sort(walls.begin(), walls.end());
        return walls.empty() ? 0.0 : (walls.size() % 2 == 1
                                          ? walls[walls.size() / 2]
                                          : 0.5 * (walls[walls.size() / 2 - 1] +
                                                   walls[walls.size() / 2]));
      }();
      std::fprintf(stderr,
                   "[circuit_bench] DONE status=%s median=%.1fms reps=%zu verify=%s "
                   "norm=%s fidelity=%s\n",
                   status.c_str(), median, reps.size(), args.verify.c_str(),
                   verify_result.norm >= 0.0 ? fmt_g(verify_result.norm).c_str() : "-",
                   verify_result.fidelity >= 0.0 ? fmt_g(verify_result.fidelity).c_str() : "-");
    }

    // 结果与旧载荷在会话关闭前析构(free 在计时区间之外)。
    last_result.reset();
    compqsim::finalize_execution_session();
    return accuracy_ok ? 0 : 3;
  }
}
