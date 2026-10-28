// M0 基线冻结工具(临时,exp/ 不入库):对给定电路+Options 跑 simulate 并对
// 最终态做确定性摘要,供改造后 R=1 等价性复核与 np 无关性对照。
//
// 输出单行清单记录(十六进制摘要、hexfloat 数值),外加 --blocks 时的逐块行。
// --twice 在同一进程内跑两次 simulate 并比对摘要,作为同进程确定性探针。
// --device N 显式钉卡(默认 -1 = auto:local rank,单进程即设备 0);越界由
// 运行时校验链报错(resolve_device_id → HipExecutionContext)。未知参数报错
// 退出 1 —— 防止 --device 被旧二进制静默忽略导致未钉卡。
// COMPQSIM_BASELINE_PHASE_TIMING=1: 每 run_once 向 stderr 打一行三段粗粒度
// 计时(simulate_ms/norm_ms/amp_digest_ms,读取与摘要合计为一段),stdout 不变。
//
// 用法: baseline_dump <qasm> <codec> <eb> <b> <g> [--blocks] [--twice] [--device N]
// 退出码: 0 = OK; 3 = 解析/校验拒绝(预期拒绝案例); 1 = 其他错误。
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/qasm.hpp>
#include <compqsim/result.hpp>
#include <compqsim/simulator.hpp>

namespace {

// ---- 紧凑 SHA-256(公有域实现,FIPS 180-4) ----
struct Sha256 {
  std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::uint64_t total = 0;
  std::uint8_t buf[64];
  std::size_t buf_len = 0;

  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void block(const std::uint8_t* p) {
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
      w[i] = (std::uint32_t(p[4 * i]) << 24) | (std::uint32_t(p[4 * i + 1]) << 16) |
             (std::uint32_t(p[4 * i + 2]) << 8) | std::uint32_t(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6],
                 hh = h[7];
    for (int i = 0; i < 64; ++i) {
      std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      std::uint32_t ch = (e & f) ^ (~e & g);
      std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const void* data, std::size_t len) {
    const std::uint8_t* p = static_cast<const std::uint8_t*>(data);
    total += len;
    while (len > 0) {
      std::size_t take = 64 - buf_len;
      if (take > len) take = len;
      std::memcpy(buf + buf_len, p, take);
      buf_len += take; p += take; len -= take;
      if (buf_len == 64) { block(buf); buf_len = 0; }
    }
  }

  void digest_hex(char out[65]) {
    std::uint8_t pad = 0x80;
    std::uint64_t bits = total * 8;
    update(&pad, 1);
    const std::uint8_t zero = 0;
    while (buf_len != 56) update(&zero, 1);
    std::uint8_t lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = std::uint8_t(bits >> (56 - 8 * i));
    update(lenb, 8);  // 此时 buf_len 归零,total 已被破坏(一次性使用)
    static const char* hexd = "0123456789abcdef";
    for (int i = 0; i < 8; ++i)
      for (int j = 28; j >= 0; j -= 4) out[i * 8 + (28 - j) / 4] = hexd[(h[i] >> j) & 0xF];
    out[64] = '\0';
  }
};

std::string to_hex(const std::uint8_t* p, std::size_t n) {
  static const char* hexd = "0123456789abcdef";
  std::string s;
  s.reserve(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    s.push_back(hexd[p[i] >> 4]);
    s.push_back(hexd[p[i] & 0xF]);
  }
  return s;
}

struct RunDigest {
  std::string state_digest;   // 全态摘要 = sha256(逐块摘要级联)
  std::vector<std::string> block_digests;
  double norm = 0.0;
  compqsim::RunStats stats;
};

RunDigest run_once(const compqsim::Circuit& circuit, const compqsim::Options& options,
                   std::size_t block_qubits, bool verbose, bool phase_timing,
                   const char* case_label, int run_index) {
  const auto t_sim0 = std::chrono::steady_clock::now();
  compqsim::SimulationResult result = compqsim::simulate(circuit, options);
  const auto t_sim1 = std::chrono::steady_clock::now();
  const std::size_t n = circuit.num_qubits;
  const std::size_t b = block_qubits;
  const std::uint64_t num_blocks = std::uint64_t{1} << (n - b);
  const std::uint64_t amps_per_block = std::uint64_t{1} << b;

  RunDigest rd;
  rd.norm = result.norm();
  rd.stats = result.stats();
  const auto t_norm1 = std::chrono::steady_clock::now();

  Sha256 global;
  for (std::uint64_t blk = 0; blk < num_blocks; ++blk) {
    Sha256 bs;
    for (std::uint64_t j = 0; j < amps_per_block; ++j) {
      const std::complex<double> a = result.amplitude((blk << b) + j);
      const double re = a.real(), im = a.imag();
      bs.update(&re, sizeof(double));
      bs.update(&im, sizeof(double));
    }
    char hex[65];
    bs.digest_hex(hex);
    rd.block_digests.emplace_back(hex);
    global.update(hex, 64);  // 输入是十六进制字符串,等价于对 32B 摘要的稳定映射
    if (verbose && num_blocks <= 4096) {
      std::fprintf(stdout, "  block id=%llu sha=%s\n",
                   static_cast<unsigned long long>(blk), hex);
    }
  }
  char gh[65];
  global.digest_hex(gh);
  rd.state_digest = gh;
  const auto t_all1 = std::chrono::steady_clock::now();
  if (phase_timing) {
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::fprintf(stderr,
                 "PHASE_TIMING case=%s run=%d simulate_ms=%.1f norm_ms=%.1f "
                 "amp_digest_ms=%.1f\n",
                 case_label, run_index, ms(t_sim0, t_sim1), ms(t_sim1, t_norm1),
                 ms(t_norm1, t_all1));
  }
  return rd;
}

std::string base_name(const std::string& path) {
  std::size_t slash = path.find_last_of('/');
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  return name;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <qasm> <codec> <eb> <b> <g> [--blocks] [--twice] [--device N]\n",
                 argv[0]);
    compqsim::finalize_execution_session();
    return 1;
  }
  const std::string qasm_path = argv[1];
  const std::string codec = argv[2];
  const double eb = std::strtod(argv[3], nullptr);
  const std::size_t b_arg = std::strtoull(argv[4], nullptr, 10);
  const std::size_t g_arg = std::strtoull(argv[5], nullptr, 10);
  bool verbose = false, twice = false;
  int device_id = -1;
  for (int i = 6; i < argc; ++i) {
    if (std::strcmp(argv[i], "--blocks") == 0) {
      verbose = true;
    } else if (std::strcmp(argv[i], "--twice") == 0) {
      twice = true;
    } else if (std::strcmp(argv[i], "--device") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s: --device requires a non-negative integer\n", argv[0]);
        compqsim::finalize_execution_session();
        return 1;
      }
      char* end = nullptr;
      const long long v = std::strtoll(argv[++i], &end, 10);
      if (end == argv[i] || *end != '\0' || v < 0 || v > 2147483647LL) {
        std::fprintf(stderr, "%s: --device requires a non-negative integer (got '%s')\n",
                     argv[0], argv[i]);
        compqsim::finalize_execution_session();
        return 1;
      }
      device_id = static_cast<int>(v);
    } else {
      std::fprintf(stderr, "%s: unknown argument '%s'\n", argv[0], argv[i]);
      compqsim::finalize_execution_session();
      return 1;
    }
  }

  compqsim::Circuit circuit;
  try {
    circuit = compqsim::load_qasm2(qasm_path);
    compqsim::validate_circuit(circuit);
  } catch (const compqsim::QasmError& e) {
    std::fprintf(stdout, "REJECT case=%s kind=qasm what=%s\n", base_name(qasm_path).c_str(),
                 e.what());
    return 3;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stdout, "REJECT case=%s kind=validate what=%s\n",
                 base_name(qasm_path).c_str(), e.what());
    return 3;
  }

  compqsim::Options options;
  options.device_id = device_id;  // -1 = auto(local rank;单进程=设备0),--device N 显式钉卡
  options.block_qubits = b_arg;
  options.group_qubits = g_arg;
  options.codec = codec;
  options.error_control = compqsim::ErrorControl::kAbsolute;
  options.abs_error_bound = eb;
  options.validate();

  const std::size_t n = circuit.num_qubits;
  const std::size_t b = b_arg == 0 ? std::min(n, std::size_t{16}) : b_arg;

  const char* phase_env = std::getenv("COMPQSIM_BASELINE_PHASE_TIMING");
  const bool phase_timing = phase_env != nullptr && std::strcmp(phase_env, "1") == 0;
  const std::string case_label = base_name(qasm_path);

  RunDigest rd = run_once(circuit, options, b, verbose, phase_timing, case_label.c_str(), 1);
  int det = -1;
  if (twice) {
    RunDigest rd2 = run_once(circuit, options, b, false, phase_timing, case_label.c_str(), 2);
    det = (rd.state_digest == rd2.state_digest && rd.norm == rd2.norm) ? 1 : 0;
  }

  std::fprintf(stdout,
               "OK case=%s n=%zu codec=%s eb=%.17g b=%zu g=%zu norm=%a digest=%s "
               "blocks=%zu enc_raw=%llu enc_hipsz=%llu fallbacks=%llu rounds=%zu det=%d\n",
               base_name(qasm_path).c_str(), n, codec.c_str(), eb, b, g_arg, rd.norm,
               rd.state_digest.c_str(), rd.block_digests.size(),
               static_cast<unsigned long long>(rd.stats.encode_calls_raw),
               static_cast<unsigned long long>(rd.stats.encode_calls_hipsz),
               static_cast<unsigned long long>(rd.stats.raw_fallbacks),
               rd.stats.encode_round_error_bounds.size(), det);
  compqsim::finalize_execution_session();
  return 0;
}
