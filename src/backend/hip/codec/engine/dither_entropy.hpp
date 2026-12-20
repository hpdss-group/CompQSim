// Dither 熵与确定性重放的共享原语(唯一定义):
// - 系统熵路径:kernel CSPRNG 全量读(getrandom 循环,短读续读);
// - 重放路径:splitmix64 计数器序列(Real 与 Quantized 共用同一
//   生成式,COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY=1 时逐键可复现)。
// 此前 encode.hip 与 native_real_wire.inc 各自维护一份 getrandom
// 循环(短读处理还不一致),现统一入口。
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sys/random.h>
#include <system_error>

namespace compqsim::backend::hip::native_codec::detail {

// The proof assumes independent uniform bytes at this entropy boundary.
// Linux supplies bytes from its initialized kernel CSPRNG.
inline void read_dither_entropy(void* output, std::size_t size) {
  auto* cursor = static_cast<unsigned char*>(output);
  while (size) {
    const auto result = ::getrandom(cursor, size, 0);
    if (result < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "dither getrandom");
    }
    if (result == 0) throw std::runtime_error("dither getrandom returned no bytes");
    const auto read = static_cast<std::size_t>(result);
    cursor += read;
    size -= read;
  }
}

// 拒绝采样单个 dither 键:掩到 field(p=2^31-1)后恰等 field 时重抽
// (与开销证明的均匀性边界一致;两条编解码路径同式)。
inline std::uint32_t draw_dither_key() {
  constexpr std::uint32_t p = 0x7fffffffu;
  std::uint32_t key = 0;
  do {
    read_dither_entropy(&key, sizeof(key));
    key &= p;
  } while (key == p);
  return key;
}

// 确定性重放键流(splitmix64;>0 起计,Real 路径原式逐字保持)。
inline std::uint32_t replay_dither_key(std::uint64_t& replay_position) {
  std::uint64_t word = (++replay_position) * 0x9e3779b97f4a7c15ULL;
  word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
  word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
  return unsigned((word ^ (word >> 31)) % 2147483647u);
}

}  // namespace compqsim::backend::hip::native_codec::detail
