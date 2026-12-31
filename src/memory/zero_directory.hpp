#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>

#include "core/types.hpp"

namespace compqsim::memory {

// A set bit is proof of a locally held canonical zero. An absent bit says
// nothing about the value or owner. Allocate pages only on first publication.
class ZeroPage {
 public:
  bool insert_word(unsigned index, std::uint64_t mask) noexcept {
    if (index >= bits_.size() || !mask || (bits_[index] & mask)) return false;
    bits_[index] |= mask;
    count_ += static_cast<unsigned>(__builtin_popcountll(mask));
    return true;
  }

  bool erase(unsigned offset) {
    check(offset);
    std::uint64_t& w = bits_[offset >> 6];
    const std::uint64_t m = std::uint64_t{1} << (offset & 63u);
    if (!(w & m)) return false;
    w &= ~m;
    --count_;
    return true;
  }

  bool empty() const noexcept { return count_ == 0; }

  bool contains(unsigned offset) const {
    check(offset);
    return (bits_[offset >> 6] >> (offset & 63u)) & std::uint64_t{1};
  }

  template <class Fn>
  void each(Fn&& fn) const {
    for (unsigned i = 0; i < bits_.size(); ++i) {
      std::uint64_t w = bits_[i];
      while (w != 0) {
        const unsigned b = static_cast<unsigned>(__builtin_ctzll(w));
        fn(i * 64u + b);
        w &= w - 1;
      }
    }
  }

 private:
  static void check(unsigned offset) {
    if (offset >= 1024u) throw std::out_of_range("ZeroPage offset out of range");
  }
  std::array<std::uint64_t, 16> bits_{};
  unsigned count_ = 0;
};

class ZeroDirectory {
 public:
  bool insert_word(std::uint64_t word, std::uint64_t mask) {
    if (!mask) return false;
    auto page = pages_.try_emplace(word >> 4).first;
    if (!page->second.insert_word(static_cast<unsigned>(word & 15), mask)) return false;
    size_ += static_cast<std::uint64_t>(__builtin_popcountll(mask));
    return true;
  }

  bool insert(BlockId id) {
    return insert_word(id >> 6, std::uint64_t{1} << (id & 63));
  }

  bool erase(BlockId id) noexcept {
    if (!size_) return false;
    auto page = pages_.find(id >> 10);
    if (page == pages_.end() || !page->second.erase(static_cast<unsigned>(id & 1023))) return false;
    --size_;
    if (page->second.empty()) pages_.erase(page);
    return true;
  }

  bool contains(BlockId id) const noexcept {
    if (!size_) return false;
    const auto page = pages_.find(id >> 10);
    return page != pages_.end() && page->second.contains(static_cast<unsigned>(id & 1023));
  }

  std::uint64_t size() const noexcept { return size_; }

  static constexpr std::uint64_t page_bytes() noexcept {
    return sizeof(std::map<BlockId, ZeroPage>::value_type) + 4 * sizeof(void*);
  }

  std::uint64_t bytes() const noexcept {
    return static_cast<std::uint64_t>(pages_.size()) * page_bytes();
  }

  template <class Fn>
  void each(Fn&& fn) const {
    for (const auto& entry : pages_)
      entry.second.each([&](unsigned offset) { fn((entry.first << 10) | offset); });
  }

 private:
  std::map<BlockId, ZeroPage> pages_;
  std::uint64_t size_ = 0;
};

}  // namespace compqsim::memory
