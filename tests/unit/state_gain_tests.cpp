#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <stdexcept>
#include <utility>

#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "state/compressed_state.hpp"

namespace {
compqsim::compression::CompressedBlock marked_block(std::byte marker) {
  compqsim::compression::BlockMeta meta;
  meta.amplitude_count = 2;
  meta.payload_len = 16;
  return compqsim::memory::make_block(0, meta, marker, 16);
}
}  // namespace

TEST_CASE("state reconstruction gain validates before changing retained state", "[state][state-gain]") {
  compqsim::CompressedState state(compqsim::StateLayout(2, 1));
  CHECK(state.reconstruction_gain() == 1.0f);
  CHECK(state.state_metadata_bytes() == 0);
  state.set_reconstruction_gain(1.25f);
  CHECK(state.state_metadata_bytes() == 4);
  for (const float invalid : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()}) {
    CHECK_THROWS_AS(state.set_reconstruction_gain(invalid), std::invalid_argument);
    CHECK(state.reconstruction_gain() == 1.25f);
  }
  state.set_reconstruction_gain(1.0f);
  CHECK(state.state_metadata_bytes() == 0);
}

TEST_CASE("state moves and swaps retain the gain with its payload", "[state][state-gain]") {
  using compqsim::CompressedState;
  const compqsim::StateLayout layout(2, 1);
  CompressedState a(layout), b(layout);
  a.publish(marked_block(std::byte{0x11}));
  b.publish(marked_block(std::byte{0x22}));
  a.set_reconstruction_gain(.5f);
  b.set_reconstruction_gain(1.25f);
  const auto a_set = a.storage_set(), b_set = b.storage_set();
  CompressedState moved(std::move(a));
  CHECK(moved.storage_set() == a_set);
  CHECK(moved.reconstruction_gain() == .5f);
  CHECK(a.storage_set() == 0);
  CHECK(a.reconstruction_gain() == 1.0f);
  std::swap(moved, b);
  CHECK(moved.storage_set() == b_set);
  CHECK(moved.reconstruction_gain() == 1.25f);
  CHECK(compqsim::memory::block_payload_read(moved.read_held(0))[0] == std::byte{0x22});
  CHECK(b.storage_set() == a_set);
  CHECK(b.reconstruction_gain() == .5f);
  CHECK(compqsim::memory::block_payload_read(b.read_held(0))[0] == std::byte{0x11});
  a = std::move(b);
  CHECK(a.storage_set() == a_set);
  CHECK(a.reconstruction_gain() == .5f);
  CHECK(b.storage_set() == 0);
  CHECK(b.reconstruction_gain() == 1.0f);
}

TEST_CASE("discarding a gained candidate preserves committed payload and gain", "[state][state-gain]") {
  const compqsim::StateLayout layout(2, 1);
  compqsim::CompressedState committed(layout);
  committed.publish(marked_block(std::byte{0x31}));
  committed.set_reconstruction_gain(1.25f);
  const auto original_set = committed.storage_set();
  std::uint64_t rejected_set = 0;
  {
    compqsim::CompressedState rejected(layout);
    rejected_set = rejected.storage_set();
    rejected.publish(marked_block(std::byte{0x42}));
    rejected.set_reconstruction_gain(.5f);
  }
  CHECK_FALSE(compqsim::memory::MemoryManager::instance().has_set(rejected_set));
  CHECK(committed.storage_set() == original_set);
  CHECK(committed.reconstruction_gain() == 1.25f);
  CHECK(compqsim::memory::block_payload_read(committed.read_held(0))[0] == std::byte{0x31});
}
