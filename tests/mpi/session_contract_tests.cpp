// 执行会话契约测试(真实 MPI,np∈{1,2,3,5} 经 wrapper;main 拥有会话)。
// 覆盖:info 与 MPI 通信域一致、幂等初始化、active 状态、run_id 全体一致、
// 集合通信薄封装语义(min/sum/and/broadcast/gather)。finalize-后-重入的
// 契约在独立可执行 compqsim_mpi_finalize_tests(会话生命周期不可逆)。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_session.hpp"
#include "core/errors.hpp"

namespace comm = compqsim::communication;
using compqsim::ExecutionSessionInfo;
using compqsim::ExecutionSessionMode;

TEST_CASE("mpi count check bounds", "[mpi][session]") {
  // 纯函数边界:0 / INT_MAX 放行,INT_MAX+1 与乘法溢出量级拒绝;不需要真实大缓冲。
  CHECK(comm::detail::checked_mpi_count(0, "test") == 0);
  CHECK(comm::detail::checked_mpi_count(0x7FFFFFFFull, "test") == 0x7FFFFFFF);
  CHECK_THROWS_AS(comm::detail::checked_mpi_count(0x7FFFFFFFull + 1, "test"),
                  std::runtime_error);
  CHECK_THROWS_AS(comm::detail::checked_mpi_count(
                      std::numeric_limits<std::uint64_t>::max(), "test"),
                  std::runtime_error);
}

TEST_CASE("session info matches the world communicator", "[mpi][session]") {
  const ExecutionSessionInfo info = compqsim::execution_session_info();
  int rank = -1, size = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  CHECK(info.rank == rank);
  CHECK(info.size == size);
  CHECK(info.local_rank >= 0);
  CHECK(info.local_rank < info.local_size);
  CHECK(info.local_size >= 1);
  CHECK(info.local_size <= size);
  // 本测试 main 以 initialize_execution_session 启动 MPI → 拥有模式。
  CHECK(info.mode == ExecutionSessionMode::kOwned);
  CHECK(compqsim::execution_session_active());
}

TEST_CASE("node topology snapshot is consistent", "[mpi][session]") {
  const ExecutionSessionInfo info = compqsim::execution_session_info();
  CHECK(info.node_count >= 1);
  CHECK(info.node_id >= 0);
  CHECK(info.node_id < info.node_count);
  // 单节点部署(本 wrapper 腿的全部 rank 同一 SHARED 域):恒单节点。
  if (info.local_size == info.size) {
    CHECK(info.node_count == 1);
    CHECK(info.node_id == 0);
  }
  // 拓扑发现为集合一致:node_id 的全域最小值恒 0,最大值落在界内。
  CHECK(static_cast<int>(comm::allreduce_min_u64(
            static_cast<std::uint64_t>(info.node_id))) == 0);
  CHECK(static_cast<int>(comm::allreduce_max_u64(
            static_cast<std::uint64_t>(info.node_id))) < info.node_count);
}

TEST_CASE("initialize is idempotent while active", "[mpi][session]") {
  int argc = 1;
  char arg0[] = "test";
  char* argv0[] = {arg0, nullptr};
  char** argv = argv0;
  const ExecutionSessionInfo again = compqsim::initialize_execution_session(argc, argv);
  const ExecutionSessionInfo info = compqsim::execution_session_info();
  CHECK(again.rank == info.rank);
  CHECK(again.size == info.size);
  CHECK(again.mode == info.mode);
}

TEST_CASE("collective thin wrapper requires an active session (active here)",
          "[mpi][session]") {
  // 名实对齐:活跃会话下薄封装可用(不抛);"需活跃会话"的错误分支由
  // finalize 生命周期测试在会话外覆盖 —— 本用例只声称它验证的内容。
  CHECK(compqsim::execution_session_active());
  CHECK_NOTHROW(comm::allreduce_and(true));
}

TEST_CASE("run ids allocate consistently across ranks", "[mpi][session]") {
  const std::uint64_t id1 = comm::allocate_run_id();
  const std::uint64_t id2 = comm::allocate_run_id();
  CHECK(id2 == id1 + 1);
  // 各 rank 序列一致:全体的 min 恒等于本地值(每 rank 递增同序列)。
  CHECK(comm::allreduce_min_u64(id1) == id1);
  CHECK(comm::allreduce_min_u64(id2) == id2);
}

TEST_CASE("collective helpers behave", "[mpi][session]") {
  const int rank = compqsim::execution_session_info().rank;
  CHECK(comm::allreduce_min_u64(static_cast<std::uint64_t>(rank)) == 0);
  std::uint64_t sum_one = 1;
  comm::allreduce_sum_u64_span(&sum_one, 1);
  CHECK(sum_one == static_cast<std::uint64_t>(compqsim::execution_session_info().size));
  CHECK_FALSE(comm::allreduce_and(rank == 123456));  // 至少 rank0 为 false
  const double sum = comm::allreduce_sum_f64(1.5);
  CHECK(sum == 1.5 * static_cast<double>(compqsim::execution_session_info().size));

  // broadcast:root 填充,非 root 覆盖为相同内容。
  std::vector<std::byte> bytes;
  if (rank == 0) {
    bytes = {std::byte{1}, std::byte{2}, std::byte{3}};
  }
  comm::broadcast_bytes(bytes, 0);
  REQUIRE(bytes.size() == 3);
  CHECK(bytes[0] == std::byte{1});
  CHECK(bytes[2] == std::byte{3});

  // gather:root 收齐按 rank 升序;非 root 空。每 rank 发 2 字节 = rank 值。
  std::vector<std::byte> mine{std::byte{static_cast<std::uint8_t>(rank)},
                              std::byte{0xFF}};
  std::vector<std::byte> all = comm::gather_bytes_root(mine);
  if (rank == 0) {
    REQUIRE(all.size() == mine.size() * static_cast<std::size_t>(
                                        compqsim::execution_session_info().size));
    CHECK(all[0] == std::byte{0});
    CHECK(all[1] == std::byte{0xFF});
  } else {
    CHECK(all.empty());
  }
  comm::session_barrier();  // 挂尾屏障:证明全体到达一致点
}

TEST_CASE("Error vote rolls back all ranks and reports the first failing rank",
          "[mpi][session]") {
  const auto info = compqsim::execution_session_info();
  int rollbacks = 0;
  const auto rollback = [&] { ++rollbacks; };
  comm::vote_error_or_throw({}, rollback);
  CHECK(rollbacks == 0);

  // Leave rank zero healthy on multi-rank runs to exercise a nonzero root.
  const int first = info.size > 1 ? 1 : 0;
  std::string error;
  if (info.rank >= first) error = "rejected by rank " + std::to_string(info.rank);
  std::string message;
  try {
    comm::vote_error_or_throw(error, rollback);
  } catch (const compqsim::UniformConfigError& e) {
    message = e.what();
  }
  CHECK(rollbacks == 1);
  CHECK(message == "compqsim: rejected by rank " + std::to_string(first));
  comm::session_barrier();
}

TEST_CASE("sparse byte exchange routes per peer across rotating rounds",
          "[mpi][session]") {
  const int rank = compqsim::execution_session_info().rank;
  const int size = compqsim::execution_session_info().size;
  const auto byte_at = [](int value) {
    return std::byte{static_cast<std::uint8_t>(value)};
  };
  const auto check_received = [](const auto& got, const auto& expected) {
    REQUIRE(got.size() == expected.size());
    int previous = -1;
    for (const auto& item : got) {
      CHECK(item.first > previous);  // 返回按发送方 rank 严格升序
      previous = item.first;
    }
    std::size_t index = 0;
    for (const auto& [sender, bytes] : expected) {
      CHECK(got[index].first == sender);
      CHECK(got[index].second == bytes);
      ++index;
    }
  };

  // 第 1 轮:全体空发 → 全体空收(集体调用仍须全员配对返回)。
  {
    const auto got = comm::exchange_bytes_sparse({});
    CHECK(got.empty());
  }

  // 第 2 轮:ring + 自发双条目合并 + 静默 rank(size>=3 的末位不发)。
  {
    const bool silent = size >= 3 && rank == size - 1;
    std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
    if (!silent) {
      if (size > 1) {
        outgoing.emplace_back((rank + 1) % size,
                              std::vector<std::byte>{byte_at(rank)});
      } else {
        outgoing.emplace_back(0, std::vector<std::byte>{byte_at(0)});
      }
      outgoing.emplace_back(rank, std::vector<std::byte>{byte_at(0x50 + rank)});
      outgoing.emplace_back(rank, std::vector<std::byte>{byte_at(0x60 + rank)});
    }
    std::map<int, std::vector<std::byte>> expected;
    if (silent) {
      expected[size - 2] = {byte_at(size - 2)};
    } else if (size == 1) {
      expected[0] = {byte_at(0), byte_at(0x50), byte_at(0x60)};
    } else {
      expected[rank] = {byte_at(0x50 + rank), byte_at(0x60 + rank)};
      const int pred = (rank - 1 + size) % size;
      if (!(size >= 3 && pred == size - 1)) expected[pred] = {byte_at(pred)};
    }
    const auto got = comm::exchange_bytes_sparse(outgoing);
    check_received(got, expected);
  }

  // 第 3..6 轮:>=128 KiB 大载荷 ring(rendezvous 路径),累计 6 轮
  // 超过 4 相轮转 tag 区间,验证回绕后匹配仍正确且字节精确。
  constexpr std::size_t kLarge = 128 * 1024 + 123;
  for (int round = 0; round < 4; ++round) {
    const int dst = (rank + 1) % size;
    std::vector<std::byte> payload(kLarge);
    for (std::size_t i = 0; i < kLarge; ++i) {
      payload[i] = byte_at((rank * 131 + round * 17 + static_cast<int>(i)) % 251);
    }
    std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
    outgoing.emplace_back(dst, payload);
    const auto got = comm::exchange_bytes_sparse(outgoing);
    const int pred = (rank - 1 + size) % size;
    REQUIRE(got.size() == 1);
    CHECK(got[0].first == pred);
    REQUIRE(got[0].second.size() == kLarge);
    bool exact = true;
    for (std::size_t i = 0; i < kLarge; ++i) {
      const std::byte want =
          byte_at((pred * 131 + round * 17 + static_cast<int>(i)) % 251);
      if (got[0].second[i] != want) exact = false;
    }
    CHECK(exact);
  }

  comm::session_barrier();
}
