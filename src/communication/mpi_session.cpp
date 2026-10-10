#include "communication/mpi_session.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

#include <mpi.h>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

struct SessionState {
  bool initialized = false;
  bool finalized = false;
  bool owned = false;
  int rank = 0;
  int size = 1;
  MPI_Comm local_comm = MPI_COMM_NULL;
  int local_rank = 0;
  int local_size = 1;
  std::uint64_t next_run_id = 1;
};

SessionState& state() {
  static SessionState st;
  return st;
}

void require_active(const char* where) {
  const SessionState& st = state();
  if (!st.initialized || st.finalized) {
    throw_invalid(std::string(where) +
                  ": execution session is not active (initialize_execution_session first)");
  }
}

}  // namespace

// ---- 公共 API(compqsim 顶层,见 include/compqsim/execution_session.hpp)----

ExecutionSessionInfo initialize_execution_session(int& argc, char**& argv) {
  SessionState& st = state();
  if (st.finalized) {
    throw_invalid(
        "initialize_execution_session: session was finalized; MPI cannot be "
        "re-initialized in this process");
  }
  if (st.initialized) {
    return execution_session_info();  // 幂等
  }

  int already = 0;
  MPI_Initialized(&already);
  int provided = MPI_THREAD_SINGLE;
  if (already) {
    // 借用:不调用 MPI_Finalize。调用者的线程级别(SINGLE 及以上)已包含
    // “单线程执行 MPI”的承诺 —— 本库为单线程 SPMD,无并发 MPI 调用,
    // 不对借用方提出额外线程级别要求。
    st.owned = false;
    MPI_Query_thread(&provided);
  } else {
    st.owned = true;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided) != MPI_SUCCESS) {
      throw std::runtime_error("compqsim: MPI_Init_thread failed");
    }
    if (provided < MPI_THREAD_SERIALIZED) {
      MPI_Finalize();
      st.owned = false;
      throw_invalid(
          "initialize_execution_session: MPI provides less than MPI_THREAD_SERIALIZED");
    }
  }

  MPI_Comm_rank(MPI_COMM_WORLD, &st.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &st.size);
  if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                          &st.local_comm) != MPI_SUCCESS) {
    throw std::runtime_error("compqsim: MPI_Comm_split_type(SHARED) failed");
  }
  MPI_Comm_rank(st.local_comm, &st.local_rank);
  MPI_Comm_size(st.local_comm, &st.local_size);
  st.initialized = true;
  return execution_session_info();
}

ExecutionSessionInfo execution_session_info() {
  const SessionState& st = state();
  if (st.finalized) {
    throw_invalid("execution_session_info: session was finalized");
  }
  if (!st.initialized) {
    throw_invalid("execution_session_info: execution session is not initialized");
  }
  ExecutionSessionInfo info;
  info.rank = st.rank;
  info.size = st.size;
  info.local_rank = st.local_rank;
  info.local_size = st.local_size;
  info.mode = st.owned ? ExecutionSessionMode::kOwned : ExecutionSessionMode::kBorrowed;
  return info;
}

bool execution_session_active() noexcept {
  const SessionState& st = state();
  return st.initialized && !st.finalized;
}

void finalize_execution_session() {
  SessionState& st = state();
  if (!st.initialized || st.finalized) {
    return;  // no-op(未初始化)
  }
  // 清理本库资源(借用与拥有同);仅拥有模式调用 MPI_Finalize。
  if (st.local_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&st.local_comm);
    st.local_comm = MPI_COMM_NULL;
  }
  st.initialized = false;
  st.finalized = true;
  if (st.owned) {
    MPI_Finalize();
  }
  st.owned = false;
}

namespace communication {

std::uint64_t allreduce_min_u64(std::uint64_t value) {
  require_active("allreduce_min_u64");
  std::uint64_t out = value;
  MPI_Allreduce(&value, &out, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
  return out;
}

std::uint64_t allreduce_max_u64(std::uint64_t value) {
  require_active("allreduce_max_u64");
  std::uint64_t out = value;
  MPI_Allreduce(&value, &out, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  return out;
}

std::uint64_t allreduce_sum_u64(std::uint64_t value) {
  require_active("allreduce_sum_u64");
  std::uint64_t out = value;
  MPI_Allreduce(&value, &out, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  return out;
}

bool allreduce_and(bool value) {
  require_active("allreduce_and");
  int in = value ? 1 : 0;
  int out = 0;
  MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  return out != 0;
}

double allreduce_sum_f64(double value) {
  require_active("allreduce_sum_f64");
  double out = value;
  MPI_Allreduce(&value, &out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return out;
}

double allreduce_max_f64(double value) {
  require_active("allreduce_max_f64");
  double out = value;
  MPI_Allreduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return out;
}

namespace {

// 打包归约共用:长度一致性由调用方(统计字段布局)保证,此处只守 MPI
// 计数表示范围(执行能力,ADR 0009)。
int span_count(std::size_t n, const char* where) {
  if (n > static_cast<std::size_t>(0x7FFFFFFF)) {
    throw std::runtime_error(std::string("compqsim: ") + where +
                             ": span exceeds MPI count limit");
  }
  return static_cast<int>(n);
}

}  // namespace

void allreduce_sum_u64_span(std::uint64_t* values, std::size_t n) {
  require_active("allreduce_sum_u64_span");
  if (n == 0) {
    return;
  }
  MPI_Allreduce(MPI_IN_PLACE, values, span_count(n, "allreduce_sum_u64_span"),
                MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
}

void allreduce_max_u64_span(std::uint64_t* values, std::size_t n) {
  require_active("allreduce_max_u64_span");
  if (n == 0) {
    return;
  }
  MPI_Allreduce(MPI_IN_PLACE, values, span_count(n, "allreduce_max_u64_span"),
                MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
}

void allreduce_max_f64_span(double* values, std::size_t n) {
  require_active("allreduce_max_f64_span");
  if (n == 0) {
    return;
  }
  MPI_Allreduce(MPI_IN_PLACE, values, span_count(n, "allreduce_max_f64_span"),
                MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
}

void broadcast_bytes(std::vector<std::byte>& buffer, int root) {
  require_active("broadcast_bytes");
  std::int64_t size = static_cast<std::int64_t>(buffer.size());
  MPI_Bcast(&size, 1, MPI_INT64_T, root, MPI_COMM_WORLD);
  buffer.resize(static_cast<std::size_t>(size));
  if (size > 0) {
    MPI_Bcast(buffer.data(), static_cast<int>(size), MPI_BYTE, root, MPI_COMM_WORLD);
  }
}

void broadcast_amplitudes(std::vector<Amplitude>& amps, int root) {
  require_active("broadcast_amplitudes");
  std::uint64_t n = amps.size();
  MPI_Bcast(&n, 1, MPI_UINT64_T, root, MPI_COMM_WORLD);
  amps.resize(static_cast<std::size_t>(n));
  const std::uint64_t bytes = n * 16;
  if (bytes == 0) {
    return;
  }
  if (bytes > 0x7FFFFFFFull) {
    throw std::runtime_error("compqsim: broadcast_amplitudes: block exceeds MPI count limit");
  }
  MPI_Bcast(amps.data(), static_cast<int>(bytes), MPI_BYTE, root, MPI_COMM_WORLD);
}

std::vector<std::byte> gather_bytes_root(const std::vector<std::byte>& sendbuf) {
  require_active("gather_bytes_root");
  const int root = 0;
  const std::int64_t my_bytes = static_cast<std::int64_t>(sendbuf.size());
  std::vector<std::int64_t> counts64(static_cast<std::size_t>(state().size));
  MPI_Allgather(&my_bytes, 1, MPI_INT64_T, counts64.data(), 1, MPI_INT64_T,
                MPI_COMM_WORLD);
  std::vector<int> counts(counts64.size());
  std::vector<int> displacements(counts64.size(), 0);
  std::int64_t total = 0;
  for (std::size_t i = 0; i < counts64.size(); ++i) {
    if (counts64[i] > 0x7FFFFFFF) {
      throw std::runtime_error(
          "compqsim: gather_bytes_root: per-rank bytes exceed MPI count limit");
    }
    counts[i] = static_cast<int>(counts64[i]);
    displacements[i] = static_cast<int>(total);
    total += counts64[i];
  }
  if (total > 0x7FFFFFFF) {
    throw std::runtime_error(
        "compqsim: gather_bytes_root: total bytes exceed MPI count limit");
  }
  std::vector<std::byte> gathered;
  if (state().rank == root && total > 0) {
    gathered.resize(static_cast<std::size_t>(total));
  }
  MPI_Gatherv(const_cast<std::byte*>(sendbuf.data()),
              static_cast<int>(sendbuf.size()), MPI_BYTE,
              gathered.empty() ? nullptr : gathered.data(), counts.data(),
              displacements.data(), MPI_BYTE, root, MPI_COMM_WORLD);
  return gathered;
}

void session_barrier() {
  require_active("session_barrier");
  MPI_Barrier(MPI_COMM_WORLD);
}

std::vector<std::uint64_t> local_allgather_u64(std::uint64_t value) {
  require_active("local_allgather_u64");
  const SessionState& st = state();
  const std::size_t n = static_cast<std::size_t>(st.local_size);
  std::vector<std::uint64_t> all(n, 0);
  MPI_Allgather(&value, 1, MPI_UINT64_T, all.data(), 1, MPI_UINT64_T, st.local_comm);
  return all;
}

void session_abort(int code) {
  std::fprintf(stderr, "[rank %d] compqsim: unrecoverable distributed error, MPI_Abort(%d)\n",
               state().rank, code);
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, code);
  std::abort();  // MPI_Abort 未生效时兜底
}

std::uint64_t allocate_run_id() {
  require_active("allocate_run_id");
  SessionState& st = state();
  const std::uint64_t id = st.next_run_id;
  ++st.next_run_id;  // SPMD 集体调用 → 各 rank 一致递增
  return id;
}

}  // namespace communication
}  // namespace compqsim
