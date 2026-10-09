// 会话生命周期不可逆契约(独立可执行,不进 Catch2):拥有模式 init →
// finalize → 再 initialize/使用必须抛错;重复 finalize 为 no-op。
#include <cstdio>
#include <stdexcept>

#include <compqsim/execution_session.hpp>

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (info.mode != compqsim::ExecutionSessionMode::kOwned) {
    std::fprintf(stderr, "[rank %d] expected owned mode\n", info.rank);
    return 1;
  }
  compqsim::finalize_execution_session();

  bool ok = true;
  try {
    compqsim::initialize_execution_session(argc_ref, argv_ref);
    ok = false;
    std::fprintf(stderr, "[rank %d] re-init after finalize did not throw\n", info.rank);
  } catch (const std::invalid_argument&) {
  }
  try {
    static_cast<void>(compqsim::execution_session_info());
    ok = false;
    std::fprintf(stderr, "[rank %d] info after finalize did not throw\n", info.rank);
  } catch (const std::invalid_argument&) {
  }
  if (compqsim::execution_session_active()) {
    ok = false;
    std::fprintf(stderr, "[rank %d] active() true after finalize\n", info.rank);
  }
  compqsim::finalize_execution_session();  // no-op,不得抛

  if (!ok) {
    return 1;
  }
  std::printf("[rank %d] finalize lifecycle OK\n", info.rank);
  return 0;
}
