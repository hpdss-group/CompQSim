// SimulationResult stub(COMPQSIM_WITH_MPI=OFF 时编入 compqsim):唯一
// 实现位于 compqsim_dist(分布式,集体查询);无 MPI 构建没有结果路径,
// 查询调用即抛错 —— 与 simulate_stub/execution_session_stub 同语义,
// 编译期互斥。
#include "compqsim/result.hpp"

#include <stdexcept>

#include "runtime/result_factory.hpp"

namespace compqsim {

struct SimulationResult::Impl {};

SimulationResult::SimulationResult() = default;
SimulationResult::SimulationResult(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SimulationResult::~SimulationResult() = default;
SimulationResult::SimulationResult(SimulationResult&&) noexcept = default;
SimulationResult& SimulationResult::operator=(SimulationResult&&) noexcept = default;

SimulationResult make_simulation_result(CompressedState&&, double, const RunStats&,
                                        const Options&, std::uint64_t) {
  throw std::runtime_error(
      "compqsim: execution engine not built (requires COMPQSIM_BUILD_HIP=ON and "
      "COMPQSIM_WITH_MPI=ON)");
}

std::size_t SimulationResult::num_qubits() const {
  throw std::runtime_error("compqsim: execution engine not built");
}
std::complex<double> SimulationResult::amplitude(std::uint64_t) {
  throw std::runtime_error("compqsim: execution engine not built");
}
std::vector<std::complex<double>> SimulationResult::amplitudes(
    const std::vector<std::uint64_t>&) {
  throw std::runtime_error("compqsim: execution engine not built");
}
double SimulationResult::probability(std::uint64_t) {
  throw std::runtime_error("compqsim: execution engine not built");
}
double SimulationResult::norm() {
  throw std::runtime_error("compqsim: execution engine not built");
}
double SimulationResult::z_expectation(const std::vector<std::uint32_t>&) {
  throw std::runtime_error("compqsim: execution engine not built");
}
StorageSummary SimulationResult::storage_summary() const {
  throw std::runtime_error("compqsim: execution engine not built");
}

}  // namespace compqsim
