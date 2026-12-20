#include "communication/exchange.hpp"

#include <utility>

#include "communication/mpi_session.hpp"

namespace compqsim {
namespace communication {
namespace detail {
namespace {

// finalize 存储集合守卫钩子存储(实现置于常建 TU,使 CPU-only 构建的
// 适配器同样可登记;mpi_session 的 finalize 经此查询)。
bool (*g_memory_sets_empty_hook)() = nullptr;

}  // namespace

void install_memory_sets_empty_hook(bool (*hook)()) { g_memory_sets_empty_hook = hook; }

bool memory_sets_empty() {
  return g_memory_sets_empty_hook == nullptr || g_memory_sets_empty_hook();
}

}  // namespace detail

ExchangeOperation ExchangeOperation::make(std::unique_ptr<Impl> impl) {
  ExchangeOperation op;
  op.impl_ = std::move(impl);
  return op;
}

ExchangeOperation::~ExchangeOperation() {
  // pending 析构 = 异常展开路径:本地清理 + 毒化 + 诊断(状态机)。
  // 正常控制流必须 complete();moved-from / 已完成对象为 no-op。
  if (impl_ && !impl_->finished) {
    impl_->abandon();
  }
}

std::vector<compression::CompressedBlock> ExchangeOperation::complete() {
  return active_impl()->complete();
}

bool ExchangeOperation::poll() { return active_impl()->poll(); }

bool ExchangeOperation::complete_may_block() const {
  return active_impl()->complete_may_block();
}


ExchangeOperation::Impl* ExchangeOperation::active_impl() const {
  if (!impl_) {
    throw std::invalid_argument(
        "compqsim: exchange: operation is moved-from or absent");
  }
  return impl_.get();
}

}  // namespace communication
}  // namespace compqsim
