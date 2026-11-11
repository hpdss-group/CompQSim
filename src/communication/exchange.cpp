#include "communication/exchange.hpp"

#include <utility>

namespace compqsim {
namespace communication {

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
  if (!impl_) {
    throw std::invalid_argument(
        "compqsim: exchange: complete() on a moved-from or absent operation");
  }
  return impl_->complete();
}

bool ExchangeOperation::poll() { return active_impl()->poll(); }

bool ExchangeOperation::receives_ready() { return active_impl()->receives_ready(); }

std::vector<compression::CompressedBlock> ExchangeOperation::take_received() {
  return active_impl()->take_received();
}

ExchangeOperation::Impl* ExchangeOperation::active_impl() const {
  if (!impl_) {
    throw std::invalid_argument(
        "compqsim: exchange: poll() on a moved-from or absent operation");
  }
  return impl_.get();
}

}  // namespace communication
}  // namespace compqsim
