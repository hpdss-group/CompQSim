#include "communication/exchange.hpp"

#include <utility>

namespace compqsim {
namespace communication {
namespace {
struct CompletedOp final : ExchangeOperation::Impl {
  bool consumed = false;

  std::vector<compression::CompressedBlock> complete() override {
    if (consumed)
      throw std::invalid_argument(
          "compqsim: exchange: complete() called twice on the same completed operation");
    consumed = true;
    finished = true;
    return {};
  }
  bool poll() override { return true; }
  bool complete_may_block() const override { return false; }
  void abandon() override { finished = true; }
};
}  // namespace

ExchangeOperation ExchangeOperation::make(std::unique_ptr<Impl> impl) {
  ExchangeOperation op;
  op.impl_ = std::move(impl);
  return op;
}

ExchangeOperation ExchangeOperation::completed() {
  auto impl = std::make_unique<CompletedOp>();
  impl->finished = true;  // no pending resources; destruction is a no-op
  return make(std::move(impl));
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
