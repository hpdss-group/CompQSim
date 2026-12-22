// FaultTransport: 测试侧故障注入装饰器(包装真实 DeviceBulkTransport)。
// 生产接口不含任何 *_for_test 缝;延迟/异步错误/staging 分配失败全部在此注入。
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/device_bulk_transport.hpp"

namespace compqsim::test {

class FaultTransport final : public bulk::DeviceBulkTransport {
 public:
  explicit FaultTransport(bulk::DeviceBulkTransport* inner) : inner_(inner) {}

  // 注入配置(测试直接写字段):
  std::uint64_t submit_poll_delay = 0;  // 每波前 N 次 poll_submit 返回 false
  std::uint64_t async_error_after_submits =
      std::numeric_limits<std::uint64_t>::max();  // submissions_ > 该值时 poll 抛错
  std::uint64_t async_error_on_check =
      std::numeric_limits<std::uint64_t>::max();  // 第 N 次 check 起抛错
  bool fail_staging_alloc = false;                // prepare_staging 抛错

  int rank() const override { return inner_->rank(); }
  int size() const override { return inner_->size(); }
  int device_id() const override { return inner_->device_id(); }
  std::uint64_t arena_capacity() const override { return inner_->arena_capacity(); }
  std::uint64_t tile_bytes() const override { return inner_->tile_bytes(); }
  std::uint64_t comm_footprint_bytes() const override { return inner_->comm_footprint_bytes(); }
  void* send_arena() override { return inner_->send_arena(); }
  void* recv_arena() override { return inner_->recv_arena(); }

  std::uint64_t prepare_staging(std::uint64_t requested, std::uint64_t max_total) override {
    if (fail_staging_alloc && requested > 0) {
      throw std::runtime_error("compqsim: rccl staging: injected pinned allocation failure");
    }
    return inner_->prepare_staging(requested, max_total);
  }
  void release_staging() override { inner_->release_staging(); }
  std::uint64_t staging_in_use() const override { return inner_->staging_in_use(); }

  void copy_h2d(void* dst, const void* src, std::uint64_t bytes) override {
    inner_->copy_h2d(dst, src, bytes);
  }
  void copy_d2h(void* dst, const void* src, std::uint64_t bytes) override {
    inner_->copy_d2h(dst, src, bytes);
  }
  void copy_d2d(void* dst, const void* src, std::uint64_t bytes) override {
    inner_->copy_d2d(dst, src, bytes);
  }

  void submit_wave(const bulk::WaveIo* sends, std::size_t send_count,
                   const bulk::WaveIo* recvs, std::size_t recv_count) override {
    inner_->submit_wave(sends, send_count, recvs, recv_count);
    ++submits_;
    delay_left_ = submit_poll_delay;
    pending_ = delay_left_ > 0 || async_error_armed();
  }

  bool poll_submit() override {
    if (!pending_) return inner_->poll_submit();
    if (delay_left_ > 0) {
      --delay_left_;
      if (delay_left_ == 0 && !async_error_armed()) pending_ = false;
      return false;
    }
    pending_ = false;
    if (async_error_armed()) {
      throw std::runtime_error(
          "compqsim: rccl: injected asynchronous fault (test seam) at rank " +
          std::to_string(inner_->rank()));
    }
    return inner_->poll_submit();
  }

  bool submit_in_progress() const override { return pending_ || inner_->submit_in_progress(); }

  void check_async_error() override {
    if (checks_++ >= async_error_on_check) {
      throw std::runtime_error(
          "compqsim: rccl: injected asynchronous fault on check (test seam) at rank " +
          std::to_string(inner_->rank()));
    }
    inner_->check_async_error();
  }

  void acquire_exclusive() override { inner_->acquire_exclusive(); }
  void release_exclusive() override { inner_->release_exclusive(); }
  bool exclusive_held() const override { return inner_->exclusive_held(); }

  void record_event() override { inner_->record_event(); }
  bool event_ready() override { return inner_->event_ready(); }
  void stream_synchronize() override { inner_->stream_synchronize(); }

  void query_broadcast(int root, void* host_buf, std::uint64_t bytes) override {
    inner_->query_broadcast(root, host_buf, bytes);
  }
  void query_allreduce_max_u64(std::uint64_t* values, std::size_t count) override {
    inner_->query_allreduce_max_u64(values, count);
  }

  bulk::TransportCounters counters() const override { return inner_->counters(); }
  void abort_in_flight() noexcept override { inner_->abort_in_flight(); }

 private:
  bool async_error_armed() const {
    return async_error_after_submits != std::numeric_limits<std::uint64_t>::max() &&
           submits_ > async_error_after_submits;
  }

  bulk::DeviceBulkTransport* inner_;
  std::uint64_t submits_ = 0;
  std::uint64_t checks_ = 0;
  std::uint64_t delay_left_ = 0;
  bool pending_ = false;
};

}  // namespace compqsim::test
