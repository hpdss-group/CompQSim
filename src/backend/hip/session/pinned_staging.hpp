// Pinned staging owner: two H2D slots and two D2H tickets. Kept independent of
// the execution context so staging lifetime, slot reuse, and ticket draining
// are reviewable on their own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <hip/hip_runtime.h>

#include "backend/hip/hip_error.hpp"
#include "spin_backoff.hpp"

namespace compqsim {

class PinnedStaging {
 public:
  PinnedStaging(std::uint64_t bytes, hipStream_t stream) : stream_(stream) {
    try {
      for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
        slot->bytes = bytes;
        hip_check(hipHostMalloc(&slot->ptr, bytes, hipHostMallocDefault),
                  "hipHostMalloc(staging)");
        hip_check(hipEventCreateWithFlags(&slot->done, hipEventDisableTiming),
                  "hipEventCreate(staging)");
      }
    } catch (...) {
      release_slots();
      throw;
    }
  }
  ~PinnedStaging() { release_slots(); }
  PinnedStaging(const PinnedStaging&) = delete;
  PinnedStaging& operator=(const PinnedStaging&) = delete;

  std::uint64_t slot_bytes() const noexcept { return upload_[0].bytes; }

  // host → pinned → 异步 H2D(上传专用槽)。复用前等待该槽事件。
  void upload_async(const std::byte* host, std::uint64_t len, void* dev) {
    if (len <= upload_[0].bytes) {
      Slot& slot = upload_[up_cursor_++ & 1];
      hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging up)");
      std::memcpy(slot.ptr, host, len);
      hip_check(hipMemcpyAsync(dev, slot.ptr, len, hipMemcpyHostToDevice, stream_),
                "hipMemcpyAsync(H2D)");
      hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging H2D)");
      return;
    }
    const std::uint64_t slot_bytes = upload_[0].bytes;
    if (slot_bytes == 0) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    for (std::uint64_t off = 0; off < len;) {
      const std::uint64_t chunk = len - off < slot_bytes ? len - off : slot_bytes;
      Slot& slot = upload_[up_cursor_++ & 1];
      hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging up)");
      std::memcpy(slot.ptr, host + off, chunk);
      hip_check(hipMemcpyAsync(static_cast<std::byte*>(dev) + off, slot.ptr, chunk,
                               hipMemcpyHostToDevice, stream_),
                "hipMemcpyAsync(H2D)");
      hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging H2D)");
      off += chunk;
    }
  }

  // 同步等待封装(查询/初始化等安全点路径):提交后等到数据落 host。
  void download_wait(std::byte* host, std::uint64_t len, const void* dev) {
    DownloadPending pending = download_submit(host, len, dev);
    SpinBackoff backoff;
    while (poll_download(pending)) {
      backoff.pause();
    }
  }

  // 未完成的异步下载:槽位与票据身份。最终落点由 staging 自己的
  // down_host_/down_len_ 保存,调用方只需凭该身份轮询。
  struct DownloadPending {
    void* slot = nullptr;
    std::uint64_t ticket = 0;
  };

  // 提交设备→pinned 的 D2H(不等待);最终 pinned→host 拷贝由 poll 完成。
  // 两下载槽均在途时,同步排干最旧提交(有界:至多两个未消费下载)。
  DownloadPending download_submit(std::byte* host, std::uint64_t len, const void* dev) {
    if (len > down_[0].bytes) {
      const std::uint64_t slot_bytes = down_[0].bytes;
      if (slot_bytes == 0) {
        throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
      }
      int first = -1, second = -1;
      if (down_ticket_slot_[0] != 0 && down_ticket_slot_[1] != 0) {
        first = down_ticket_slot_[0] < down_ticket_slot_[1] ? 0 : 1;
        second = 1 - first;
      } else if (down_ticket_slot_[0] != 0) {
        first = 0;
      } else if (down_ticket_slot_[1] != 0) {
        first = 1;
      }
      if (first >= 0) force_drain(&down_[first]);
      if (second >= 0) force_drain(&down_[second]);
      Slot& slot = down_[0];
      for (std::uint64_t off = 0; off < len;) {
        const std::uint64_t chunk = len - off < slot_bytes ? len - off : slot_bytes;
        hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging down)");
        hip_check(hipMemcpyAsync(slot.ptr, static_cast<const std::byte*>(dev) + off, chunk,
                                 hipMemcpyDeviceToHost, stream_),
                  "hipMemcpyAsync(D2H)");
        hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging D2H)");
        hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging down)");
        std::memcpy(host + off, slot.ptr, chunk);
        off += chunk;
      }
      return DownloadPending{nullptr, 0};
    }
    Slot* slot = nullptr;
    if (down_ticket_slot_[0] == 0) {
      slot = &down_[0];
    } else if (down_ticket_slot_[1] == 0) {
      slot = &down_[1];
    } else {
      const int idx = down_ticket_slot_[0] < down_ticket_slot_[1] ? 0 : 1;
      force_drain(&down_[idx]);
      slot = &down_[idx];
    }
    hip_check(hipEventSynchronize(slot->done), "hipEventSynchronize(staging down)");
    hip_check(hipMemcpyAsync(slot->ptr, dev, len, hipMemcpyDeviceToHost, stream_),
              "hipMemcpyAsync(D2H)");
    hip_check(hipEventRecord(slot->done, stream_), "hipEventRecord(staging D2H)");
    const std::uint64_t ticket = ++ticket_;
    down_ticket_slot_[slot == &down_[0] ? 0 : 1] = ticket;
    down_host_[slot == &down_[0] ? 0 : 1] = host;
    down_len_[slot == &down_[0] ? 0 : 1] = len;
    return DownloadPending{slot, ticket};
  }

  // 轮询全部活动下载:完成即做最终 pinned→host 拷贝并释放票据。
  // 返回是否仍有未完成下载。活动槽最多两个,状态固定。
  bool poll_all_downloads() {
    bool active = false;
    for (int idx = 0; idx < 2; ++idx) {
      if (down_ticket_slot_[idx] == 0) continue;
      const hipError_t state = hipEventQuery(down_[idx].done);
      if (state == hipErrorNotReady) {
        active = true;
        continue;
      }
      hip_check(state, "hipEventQuery(staging D2H)");
      deliver(idx);
    }
    return active;
  }

 private:
  // 推进单个提交:事件完成 → 最终 pinned→host 拷贝并返回 false;
  // 未完成返回 true(不阻塞)。票据已被强制排干 → 直接返回 false。
  bool poll_download(const DownloadPending& pending) {
    if (pending.slot == nullptr || pending.ticket == 0) return false;
    const int idx = pending.slot == &down_[0] ? 0 : 1;
    if (down_ticket_slot_[idx] != pending.ticket) {
      return false;
    }
    const hipError_t state = hipEventQuery(down_[idx].done);
    if (state == hipErrorNotReady) {
      return true;
    }
    hip_check(state, "hipEventQuery(staging D2H)");
    deliver(idx);
    return false;
  }

  void release_slots() noexcept {
    for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
      if (slot->done != nullptr) static_cast<void>(hipEventSynchronize(slot->done));
      if (slot->ptr != nullptr) static_cast<void>(hipHostFree(slot->ptr));
      if (slot->done != nullptr) static_cast<void>(hipEventDestroy(slot->done));
      slot->ptr = nullptr;
      slot->done = nullptr;
    }
  }

  struct Slot {
    void* ptr = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t bytes = 0;
  };

  void deliver(int idx) {
    std::memcpy(down_host_[idx], down_[idx].ptr, down_len_[idx]);
    down_ticket_slot_[idx] = 0;
  }

  void force_drain(Slot* slot) {
    const int idx = slot == &down_[0] ? 0 : 1;
    hip_check(hipEventSynchronize(slot->done), "hipEventSynchronize(staging drain)");
    deliver(idx);
  }

  Slot upload_[2];
  Slot down_[2];
  std::uint64_t up_cursor_ = 0;
  std::uint64_t ticket_ = 0;
  std::uint64_t down_ticket_slot_[2] = {0, 0};
  std::byte* down_host_[2] = {nullptr, nullptr};
  std::uint64_t down_len_[2] = {0, 0};
  hipStream_t stream_ = nullptr;
};

}  // namespace compqsim
