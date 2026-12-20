#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim::memory {

// 作用域 Host 外部登记:构造时按 key 计入 Host 账本,析构时按同一 key 清零。
// 仅覆盖本作用域内共存的临时 Host 分配(初始化种子、查询缓冲、阶段质量
// 缓冲);结果对象持有的查询缓存与长期索引继续由结果生命周期自行登记。
// 同一 key 的登记必须恰好对应一个所有权作用域,故租约不可复制、可移动
// (移动后源租约失活,登记恰好清零一次)。
class HostLease {
 public:
  HostLease(std::string key, std::uint64_t bytes)
      : key_(std::move(key)), active_(bytes != 0) {
    if (active_) MemoryManager::instance().note_external_host_usage(key_, bytes);
  }
  HostLease(const HostLease&) = delete;
  HostLease& operator=(const HostLease&) = delete;
  HostLease(HostLease&& other) noexcept : key_(std::move(other.key_)), active_(other.active_) {
    other.active_ = false;
  }
  HostLease& operator=(HostLease&& other) noexcept {
    if (this != &other) {
      release();
      key_ = std::move(other.key_);
      active_ = other.active_;
      other.active_ = false;
    }
    return *this;
  }
  ~HostLease() { release(); }

 private:
  void release() {
    if (active_) {
      MemoryManager::instance().note_external_host_usage(key_, 0);
      active_ = false;
    }
  }
  std::string key_;
  bool active_ = false;
};

// 设备外部登记的作用域租约(与 HostLease 对称):构造时按 (device,key)
// 计入设备账本,析构清零;可移动。
class DeviceLedgerLease {
 public:
  DeviceLedgerLease(int device_id, std::string key, std::uint64_t bytes)
      : device_id_(device_id), key_(std::move(key)), active_(bytes != 0) {
    if (active_) {
      MemoryManager::instance().note_external_device_usage(device_id_, key_, bytes);
    }
  }
  DeviceLedgerLease(const DeviceLedgerLease&) = delete;
  DeviceLedgerLease& operator=(const DeviceLedgerLease&) = delete;
  DeviceLedgerLease(DeviceLedgerLease&& other) noexcept
      : device_id_(other.device_id_), key_(std::move(other.key_)), active_(other.active_) {
    other.active_ = false;
  }
  DeviceLedgerLease& operator=(DeviceLedgerLease&& other) noexcept {
    if (this != &other) {
      release();
      device_id_ = other.device_id_;
      key_ = std::move(other.key_);
      active_ = other.active_;
      other.active_ = false;
    }
    return *this;
  }
  ~DeviceLedgerLease() { release(); }

 private:
  void release() {
    if (active_) {
      MemoryManager::instance().note_external_device_usage(device_id_, key_, 0);
      active_ = false;
    }
  }
  int device_id_ = -1;
  std::string key_;
  bool active_ = false;
};

}  // namespace compqsim::memory
