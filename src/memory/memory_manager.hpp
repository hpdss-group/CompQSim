// MemoryManager:本地编码存储的唯一权威(HIP-free Host 层;设备层经
// DeviceAllocator 接口接入,实现在 backend/hip)。
//
// 职责:本地块记录(状态存储集合,按状态身份 run_id 划分)、Host/Device
// 缓冲池、容量预约(②)、本地迁移与回收(②)、四口径核算。不做:寻找
// 远端块、推导生产者、选择 executor、推进分布式执行。
//
// 资源生命周期契约:
//   - 句柄不拥有资源;持久块表项与操作(交换/组计算)持有租约;
//   - 槽位每次租出/归还推进 generation,陈旧句柄访问被拒(缓冲安全);
//   - 传输接收块属于操作输入,不因同一身份立即安装为当前块记录——只有
//     持久输出完成后才经 install_block 发布;旧记录的撤销与载荷租约
//     释放在当前(同步)实现中同点发生,异步化时再分离;
//   - 进程级单例;生命周期边界由执行会话定义(finalize 时契约断言存储
//     集合已全部释放)。
//
// 核算口径(每份物理分配只计一次):
//   有效载荷字节   = Σ meta.payload_len(集合内已发布记录)
//   实际保留容量   = 在用 + 待回收(②设备延迟释放) + 池空闲保留
//   已预约未分配   = 准入预约(②)
//   尚不可回收     = 状态标记,不重复计分配
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "core/layout.hpp"
#include "core/types.hpp"
#include "memory/device_allocator.hpp"
#include "memory/zero_directory.hpp"

namespace compqsim {
namespace memory {

// 已发布块的元数据开销估价(块对象 + 键 + std::map 节点开销上界):
// 准入与核算的四处口径必须同式,集中定义于此。
inline constexpr std::uint64_t kBlockMetaOverheadBytes =
    sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*);

// Safe per-block metadata upper bound across representations: an explicit
// block costs kBlockMetaOverheadBytes, while one isolated canonical zero
// can cost a whole ZeroDirectory page.
inline constexpr std::uint64_t block_metadata_upper_bytes() noexcept {
  return kBlockMetaOverheadBytes > ZeroDirectory::page_bytes()
             ? kBlockMetaOverheadBytes
             : ZeroDirectory::page_bytes();
}

// 四口径核算。reserved_in_use 是活跃租出容量,不含 retiring;
// 池物理容量 = reserved_in_use + retiring + idle_reclaimable +
// idle_reusable_only + idle_free_failed(Host 的 reusable-only 恒为 0)。
struct Accounting {
  std::uint64_t payload_bytes = 0;             // 有效载荷(已发布记录)
  std::uint64_t rounded_bytes = 0;             // 按实际长度对齐的最小容量
  std::uint64_t reserved_in_use = 0;           // 活跃租出容量(不含退休中)
  std::uint64_t reserved_idle_retained = 0;    // 池空闲保留
  std::uint64_t retiring_bytes = 0;            // 已归还租约、读租约未清零的槽位
  std::uint64_t idle_reclaimable_bytes = 0;    // 可整分配物理归还的空闲容量
  std::uint64_t idle_reusable_only_bytes = 0;  // 部分在用页中的空闲容量
  std::uint64_t idle_free_failed_bytes = 0;    // 空闲但底层释放失败,不可计入可回收量
};

// Host 资源只读快照:所有准入公式共用同一事实来源。occupied_bytes() 是
// 准入口径(in-use + idle-retained + external + metadata);已发布载荷的
// 容量已计入 in-use/idle,尚未发生的 pending 另行传入。
struct HostUsage {
  std::uint64_t reserved_in_use = 0;
  std::uint64_t reserved_idle_retained = 0;
  std::uint64_t external_bytes = 0;
  std::uint64_t metadata_bytes = 0;

  std::uint64_t occupied_bytes(std::uint64_t pending = 0,
                               std::uint64_t metadata = 0) const noexcept {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t total = 0;
    const auto add = [&total](std::uint64_t value) {
      total = value > max - total ? max : total + value;
    };
    add(reserved_in_use);
    add(reserved_idle_retained);
    add(external_bytes);
    add(metadata_bytes);
    add(pending);
    add(metadata);
    return total;
  }
};

// Keep the physical reserve outside the user quota at both planning and admission.
inline std::uint64_t physical_room(std::uint64_t free, std::uint64_t total) {
  constexpr std::uint64_t floor = 64u << 20;
  const auto reserve = total / 20 > floor ? total / 20 : floor;
  return free > reserve ? free - reserve : 0;
}

// 设备层只读准入快照。room_bytes() 在占用超过预算时返回 0。
struct DeviceUsage {
  std::uint64_t occupied_bytes = 0;
  std::uint64_t budget_bytes = 0;

  std::uint64_t room_bytes() const noexcept {
    return budget_bytes > occupied_bytes ? budget_bytes - occupied_bytes : 0;
  }
};

// 设备层计量快照(进程累计计数;两次快照差值 = 区间增量)。
// oom_*/spills/allocs/reuse 为进程级;retained_* 为指定设备口径
//(device_id < 0 时取全部设备的最大值)。
struct DeviceMeters {
  std::uint64_t oom_events = 0;       // 进入 OOM 恢复流程的请求数
  std::uint64_t oom_recovered = 0;    // 恢复成功(重试得到设备句柄)
  std::uint64_t oom_spilled = 0;      // 恢复失败降级 Host(异常逃出路径不计)
  std::uint64_t device_spills = 0;    // 设备层降级 Host 总次数(含预算拒绝)
  std::uint64_t device_spilled_bytes = 0;  // 降级请求的容量累计
  std::uint64_t device_pool_allocs = 0;      // 池物理申请次数
  std::uint64_t device_reuse_hits = 0;       // 空闲槽复用次数
  std::uint64_t device_retained_now_bytes = 0;  // 当前池保留(在用+空闲)
  std::uint64_t device_retained_peak_bytes = 0; // 池保留水位(自分配器挂载起)
  std::uint64_t device_idle_reclaimable_bytes = 0;
  std::uint64_t device_idle_reusable_only_bytes = 0;
  std::uint64_t device_idle_free_failed_bytes = 0;
  std::uint64_t device_retiring_bytes = 0;
  std::uint64_t device_returned_bytes = 0;  // 进程累计物理归还量
};

class MemoryManager {
 public:
  MemoryManager(const MemoryManager&) = delete;
  MemoryManager& operator=(const MemoryManager&) = delete;

  // 进程级单例(函数局部静态;析构在进程退出期,集合残留仅契约断言)。
  static MemoryManager& instance();

  // ---- 存储集合(身份 = run_id;会话内单调,失败运行消耗不回收) ----
  // 显式身份创建(生产路径:run_id;重复身份 = 编程误用)。
  void create_set(std::uint64_t set_id);
  // 自动身份(CPU 单测等无会话场景),返回新身份。
  std::uint64_t create_auto_set();
  void destroy_set(std::uint64_t set_id);  // 释放全部记录与租约
  std::uint64_t metadata_bytes() const;
  bool sets_empty() const;  // finalize 契约断言用

  // ---- 块表(已发布记录;按 BlockId 组织) ----
  // 发布/替换:安装新块(整块所有权转移);替换时旧块析构自动释放旧
  // 载荷租约(旧记录撤销与租约释放在当前同步实现中同点完成)。
  void enable_zero_directory(std::uint64_t set_id, std::uint32_t amps);
  // Only for fresh, disjoint groups in a new candidate or initial state.
  void install_zero_group(std::uint64_t set_id, const BlockGroupIterator& it,
                          std::uint64_t group);
  void discard_zero_remainder(std::uint64_t set_id, std::uint64_t expected);
  bool has_block(std::uint64_t set_id, BlockId id) const noexcept;
  void install_block(std::uint64_t set_id, compression::CompressedBlock&& block);
  void install_block_once(std::uint64_t set_id, compression::CompressedBlock&& block);
  void install_block_replace(std::uint64_t set_id, compression::CompressedBlock&& block);
  const compression::CompressedBlock* find_block(std::uint64_t set_id, BlockId id) const;
  std::uint64_t block_count(std::uint64_t set_id) const;
  // 撤销:移除记录并释放载荷租约(③:原持有者在最后一次使用后调用)。
  void remove_block(std::uint64_t set_id, BlockId id);
  // 升序遍历集合内块:fn(BlockId, const CompressedBlock&)(只读)。
  void for_each_block(
      std::uint64_t set_id,
      const std::function<void(BlockId, const compression::CompressedBlock&)>& fn) const;

  // ---- 载荷租约(操作输入/临时缓冲;非块表) ----
  // 按实际长度选择容量(有界取整;浪费上界见 round_capacity)。
  // Host 层:无条件可用。Device 层:须先挂载该设备的分配器。
  BufferHandle allocate_payload(std::uint64_t len,
                                MemoryTier tier = MemoryTier::kHost,
                                int device_id = -1);
  // 归还租约(陈旧/重复释放抛 std::invalid_argument)。
  void release_payload(const BufferHandle& handle);

  // ---- 只读载荷租约(计数型;计划 C2)----
  // 交换 begin 时对每个源块槽位取得只读租约(按 (slot, generation) 去重由
  // 调用方保证),complete/failed-clean/abandon 成对释放。租约 >0 时:
  // host_write/device_write 拒绝,槽位不可复用/回收。逻辑移除
  // (remove/install 替换)立即扣减 payload_bytes,但物理槽保持在用
  // (retiring),最后一个 release_read_lease 才推进 generation 转空闲。
  void acquire_read_lease(const BufferHandle& handle);
  void release_read_lease(const BufferHandle& handle);
  std::uint64_t active_read_leases() const noexcept { return active_read_leases_; }

  friend struct MemoryManagerTestAccess;

  // ---- 设备层准入(②预算公式;调用时点确定上界,不随分配反复变化)----
  // 本库在该设备的物理占用(在用 + 待回收 + 空闲保留 + 外部登记 +
  // 分配器会话级工作区 scratch_bytes)。
  std::uint64_t device_occupied_bytes(int device_id) const;
  // 预算上界:非零用户预算 → 该值;零(自动)→ 当前物理占用 + 可用空闲
  // (可用空闲 = max(0, 缓存校正空闲 − 安全余量),安全余量 = max(64MiB,
  // 总量/20);缓存窗口内以池自身物理净增校正,外部登记变化即失效重采样)。
  std::uint64_t device_budget_bytes(int device_id, std::uint64_t user_budget_mb) const;
  // 当前占用与预算的只读快照(无分配器时 budget=0)。
  DeviceUsage device_usage(int device_id, std::uint64_t user_budget_mb) const;
  // 增量判定:本次需新增物理容量 = max(0, demand − 空闲保留**可满足**
  // 部分);可满足 = 与租出同一规则兼容的空闲槽存在(设备层两级 best-fit:
  // 一级 [demand, 2×demand] 恒可借;二级非回收大槽仅在新增物理将突破
  // 预算(余量 < demand 且占用 ≤ 上界)时复用。可回收容量不经此判满足,
  // 由回收后余量计价。Host 层无界 best-fit。
  // 增量按 round_capacity 取整口径计价(与物理申请容量一致)。
  // 占用 + 增量 ≤ 上界 即可容纳。
  bool device_admits(int device_id, std::uint64_t user_budget_mb,
                     std::uint64_t demand_bytes) const;
  // 只读预测:按与 allocate_payload 相同的选槽规则,当前空闲表中可被
  // 同长度载荷复用的槽数(Device 同设备且容量 ∈ [cap,2cap](一级规则);
  // Host 无界 best-fit,容量 ≥ cap 的已用槽均可复用 —— 与租出同一
  // match_upper_bound)。设备层二级复用依赖预算余量,由
  // device_admissible_blocks 的模拟统一计价,不经本预测。
  std::uint64_t reusable_payload_slots(MemoryTier tier, std::uint64_t len,
                                       int device_id = -1) const;
  // 只读预测:按 try_allocate_device 的复用/新增/单次回收顺序,当前状态
  // 最多可容纳多少块同长度(≤ limit)设备载荷;不修改池状态。
  std::uint64_t device_admissible_blocks(int device_id, std::uint64_t user_budget_mb,
                                         std::uint64_t len, std::uint64_t limit) const;
  // 预算紧张时按缺口回收完整空闲页;仍不可容纳 →
  // 返回空句柄(调用方降级 Host;可完成路径由 Host 预约保证)。物理
  // 申请抛 DeviceOOMError 时进入恢复:刷新实际状态(失效 free 缓存)→
  // 回收该设备安全 idle → 重新准入 → 最多重试一次;仍失败降级 Host。
  // 普通错误(非 OOM)不在恢复范围,原样上抛。
  BufferHandle try_allocate_device(std::uint64_t len, int device_id,
                                   std::uint64_t user_budget_mb, std::size_t remaining = 1);
  std::uint64_t reclaimable_bytes(int device_id) const;
  std::uint64_t reclaim_device_idle(int device_id,
                                    std::uint64_t target = std::numeric_limits<std::uint64_t>::max());
  std::uint64_t reclaim_device_after_stage(int device_id);
  std::uint64_t reclaim_host_idle(std::uint64_t target);
  std::uint64_t returned_bytes(MemoryTier tier) const noexcept;
  std::uint64_t run_returned_bytes(MemoryTier tier) const noexcept;
  void invalidate_device_free_cache(int device_id);
  // 设备指针访问(仅 Device 槽;Host 槽抛错)。
  const void* device_read(const BufferHandle& handle) const;
  void* device_write(const BufferHandle& handle, std::uint64_t len);
  // 返回已租出 Device 槽所属设备编号(非 Device 槽抛错)。
  int device_id_of(const BufferHandle& handle) const;
  // 设备载荷只读拷贝到宿主缓冲(不改变驻留层级;供阶段边界测试采集等
  // 只读观察使用)。仅 Device 槽;len 超容量抛错。
  void copy_device_to_host(const BufferHandle& handle, void* dst, std::uint64_t len) const;
  // 设备层降级 Host 的次数(池统计;try_allocate_device 无路径时递增)。
  std::uint64_t device_spill_count() const noexcept { return device_spills_; }
  // 设备层计量快照(诊断/基准差分;口径见 DeviceMeters)。
  DeviceMeters device_meters(int device_id) const;

  // ---- 降级(受控 Host 后备) ----
  // 单块 D→H(拷贝经设备分配器,安全点调用):Device 驻留块的宿主侧
  // 取回语义(线格式发送前/测试读取)。块已在 Host 时为 no-op;失败抛错。
  void demote_block(std::uint64_t set_id, BlockId id);

  // ---- Host 访问(仅 Host 槽;Device 槽抛错——设备数据只经设备侧接口移动) ----
  const std::byte* host_read(const BufferHandle& handle, std::uint64_t len) const;
  std::byte* host_write(const BufferHandle& handle, std::uint64_t len);

  // ---- 核算 ----
  Accounting set_accounting(std::uint64_t set_id) const;   // 集合内已发布口径
  Accounting global_accounting(MemoryTier tier) const;     // 该层整账(含操作持有/空闲)
  // Host 准入快照(in-use/idle/external/metadata 同一来源;只读)。
  HostUsage host_usage() const;

  // 提交期新旧载荷共存峰值(仅契约/统计构建维护,正式构建恒 0)。
  // pending_bytes 必须是尚未安装的新载荷字节:峰值采样点为安装前
  // (旧记录尚存、新载荷已分配),不得在发布后调用(否则已入账载荷
  // 被再加一次)。
  void note_transient(std::uint64_t set_id, std::uint64_t pending_bytes);
  std::uint64_t peak_transient(std::uint64_t set_id) const;

  // Host 账本瞬态峰值(仅契约/统计构建维护,正式构建恒 0):运行期间
  // Host 账本三类占用之和的最大值 -- 池在用容量(host_counters in_use,
  // 含已发布与临时租约的取整容量)+ 外部 Host 登记 + 存储集合元数据
  // 估价(metadata_bytes)。池空闲保留容量与 Device 层载荷不计入(它们
  // 各有独立口径:pool_idle_retained_bytes / device_* 系列)。
  // 采样点:Host 租约授予、外部 Host 登记变更与块安装时(即每次账本
  // 增加的时刻),窗口/阶段间以最大值保留。reset 以当前账本总量为
  // 新运行的起点(已存活的旧结果等既存占用计入起点)。
  std::uint64_t host_transient_peak() const;
  std::uint64_t host_peak_bytes() const;
  void reset_host_transient_peak();

  // 空闲容量回收:归还池空闲保留(仅未租出槽),返回回收字节数。
  // device=true 时连同设备层空闲槽(经分配器释放;安全点调用)。
  std::uint64_t reclaim_idle(bool device = false);

  // ②:设备分配器挂载(按 device_id 隔离;重复挂载覆盖旧实例,同时
  // 失效该设备 free/total 缓存并重置保留水位 —— 新分配器即新数据源)。
  void attach_device_allocator(int device_id, std::unique_ptr<DeviceAllocator> allocator);
  DeviceAllocator* device_allocator(int device_id) const;

  // 外部设备资源登记(查询上下文等工作集/暂存;非池槽):按 key 覆盖
  // 记账,计入会话设备占用;析构方负责清零。
  void note_external_device_usage(int device_id, const std::string& key,
                                  std::uint64_t bytes);
  // Host 查询缓存登记(同口径,计入 Host 侧占用)。
  void note_external_host_usage(const std::string& key, std::uint64_t bytes);
  void update_host_charge(const std::string& key, std::uint64_t allocated_bytes,
                          std::uint64_t reserved_bytes);
  std::uint64_t external_host_bytes() const;
  std::uint64_t host_reservation_bytes() const noexcept { return host_reservation_total_; }
  std::uint64_t host_committed_peak_bytes() const;

  // ---- 工作区扩容准入(分配器 meta/staging 扩容点复核)----
  // 按峰值增量与当前操作显式预算(ScratchBudget,调用方逐次传递)复核
  // 设备/Host 上界;无任何全局/最近绑定状态。返回 false 时扩容点抛
  // ScratchBudgetError,绝不静默突破预算。
  bool device_scratch_admits(int device_id, std::uint64_t device_growth,
                             std::uint64_t host_growth, const ScratchBudget& budget) const;

  // 容量取整(公开供测试断言有界性):浪费上界 = min(cap-1, 4095)。
  static std::uint64_t round_capacity(std::uint64_t len);

 private:
  MemoryManager() = default;
  ~MemoryManager();  // 契约构建断言无集合残留、无在用租约

  struct Slot;
  // The tree orders size classes only. Slots stay in their class until
  // physical reclamation, so returning a lease never needs a tree insertion.
  struct FreeBin {
    Slot* first = nullptr;
    Slot* last = nullptr;
    std::size_t owners = 0;
    // The preceding free slots all belong to fully idle pages. Preserve the
    // original queue order for whole-page reuse, admission and reclamation.
    mutable Slot* candidate = nullptr;
    Slot* first_candidate() const noexcept;
  };
  using FreeList = std::map<std::uint64_t, FreeBin>;

  // Members keep a stable address and can only be evicted as a whole.
  struct DevicePage {
    std::vector<Slot*> members;
    std::size_t leased = 0;
  };

  struct Slot {
    std::uint32_t index = 0;         // slots_ 下标(自持,便于释放回收)
    MemoryTier tier = MemoryTier::kHost;
    std::byte* host = nullptr;      // Host 层物理缓冲(new[],容量 = capacity)
    void* device = nullptr;         // Device 层物理缓冲(②;DeviceAllocator 所有)
    std::uint64_t capacity = 0;
    std::uint64_t generation = 0;   // 0 = 从未租出;每次租出/归还推进
    bool leased = false;
    bool retiring = false;       // payload 租约已归还、读租约未清零:物理槽仍在用
    std::uint64_t free_failed_epoch = 0;  // 非 0 表示底层释放失败的回收代次
    std::uint32_t read_leases = 0;  // 活跃只读租约计数
    bool fresh = true;
    bool is_free_failed() const noexcept { return free_failed_epoch != 0; }
    // A fresh page segment is held for another packet in its size class.
    bool reusable(std::uint64_t requested, int device) const noexcept {
      // A failed physical allocation is quarantined: it cannot be borrowed
      // again until a later free succeeds and destroys the slot. This keeps
      // free_failed disjoint from pinned/reusable classifications.
      return generation && read_leases == 0 && !retiring && !is_free_failed() &&
             (device < 0 || device_id == device) && (!fresh || capacity == requested);
    }
    std::uint8_t segment = 0;
    std::shared_ptr<DevicePage> page;
    int device_id = -1;             // Device 层隔离键(②)
    FreeList::iterator bin;
    Slot* prev = nullptr;
    Slot* next = nullptr;
    void enqueue() noexcept;
    void unlink() noexcept;
  };

  struct Set {
    std::map<BlockId, compression::CompressedBlock> blocks;
    ZeroDirectory zeros;
    std::uint32_t zero_amps = 0;
    // Durable read_held references until retirement, never used for membership.
    mutable std::map<BlockId, compression::CompressedBlock> zero_views;
    std::uint64_t payload_bytes = 0;
    std::uint64_t peak_transient_bytes = 0;
  };

  Slot& leased_slot(const BufferHandle& handle) const;  // 校验索引/generation/在租
  Slot& leased_host_slot(const BufferHandle& handle, std::uint64_t len, const char* op) const;
  std::uint64_t reclaim(bool host, bool device, int device_id, std::uint64_t target);
  void destroy_slot(Slot& slot) noexcept;
  std::uint64_t reclaim_host_slots(std::uint64_t target);
  std::uint64_t release_device_allocation(Slot& slot, std::uint64_t epoch);
  std::uint64_t reclaim_device_pass(int device_id, std::uint64_t target,
                                    bool retry_failed, std::uint64_t epoch);
  void reserve_reclaim_indices(std::size_t additional);
  // ④修正:层级占用增量记账(分配尝试频繁,核算必须 O(1) —— 逐槽扫描
  // 会造成 O(n²) 的灾难性退化)。free 读取按时间缓存(自动预算路径的
  // hipMemGetInfo 不再逐次调用),窗口内以池自身物理净增校正;外部登记
  // 变化或分配器重挂载即整条失效重采样。
  struct TierCounters {
    std::uint64_t in_use = 0;
    std::uint64_t idle = 0;
    std::uint64_t pinned = 0;  // 包含在 idle 中,与在租槽同页,可复用但不可回收。
    std::uint64_t retiring = 0;
    std::uint64_t free_failed = 0;  // idle 中底层释放失败的部分
  };
  // 单次 free 采样的完整周期状态(读数/时点/池自身净增,同生同灭)。
  struct DeviceFreeSample {
    bool sampled = false;        // 区分"未采样"与"读数恰为 0"
    std::uint64_t free_bytes = 0;
    std::chrono::steady_clock::time_point sampled_at{};
    std::int64_t pool_delta = 0;  // 采样后池物理净增(申请+/释放-)
    std::uint64_t scratch_bytes = 0;  // 采样时分配器工作区容量(增长校正基准)
  };
  // 槽位物理释放的收尾(记账转 idle + 代次推进 + 入空闲链),payload 归还
  // 与最后一个读租约释放共用;到达点须保证无活跃读租约。
  void finish_slot_release(Slot& slot);
  void note_leased(const Slot& slot);
  void note_host_transient() const;
  void note_released(const Slot& slot);
  void note_idle_gone(const Slot& slot);
  TierCounters& counters_for(const Slot& slot);
  void touch_device_peak(int device_id);  // 保留水位 = max(在用+空闲)
  std::uint64_t cached_device_free(int device_id) const;
  // 共享选槽规则:容量 ∈ [capacity, match_upper_bound] 的首条空闲槽
  //(准入与租出同源,回收后自然重选,不存在跨回收的候选指针)。
  static std::uint64_t match_upper_bound(MemoryTier tier, std::uint64_t capacity);
  static Slot* compatible(const FreeList& list, std::uint64_t capacity,
                          std::uint64_t upper, int device_id);
  BufferHandle borrow(MemoryTier tier, std::uint64_t capacity, int device_id,
                      std::uint64_t upper);
  BufferHandle borrow_found(Slot& slot, MemoryTier tier);
  // 一级/二级设备槽准入与借用的唯一共享判据(内联无堆分配):
  //   - 一级资格:页非全空、可选跳过无页单槽(超预算回收变现)、满足 reusable。
  //   - 二级资格:严格保留全部 7 项条件(代际有效/设备匹配/容量满足/排除一级槽/
  //     所在页仍有租约成员/不可整页回收已入账空间 + 预算条件新增物理突破上界)。
  static bool tier1_device_eligible(const Slot& slot, std::uint64_t capacity,
                                    int device_id,
                                    bool skip_pageless = false) noexcept;
  static bool tier2_budget_allows(const DeviceUsage& usage,
                                  std::uint64_t capacity) noexcept;
  static bool tier2_eligible(const Slot& slot, std::uint64_t capacity,
                             std::uint64_t upper1, int device_id) noexcept;
  static Slot* compatible_tier2(const FreeList& list, std::uint64_t capacity,
                                int device_id);
  Slot* find_borrowable_device_slot(std::uint64_t capacity, int device_id,
                                    const DeviceUsage& usage) const;
  // 设备层两级借用(try_allocate_device 唯一入口):与 device_admits 共用
  // find_borrowable_device_slot。
  BufferHandle borrow_device_slot(std::uint64_t capacity, int device_id,
                                  const DeviceUsage& usage);
  BufferHandle borrow_or_allocate_device(std::uint64_t len, std::uint64_t capacity,
                                         int device_id, std::uint64_t user_budget_mb);
  std::uint64_t allocator_pinned_host_bytes() const;
  void debug_force_generation(const BufferHandle& handle, std::uint64_t generation);
  void debug_fail_external_device_ledger_allocation_for_test(int step);
  void install_clock_for_test(
      std::function<std::chrono::steady_clock::time_point()> clock);
  BufferHandle activate(Slot& slot);
  Slot& create_slot(MemoryTier tier, std::uint64_t capacity, int device_id, std::size_t count = 1);
  std::uint64_t device_external_bytes(int device_id) const;

  std::map<std::uint64_t, Set> sets_;
  std::uint64_t next_auto_set_ = std::uint64_t{1} << 63;  // Standalone sets cannot collide with session IDs.
  std::vector<std::unique_ptr<Slot>> slots_;
  // 回收索引连同下一发行代次一起保存:槽对象销毁后代次不失忆,
  // 重建槽位永不与已发行句柄同名(回绕耗尽的代次以 0 墓碑标记,不入此表)。
  struct RecycledIndex {
    std::uint32_t index;
    std::uint64_t generation;
  };
  std::vector<RecycledIndex> free_slot_indices_;
  // Retired slots stay in their size class for page reclamation.
  // A zero generation keeps them out of reuse and admission.
  FreeList host_free_;
  FreeList device_free_;
  std::map<int, std::unique_ptr<DeviceAllocator>> device_allocators_;
  // 外部资源登记(查询上下文/查询缓存;非池槽)。
  struct ExternalDeviceKeyLess {
    using is_transparent = void;
    using KeyView = std::pair<int, std::string_view>;

    bool operator()(KeyView lhs, KeyView rhs) const noexcept { return lhs < rhs; }
  };

  std::map<std::pair<int, std::string>, std::uint64_t, ExternalDeviceKeyLess> external_device_;
  std::map<int, std::uint64_t> external_device_totals_;  // 按设备增量汇总(O(1) 查询)
  int external_device_allocation_failure_ = -1;  // 测试缝:下一次分配失败点
  std::function<std::chrono::steady_clock::time_point()> clock_ = [] {
    return std::chrono::steady_clock::now();
  };
  // One record per owner carries both actual allocations and unfulfilled
  // reservations, so a pair update allocates at most the (pre-inserted)
  // nodes and then mutates without allocation.
  struct HostCharge {
    std::uint64_t allocated = 0;
    std::uint64_t reserved = 0;
  };
  std::map<std::string, HostCharge> host_charges_;
  std::uint64_t external_host_total_ = 0;  // allocated 之和(增量维护)
  mutable std::uint64_t host_transient_peak_bytes_ = 0;
  mutable std::uint64_t host_peak_bytes_ = 0;
  mutable std::uint64_t host_committed_peak_bytes_ = 0;
  std::uint64_t host_reservation_total_ = 0;  // reserved 之和(增量维护)
  std::uint64_t host_returned_baseline_ = 0;
  std::uint64_t device_returned_baseline_ = 0;
  std::uint64_t host_returned_bytes_ = 0;
  std::uint64_t device_returned_bytes_ = 0;
  std::uint64_t host_pool_allocs_ = 0;
  std::uint64_t host_reuse_hits_ = 0;
  std::uint64_t reclaim_epoch_ = 0;
  std::uint64_t active_read_leases_ = 0;  // 全局活跃读租约计数(finalize 断言)
  std::uint64_t device_spills_ = 0;
  std::uint64_t device_spilled_bytes_ = 0;  // 降级请求容量累计
  // OOM 恢复计量(oom_events 口径:进入恢复流程的请求数;异常逃出路径
  // 不保证 events = recovered + spilled 闭合)。
  std::uint64_t oom_events_ = 0;
  std::uint64_t oom_recovered_ = 0;
  std::uint64_t oom_spilled_ = 0;
  // 池计量:物理申请/复用命中(进程级);保留水位(按设备,重挂载归零)。
  std::uint64_t device_pool_allocs_ = 0;
  std::uint64_t device_reuse_hits_ = 0;
  std::map<int, std::uint64_t> device_pool_peak_;
  // 增量层级计数 + 设备总量/free 缓存。
  TierCounters host_counters_;
  std::map<int, TierCounters> device_counters_;
  mutable std::map<int, std::uint64_t> device_total_cache_;
  mutable std::map<int, DeviceFreeSample> device_free_cache_;
};

// ---- 测试夹具构造与块级只读访问 ----

// 按实际长度分配池缓冲并拷入字节,构造完整编码块。
compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        const void* data, std::uint64_t len);
// 填充式构造(len 字节 fill)。
compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        std::byte fill, std::uint64_t len);
// 块载荷的 Host 只读指针(长度 = meta.payload_len;校验同 host_read)。
const std::byte* block_payload_read(const compression::CompressedBlock& block);

}  // namespace memory
}  // namespace compqsim
