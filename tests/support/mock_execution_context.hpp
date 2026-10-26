// MockExecutionContext:CPU 完成顺序模型(实验台 ModelOps 思路移植)。
// 消费与生产同一条 ExecutionContext 契约 —— 驱动 GroupStream/GroupOperation
// 在无设备环境下穷举完成交错,并检测生命周期违规:
//   W1 槽位写完成时仍有更早提交的未完成读者;
//   W2 门/缩放完成时仍有更早提交的未完成槽读者;
//   W4 等待未记录票据;
//   W6 drain 后仍有未完成操作 / 引擎未销毁的存活票据;
//   通道复用:persist 未落定(最终拷出)前 ready 票据不得完成
//   (DMA 完成 ≠ 数据已拷出)。
// 设备语义按流序建模:票据在流上记录 = 绑定"该流上此前全部已提交
// 操作";跨流等待把依赖附加到等待流的后续操作。数据按字节变换携带
// (上传/解码/门/压缩/persist 各带可区分标记),错误交错会改变输出
// 字节,与参考序输出逐字节比较即可判定。
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "codec/block_format.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"

namespace compqsim::test {

class MockExecutionContext final : public ExecutionContext {
 public:
  enum class Order : std::uint8_t { kFifo = 0, kLaneFirst, kRandom, kStalled };

  // slots = 工作集槽位数(bpg);zero_slots = 守护判定为零证书的槽集合
  //(跨组按 (group_tag, slot) 之外简化:按全局槽序号轮转,见 zero_every)。
  struct Config {
    std::uint64_t slots = 4;
    int lanes = 2;
    Order order = Order::kFifo;
    unsigned seed = 1;
    std::uint64_t zero_every = 0;  // >0:每 N 个编码槽产生零证书(guard=0)
    std::size_t upload_slots = 1;  // 上传槽并发(1 = 制造 Pending 路径)
    std::map<std::string, int> stalls;  // op 名 → 完成前额外泵次数
  };

  explicit MockExecutionContext(Config cfg) : cfg_(std::move(cfg)) {
    ws_slots_.assign(static_cast<std::size_t>(cfg_.slots), Bytes{});
    lane_io_.assign(static_cast<std::size_t>(cfg_.lanes), Bytes{});
    rng_.seed(cfg_.seed);
  }
  ~MockExecutionContext() override {
    if (violated_) {
      std::fprintf(stderr, "compqsim-test: mock context violation: %s\n",
                   violation_.c_str());
      std::abort();
    }
  }
  MockExecutionContext(const MockExecutionContext&) = delete;
  MockExecutionContext& operator=(const MockExecutionContext&) = delete;

  // ---- 观察点 ----
  bool violated() const { return violated_; }
  // 测试已观察并断言违规后清除(避免析构再次中止;负例用例使用)。
  void acknowledge_violation() { violated_ = false; }
  const std::string& violation() const { return violation_; }
  std::size_t live_ticket_count() const override { return live_tickets_; }
  // drain 后残留操作数(W6:应为 0)。
  std::size_t residue_ops() const { return ops_.size(); }
  // 诊断:未完成操作与未决等待快照。
  std::string debug_ops() const {
    std::string out;
    for (const Op& op : ops_) {
      if (op.completed) {
        continue;  // 只列未完成
      }
      out += op.name + "@" + (op.stream == kWsStream ? "ws" : "L" + std::to_string(op.stream)) +
             "#" + std::to_string(op.seq) + "stall" + std::to_string(op.stall_rounds) + "(";
      for (const auto& d : op.deps) {
        out += (d.first == kWsStream ? "ws" : "L" + std::to_string(d.first)) + "<=" +
               std::to_string(d.second) + ",";
      }
      out += ") ";
    }
    for (const auto& [stream, waits] : pending_waits_) {
      out += "|pendingwait@" + (stream == kWsStream ? "ws" : "L" + std::to_string(stream)) +
             ":" + std::to_string(waits.size());
    }
    out += " | tickets:";
    for (const auto& [id, st] : tickets_) {
      out += "#" + std::to_string(id) +
             (st.kind == TicketState::Kind::kHost ? "H" : "E") +
             (st.recorded ? "r" : "?") + (st.host_done ? "d" : "?") +
             "@" + (st.stream == kWsStream ? "ws" : "L" + std::to_string(st.stream)) +
             "<=" + std::to_string(st.seq_bound) + " ";
    }
    out += "| staged:" + std::to_string(staged_.size());
    return out;
  }
  std::size_t pending_upload_stalls() const { return upload_pending_stalls_; }

  // ---- 资源自述 ----
  std::uint64_t workspace_amplitudes() const override { return cfg_.slots << 8; }
  const void* workspace_handle() const override { return &ws_slots_; }
  int lane_count() const override { return cfg_.lanes; }
  std::uint64_t upload_slot_bytes() const override { return 1ull << 40; }

  // ---- 票据 ----
  Ticket ticket_create() override {
    const std::uint64_t id = ++ticket_id_;
    ++live_tickets_;
    tickets_[id] = TicketState{};  // 未记录的事件票据
    return Ticket{id};
  }
  void ticket_record_on_ws(Ticket t) override { record_on(t, kWsStream); }
  void ticket_record_on_lane(int lane, Ticket t) override {
    record_on(t, lane_stream(lane));
  }
  bool ticket_recorded(Ticket t) const override {
    return tickets_.count(t.opaque) != 0 && tickets_.at(t.opaque).recorded;
  }
  bool ticket_done(Ticket t) override {
    pump();
    const auto it = tickets_.find(t.opaque);
    if (it == tickets_.end() || !it->second.recorded) {
      return false;
    }
    const TicketState& st = it->second;
    if (st.kind == TicketState::Kind::kHost) {
      return st.host_done;
    }
    return stream_upto(st.stream, st.seq_bound);
  }
  void ticket_destroy(Ticket t) override {
    if (tickets_.erase(t.opaque) == 0) {
      violate("destroy of unknown/destroyed ticket");
      return;
    }
    --live_tickets_;
  }
  void ws_wait_ticket(Ticket t) override { wait_stream(t, kWsStream); }
  void lane_wait_ticket(int lane, Ticket t) override {
    wait_stream(t, lane_stream(lane));
  }

  // ---- ws 流 ----
  bool try_upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                        const std::byte* payload, std::uint64_t len) override {
    if (in_flight_uploads_ >= cfg_.upload_slots) {
      ++upload_pending_stalls_;
      return false;  // Pending:源未消费,同一源可重试
    }
    const Bytes src(payload, payload + len);
    if (meta.codec == codec::kCodecRaw) {
      submit_ws("upload-raw", Op::Kind::kWrite, rank, [this, rank, src](Op&) {
        ws_slots_[static_cast<std::size_t>(rank)] = tag('U', src);
      });
    } else {
      submit_ws("upload-enc", Op::Kind::kIo, rank, [this, src](Op&) {
        decode_io_ = tag('u', src);
      });
    }
    ++in_flight_uploads_;
    submit_ws("upload-release", Op::Kind::kRelease, rank, [this](Op&) {
      --in_flight_uploads_;  // 上传槽复用:H2D 完成即可
    });
    return true;
  }
  void upload_block_device(std::uint64_t rank, const codec::BlockMeta& meta,
                           const void* device_payload, std::uint64_t len) override {
    const Bytes* src = static_cast<const Bytes*>(device_payload);
    if (meta.codec == codec::kCodecRaw) {
      submit_ws("d2d-raw", Op::Kind::kWrite, rank, [this, rank, src](Op&) {
        ws_slots_[static_cast<std::size_t>(rank)] = tag('V', *src);
      });
    } else {
      submit_ws("d2d-enc", Op::Kind::kIo, rank, [this, src](Op&) {
        decode_io_ = tag('v', *src);
      });
    }
  }
  void decode_block(std::uint64_t rank, const codec::BlockMeta& meta) override {
    if (meta.codec == codec::kCodecRaw) {
      return;  // 恒等解码
    }
    submit_ws("decode", Op::Kind::kWrite, rank, [this, rank](Op&) {
      ws_slots_[static_cast<std::size_t>(rank)] = tag('D', decode_io_);
    });
  }
  void zero_workspace_slot(std::uint64_t rank, std::uint32_t block_qubits) override {
    submit_ws("zero", Op::Kind::kWrite, rank, [this, rank](Op&) {
      ws_slots_[static_cast<std::size_t>(rank)].clear();  // 全 +0.0 → 空字节
    });
  }
  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    submit_ws("gates", Op::Kind::kGates, -1, [this, count](Op& op) {
      for (auto& [slot, readers] : slot_readers_) {
        static_cast<void>(readers);
        for (const Reader& rd : readers) {
          if (rd.submit_seq < op.submit_seq && !rd.done) {
            violate("W2: gates completed with earlier incomplete slot reader");
          }
        }
        static_cast<void>(slot);
      }
      for (std::size_t r = 0; r < ws_slots_.size(); ++r) {
        ws_slots_[r] = tag('G', ws_slots_[r]);
      }
      gate_batches_ += count;
    });
    (void)gates;
    (void)ws_qubits;
  }
  void set_valid_range(std::uint64_t amplitudes) override {
    valid_amps_ = amplitudes;
  }
  void scale_working_set(std::complex<double> factor) override {
    submit_ws("scale", Op::Kind::kGates, -1, [this, factor](Op&) {
      for (std::size_t r = 0; r < ws_slots_.size(); ++r) {
        ws_slots_[r] = tag('S', ws_slots_[r]);
      }
      (void)factor;
    });
  }

  // ---- 编码通道 ----
  void lane_begin_encode(int lane, std::uint64_t rank, std::uint32_t block_qubits,
                         const codec::CodecParams& requested) override {
    const int stream = lane_stream(lane);
    if (lane_busy_.count(stream) && lane_busy_[stream]) {
      violate("W3: lane task overlap (begin while task unfinished)");
    }
    lane_busy_[stream] = true;
    ++encode_seq_;
    LaneTask& task = lane_tasks_[stream];
    task = LaneTask{};
    task.lane = lane;
    task.rank = rank;
    task.block_qubits = block_qubits;
    task.requested = requested;
    task.valid = true;
    task.token = ++lane_token_[stream];
  }
  bool lane_poll_encode(int lane, EncodedResult& out) override {
    pump();
    LaneTask& task = lane_tasks_[lane_stream(lane)];
    if (!task.valid || task.lane != lane) {
      violate("lane_poll_encode without matching task");
      return false;
    }
    if (std::holds_alternative<codec::RawParams>(task.requested)) {
      complete_encode_task(lane, out, /*raw=*/true);
      return true;  // Raw 恒等:无设备操作,产出即时就绪
    }
    if (!task.guard_done) {
      if (!task.guard_submitted) {
        task.guard_submitted = true;
        submit("guard", lane_stream(lane), Op::Kind::kRead, task.rank, true,
               [this, &task](Op&) {
                 // 守护读取槽位(唯一读者候选);零证书判定按配置轮转。
                 task.zero_cert =
                     cfg_.zero_every > 0 && encode_seq_ % cfg_.zero_every == 0;
                 task.guard_done = true;
               });
      }
      pump();
      if (!task.guard_done) {
        return false;
      }
      if (task.zero_cert) {
        out.meta = codec::make_zero_meta(
            codec::kCodecHipSZp, task.requested,
            static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits));
        out.length = 0;
        out.lane = lane;
        out.ws_rank = task.rank;
        out.from_encoded_io = false;
        out.token = task.token;
        finish_encode_task(lane);
        return true;  // 产出即终态:guard 是唯一读者,范围票据随后记录
      }
      return false;  // 守护就绪:压缩下轮提交
    }
    if (!task.compress_submitted) {
      task.compress_submitted = true;
      submit("compress", lane_stream(lane), Op::Kind::kRead, task.rank, true,
             [this, &task, lane](Op&) {
               lane_io_[static_cast<std::size_t>(lane)] =
                   tag('C', ws_slots_[static_cast<std::size_t>(task.rank)]);
               task.compress_done = true;
             });
    }
    pump();
    if (!task.compress_done) {
      return false;
    }
    complete_encode_task(lane, out, /*raw=*/false);
    return true;
  }
  Ticket lane_persist_host(int lane, const EncodedResult& result, std::byte* host_dst,
                           std::uint64_t cap, Ticket* range_out) override {
    // 交付数据 = 源标记字节,按编码长度截断/确定性填充(与分配一致)。
    Bytes src = result.from_encoded_io
                    ? lane_io_[static_cast<std::size_t>(lane)]
                    : ws_slots_[static_cast<std::size_t>(result.ws_rank)];
    const std::uint64_t len = result.length;
    src.resize(static_cast<std::size_t>(len), std::byte{'z'});
    src.resize(static_cast<std::size_t>(len));
    Ticket ready = ticket_create();
    // 落点交付完成制:票据出生即"已记录"(无流事件),完成 = 最终拷出。
    tickets_[ready.opaque].kind = TicketState::Kind::kHost;
    tickets_[ready.opaque].recorded = true;
    submit_lane("persist-d2h", lane, Op::Kind::kPersist, result.ws_rank,
                [this, src, len, host_dst, ready](Op&) {
                  staged_.push_back(Staged{ready, host_dst, src, len});
                });
    if (range_out != nullptr) {
      *range_out = record_new_on(lane_stream(lane));
    }
    consume_result_lane(lane);
    (void)cap;
    return ready;
  }
  Ticket lane_persist_device(int lane, const EncodedResult& result, void* device_dst,
                             std::uint64_t cap, Ticket* range_out) override {
    const Bytes src = result.from_encoded_io
                          ? lane_io_[static_cast<std::size_t>(lane)]
                          : ws_slots_[static_cast<std::size_t>(result.ws_rank)];
    auto* dst = static_cast<Bytes*>(device_dst);
    submit_lane("persist-d2d", lane, Op::Kind::kPersist, result.ws_rank,
                [this, src, dst](Op&) { *dst = tag('P', src); });
    Ticket ready = record_new_on(lane_stream(lane));
    if (range_out != nullptr) {
      *range_out = record_new_on(lane_stream(lane));
    }
    consume_result_lane(lane);
    (void)cap;
    return ready;
  }
  bool poll_persists() override {
    pump();
    // 交付:staging 仅在 D2H 操作完成后出现(execute 已跑)→ 最终拷出
    // 并标记 ready 票据完成(DMA 完成 ≠ 数据已拷出;交付以本 poll 为准)。
    const bool had = !staged_.empty();
    for (const Staged& st : staged_) {
      std::memcpy(st.dst, st.data.data(), static_cast<std::size_t>(st.len));
      const auto it = tickets_.find(st.ready.opaque);
      if (it != tickets_.end()) {
        it->second.host_done = true;
      }
    }
    staged_.clear();
    return had;
  }

  // ---- 同步薄封装(同一套异步操作推进至完成)----
  void upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    while (!try_upload_block(rank, meta, payload, len)) {
      pump();
    }
  }
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                             const codec::CodecParams& requested) override {
    Ticket dep = record_new_on(kWsStream);
    lane_wait_ticket(0, dep);
    ticket_destroy(dep);
    lane_begin_encode(0, rank, block_qubits, requested);
    EncodedResult out;
    while (!lane_poll_encode(0, out)) {
      pump();
    }
    return out;
  }
  void persist(const EncodedResult& result, std::byte* dst,
               std::uint64_t cap) override {
    Ticket ready = lane_persist_host(result.lane, result, dst, cap, nullptr);
    while (!ticket_done(ready)) {
      poll_persists();
    }
    ticket_destroy(ready);
  }
  void persist_to_device(const EncodedResult& result, void* device_dst,
                         std::uint64_t cap) override {
    Ticket ready = lane_persist_device(result.lane, result, device_dst, cap, nullptr);
    while (!ticket_done(ready)) {
      pump();
    }
    ticket_destroy(ready);
  }
  void read_workspace(std::byte* out, std::uint64_t bytes) override {
    submit_ws("readback", Op::Kind::kRelease, 0, [this, out, bytes](Op&) {
      const Bytes& joined = ws_slots_.empty() ? empty_ : ws_slots_.front();
      for (std::uint64_t i = 0; i < bytes; ++i) {
        out[i] = joined.empty() ? std::byte{0}
                                : joined[static_cast<std::size_t>(i) % joined.size()];
      }
    });
  }
  void drain() override {
    for (int i = 0; i < 1000000 && !ops_.empty(); ++i) {
      pump();
    }
    if (!ops_.empty()) {
      violate("W6: drain with unfinished ops (structural deadlock)");
    }
    pump();
    if (live_tickets_ != 0) {
      violate("W6: drain with live tickets");
    }
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

 private:
  using Bytes = std::vector<std::byte>;

  struct TicketState {
    enum class Kind : std::uint8_t { kEvent, kHost };
    Kind kind = Kind::kEvent;
    int stream = 0;
    std::uint64_t seq_bound = 0;
    bool host_done = false;
    bool recorded = false;
  };
  struct Staged {
    Ticket ready;
    std::byte* dst = nullptr;
    Bytes data;
    std::uint64_t len = 0;
    bool delivered = false;
  };
  struct Reader {
    std::uint64_t submit_seq = 0;
    bool done = false;
  };
  struct Op {
    enum class Kind : std::uint8_t { kWrite, kIo, kGates, kRead, kPersist, kRelease };
    std::uint64_t submit_seq = 0;
    int stream = 0;
    std::uint64_t seq = 0;
    Kind kind = Kind::kRelease;
    std::uint64_t slot = 0;
    bool reads_ws = false;
    std::vector<std::pair<int, std::uint64_t>> deps;  // (stream, 完成到该 seq)
    bool completed = false;
    std::function<void(Op&)> execute;
    std::uint64_t stall_rounds = 0;
    std::string name;
  };
  struct LaneTask {
    int lane = -1;
    std::uint64_t rank = 0;
    std::uint32_t block_qubits = 0;
    codec::CodecParams requested;
    bool valid = false;
    bool guard_done = false;
    bool guard_submitted = false;
    bool compress_submitted = false;
    bool compress_done = false;
    bool zero_cert = false;
    std::uint64_t token = 0;
  };

  static constexpr int kWsStream = 100;

  int lane_stream(int lane) const {
    if (lane < 0 || lane >= cfg_.lanes) {
      throw std::invalid_argument("mock: lane out of range");
    }
    return 200 + lane;
  }

  void violate(const std::string& what) {
    if (!violated_) {
      violated_ = true;
      violation_ = what;
    }
    throw std::runtime_error("compqsim-test: mock violation: " + what);
  }

  static Bytes tag(char t, const Bytes& src) {
    Bytes out;
    out.push_back(std::byte{static_cast<unsigned char>(t)});
    out.insert(out.end(), src.begin(), src.end());
    out.push_back(std::byte{':'});
    return out;
  }

  void note_reader(const Op& op) {
    if (op.reads_ws) {
      slot_readers_[op.slot].push_back(Reader{op.submit_seq, false});
    }
  }
  void complete_reader(const Op& op) {
    if (!op.reads_ws) {
      return;
    }
    for (auto& rd : slot_readers_[op.slot]) {
      if (rd.submit_seq == op.submit_seq && !rd.done) {
        rd.done = true;
        return;
      }
    }
  }
  void check_write_rules(const Op& op) {
    if (op.kind == Op::Kind::kWrite) {
      for (const Reader& rd : slot_readers_[op.slot]) {
        if (!rd.done && rd.submit_seq < op.submit_seq) {
          violate("W1: slot write completed with earlier incomplete reader");
        }
      }
    }
    if (op.kind == Op::Kind::kGates) {
      for (const auto& [slot, readers] : slot_readers_) {
        static_cast<void>(slot);
        for (const Reader& rd : readers) {
          if (!rd.done && rd.submit_seq < op.submit_seq) {
            violate("W2: gates completed with earlier incomplete reader");
          }
        }
      }
    }
  }

  // ---- 提交 ----
  std::uint64_t submit(const std::string& name, int stream, Op::Kind kind,
                       std::uint64_t slot, bool reads_ws,
                       std::function<void(Op&)> execute) {
    Op op;
    op.submit_seq = ++submit_seq_;
    op.stream = stream;
    op.seq = ++stream_seq_[stream];
    op.kind = kind;
    op.slot = slot;
    op.reads_ws = reads_ws;
    op.execute = std::move(execute);
    op.name = name;
    if (auto it = pending_waits_.find(stream); it != pending_waits_.end()) {
      op.deps = it->second;
      pending_waits_.erase(it);
    }
    if (auto sit = cfg_.stalls.find(name); sit != cfg_.stalls.end()) {
      op.stall_rounds = static_cast<std::uint64_t>(sit->second);
    }
    note_reader(op);
    ops_.push_back(std::move(op));
    return ops_.back().seq;
  }
  void submit_ws(const std::string& name, Op::Kind kind, std::uint64_t slot,
                 std::function<void(Op&)> execute) {
    submit(name, kWsStream, kind, slot,
           kind == Op::Kind::kRead || kind == Op::Kind::kPersist, std::move(execute));
  }
  void submit_lane(const std::string& name, int lane, Op::Kind kind,
                   std::uint64_t slot, std::function<void(Op&)> execute) {
    submit(name, lane_stream(lane), kind, slot, kind == Op::Kind::kPersist,
           std::move(execute));
  }
  bool complete_encode_task(int lane, EncodedResult& out, bool raw) {
    LaneTask& task = lane_tasks_[lane_stream(lane)];
    if (raw) {
      out.meta.codec = codec::kCodecRaw;
      out.meta.amplitude_count =
          static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits);
      out.meta.payload_len = out.meta.amplitude_count * 16;
      out.meta.params = codec::RawParams{};
      out.length = out.meta.payload_len;
      out.lane = lane;
      out.ws_rank = task.rank;
      out.from_encoded_io = false;
      out.token = task.token;
      finish_encode_task(lane);
      return true;
    }
    const Bytes& io = lane_io_[static_cast<std::size_t>(lane)];
    out.meta.codec = codec::kCodecHipSZp;
    out.meta.amplitude_count =
        static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits);
    out.meta.payload_len = static_cast<std::uint32_t>(io.size() + 1);
    out.meta.params = task.requested;
    out.length = out.meta.payload_len;
    out.lane = lane;
    out.ws_rank = task.rank;
    out.from_encoded_io = true;
    out.token = task.token;
    finish_encode_task(lane);
    return true;
  }
  void finish_encode_task(int lane) {
    lane_busy_[lane_stream(lane)] = false;
    lane_tasks_[lane_stream(lane)].valid = false;
  }
  void consume_result_lane(int lane) {
    // token 消费记账(通道作用域):重复 persist 由结果校验路径拒绝,
    // mock 以 in-flight 编码任务结束为准。
    static_cast<void>(lane);
  }

  // ---- 票据记录/等待 ----
  Ticket record_new_on(int stream) {
    Ticket t = ticket_create();
    record_on(t, stream);
    return t;
  }
  void record_on(Ticket t, int stream) {
    auto it = tickets_.find(t.opaque);
    if (it == tickets_.end()) {
      violate("record on unknown ticket");
      return;
    }
    if (it->second.recorded) {
      violate("double record on ticket");
      return;
    }
    it->second.recorded = true;
    it->second.stream = stream;
    it->second.seq_bound = stream_seq_[stream];
  }
  void wait_stream(Ticket t, int stream) {
    const auto it = tickets_.find(t.opaque);
    if (it == tickets_.end() || !it->second.recorded) {
      violate("W4: wait on unrecorded/unknown ticket");
      return;
    }
    pending_waits_[stream].emplace_back(it->second.stream, it->second.seq_bound);
  }
  bool stream_upto(int stream, std::uint64_t seq_bound) const {
    // 该流上 seq ≤ seq_bound 的操作是否全部完成。
    for (const Op& op : ops_) {
      if (op.stream == stream && op.seq <= seq_bound && !op.completed) {
        return false;
      }
    }
    return true;
  }

  // ---- 推进泵:按模式完成一个可完成操作 ----
  void pump() {
    for (int budget = 0; budget < 64; ++budget) {
      std::vector<std::size_t> candidates;
      for (std::size_t i = 0; i < ops_.size(); ++i) {
        const Op& op = ops_[i];
        if (op.completed || op.stall_rounds > 0) {
          continue;
        }
        bool ready = true;
        // 同流 FIFO:本流更早的操作必须已完成(设备流的提交序语义)。
        if (op.seq > 1 && !stream_upto(op.stream, op.seq - 1)) {
          ready = false;
        }
        for (const auto& [dep_stream, dep_seq] : op.deps) {
          if (!stream_upto(dep_stream, dep_seq)) {
            ready = false;
            break;
          }
        }
        if (ready) {
          candidates.push_back(i);
        }
      }
      if (candidates.empty()) {
        for (Op& op : ops_) {
          if (op.stall_rounds > 0) {
            --op.stall_rounds;
          }
        }
        return;
      }
      std::size_t pick = candidates.front();
      switch (cfg_.order) {
        case Order::kFifo:
          pick = candidates.front();
          break;
        case Order::kLaneFirst:
          for (std::size_t c : candidates) {
            if (ops_[c].stream != kWsStream) {
              pick = c;
              break;
            }
          }
          break;
        case Order::kRandom:
        case Order::kStalled:
          pick = candidates[rng_() % candidates.size()];
          break;
      }
      Op& op = ops_[pick];
      op.completed = true;
      check_write_rules(op);
      op.execute(op);
      complete_reader(op);
      ops_.erase(ops_.begin() + static_cast<std::ptrdiff_t>(pick));
    }
  }

  Config cfg_;
  RunStats stats_;
  std::vector<Bytes> ws_slots_;
  Bytes decode_io_;
  std::vector<Bytes> lane_io_;
  std::uint64_t valid_amps_ = 0;
  std::uint64_t gate_batches_ = 0;
  std::uint64_t encode_seq_ = 0;
  std::uint64_t submit_seq_ = 0;
  std::uint64_t ticket_id_ = 0;
  std::size_t live_tickets_ = 0;
  std::size_t in_flight_uploads_ = 0;
  std::size_t upload_pending_stalls_ = 0;
  std::map<std::uint64_t, TicketState> tickets_;
  std::map<int, std::vector<std::pair<int, std::uint64_t>>> pending_waits_;
  std::map<int, std::uint64_t> stream_seq_;
  std::map<int, bool> lane_busy_;
  std::map<int, std::uint64_t> lane_token_;
  std::map<std::uint64_t, std::vector<Reader>> slot_readers_;
  std::vector<Staged> staged_;
  std::vector<Op> ops_;
  std::map<int, LaneTask> lane_tasks_;
  std::mt19937_64 rng_;
  bool violated_ = false;
  std::string violation_;
  Bytes empty_;
};

}  // namespace compqsim::test
