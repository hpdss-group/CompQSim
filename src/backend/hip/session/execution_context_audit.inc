// HipExecutionContext 分节片段:同步、门组审计能量与统计访问。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
  void synchronize() override {
    flush_packet_copies();
    {
      auto& gh = stats_.gate_plan_hits;
      gh.phase += gate_plan_hits_[backend::hip::kHitPhase].exchange(0, std::memory_order_relaxed);
      gh.permutation += gate_plan_hits_[backend::hip::kHitPermutation].exchange(0, std::memory_order_relaxed);
      gh.counted += gate_plan_hits_[backend::hip::kHitCounted].exchange(0, std::memory_order_relaxed);
      gh.axial += gate_plan_hits_[backend::hip::kHitAxial].exchange(0, std::memory_order_relaxed);
      gh.plain += gate_plan_hits_[backend::hip::kHitPlain].exchange(0, std::memory_order_relaxed);
      gh.mapped += gate_plan_hits_[backend::hip::kHitMapped].exchange(0, std::memory_order_relaxed);
      gh.duo += gate_plan_hits_[backend::hip::kHitDuo].exchange(0, std::memory_order_relaxed);
      gh.perm_mix += gate_plan_hits_[backend::hip::kHitPermMix].exchange(0, std::memory_order_relaxed);
      gh.single += gate_plan_hits_[backend::hip::kHitSingle].exchange(0, std::memory_order_relaxed);
    }
    if constexpr (kProfiling) {
      if (device_window_open_)
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
    }
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    if (staging_) static_cast<void>(staging_->poll_all_downloads());
    if constexpr (kProfiling) {
      if (device_window_open_) {
        float elapsed = 0.0f;
        hip_check(hipEventElapsedTime(&elapsed, device_start_, device_end_), "hipEventElapsedTime");
        stats_.device_ms += double(elapsed);
        device_window_open_ = false;
      }
      stats_.host_submit_ms = host_submit_ms_;
    }
  }

  void audit_begin_gate_group() override {
    if (!norm_audit_ || audit_gate_pending_) return;
    audit_gate_before_ = audit_energy(ws_valid_amplitudes_, banks_->submission_stream());
    audit_gate_pending_ = true;
  }
  void audit_end_gate_group() override {
    if (!norm_audit_ || !audit_gate_pending_) return;
    const double after = audit_energy(ws_valid_amplitudes_, stream_);
    audit_gate_pending_ = false;
    if (std::isfinite(audit_gate_before_) && audit_gate_before_ >= 0.0)
      audit_stage_gate_before_energy_ += audit_gate_before_;
    if (std::isfinite(after) && after >= 0.0)
      audit_stage_gate_after_energy_ += after;
  }
  void audit_take_gate_energies(double& before, double& after) override {
    before = audit_stage_gate_before_energy_;
    after = audit_stage_gate_after_energy_;
    audit_stage_gate_before_energy_ = 0.0;
    audit_stage_gate_after_energy_ = 0.0;
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

