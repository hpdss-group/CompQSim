// Included in real_codec after the existing label, packing and moment kernels.
struct LocalGridChoice {
  unsigned slot = 0;
  float bound = 0.f;
  real_pfpl::Block shape{};
  Initial moments{};
};

constexpr unsigned max_local_grid_blocks = 4;

struct LocalGridBatch {
  LocalGridChoice choices[max_local_grid_blocks]{};
  unsigned count = 0;

  const LocalGridChoice* find(unsigned slot) const {
    for (unsigned i = 0; i < count; ++i)
      if (choices[i].slot == slot) return choices + i;
    return nullptr;
  }
};

class LocalGridWorkspace {
 public:
  explicit LocalGridWorkspace(unsigned capacity)
      : capacity(capacity), labels(capacity * kIn), chunks(capacity * real_pfpl::kChunksPerBlock),
        size(capacity), scratch(capacity * real_pfpl::kBlockBytes), packet(capacity * real_pfpl::kStride),
        measured(capacity) {}

  static std::uint64_t device_bytes(unsigned capacity) {
    return capacity * (kIn * sizeof(unsigned) + real_pfpl::kChunksPerBlock * sizeof(real_pfpl::Chunk) +
        sizeof(real_pfpl::Block) + real_pfpl::kBlockBytes + real_pfpl::kStride + sizeof(Initial));
  }

  const unsigned capacity;
  pinned::Device<unsigned> labels;
  pinned::Device<real_pfpl::Chunk> chunks;
  pinned::Device<real_pfpl::Block> size;
  pinned::Device<byte> scratch, packet;
  pinned::Device<Initial> measured;
};

inline double local_grid_allowance(Initial total, Initial selected, NativeStructureCodec::Offer offer,
                                   double residual_allowance) {
  const double other_e = std::max(0., total.m.e - selected.m.e);
  if (offer.residual_cap >= 0.L) return residual_allowance - other_e;
  const double other_q = std::max(0., total.m.q - selected.m.q);
  const double lo = std::max(0., offer.norm_lo * total.n - other_q);
  const double hi = offer.norm_hi * total.n - other_q;
  if (!(hi > 0. && hi >= lo)) return 0.;
  const double target = std::clamp(selected.n, lo, hi);
  const double radial = std::sqrt(target) - std::sqrt(selected.n);
  return offer.direction * (other_q + target) - other_e - radial * radial;
}

inline LocalGridChoice nominate_local_grid(const std::vector<Initial>& existing, unsigned blocks,
                                           Initial total, NativeStructureCodec::Offer offer, float bound) {
  LocalGridChoice selected{};
  double best_added_bits = std::numeric_limits<double>::infinity();
  const double residual_allowance = offer.residual_cap >= 0.L ? real_residual_allowance(offer, total.n) : 0.;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto& current = existing[i];
    if (!(current.n > 0. && current.m.e > 0. && current.active)) continue;
    const double allowance = local_grid_allowance(total, current, offer, residual_allowance);
    if (!(allowance > 0.)) continue;
    // The first estimate uses the existing uniform-cell model. The second
    // preserves the observed local error scale when the initial model was poor.
    const double modeled = std::sqrt(3. * allowance / static_cast<double>(current.active));
    const double observed = double(bound) * std::sqrt(allowance / current.m.e);
    const double proposal = std::min({modeled, observed, double(std::nextafter(bound, 0.f))});
    float narrower = 0.f;
    if (!normalize_bound(proposal, narrower) || !(narrower < bound) ||
        !label_range(current.n, narrower)) continue;
    const double added_bits = double(current.active) * std::log2(double(bound) / narrower);
    if (added_bits >= best_added_bits) continue;
    best_added_bits = added_bits;
    selected.slot = i;
    selected.bound = narrower;
  }
  return selected;
}

inline double modeled_grid_bytes(const Initial& old, float before, float after) {
  return double(old.active) * std::log2(double(before) / after) / 8.;
}

inline LocalGridBatch nominate_multi_grid(const std::vector<Initial>& existing, unsigned blocks,
                                         Initial total, NativeStructureCodec::Offer offer, float bound,
                                         const LocalGridChoice& single) {
  LocalGridBatch best{};
  double best_cost = std::numeric_limits<double>::infinity();
  if (single.bound) {
    best.choices[0] = single;
    best.count = 1;
    best_cost = modeled_grid_bytes(existing[single.slot], bound, single.bound);
  }
  const bool common_gain = offer.residual_cap >= 0.L;
  const double residual_allowance = common_gain ? real_residual_allowance(offer, total.n) : 0.;
  const double direction_debt = common_gain ? 0. : std::max(0., total.m.e - offer.direction * total.m.q);
  const double correction = common_gain ? 0. :
      std::clamp(total.m.q, offer.norm_lo * total.n, offer.norm_hi * total.n) - total.m.q;
  LocalGridBatch prefix{};
  Initial selected{};
  for (unsigned count = 1; count <= std::min(blocks, max_local_grid_blocks); ++count) {
    unsigned slot = blocks;
    double best_return = 0.;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& old = existing[i];
      if (!(old.n > 0. && old.m.e > 0. && old.active) || prefix.find(i)) continue;
      // Model E(s)=E*s^2 after tightening the step by a factor s.
      // Only the legacy corridor also needs a model of Q(s)-N.
      const double drift = old.m.q - old.n;
      const double angular = direction_debt
          ? std::max(0., 2. * old.m.e - offer.direction * drift) / direction_debt : 0.;
      const double radial = correction ? std::max(0., -drift / correction) : 0.;
      const double saving = common_gain ? 2. * old.m.e : angular + radial;
      const double per_byte = saving / double(old.active);
      if (per_byte <= best_return) continue;
      best_return = per_byte;
      slot = i;
    }
    if (slot == blocks) break;
    prefix.choices[prefix.count++].slot = slot;
    selected = add(selected, existing[slot]);
    if (count < 2) continue;
    const double available = local_grid_allowance(total, selected, offer, residual_allowance);
    if (!(available > 0.)) continue;
    // Under the rate model, giving each active coefficient equal residual
    // allowance minimizes total added bits at fixed E. Cap at the old pitch.
    const double per_active = available / double(selected.active);
    double cost = 0.;
    bool valid = true;
    for (unsigned i = 0; i < prefix.count; ++i) {
      auto& plan = prefix.choices[i];
      const auto& old = existing[plan.slot];
      const double modeled = std::sqrt(3. * per_active);
      const double observed = double(bound) * std::sqrt(per_active * double(old.active) / old.m.e);
      const double tighter = std::min({modeled, observed, double(std::nextafter(bound, 0.f))});
      if (!normalize_bound(tighter, plan.bound) || !(plan.bound < bound) || !label_range(old.n, plan.bound)) {
        valid = false;
        break;
      }
      cost += modeled_grid_bytes(old, bound, plan.bound);
    }
    if (valid && cost < best_cost) {
      best = prefix;
      best_cost = cost;
    }
  }
  return best;
}

inline Initial with_local_grid(const std::vector<Initial>& existing, unsigned blocks,
                              const LocalGridBatch& repair) {
  Initial total{};
  for (unsigned i = 0; i < blocks; ++i) {
    const auto* local = repair.find(i);
    total = add(total, local ? local->moments : existing[i]);
  }
  return total;
}

template<class State>
bool measure_local_grid(State& p, const float2* source, float* real, unsigned blocks,
                        RealPreview& candidate, LocalGridBatch& repair) {
  auto& workspace = *p.real_local_grid;
  if (!repair.count) return false;
  if (repair.count > 1) {
    ++p.real_stats.grid_multi_tried;
    p.real_stats.grid_multi_blocks += repair.count;
  }
  for (unsigned j = 0; j < repair.count; ++j) {
    const auto& local = repair.choices[j];
    const auto offset = std::size_t(local.slot) * kIn;
    auto* labels = workspace.labels.data + std::size_t(j) * kIn;
    hipLaunchKernelGGL(gather_labels, dim3(real_pfpl::kChunksPerBlock), dim3(TPB), 0, p.queue,
                       source + offset, real + offset, labels, local.bound);
    real_pfpl::pack_labels(real + offset, labels, 1, local.bound,
                      workspace.scratch.data + std::size_t(j) * real_pfpl::kBlockBytes,
                      workspace.chunks.data + std::size_t(j) * real_pfpl::kChunksPerBlock,
                      workspace.size.data + j, workspace.packet.data + std::size_t(j) * real_pfpl::kStride, p.queue);
  }
  for (unsigned j = 0; j < repair.count; ++j) {
    const auto& local = repair.choices[j];
    const auto offset = std::size_t(local.slot) * kIn;
    auto* labels = workspace.labels.data + std::size_t(j) * kIn;
    auto* chunks = workspace.chunks.data + std::size_t(j) * real_pfpl::kChunksPerBlock;
    hipLaunchKernelGGL(measure<false>, dim3(1), dim3(threads), 0, p.queue,
                       source + offset, real + offset, labels, chunks, workspace.size.data + j,
                       local.bound, workspace.measured.data + j, nullptr);
  }
  pinned::check(hipGetLastError());
  real_pfpl::Block shapes[max_local_grid_blocks]{};
  Initial moments[max_local_grid_blocks]{};
  p.get(shapes, workspace.size.data, repair.count);
  p.get(moments, workspace.measured.data, repair.count);
  p.wait();
  for (unsigned j = 0; j < repair.count; ++j) {
    if (shapes[j].kind != real_pfpl::native_block) {
      ++p.real_stats.grid_nonwire;
      return false;
    }
    repair.choices[j].shape = shapes[j];
    repair.choices[j].moments = moments[j];
  }
  const auto combined = with_local_grid(p.host_totals, blocks, repair);
  if (!real_accepts(combined, p.offer)) return false;
  p.real_stats.grid_multi_feasible += repair.count > 1;
  for (unsigned j = 0; j < repair.count; ++j) {
    const auto& local = repair.choices[j];
    const auto old = p.host_sizes[local.slot];
    const auto old_bytes = old.stored + (old.kind == real_pfpl::zero_block ? 0u : pinned::kParameterBytes);
    const auto new_bytes = local.shape.stored + pinned::kParameterBytes;
    candidate.bytes = candidate.bytes - old_bytes + new_bytes;
  }
  candidate.total = combined;
  return true;
}

template<class State, class Worthwhile>
bool try_local_grid(State& p, const float2* source, float* real, unsigned blocks, float bound,
                    RealPreview& candidate, LocalGridBatch& repair, const Worthwhile& worthwhile) {
  const auto single = nominate_local_grid(p.host_totals, blocks, candidate.total, p.offer, bound);
  if (!p.real_grid_after_single) {
    if (p.real_local_grid->capacity > 1) {
      repair = nominate_multi_grid(p.host_totals, blocks, candidate.total, p.offer, bound, single);
    } else if (single.bound) {
      repair.choices[0] = single;
      repair.count = 1;
    }
    p.real_stats.grid_tried += repair.count > 0;
    const bool passed = measure_local_grid(p, source, real, blocks, candidate, repair);
    p.real_stats.grid_feasible += passed;
    return passed;
  }

  // Keep the original proposal whenever its measured window actually wins.
  // A later multi-block trial starts from the unchanged original moments.
  const auto original = candidate;
  bool single_passed = false;
  if (single.bound) {
    repair.choices[0] = single;
    repair.count = 1;
    ++p.real_stats.grid_tried;
    single_passed = measure_local_grid(p, source, real, blocks, candidate, repair);
    if (single_passed && worthwhile(candidate.bytes)) {
      ++p.real_stats.grid_feasible;
      return true;
    }
    candidate = original;
  }
  repair = nominate_multi_grid(p.host_totals, blocks, original.total, p.offer, bound, {});
  if (repair.count) {
    if (!single.bound) {
      ++p.real_stats.grid_tried;
      ++p.real_stats.grid_after_missing;
    } else if (single_passed) {
      ++p.real_stats.grid_after_rate;
    } else {
      ++p.real_stats.grid_after_quality;
    }
  }
  const bool passed = measure_local_grid(p, source, real, blocks, candidate, repair);
  p.real_stats.grid_feasible += single_passed || passed;
  return passed;
}

template<class State>
void install_local_grid(State& p, const LocalGridBatch& repair) {
  auto& workspace = *p.real_local_grid;
  for (unsigned j = 0; j < repair.count; ++j) {
    const auto& local = repair.choices[j];
    const auto* packet = workspace.packet.data + std::size_t(j) * real_pfpl::kStride;
    pinned::check(hipMemcpyAsync(p.nested.data + std::size_t(local.slot) * real_pfpl::kStride,
                                packet, local.shape.stored, hipMemcpyDeviceToDevice, p.queue));
    p.host_sizes[local.slot] = local.shape;
    p.host_totals[local.slot] = local.moments;
  }
  ++p.real_stats.grid_kept;
  p.real_stats.grid_multi_kept += repair.count > 1;
  p.real_stats.grid_multi_kept_blocks += repair.count > 1 ? repair.count : 0u;
}
