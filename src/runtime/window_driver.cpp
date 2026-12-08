#include "runtime/window_driver.hpp"
#include "runtime/native_gate_trace.hpp"
#include "compression/unified_window_budget.hpp"
#include "state/orbit_alias_owner.hpp"
#include "runtime/native_orbit_schedule.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "compression/compensated_response.hpp"
#include "compression/compensated_sum.hpp"
#include "compression/dynamic_lambda.hpp"
#include "compression/fidelity_policy.hpp"
#include "compression/invalid_recovery.hpp"
#include "compression/norm_gain.hpp"
#include "compression/terminal_gain_target.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/plan_validation.hpp"
#include "profile_clock.hpp"
#include "runtime/distribution.hpp"
#include "runtime/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "runtime/stage_transaction.hpp"
#include "runtime/tail_search.hpp"
#include "runtime/quality_gate.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_scheduler.hpp"
#include "spin_backoff.hpp"


#if COMPQSIM_HAS_HIP
extern "C" void compqsim_final_proof_begin(std::size_t stage, unsigned attempt);
#endif

namespace compqsim {
namespace {

bool budget_stage_enabled(const Options& options, int ranks, unsigned block_qubits) {
  const auto enabled = [](const char* key) {
    const auto* value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
  };
  if (ranks != 1 || block_qubits != 16 ||
      options.codec != compression::kCodecPFPLRaw ||
      options.fidelity_strategy != FidelityStrategy::kRss ||
      options.fidelity_layout != FidelityLayout::kInterleaved ||
      !enabled("COMPQSIM_PFPL_BUDGET_ONLY") || !enabled("COMPQSIM_PFPL_BUDGET_STAGE_CONTROL"))
    return false;
  if (enabled("COMPQSIM_PFPL_DIRECT"))
    throw std::invalid_argument("budget stage control cannot share the legacy PFPL direct anchor");
  if (!enabled("COMPQSIM_PFPL_TEMPLATE_BUDGET_QUOTE") ||
      !enabled("COMPQSIM_PFPL_BUDGET_NEAR_REAL"))
    throw std::invalid_argument("budget stage control requires budget template quotes and near-real grids");
  return true;
}



bool certified_commit_requested() {
  const auto* value = std::getenv("COMPQSIM_UNIFIED_CERTIFIED_COMMIT");
  return value && std::strcmp(value, "1") == 0;
}

bool certified_retirement_requested() {
  const auto* value = std::getenv("COMPQSIM_UNIFIED_CERTIFIED_RETIRE");
  return value && std::strcmp(value, "1") == 0;
}

struct CertifiedStageLimits {
  long double direction=0.L, slope=0.L, lo=1.L, hi=1.L;

  bool read(const ExecutionContext& context) {
    return context.unified_guarded_stage_state(direction,slope,lo,hi);
  }
};

// Use the final serialized candidate's existing moments. No codec rerun or
// validation decode is needed. The old quality gate still audits the same
// packet in this single-rank pilot and supplies the unchanged ledger values.
bool certified_stage_packet(const CertifiedStageLimits& limits,
                            const compression::TrialProposal& proposal,
                            const compression::StageQuality& raw) {
  namespace uw = compression::unified_window;
  uw::Moments moments;
  moments.add(raw.moments);
  if (!raw.valid || !uw::guarded_valid(moments) || !(moments.n>0.L)) return false;
  if (proposal.exact)
    return moments.n==moments.q && moments.error==0.L && raw.alpha==0. && raw.log_norm==0.;
  return uw::guarded_accepts(moments,limits.direction,limits.slope,limits.lo,limits.hi,0.L);
}

bool certified_stage_gain(const CertifiedStageLimits& limits,
                          const compression::StageQuality& raw, std::uint64_t amplitudes,
                          float applied_gain) {
  namespace uw = compression::unified_window;
  if (applied_gain==1.f) return true;
  if (!(std::isfinite(applied_gain) && applied_gain>=std::numeric_limits<float>::min())) return false;
  const long double g=applied_gain;
  const auto qlo=uw::moment_lower(raw.moments.o), qhi=uw::moment_upper(raw.moments.o);
  const auto nlo=uw::moment_lower(raw.moments.n), nhi=uw::moment_upper(raw.moments.n);
  const auto ehi=uw::moment_upper(raw.moments.e);
  const auto g2hi=uw::up(g*g);
  if (!(qlo>0.L && nlo>0.L)) return false;
  const long double fmax=std::numeric_limits<float>::max();
  if (!(uw::up(g2hi*qhi)<uw::down(fmax*fmax*.25L))) return false;

  // A deliberately loose bound on scaling roundoff and subnormal flushing.
  // min(1,Q) <= sqrt(Q), and sqrt(2*amplitudes) <= 2*amplitudes.
  const auto scaled_norm=uw::down(g*std::min(1.L,qlo));
  if (!(scaled_norm>0.L)) return false;
  const auto flush=uw::up(2.L*amplitudes*uw::up(g+1.L)*std::numeric_limits<float>::min());
  const auto rho=uw::up(0x1p-24L+uw::up(flush/scaled_norm));
  if (!(rho>0.L && rho<.25L)) return false;
  const auto one_minus=uw::down(1.L-rho), one_plus=uw::up(1.L+rho);
  const auto beta_sine=uw::up(rho/one_minus);
  const auto pre_sine_squared=uw::up(ehi/qlo);
  if (!(pre_sine_squared<.25L)) return false;
  const auto rounding_sine_squared=uw::up(uw::up(2.L*beta_sine)+uw::up(beta_sine*beta_sine));
  const auto sine_squared=uw::up(pre_sine_squared+rounding_sine_squared);
  const auto scale_lo=uw::down(g*one_minus), scale_hi=uw::up(g*one_plus);
  const auto ratio_lo=uw::down(uw::down(uw::down(scale_lo*scale_lo)*qlo)/nhi);
  const auto ratio_hi=uw::up(uw::up(uw::up(scale_hi*scale_hi)*qhi)/nlo);
  const auto angular=uw::down(limits.slope-sine_squared);
  const auto target=uw::up(limits.slope-limits.direction);
  // The per-window band is also a certified upper cap for the stage norm.
  return angular>0.L && uw::down(ratio_lo*angular)>target && ratio_hi<=limits.hi;
}


compression::CompensatedResponse stage_common_gain(const compression::StageQuality& raw,
                                                    std::uint64_t amplitudes,
                                                    long double target) {
  compression::CompensatedResponse result;
  if (!raw.valid || !(raw.moments.n>0. && raw.moments.o>0.)) return result;
  const auto request=std::sqrt(target*raw.moments.n/raw.moments.o);
  if (!(request>=std::numeric_limits<float>::min() && request<=std::numeric_limits<float>::max()))
    return result;
  result.gain=compression::make_norm_gain_quality_for_gain(raw,amplitudes,static_cast<float>(request));
  if (result.gain.valid) {
    result.quality=compression::compensated_quality(result.gain);
    result.energy=raw.residual/raw.moments.o;
    result.valid=true;
  }
  return result;
}

bool certified_stage_common_gain(const CertifiedStageLimits& limits,
                                const compression::StageQuality& raw,
                                std::uint64_t amplitudes,float gain) {
  namespace uw=compression::unified_window;
  if (!std::isfinite(gain) || gain<std::numeric_limits<float>::min()) return false;
  const long double g=gain;
  const auto qlo=uw::moment_lower(raw.moments.o), qhi=uw::moment_upper(raw.moments.o);
  const auto nlo=uw::moment_lower(raw.moments.n), nhi=uw::moment_upper(raw.moments.n);
  if (!(nlo>0.L && qlo>0.L)) return false;
  const long double fmax=std::numeric_limits<float>::max();
  if (!(uw::up(uw::up(g*g)*qhi)<uw::down(fmax*fmax*.25L))) return false;
  // Real FP32 products are evaluated only on reload or final result access.
  // Bound their perturbation with the same flush guard as the original audit.
  const auto scaled_norm=uw::down(g*std::min(1.L,qlo));
  if (!(scaled_norm>0.L)) return false;
  const auto flush=uw::up(2.L*amplitudes*uw::up(g+1.L)*std::numeric_limits<float>::min());
  const auto rho=g==1.L ? 0.L : uw::up(0x1p-24L+uw::up(flush/scaled_norm));
  if (!(rho>=0.L && rho<.25L)) return false;
  const auto scale_lo=uw::down(g*uw::down(1.L-rho)), scale_hi=uw::up(g*uw::up(1.L+rho));
  const auto ratio_lo=uw::down(uw::down(uw::down(scale_lo*scale_lo)*qlo)/nhi);
  const auto ratio_hi=uw::up(uw::up(uw::up(scale_hi*scale_hi)*qhi)/nlo);
  const auto beta=uw::up(rho/uw::down(1.L-rho));
  const auto padded_sine_sq=uw::up(uw::up(uw::moment_upper(raw.moments.e)/nlo)+
                                       uw::up(uw::up(2.L*beta)+uw::up(beta*beta)));
  const auto angular=uw::down(limits.slope-padded_sine_sq);
  return ratio_hi<=limits.hi && angular>0.L &&
      uw::down(ratio_lo*angular)>uw::up(limits.slope-limits.direction);
}

bool source_retirement_enabled() {
  const auto* value = std::getenv("COMPQSIM_UNIFIED_RETIRE_SOURCE");
  return value && std::strcmp(value, "1") == 0;
}

// Each original packet has its direct use plus one use for every alias that
// reloads it. An already prefetched group retains its counts until its window
// finishes, including the device read fence in GroupOperation.
class SourceRetirement {
 public:
  explicit SourceRetirement(CompressedState& state)
      : state_(state), remaining_(state.layout().num_blocks(), 1),
        initial_blocks_(state.held_count()) {
    if (initial_blocks_ != remaining_.size())
      throw std::logic_error("source retirement requires a complete single-rank input");
    state_.for_each_held([&](BlockId id, const compression::CompressedBlock& block) {
      if (block.meta.codec == compression::kCodecOrbitAlias) {
        const auto& owner = orbit_alias_owner(block, state_);
        auto& reads = remaining_.at(owner.id);
        if (owner.id == id || reads == std::numeric_limits<std::uint32_t>::max())
          throw std::logic_error("invalid orbit dependency in source retirement");
        ++reads;
        ++expected_alias_reads_;
      }
    });
  }

  void consume(BlockId id) {
    const auto& block = state_.read_held(id);
    if (block.meta.codec == compression::kCodecOrbitAlias) {
      const auto owner = std::get<compression::OrbitAliasParams>(block.meta.params).owner;
      release_read(owner);
      ++alias_reads_;
    } else if (remaining_.at(id) > 1) {
      ++alias_owners_deferred_;
    }
    release_read(id);
  }

  void finish_window(bool prefetched) {
    if (prefetched) ++prefetched_windows_;
    if (++windows_ == 1) first_window_blocks_ = retired_blocks_;
  }

  void finish_stage(std::size_t stage) {
    if (state_.held_count() != 0 || retired_blocks_ != initial_blocks_ ||
        alias_reads_ != expected_alias_reads_)
      throw std::logic_error("source retirement left unconsumed packets");
    std::fprintf(stderr, "UNIFIED_SOURCE_RETIRED stage=%zu windows=%llu blocks=%llu "
                         "payload_bytes=%llu first_window_blocks=%llu old_blocks=0 "
                         "alias_reads=%llu alias_owners_deferred=%llu prefetched_windows=%llu\n",
                 stage, static_cast<unsigned long long>(windows_),
                 static_cast<unsigned long long>(retired_blocks_),
                 static_cast<unsigned long long>(retired_payload_),
                 static_cast<unsigned long long>(first_window_blocks_),
                 static_cast<unsigned long long>(alias_reads_),
                 static_cast<unsigned long long>(alias_owners_deferred_),
                 static_cast<unsigned long long>(prefetched_windows_));
  }

 private:
  void release_read(BlockId id) {
    auto& reads = remaining_.at(id);
    if (reads == 0) throw std::logic_error("source packet read retired twice");
    if (--reads == 0) {
      retired_payload_ += state_.read_held(id).meta.payload_len;
      state_.retract(id);
      ++retired_blocks_;
    }
  }

  CompressedState& state_;
  std::vector<std::uint32_t> remaining_;
  std::uint64_t initial_blocks_, retired_blocks_ = 0, retired_payload_ = 0;
  std::uint64_t windows_ = 0, first_window_blocks_ = 0;
  std::uint64_t expected_alias_reads_ = 0, alias_reads_ = 0, alias_owners_deferred_ = 0;
  std::uint64_t prefetched_windows_ = 0;
};

bool pfpl_direct_enabled(const Options& options) {
  const auto* value = std::getenv("COMPQSIM_PFPL_DIRECT");
  if (!value || std::strcmp(value, "1") != 0) return false;
  if (options.codec != compression::kCodecPFPLRaw ||
      options.fidelity_strategy != FidelityStrategy::kRss ||
      options.fidelity_layout != FidelityLayout::kInterleaved)
    throw std::invalid_argument("direct PFPL error control requires PFPLRaw RSS-AOS");
  return true;
}

bool pfpl_capture_enabled(const Options& options, int ranks) {
  const auto* file = std::getenv("COMPQSIM_PFPL_CAPTURE_FILE");
  if (!file || !*file) return false;
  if (ranks != 1 || options.codec != compression::kCodecPFPLRaw ||
      options.fidelity_layout != FidelityLayout::kInterleaved)
    throw std::invalid_argument("PFPL stage-2 capture requires single-rank PFPLRaw AoS");
  return true;
}

struct PfplDirectAnchor {
  double relative_l2 = 0.0;
  double factor = 0.0;

  double target_squared(const compression::TrialProposal& proposal) const {
    if (proposal.exact || !(relative_l2 > 0.0) || !(factor > 0.0)) return 0.0;
    const long double scaled = static_cast<long double>(relative_l2) * proposal.factor / factor;
    const long double squared = scaled * scaled;
    if (!std::isfinite(squared) || squared > std::numeric_limits<double>::max()) return 0.0;
    return static_cast<double>(squared);
  }

  void commit(const compression::TrialProposal& proposal,
              const compression::StageQuality& raw_quality) {
    if (!proposal.exact && raw_quality.valid && raw_quality.relative_l2 > 0.0 &&
        std::isfinite(raw_quality.relative_l2) && proposal.factor > 0.0 &&
        std::isfinite(proposal.factor)) {
      relative_l2 = raw_quality.relative_l2;
      factor = proposal.factor;
    } else {
      *this = {};
    }
  }
};

enum class PfplNormAblation { kStock, kAlways, kOff };

PfplNormAblation pfpl_norm_ablation(const std::string& codec) {
  const auto* value = std::getenv("COMPQSIM_PFPL_NORM_ABLATION");
  if (!value || !*value) return PfplNormAblation::kStock;
  if (codec != compression::kCodecPFPLRaw)
    throw std::invalid_argument("PFPL norm ablation requires the PFPLRaw codec");
  if (std::strcmp(value, "always") == 0) return PfplNormAblation::kAlways;
  if (std::strcmp(value, "off") == 0) return PfplNormAblation::kOff;
  throw std::invalid_argument("COMPQSIM_PFPL_NORM_ABLATION must be 'always' or 'off'");
}

namespace {
// Constrain every window with the same projection and the same radial band.
// A window offers actual encoded moments to the unmodified stage ledger.
struct PairOffer {
  double direction, norm_lo, norm_hi;
};


// For RSS angles in [0, pi/2], sin(sqrt(t))^2 is concave with f(0)=0.
// Thus cos(hypot(used, alpha))^2 >= cos(used)^2 - sin(alpha)^2.
// The sufficient stage debit is E <= W*Q - T*N. Its components add over
// disjoint windows. This pilot keeps the existing floating stage audit.
void configure_unified_affine(ExecutionContext& context,
                              const compression::ErrorController& controller,
                              const compression::TrialProposal& proposal,
                              const PairOffer& offer) {
  if (!compression::unified_window::affine_requested() || proposal.exact) {
    context.configure_unified_affine(0.L,0.L);
    return;
  }
  namespace uw = compression::unified_window;
  if (uw::guarded_requested()) {
    const long double u=controller.used_angle(), lower=controller.used_log_norm_lower(),
        upper=controller.used_log_norm_upper(), delta=proposal.delta;
    if (!(u>=0.L && u<=.5L && std::abs(lower)<=.5L && std::abs(upper)<=.5L &&
          delta>=0.L && delta<1.L))
      throw std::logic_error("guarded affine stage lies outside the coefficient domain");
    const auto u2=u*u;
    // cos(u)^2 alternating expansion ending at its negative sixth-degree term.
    auto w=uw::down(1.L-u2+u2*u2*(1.L/3.L-2.L*u2/45.L)-uw::coefficient_pad);
    auto t=uw::up((1.L-delta)*(uw::exp_polynomial(-lower)+uw::exp_tail(lower))+
                       uw::coefficient_pad);
    const auto upper_ratio=uw::down((1.L+delta)*(uw::exp_polynomial(-upper)-uw::exp_tail(upper))-
                                    uw::coefficient_pad);
    if (controller.strategy()==FidelityStrategy::kTriangle && u>0.L && w>t) {
      // For p=sin^2(alpha), cos^2(u+alpha) >= w-p-2*u*sqrt(p).
      // Bound 2*sqrt(p) by lambda+p/lambda. Any lambda>0 is valid;
      // choose it near the actual stage offer and retain an identity envelope.
      const auto lambda=std::min(std::sqrt(static_cast<long double>(offer.direction)),
                                 (w-t)/(2.L*u));
      if (!(lambda>0.L)) throw std::logic_error("triangle affine stage has no angle allowance");
      const auto scale=uw::up(1.L+uw::up(u/lambda));
      w=uw::down(uw::down(w-uw::up(u*lambda))/scale);
      t=uw::up(t/scale);
    }
    const auto direction=uw::down(w-t);
    if (!(direction>=0.L && w>direction && offer.norm_lo>0. &&
          offer.norm_lo<=1. && offer.norm_hi>=1. && offer.norm_hi<=upper_ratio))
      throw std::logic_error("guarded affine stage has no certified identity/norm envelope");
    context.configure_unified_affine(direction,w);
    std::fprintf(stderr,"UNIFIED_GUARDED_OFFER stage=%zu direction=%.17Lg slope=%.17Lg target=%.17Lg\n",
                 proposal.stage,direction,w,t);
    return;
  }
  const long double cosine = std::cos(static_cast<long double>(controller.used_angle()));
  const long double w = cosine*cosine;
  const long double t = (1.L-proposal.delta)*std::exp(
      -static_cast<long double>(controller.used_log_norm_lower()));
  // Guard against cancellation at the strict quality gate. This engineering
  // margin does not replace an outward-rounded certificate for retirement.
  const long double delta = w-t-64.L*std::numeric_limits<double>::epsilon();
  if (!(delta>=0.L && w>0.L && std::isfinite(w))) {
    context.configure_unified_affine(0.L,0.L);
    return;
  }
  context.configure_unified_affine(delta,w);
  std::fprintf(stderr,"UNIFIED_AFFINE_OFFER stage=%zu direction=%.17Lg slope=%.17Lg target=%.17Lg\n",
               proposal.stage,delta,w,t);
}

double unified_stage_ceiling(const compression::ErrorController& controller,
                            const PairOffer& offer) {
  // Guarded stages use their affine offer for all window pricing and debits.
  if (compression::unified_window::guarded_requested()) return offer.direction;
  static const bool enabled=[] {
    const auto* value=std::getenv("COMPQSIM_UNIFIED_STAGE_CEILING");
    return value && std::strcmp(value,"1")==0;
  }();
  if (!enabled || controller.proposal().exact || !(offer.direction>0.)) return offer.direction;

  // The stage controller is monotone in angle and in each adverse norm endpoint.
  compression::StageQuality quality;
  quality.moments.n=quality.moments.o=quality.moments.d_re=1.;
  quality.valid=true;
  quality.norm_interval=true;
  quality.log_norm_lower=std::nextafter(std::log(offer.norm_lo),-
      std::numeric_limits<double>::infinity());
  quality.log_norm_upper=std::nextafter(std::log(offer.norm_hi),
      std::numeric_limits<double>::infinity());
  const auto accepts=[&](double sin_squared) {
    quality.residual=sin_squared;
    quality.alpha=std::asin(std::sqrt(sin_squared));
    return controller.accepts(quality);
  };
  if (!accepts(offer.direction)) return offer.direction;
  double lower=offer.direction, upper=1.;
  for (unsigned i=0;i<48;++i) {
    const double midpoint=lower+(upper-lower)*.5;
    if (accepts(midpoint)) lower=midpoint;
    else upper=midpoint;
  }
  // Leave an interior buffer; the runtime retains its measured stage check.
  return std::max(offer.direction,std::nextafter(lower*(1.-1.e-6),0.));
}

PairOffer native_pair_offer(const Options& options, const compression::ErrorController& control,
                              compression::TrialProposal proposal, std::size_t stages,
                              double first_factor, bool tighten_norm = false) {
  if (proposal.exact) return {0.,1.,1.};
  const double loss = .99*options.fidelity_error_budget;
  const double lower = control.used_log_norm_lower();
  const double upper = control.used_log_norm_upper();
  const double used = control.used_angle();
  const double log_cos = std::log(std::cos(used));
  const auto remaining = stages-proposal.stage;
  const double current_room = lower+2.*log_cos-std::log1p(-proposal.delta);
  const double terminal_room = lower+2.*log_cos-std::log1p(-loss);
  const double upper_room = std::min(std::log1p(proposal.delta)-upper,
      (std::log1p(loss)-upper)/remaining);
  if (!(current_room > 0. && terminal_room > 0. && upper_room > 0.))
    return {0.,1.,1.};

  // Reserve up to one eighth of the smaller lower-overlap allowance for
  // negative raw norm drift. Positive drift does not buy directional credit.
  const double negative = .125*std::min(current_room,terminal_room/remaining);
  const double positive = .90*upper_room;
  const auto physical_cap = [&](double log_limit) {
    return std::acos(std::clamp(std::exp(.5*log_limit),0.,1.));
  };
  const double current = physical_cap(std::log1p(-proposal.delta)-lower+negative);
  const double terminal = physical_cap(std::log1p(-loss)-lower+remaining*negative);
  const double paced = std::min(std::asin(std::clamp(proposal.tau,0.,1.)),
      std::min(compression::remaining_angle_share(control.strategy(),current,used,1),
               compression::remaining_angle_share(control.strategy(),terminal,used,remaining)));
  const double retry = proposal.attempt ? std::min(1.,proposal.factor/first_factor) : 1.;
  const double sine = std::sin(.995*paced*retry);
  const double norm_retry = tighten_norm ? retry : 1.;
  return {sine*sine,std::exp(-norm_retry*negative),std::exp(norm_retry*positive)};
}
}  // namespace

std::array<double, 2> modeled_overlap_interval(
    const compression::ErrorController& controller,
    const compression::StageQuality& quality) {
  const double angle = compression::accumulated_angle(
      controller.strategy(), controller.used_angle(), quality.alpha);
  const double lower = quality.norm_interval ? quality.log_norm_lower : quality.log_norm;
  const double upper = quality.norm_interval ? quality.log_norm_upper : quality.log_norm;
  return {std::exp(controller.used_log_norm_lower() + lower) * std::pow(std::cos(angle), 2),
          std::exp(controller.used_log_norm_upper() + upper)};
}

[[noreturn]] void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

// 契约构建:窗口级期望集合核对 —— 与两构建一致的块数单计数互补,把
// "缺失/重复/意外块"具体化。期望集合来自调度快照 + 当前分布描述。
void verify_expected_block_set(const std::vector<compression::CompressedBlock>& blocks,
                               const std::set<BlockId>& expected, const char* stage) {
  std::set<BlockId> got;
  for (const auto& block : blocks) {
    if (!got.insert(block.id).second) {
      throw_protocol(std::string(stage) + ": duplicate block " + std::to_string(block.id));
    }
    if (expected.find(block.id) == expected.end()) {
      throw_protocol(std::string(stage) + ": unexpected block " + std::to_string(block.id));
    }
  }
  for (const BlockId id : expected) {
    if (got.find(id) == got.end()) {
      throw_protocol(std::string(stage) + ": missing block " + std::to_string(id));
    }
  }
}

// ---- 窗口输入流(③:源 = 当前分布描述,目的 = 组 executor)----

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:线格式到达的输入块数
  std::vector<communication::OutboundBlocks> outbound;  // 旧持有者 → executor
  std::vector<BlockId> sent_ids;  // 我作为旧持有者发出的块(发送完成后撤销)
  std::set<BlockId> local_input_ids;  // 源与 executor 都是我(不经线格式)
};

// 输入交换的发送意图与流量对价(单计数):
//   到达核对以 expected_arrivals 与交换后块数一致为准;缺哪块由随后
//   按组绑定的按 id 查找指出。发送意图持有指向本地持有块的非拥有指针:
//   begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me) {
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const int src = source.holder(id);
      if (src == me && executor == me) {
        if constexpr (kContractChecks) flow.local_input_ids.insert(id);
      } else if (src == me) {
        // 线格式从 Host 字节打包:Device 驻留块先降级(每块至多一次)。
        if (state.read_held(id).payload.tier == MemoryTier::kDevice) {
          state.host_materialize(id);
        }
        by_dst[executor].blocks.push_back(&state.read_held(id));
        flow.sent_ids.push_back(id);
      } else if (executor == me) {
        ++flow.expected_arrivals;  // 远端旧持有者发给我
      }
    }
  }
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// ---- 窗口准入(③口径:瞬态完整预约 + 执行后持久集中)----

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。
std::vector<std::uint64_t> transient_footprints(const BlockGroupIterator& it,
                                                const WindowSchedule& window,
                                                const StageDistribution& source,
                                                const CompressedState& state,
                                                std::uint64_t bpg,
                                                std::uint64_t capacity_bound, int me) {
  const std::uint64_t envelope = communication::kMessageHeaderSize +
                                 communication::kEnvelopePrefixSize + compression::kPlanarParamsBytes;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    std::uint64_t bytes = 0;
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (source.holder(id) == me) {
        bytes += state.read_held(id).meta.payload_len + envelope;  // 发送(实际)
      }
      if (executor == me) {
        bytes += capacity_bound + envelope;  // 接收(上界)或输出暂存
        if (source.holder(id) != me) {
          bytes += capacity_bound + envelope;  // 远端输入的接收
        }
      }
    }
    footprints.push_back(bytes);
  }
  return footprints;
}

// 每组执行后持久增量(executor 发布 / 旧持有者撤销,均按 capacity_bound
// 上界估算;负值计入后续组的余量)。
std::vector<std::int64_t> persistent_deltas(const BlockGroupIterator& it,
                                            const WindowSchedule& window,
                                            const StageDistribution& source,
                                            const CompressedState& state,
                                            std::uint64_t bpg,
                                            std::uint64_t capacity_bound, int me,
                                            bool transactional) {
  capacity_bound = memory::MemoryManager::round_capacity(capacity_bound);
  std::vector<std::int64_t> deltas;
  deltas.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    std::int64_t delta = 0;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool mine_now = state.is_held(id);
      if (executor == me) {
        // 发布:新块按上界;替换按增量(旧容量可能更小)。
        const std::int64_t held_cap =
            mine_now && !transactional ? static_cast<std::int64_t>(state.read_held(id).payload.capacity)
                                      : 0;
        delta += static_cast<std::int64_t>(capacity_bound) - held_cap;
      } else if (!transactional && source.holder(id) == me) {
        // 撤销:发出的旧记录释放。
        delta -= static_cast<std::int64_t>(state.read_held(id).payload.capacity);
      }
    }
    deltas.push_back(delta);
  }
  return deltas;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const std::vector<std::int64_t>& deltas,
                           std::uint64_t prefix_groups,
                           const Options& options, std::uint64_t host_only,
                           std::uint64_t pending_payload) {
  std::int64_t running = 0;
  for (std::size_t i = 0; i < prefix_groups; ++i) {
    running += deltas[i];
    if (running < 0) {
      running = 0;  // 撤销释放的容量即时可用
    }
  }
  const std::uint64_t after = static_cast<std::uint64_t>(running) + pending_payload;
  auto& manager = memory::MemoryManager::instance();
  std::uint64_t device_room = 0;
  if (manager.has_device_allocator(options.device_id)) {
    device_room =
        manager.device_usage(options.device_id, options.device_memory_budget_mb).room_bytes();
  }
  std::uint64_t host_room = std::numeric_limits<std::uint64_t>::max();
  if (options.host_memory_budget_mb != 0) {
    const std::uint64_t used = manager.host_usage().occupied_bytes();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    host_room = budget > used ? budget - used : 0;
  }
  if (host_only > host_room) return false;
  host_room -= host_only;
  const std::uint64_t total_room =
      device_room > std::numeric_limits<std::uint64_t>::max() - host_room
          ? std::numeric_limits<std::uint64_t>::max()
          : device_room + host_room;
  return after <= total_room;
}

// ---- 运行时观察点(仅测试/诊断消费;不进公开 API) ----
// COMPQSIM_RUNTIME_TRACE=<file>:事件行追加(每次事件独立 open+单次
// append write+close,行级原子;同一进程内的多个用例可各自启停 ——
// 不缓存 fd,避免先运行的无 trace 用例把 fd=-1 缓存给后续用例)。
// 未设置环境变量时仅一次 getenv 判断,其余零开销:
//   EXEC stage=<i> group=<g> rank=<r>      —— 本 rank 逻辑完成的组
//   ZSKIP stage=<i> group=<g> rank=<r>     —— 全零组跳过设备执行
//   ADMIT stage=<i> candidate=<c> admitted=<w> —— 窗口准入决策(仅 rank 0)
void trace_line(const char* path, const char* line, std::size_t n) {
  const int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  if (fd < 0) {
    return;
  }
  (void)::write(fd, line, n);
  (void)::close(fd);
}

void trace_group(const char* event, std::size_t stage_index, std::uint64_t group, int rank) {
  const char* path = std::getenv("COMPQSIM_RUNTIME_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[96];
  const int n = std::snprintf(buf, sizeof buf, "%s stage=%zu group=%llu rank=%d\n",
                              event, stage_index, static_cast<unsigned long long>(group), rank);
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
  }
}

void trace_admit(std::size_t stage_index, std::uint64_t candidate, std::uint64_t admitted) {
  const char* path = std::getenv("COMPQSIM_RUNTIME_TRACE");
  if (path == nullptr || *path == '\0') {
    return;
  }
  char buf[112];
  const int n = std::snprintf(buf, sizeof buf,
                              "ADMIT stage=%zu candidate=%llu admitted=%llu\n", stage_index,
                              static_cast<unsigned long long>(candidate),
                              static_cast<unsigned long long>(admitted));
  if (n > 0) {
    trace_line(path, buf, static_cast<std::size_t>(n));
  }
}

// ---- 组计算与本地发布(③:executor 即新持有者)----

// Shared input lookup for the current and prepared successor group.
using WindowInputs = std::map<BlockId, compression::CompressedBlock>;

std::vector<const compression::CompressedBlock*> group_input_blocks(
    const BlockGroupIterator& it, std::uint64_t group, std::uint64_t bpg,
    const WindowInputs& inputs, const CompressedState& state) {
  std::vector<const compression::CompressedBlock*> blocks;
  blocks.reserve(static_cast<std::size_t>(bpg));
  for (std::uint64_t r = 0; r < bpg; ++r) {
    const BlockId id = it.block_id(group, r);
    const auto found = inputs.find(id);
    blocks.push_back(found == inputs.end() ? &state.read_held(id) : &found->second);
  }
  return blocks;
}

bool all_zero_inputs(const std::vector<const compression::CompressedBlock*>& blocks) {
  return std::all_of(blocks.begin(), blocks.end(), [](const auto* block) {
    return block->meta.codec == compression::kCodecZero;
  });
}

// A window owns at most one group on this rank. Persistence and publication
// remain ordered even when the next admitted window supplies a second bank.
template<class PrepareWindow, class PrepareNext, class PollNext>
std::vector<compression::CompressedBlock> compute_window_groups(
    const Stage& stage, std::size_t stage_index, const StagePreparation& prep,
    const BlockGroupIterator& it, const WindowSchedule& window, const Options& options,
    ExecutionContext& context, const WindowInputs& inputs,
    const CompressedState& state, std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, RunStats& stats,
    bool allow_zero_skip, GroupOperation* prepared, bool gate_before_admit,
    PrepareWindow&& prepare_window, PrepareNext&& prepare_next, PollNext&& poll_next) {
  if (!gate_before_admit) prepare_window();
  std::uint64_t my_outputs = 0;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) == me) {
      my_outputs += bpg;
    }
  }
  std::vector<compression::CompressedBlock> outputs;
  outputs.reserve(static_cast<std::size_t>(my_outputs));

  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    if (window.executor(g) != me) {
      continue;
    }
    auto group_inputs = prepared ? std::vector<const compression::CompressedBlock*>{}
                                 : group_input_blocks(it, g, bpg, inputs, state);
    const bool all_zero = !prepared && allow_zero_skip && all_zero_inputs(group_inputs);
    if (all_zero) {
      if (gate_before_admit) prepare_window();
      // Linear gates preserve an all-zero group. Keep the same Zero packets and
      // quality order as the lossy encoder; exact trials must retain Raw output.
      for (const auto* src : group_inputs) {
        compression::validate_block_meta(src->meta);
        if (src->meta.amplitude_count != it.layout().block_amplitudes() ||
            !src->payload.null()) {
          throw std::invalid_argument("compqsim: zero group block geometry or payload is invalid");
        }
      }
      context.append_zero_quality(group_inputs.size());
      for (const auto* src : group_inputs) {
        compression::CompressedBlock block;
        block.id = src->id;
        block.meta = src->meta;
        outputs.push_back(std::move(block));
      }
      poll_next();
      trace_group("ZSKIP", stage_index, g, me);
    } else {
      std::optional<GroupOperation> local;
      if (!prepared) {
        local.emplace(stage, prep, it, g, options, context, capacity_bound, std::move(group_inputs),
                      std::vector<bool>(static_cast<std::size_t>(bpg), true),
                      state.reconstruction_gain(), 0, &state);
      }
      auto& op = prepared ? *prepared : *local;
      if (prepared && op.gates_prelaunched() && std::getenv("COMPQSIM_RUNTIME_TRACE"))
        trace_group("S3_GATE", stage_index, g, me);
      op.start_gates();
      if (gate_before_admit) prepare_window();
      auto* successor = prepare_next(1u - op.workspace_bank());
      while (!op.advance(successor)) poll_next();
      for (auto& block : op.take_outputs()) {
        outputs.push_back(std::move(block));  // 容量已预留,指针稳定
      }
      if constexpr (kProfiling) {
        stats.blocks_materialized += bpg;
        stats.blocks_encoded += bpg;
      }
    }
    trace_group("EXEC", stage_index, g, me);
    ++stats.attempted_groups;
    if constexpr (kProfiling) {
      stats.groups++;
    }
  }
  // Every rank participates in the same window collectives, including ranks
  // with no local group in a shortened window.
  if (gate_before_admit && my_outputs == 0) prepare_window();
  return outputs;
}

// executor 发布:容量/raw 长度为保留的轻量本地守卫(单比较);新旧载荷
// 共存峰值仅契约/统计构建维护(正式构建不执行 pending 累计)。
void publish_outputs(CompressedState& state, const Options& options,
                     std::vector<compression::CompressedBlock> outputs,
                     std::uint64_t block_bytes, std::uint64_t capacity_bound) {
  [[maybe_unused]] std::uint64_t pending_bytes = 0;
  for (auto& block : outputs) {
    if (block.meta.payload_len > capacity_bound) {
      throw_protocol("output block " + std::to_string(block.id) +
                     " payload exceeds capacity bound");
    }
    if (block.meta.codec == compression::kCodecRaw &&
        block.meta.payload_len != block_bytes) {
      throw_protocol("raw output block " + std::to_string(block.id) +
                     " payload length mismatch");
    }
    if constexpr (kContractChecks || kProfiling) {
      pending_bytes += block.meta.payload_len;
    }
    state.publish(std::move(block));  // 发布:替换或安装当前记录
  }
  if constexpr (kContractChecks || kProfiling) {
    state.note_transient(pending_bytes);
  }
  // 提交点安全点:持久量复查(本 rank 持有量判定,失败归执行类 Abort)。
  check_host_budget(options, 0, 0);
}

// Stage 完成不变量(契约构建):本地集合 == 该 Stage 分布描述的期望集合。
void verify_stage_distribution(const BlockGroupIterator& it,
                               const StageDistribution& distribution,
                               const CompressedState& state, std::uint64_t bpg,
                               int me) {
  std::set<BlockId> expected;
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (distribution.holder(id) == me) {
        expected.insert(id);
      }
    }
  }
  std::set<BlockId> held;
  state.for_each_held([&held](BlockId id, const compression::CompressedBlock&) {
    held.insert(id);
  });
  if (held != expected) {
    // 数量一致但集合不符 = "重复一个、遗漏一个"级别的破坏:必须逐集合核对。
    std::string detail;
    for (const BlockId id : held) {
      if (expected.find(id) == expected.end()) {
        detail += " unexpected " + std::to_string(id);
      }
    }
    for (const BlockId id : expected) {
      if (held.find(id) == held.end()) {
        detail += " missing " + std::to_string(id);
      }
    }
    throw_protocol("stage distribution invariant violated:" + detail);
  }
}


// ---- Window admission: independent width and prefetch reductions ----

struct AdmitResult {
  std::uint64_t w = 0;        // 共同执行的窗口组数
  bool prefetch_ok = false;   // 下一窗口输入交换可随当前计算共存
};

// Width and prefetch feasibility are reduced independently. Coexistence includes
// the current window and the prospective next window's retained allocations.
AdmitResult admit_window(const BlockGroupIterator& it, std::uint64_t cursor,
                         const WindowScheduler& scheduler,
                         const StageDistribution& source, CompressedState& state,
                         const Options& options, std::uint64_t bpg,
                         std::uint64_t capacity_bound, std::uint64_t window_budget,
                         int me, std::uint64_t coexistence_bytes,
                         std::size_t stage_index, bool transactional,
                         std::uint64_t pending_payload = 0, std::uint64_t pending_meta = 0) {
  const std::uint64_t cand_size =
      scheduler.candidate_count(it.group_count() - cursor);
  const WindowSchedule candidate = scheduler.schedule(cursor, cand_size);
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  if (!check_transient && !check_persistent) {
    // 正式构建 + 无预算:计划确定性保证候选一致;预取恒可(分支恒一)。
    // 零集体(诊断通信不进正式路径)。
    return AdmitResult{cand_size, true};
  }
  std::uint64_t w = cand_size;
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(
        it, candidate, source, state, bpg, capacity_bound, me);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const std::vector<std::int64_t> deltas =
        persistent_deltas(it, candidate, source, state, bpg, capacity_bound, me, transactional);
    std::uint64_t pw = w;
    while (pw > 0) {
      std::uint64_t host_only = pending_meta;
      const std::uint64_t envelope = communication::kMessageHeaderSize +
          communication::kEnvelopePrefixSize + compression::kPlanarParamsBytes;
      for (std::uint64_t g = candidate.first_group(); g < candidate.first_group() + pw; ++g) {
        for (std::uint64_t r = 0; r < bpg; ++r) {
          const auto id = it.block_id(g, r);
          const int executor = candidate.executor(g);
          if (executor == me && (transactional || !state.is_held(id)))
            host_only += sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*);
          if (source.holder(id) == me && executor != me) {
            const auto& block = state.read_held(id);
            if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
              host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
            host_only += block.meta.payload_len + envelope; // Outgoing frame.
          } else if (source.holder(id) != me && executor == me) {
            // Incoming frame and decoded payload coexist until complete().
            host_only += capacity_bound + envelope +
                         memory::MemoryManager::round_capacity(capacity_bound) +
                         sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
          }
        }
      }
      if (persistent_admissible(deltas, pw, options, host_only, pending_payload)) break;
      --pw;
    }
    w = std::min(w, pw);
  }
  // Width uses MIN and prefetch uses AND; packed lexicographic MIN is not
  // a component-wise reduction. Include current and next transient allocations.
  bool pf = true;
  if (window_budget != 0) {
    // Persistent admission may shorten w, but the same prefix retains its
    // executors and per-group footprints.
    const auto next_bytes = std::accumulate(footprints.begin(), footprints.begin() + w,
                                           std::uint64_t{0});
    pf = coexistence_bytes <= window_budget && next_bytes <= window_budget - coexistence_bytes;
  }
  const auto decided_w = communication::allreduce_min_u64(w);
  const bool decided_pf = communication::allreduce_and(pf);
  if (me == 0) trace_admit(stage_index, cand_size, decided_w);
  return AdmitResult{decided_w, decided_pf};
}

template <bool Stable = false>
compression::StageQuality reduce_quality(const std::vector<compression::BlockQuality>& blocks, std::uint64_t expected_blocks) {
  // Five quality moments, followed by nonfinite and total block counts.
  std::array<double, 7> sums{};
  compression::CompensatedSum local_moments[5];
  sums[6] = double(blocks.size());
  for (const auto& b : blocks) {
    if constexpr (Stable) {
      local_moments[0].add(b.moments.n);
      local_moments[1].add(b.moments.o);
      local_moments[2].add(b.moments.d_re);
      local_moments[3].add(b.moments.d_im);
      local_moments[4].add(b.moments.e);
    } else {
      sums[0] += b.moments.n;
      sums[1] += b.moments.o;
      sums[2] += b.moments.d_re;
      sums[3] += b.moments.d_im;
      sums[4] += b.moments.e;
    }
    sums[5] += double(b.moments.nonfinite != 0);
  }
  if constexpr (Stable) {
    for (std::size_t i = 0; i < 5; ++i) sums[i] = local_moments[i].value();
  }
  communication::allreduce_sum_f64_span(sums.data(), sums.size());
  if (sums[6] != double(expected_blocks)) throw_protocol("incomplete stage quality summaries");
  const std::complex<double> projection = sums[0] > 0
      ? std::complex<double>(sums[2], sums[3]) / sums[0] : std::complex<double>{};
  double residual = 0.0;
  if constexpr (Stable) {
    compression::CompensatedSum local_residual;
    for (const auto& b : blocks) local_residual.add(compression::corrected_residual(b, projection));
    residual = local_residual.value();
  } else {
    for (const auto& b : blocks) residual += compression::corrected_residual(b, projection);
  }
  residual = communication::allreduce_sum_f64(residual);
  compression::QualityMoments moments;
  moments.n = sums[0]; moments.o = sums[1];
  moments.d_re = sums[2]; moments.d_im = sums[3]; moments.e = sums[4];
  moments.nonfinite = sums[5] != 0;
  return compression::finish_quality(moments, residual);
}

bool root_decision(bool local_accepted, int rank) {
  std::vector<std::byte> message;
  if (rank == 0) message.push_back(local_accepted ? std::byte{1} : std::byte{0});
  communication::broadcast_bytes(message, 0);
  if (message.size() != 1) throw_protocol("invalid compression decision");
  return message[0] == std::byte{1};
}

void predict_next_response(compression::ErrorController& controller,
                           const compression::StageQuality& raw,
                           const compression::CompensatedResponse& compensated,
                           const compression::TrialProposal& accepted,
                           double initial_abs_bound, int rank,
                           compression::DynamicLambda& raw_dynamic,
                           compression::DynamicLambda& compensated_dynamic,
                           bool& next_compensated,
                           CompressionTrialStats& trial) {
  next_compensated = false;
  if (controller.complete() || accepted.exact) return;
  // Rank zero publishes both the physical factor and the response that was
  // used to choose it. A projective forecast must never silently become raw.
  std::array<double, 6> values{controller.proposal().factor, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (rank == 0) {
    double raw_factor = controller.predict_next_factor(raw, accepted);
    raw_factor = raw_dynamic.propose(accepted.factor, raw_factor,
        raw.moments.e / raw.moments.n, raw.log_norm);
    raw_factor = compression::supported_absolute_response_factor(
        raw_factor, controller.proposal().tau, initial_abs_bound);
    double compensated_factor = 0.0;
    if (compensated.valid) {
      compensated_factor = controller.predict_compensated_factor(
          compensated.quality, accepted, compensated.gain.alpha_roundoff);
      if (compensated_factor > 0.0) {
        compensated_factor = compensated_dynamic.propose(accepted.factor,
            compensated_factor, compensated.energy, 0.0);
      } else {
        // Keep an independent response anchor even when this stage chooses raw.
        // This is not another proposal or a synthetic norm observation.
        compensated_dynamic.propose(accepted.factor, accepted.factor,
                                     compensated.energy, 0.0);
      }
      compensated_factor = compression::supported_absolute_response_factor(
          compensated_factor, controller.proposal().tau, initial_abs_bound);
    }
    const auto choice = compression::select_response_factor(
        raw_factor, compensated_factor, values[0]);
    values = {choice.factor, raw_factor, compensated_factor, choice.compensated ? 1.0 : 0.0,
              raw_dynamic.proposal_lambda, compensated_dynamic.proposal_lambda};
  }
  std::vector<std::byte> message(sizeof(values));
  if (rank == 0) std::memcpy(message.data(), values.data(), sizeof(values));
  communication::broadcast_bytes(message, 0);
  if (message.size() != sizeof(values)) throw_protocol("invalid compensated response proposal");
  std::memcpy(values.data(), message.data(), sizeof(values));
  controller.set_trial_factor(values[0]);
  trial.raw_next_factor = values[1];
  trial.compensated_next_factor = values[2];
  trial.raw_next_lambda = values[4];
  trial.compensated_next_lambda = values[5];
  next_compensated = values[3] != 0.0;
  trial.next_proposal_compensated = next_compensated;
}

void verify_shared_controller(const compression::ErrorController& controller, int rank) {
  std::array<double, 5> values{controller.used_angle(), controller.used_log_norm(),
                              controller.complete() ? 0.0 : controller.proposal().factor,
                              controller.used_log_norm_lower(), controller.used_log_norm_upper()};
  std::vector<std::byte> message(sizeof(values));
  if (rank == 0) std::memcpy(message.data(), values.data(), sizeof(values));
  communication::broadcast_bytes(message, 0);
  if (message.size() != sizeof(values) ||
      std::memcmp(message.data(), values.data(), sizeof(values)) != 0)
    throw_protocol("compression controller ledger differs from root");
}

// Executes one attempt's windows: admission, input exchange, optional
// prefetch, ordered publication, and source-retraction ordering. The stage
// loop owns attempts/quality decisions; this function owns window lifetime and
// keeps all progress state local to the attempt.
void run_window_pipeline(const BlockGroupIterator& it, const Stage& stage,
                         const StagePreparation& prep, const StageDistribution& current,
                         CompressedState& state, CompressedState& destination,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler, std::size_t si,
                         bool proposal_exact,
                         const pauli_orbit::GroupSchedule* group_order,
                         bool retire_source) {
  // Derive the attempt facts from the objects already passed: the stage loop
  // must not be able to pair a stale copy with a different iterator/state.
  const int me = state.shard_rank();
  const int R = state.shard_size();
  RunStats& stats = context.stats();
  const std::uint64_t bpg = it.blocks_per_group();
  const std::uint64_t group_count = it.group_count();
  const std::uint64_t block_bytes = state.layout().block_bytes();
  const bool controlled = options.codec != compression::kCodecRaw;
  const std::uint64_t window_budget =
      options.window_host_budget_mb == 0 ? 0 : options.window_host_budget_mb << 20;
  const std::uint64_t capacity_bound = std::max(
      compression::max_encoded_bytes(options.codec, state.layout().block_qubits),
      block_bytes);
    // WindowSchedule receives native group IDs. The single-rank visit
    // ordinal advances independently of the mapped physical group number.
    std::optional<SourceRetirement> source_retirement;
    if (retire_source) source_retirement.emplace(state);
    const auto group_at = [group_order](std::uint64_t visit) {
      return group_order ? group_order->group_at(visit) : visit;
    };
    std::uint64_t cursor = 0;
    // ④有界前瞻:当前 Group 与一个已准入的下一窗口输入交换在途。
    // 有第二工作集时可提前物化后组;发布仍按窗口顺序。可容纳 → 提交预取;
    // 暂不可容纳(当前窗口占用) → 完成当前窗口,下一循环重新准入;
    // 静止点单组仍不可容纳 → 协调拒绝(安全点:当前交换已完成、计算
    // 未开始、无在途请求)。所有 rank 按共同窗口序调用集体(打包 MIN
    // 保证分支一致)。
    struct Prefetch {
      bool active = false;                 // 下一窗口已准入且交换已提交
      WindowSchedule window;               // 下一窗口(已缩)
      WindowFlow flow;                     // 其输入流(计数/撤销信息)
      communication::ExchangeOperation op; // 在途交换(可能为空对象)
      std::optional<WindowInputs> ready_inputs;
      std::optional<GroupOperation> ready_group;
      bool receives_taken = false;
    } prefetch;
    const bool overlap_groups = controlled && !proposal_exact && context.stage_pipeline_enabled();
    const bool early_gate = R > 1 && overlap_groups;

    auto admit_or_throw = [&](std::uint64_t at_cursor) -> WindowSchedule {
      const auto group = group_at(at_cursor);
      const AdmitResult res =
          admit_window(it, group, scheduler, current, state, options, bpg,
                       capacity_bound, window_budget, me, 0, si, controlled);
      if (res.w == 0) {
        throw UniformConfigError(
            "window admission: a single group is inadmissible (transient/persistent "
            "demand exceeds every completable path)");
      }
      const std::uint64_t cand_size =
          scheduler.candidate_count(group_count - group);
      return scheduler.schedule(group, cand_size).prefix(res.w);
    };

    auto collect_inputs = [&](std::vector<compression::CompressedBlock> arrived,
                              const WindowSchedule& window, const WindowFlow& flow) {
      if (static_cast<std::uint64_t>(arrived.size()) != flow.expected_arrivals) {
        throw_protocol("input exchange: arrived " + std::to_string(arrived.size()) +
                       " blocks, expected " + std::to_string(flow.expected_arrivals) +
                       " for rank " + std::to_string(me) + "'s groups");
      }
      if constexpr (kContractChecks) {
        // 期望集合:executor==me 的组的块 id 去掉自发输入。
        std::set<BlockId> expected_arrival_ids;
        for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
          if (window.executor(g) == me) {
            for (std::uint64_t r = 0; r < bpg; ++r) {
              const BlockId id = it.block_id(g, r);
              if (flow.local_input_ids.find(id) == flow.local_input_ids.end()) {
                expected_arrival_ids.insert(id);
              }
            }
          }
        }
        verify_expected_block_set(arrived, expected_arrival_ids, "input exchange");
      }
      WindowInputs inputs;
      for (auto& block : arrived) {
        inputs.emplace(block.id, std::move(block));
      }
      return inputs;
    };

    while (cursor < group_count) {
      // ---- 准入 + 输入交换(预取命中或现在提交)----
      WindowSchedule window;
      WindowFlow flow;
      communication::ExchangeOperation input_op;
      if (prefetch.active) {
        window = prefetch.window;  // 上一轮已准入并提交的下一窗口
        flow = std::move(prefetch.flow);
        input_op = std::move(prefetch.op);
        prefetch.active = false;
      } else {
        window = admit_or_throw(cursor);
        flow = plan_input_flow(it, window, current, state, bpg, me);
        input_op = exchange.begin(std::move(flow.outbound));
      }
      WindowInputs inputs;
      std::optional<GroupOperation> prepared;
      if (prefetch.ready_inputs) {
        if (prefetch.receives_taken) {
          // Keep the original retirement point for outgoing message buffers.
          // A new exchange can begin only after the previous sends are drained.
          if (!input_op.complete().empty())
            throw_protocol("input exchange: received blocks were consumed twice");
          prefetch.receives_taken = false;
        }
        inputs = std::move(*prefetch.ready_inputs);
        prepared = std::move(prefetch.ready_group);
        prefetch.ready_group.reset();
        prefetch.ready_inputs.reset();
      } else {
        inputs = collect_inputs(input_op.complete(), window, flow);
      }

      const auto next_cursor = cursor + window.group_count();
      auto prepare_window = [&] {
        if (next_cursor >= group_count) return;
        const auto next_group = group_at(next_cursor);
        std::uint64_t coexistence = 0, pending_payload = 0, pending_meta = 0;
        if (window_budget != 0 || kContractChecks) {
          const auto footprints = transient_footprints(
              it, window, current, state, bpg, capacity_bound, me);
          coexistence = std::accumulate(footprints.begin(), footprints.end(),
                                       std::uint64_t{0});
        }
        if (options.host_memory_budget_mb != 0 || kContractChecks) {
          std::uint64_t pending_blocks = 0;
          for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g)
            if (window.executor(g) == me) pending_blocks += bpg;
          pending_payload = pending_blocks *
              memory::MemoryManager::round_capacity(capacity_bound);
          pending_meta = pending_blocks *
              (sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*));
        }
        const AdmitResult next_res =
            admit_window(it, next_group, scheduler, current, state, options, bpg,
                         capacity_bound, window_budget, me, coexistence, si, controlled,
                         pending_payload, pending_meta);
        if (next_res.w != 0 && next_res.prefetch_ok) {
          // 分支一(可容纳):提交下一窗口输入交换(与当前计算共存)。
          const std::uint64_t cand_next =
              scheduler.candidate_count(group_count - next_group);
          prefetch.window =
              scheduler.schedule(next_group, cand_next).prefix(next_res.w);
          prefetch.flow =
              plan_input_flow(it, prefetch.window, current, state, bpg, me);
          prefetch.op = exchange.begin(std::move(prefetch.flow.outbound));
          prefetch.active = true;
        }
        // 分支二(暂不可容纳):不预取,下一循环在窗口完成后重新准入。

      };

      auto prepare_next = [&](unsigned bank) -> GroupOperation* {
        if (!overlap_groups || !prefetch.active) return nullptr;
        // Checked multi-rank complete() has a collective rendezvous. Leave it
        // in the original common window sequence, even if the local requests are ready.
        if constexpr (kContractChecks) {
          if (R > 1) return nullptr;
        }
        const auto& next = prefetch.window;
        auto g = next.first_group();
        while (g < next.end_group() && next.executor(g) != me) ++g;
        if (g == next.end_group()) return nullptr;

        const bool all_ready = prefetch.op.poll();
        if (!all_ready) {
          bool ready_during_gates = false;
          SpinBackoff backoff;
          // Receive only while A's existing gate fence is pending. Outgoing
          // buffers remain owned until the original window retirement point.
          while (context.overlap_gates_running(1u - bank)) {
            if (prefetch.op.receives_ready()) {
              ready_during_gates = context.overlap_gates_running(1u - bank);
              break;
            }
            backoff.pause();
          }
          if (!ready_during_gates) return nullptr;
        }

        // Use the shared decoder before the current group starts native
        // compression. Publication stays in the original window order.
        prefetch.ready_inputs.emplace(collect_inputs(
            all_ready ? prefetch.op.complete() : prefetch.op.take_received(), next, prefetch.flow));
        prefetch.receives_taken = !all_ready;
        auto blocks = group_input_blocks(it, g, bpg, *prefetch.ready_inputs, state);
        if (all_zero_inputs(blocks)) return nullptr;
        prefetch.ready_group.emplace(stage, prep, it, g, options, context, capacity_bound,
                                    std::move(blocks),
                                    std::vector<bool>(static_cast<std::size_t>(bpg), true),
                                    state.reconstruction_gain(), bank, &state);
        if (!all_ready && std::getenv("COMPQSIM_RUNTIME_TRACE"))
          trace_group("S3_RECEIVE", si, g, me);
        return &*prefetch.ready_group;
      };
      auto poll_next = [&] {
        if (prefetch.active && (!prefetch.ready_inputs || prefetch.receives_taken)) {
          prefetch.op.poll();
          if constexpr (kProfiling) stats.async_overlap_polls++;
        }
      };

      // The existing per-packet writeback and window publication are common.
      std::vector<compression::CompressedBlock> outputs = compute_window_groups(
          stage, si, prep, it, window, options, context, inputs, state, bpg, capacity_bound,
          me, stats,
          controlled && !proposal_exact, prepared ? &*prepared : nullptr,
          early_gate && next_cursor < group_count, prepare_window, prepare_next, poll_next);
      if (group_order) context.finalize_orbit_alias_group(window.first_group(),outputs);
      publish_outputs(destination, options, std::move(outputs), block_bytes, capacity_bound);
      // 撤销:我发出的旧记录(发送已完成 = 最后一次使用)。
      if (source_retirement) {
        for (auto group = window.first_group(); group < window.end_group(); ++group)
          for (std::uint64_t slot = 0; slot < bpg; ++slot)
            source_retirement->consume(it.block_id(group, slot));
        source_retirement->finish_window(prepared.has_value());
      } else if (!controlled) {
        for (const BlockId id : flow.sent_ids) state.retract(id);
      }
      if constexpr (kProfiling) {
        stats.host_peak_transient_bytes =
            memory::MemoryManager::instance().peak_transient(state.storage_set());
      }

      cursor = next_cursor;
    }
  if (source_retirement) source_retirement->finish_stage(si);
}

}  // namespace

StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                                      const Options& options, ExecutionContext& context,
                                      communication::BlockExchange& exchange,
                                      const WindowScheduler& scheduler,
                                      const std::vector<pauli_orbit::Mask>* orbit_masks) {
  validate_plan_for_execute(plan, state.layout(), options);

  [[maybe_unused]] const auto t0 = profile_now();
  const std::uint32_t b = plan.layout.block_qubits;
  const int R = state.shard_size();
  const int me = state.shard_rank();
  // scheduler 的 rank 域必须与状态分片一致(装配层保证;调度与分布描述
  // 共用 executor 公式,此处核对域大小)。
  if (scheduler.rank_count() != R) {
    throw std::invalid_argument("compqsim: execute_distributed: scheduler rank count (" +
                                std::to_string(scheduler.rank_count()) +
                                ") != state shard size (" + std::to_string(R) + ")");
  }
  const std::uint64_t block_bytes = plan.layout.block_bytes();
  RunStats& stats = context.stats();

  // 当前分布:初始轮转;每 Stage 完成后演化为该 Stage 的 executor 分布。
  // Stage 内组不相交 ⇒ 窗口 N+1 的输入源仍是上一 Stage 的分布(未被本
  // Stage 更早窗口触碰),源推导因此静态可靠。
  StageDistribution current = StageDistribution::initial(plan.layout, R);

  const bool controlled = options.codec != compression::kCodecRaw;
  const bool budget_stage_control = budget_stage_enabled(options, R, b);
  if (budget_stage_control && !context.native_pair_enabled())
    throw std::invalid_argument("budget stage control requires the PFPL device offer channel");
  // A zero bound signals that the codecs must consume the dimensionless offer.
  const bool certified_commit = certified_commit_requested();
  const bool certified_retirement = certified_retirement_requested();
  const bool traditional_retirement = source_retirement_enabled();
  const bool stage_gain_enabled=compression::unified_window::stage_gain_requested();
  const bool retire_source = certified_retirement || traditional_retirement;
  if (stage_gain_enabled && !certified_commit)
    throw std::invalid_argument("stage common gain requires the guarded certified RSS pilot");
  if (certified_retirement && (!certified_commit || traditional_retirement))
    throw std::invalid_argument("certified source retirement requires the certified commit arm");
  if (certified_commit &&
      (traditional_retirement || R!=1 || !budget_stage_control || !context.native_pair_enabled() ||
       options.codec!=compression::kCodecPFPLRaw ||
       options.fidelity_strategy!=FidelityStrategy::kRss ||
       options.fidelity_layout!=FidelityLayout::kInterleaved || b!=16 ||
       plan.layout.num_blocks()>4096 || !compression::unified_window::guarded_requested()))
    throw std::invalid_argument("certified commit requires guarded single-rank PFPLRaw RSS-AOS with 16-qubit blocks");
  if (compression::unified_window::guarded_requested() &&
      (!compression::unified_window::affine_requested() || !budget_stage_control ||
       plan.layout.num_qubits>28 ||
       compression::unified_window::mode()!=compression::unified_window::Mode::legacy_credit))
    throw std::invalid_argument("guarded windows require the affine legacy-credit stage configuration");
  if (compression::unified_window::affine_requested() &&
      ((retire_source && !certified_retirement) || !budget_stage_control ||
       compression::unified_window::mode()!=compression::unified_window::Mode::legacy_credit))
    throw std::invalid_argument("affine window pilot requires chart legacy-credit with source retention");
  if (retire_source) {
    const auto* budget = std::getenv("COMPQSIM_PFPL_BUDGET_ONLY");
    if (R != 1 || !budget_stage_control || !context.native_pair_enabled() ||
        options.codec != compression::kCodecPFPLRaw ||
        options.fidelity_strategy != FidelityStrategy::kRss ||
        options.fidelity_layout != FidelityLayout::kInterleaved ||
        !budget || std::strcmp(budget, "1") != 0 ||
        compression::unified_window::mode() == compression::unified_window::Mode::off)
      throw std::invalid_argument("source retirement requires certified single-rank PFPLRaw RSS-AOS");
  }
  const double initial_abs_bound = budget_stage_control ? 0.0 :
      options.fidelity_error_budget * std::exp2(-.5 * double(plan.layout.num_qubits));
  const auto* triangle_mode = std::getenv("COMPQSIM_COMPARE_TRIANGLE");
  const bool sum_angles = triangle_mode && std::strcmp(triangle_mode,"1")==0;
  if (me==0 && std::getenv("COMPQSIM_DITHER_GRID") && std::strcmp(std::getenv("COMPQSIM_DITHER_GRID"),"1")==0)
    std::fprintf(stderr,"COMPQSIM_DITHER_GRID mode=shifted recovery=1\n");
  compression::ErrorController controller(options.fidelity_error_budget,
      plan.stages.size(), sum_angles ? FidelityStrategy::kTriangle : options.fidelity_strategy);
  if (me==0) std::fprintf(stderr,"COMPQSIM_ACCOUNTING accumulation=%s\n",sum_angles?"triangle":"rss");
  // Accepted generic repair: only a single-stage run seeds its first ABS
  // proposal from the whole available angular budget.
  if (controlled && plan.stages.size() == 1 && !controller.complete() &&
      initial_abs_bound > 0.0) {
    const double seed = controller.initial_budget_abs_seed(
        plan.layout.num_blocks() * plan.layout.block_amplitudes());
    const double factor = compression::supported_absolute_response_factor(
        1.5 * (seed / initial_abs_bound), controller.proposal().tau,
        initial_abs_bound);
    if (factor > 0.0) controller.set_trial_factor(factor);
  }

  compression::DynamicLambda dynamic_state;
  compression::DynamicLambda compensated_dynamic_state;
  compensated_dynamic_state.projective_response = true;

  const bool pfpl_direct = !budget_stage_control && pfpl_direct_enabled(options);
  const bool pfpl_capture = pfpl_capture_enabled(options, R);
  PfplDirectAnchor pfpl_direct_anchor;
  compression::InvalidCandidateRecovery invalid_recovery;
  const auto norm_ablation = pfpl_norm_ablation(options.codec);
  bool next_response_compensated = false;


  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    if (!budget_stage_control) invalid_recovery.begin_stage();
    bool proposed_compensated = next_response_compensated;
    bool force_compensated = false;
    next_response_compensated = false;
    if (state.reconstruction_gain() != 1.0f && !controlled) {
      throw std::logic_error("compqsim: a terminal reconstruction gain cannot feed another stage");
    }
    const float input_reconstruction_gain = state.reconstruction_gain();
    const Stage& stage = plan.stages[si];
    const StagePreparation prep = prepare_stage(stage, b);
    BlockGroupIterator it(plan.layout, stage.inner);
    if (R == 1 && me == 0 && std::getenv("COMPQSIM_PROOF_GATE_TRACE"))
      proof_gate_trace::stage(si, stage, prep, it);
    const auto orbit_mask = orbit_masks ? orbit_masks->at(si) : pauli_orbit::Mask{};
    std::optional<pauli_orbit::GroupSchedule> group_order;
    if (R == 1 && controlled && orbit_mask.known && orbit_mask.flip) {
      group_order.emplace(it, orbit_mask.flip);
    }
    const std::uint64_t bpg = it.blocks_per_group();
    const std::uint64_t group_count = it.group_count();
    // 有效工作集范围 = 当前 Stage 的组规模(Gate/Scale/扫描按此作用)。
    context.set_valid_range(bpg << b);

    StageTransaction transaction;
    double first_pair_factor = 0.;
    // The frozen triangle strategy may refine its final n28 packet once.
    // Keep the source, feasibility checks and accepted incumbent unchanged.
    const bool probe_tail = options.fidelity_strategy == FidelityStrategy::kTriangle &&
        controlled && si + 1 == plan.stages.size() &&
        R == 1 &&
        options.host_memory_budget_mb == 0 && options.device_memory_budget_mb == 0 &&
        options.window_host_budget_mb == 0;
    while (!transaction.accepted()) {
    const auto attempt_start = std::chrono::steady_clock::now();
    compression::TrialProposal proposal;
    double absolute_bound = 0.0;
    double direct_target_squared = 0.0;
    const auto direct_anchor = pfpl_direct_anchor;
    CertifiedStageLimits certified_limits;
    StageDistribution next_distribution;
    std::unique_ptr<CompressedState> candidate;
    if (controlled) {
      proposal = controller.proposal();
      if (certified_commit && proposal.attempt!=0)
        throw_protocol("certified commit entered a stage retry");
      candidate = std::make_unique<CompressedState>(plan.layout, me, R,
                                                    communication::allocate_run_id());
      std::string trial_resource_error;
      try {
        next_distribution = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
        if (!budget_stage_control && !proposal.exact)
          absolute_bound = initial_abs_bound * (proposal.factor / 1.5);
        if (pfpl_direct) {
          direct_target_squared = direct_anchor.target_squared(proposal);
          context.configure_pfpl_direct(direct_target_squared, absolute_bound);
        }
        if (pfpl_capture) context.configure_pfpl_capture(si, proposal.attempt);
        if (context.native_pair_enabled()) {
          if (proposal.attempt == 0) first_pair_factor = proposal.factor;
          const auto offer = native_pair_offer(options, controller, proposal,
              plan.stages.size(), first_pair_factor, budget_stage_control);
          if (budget_stage_control && me == 0) {
            const double retry = proposal.exact ? 0. : std::min(1., proposal.factor / first_pair_factor);
            std::fprintf(stderr,
                "PFPL_BUDGET_STAGE stage=%zu attempt=%u exact=%d abs=%.17g retry_scale=%.17g\n",
                si, proposal.attempt, int(proposal.exact), absolute_bound, retry);
          }
          context.configure_native_pair(offer.direction,offer.norm_lo,offer.norm_hi,si);
          context.configure_unified_stage_ceiling(unified_stage_ceiling(controller,offer));
          configure_unified_affine(context,controller,proposal,offer);
          context.configure_abs_rate_stage(R == 1 ? std::exp(controller.used_log_norm_lower()) : 0.,
                                           plan.layout.num_blocks() * plan.layout.block_amplitudes());
          if (me == 0) std::fprintf(stderr,
              "PAIR_OFFER stage=%zu attempt=%u direction=%.17g norm_lo=%.17g norm_hi=%.17g\n",
              si,proposal.attempt,offer.direction,offer.norm_lo,offer.norm_hi);
        }
        context.configure_trial(absolute_bound, proposal.exact,
                                next_distribution.held_count(me));
        if (certified_commit && !proposal.exact && !certified_limits.read(context))
          throw std::logic_error("guarded stage was not initialized before window publication");
      } catch (const std::exception& error) {
        trial_resource_error = error.what();
      }
      if (!communication::allreduce_and(trial_resource_error.empty())) {
        throw UniformConfigError("stage quality reservation failed: " +
            (trial_resource_error.empty() ? std::string("peer rank resource limit") : trial_resource_error));
      }
    }
    CompressedState& destination = controlled ? *candidate : state;
    const auto native_before = stats.native_compress_calls;
    const auto native_planes_before = stats.native_planes;
    const auto logical_groups_before = stats.groups;
    const auto comp_before = stats.codec_compress_ms;
    const auto validation_before = stats.codec_validation_ms;
    const auto* attempt_order = group_order && !proposal.exact ? &*group_order : nullptr;
    if (orbit_masks) {
      context.configure_orbit_group_order(
          attempt_order ? orbit_mask : pauli_orbit::Mask{},
          attempt_order ? attempt_order->group_xor() : 0,
          attempt_order ? attempt_order->slot_xor() : 0,
          attempt_order ? attempt_order->local_xor() : 0);
    }
#if COMPQSIM_HAS_HIP
    const bool final_proof=controlled && R==1 && me==0 && std::getenv("COMPQSIM_SHADOW_DEBIT");
    if (final_proof) compqsim_final_proof_begin(si,proposal.attempt);
#else
    constexpr bool final_proof = false;
#endif

    if (final_proof) {
      const auto highest_bit = [](std::uint64_t bits) {
        std::uint64_t pivot = 0;
        for (; bits; bits >>= 1) pivot = pivot ? pivot << 1 : 1;
        return pivot;
      };
      std::uint64_t selector = 0;
      if (attempt_order) {
        const auto group_pivot = highest_bit(attempt_order->group_xor());
        const auto slot_pivot = group_pivot ? 0 : highest_bit(attempt_order->slot_xor());
        selector = it.block_id(group_pivot, slot_pivot) ^ it.block_id(0, 0);
      }
      std::fprintf(stderr,"PROOF_PREKEY_ALIAS stage=%zu trial=%u blocks=%zu selector=%llu "
          "block_xor=%llu local_xor=%llu parity=%llu phase=%u\n",
          si,proposal.attempt,std::size_t(plan.layout.num_blocks()),static_cast<unsigned long long>(selector),
          static_cast<unsigned long long>(selector ? orbit_mask.flip >> b : 0),
          static_cast<unsigned long long>(selector ? attempt_order->local_xor() : 0),
          static_cast<unsigned long long>(selector ? orbit_mask.parity : 0),selector ? orbit_mask.phase : 0u);
    }
    run_window_pipeline(it, stage, prep, current, state, destination, options,
                        context, exchange, scheduler, si, proposal.exact, attempt_order, retire_source);

    if (!controlled)
      next_distribution = StageDistribution(plan.layout, stage.inner, R, scheduler.policy());
    if constexpr (kContractChecks) {
      verify_stage_distribution(it, next_distribution, destination, bpg, me);
    }
    if (controlled) {
      context.synchronize();

      auto quality_blocks = context.take_trial_quality();
      if (attempt_order) attempt_order->restore_group_order(quality_blocks);
      if (final_proof && !quality_blocks.empty()) {
        std::size_t cursor=0;
        for (std::uint64_t g=0;g<it.group_count();++g) {
          for (std::uint64_t slot=0;slot<bpg;++slot) {
            const auto id=it.block_id(g,slot);
            const auto& packet=destination.read_held(id);
            const auto& m=quality_blocks.at(cursor++).moments;
            const auto* alias=std::get_if<compression::OrbitAliasParams>(&packet.meta.params);

            if (alias) std::fprintf(stderr,"PROOF_ALIAS_META stage=%zu trial=%u block=%llu owner=%llu "
                "local_xor=%llu parity=%llu phase=%u\n",si,proposal.attempt,
                static_cast<unsigned long long>(id),static_cast<unsigned long long>(alias->owner),
                static_cast<unsigned long long>(alias->local_xor),static_cast<unsigned long long>(alias->parity),
                unsigned(alias->phase));
            std::fprintf(stderr,"PROOF_FINAL stage=%zu trial=%u block=%llu kind=%s owner=%llu "
                "n=%.17g q=%.17g e=%.17g bad=%llu bytes=%llu mr=%.17g mi=%.17g\n",si,proposal.attempt,
                static_cast<unsigned long long>(id),packet.meta.codec.c_str(),
                static_cast<unsigned long long>(alias ? alias->owner : id),m.n,m.o,m.e,
                static_cast<unsigned long long>(m.nonfinite),
                static_cast<unsigned long long>(packet.meta.payload_len),m.d_re,m.d_im);
          }
        }
        if (cursor!=quality_blocks.size()) throw std::logic_error("compqsim: final proof quality order mismatch");
      }
      auto& manager = memory::MemoryManager::instance();
      const std::string quality_key = "trial-quality:" + std::to_string(candidate->storage_set());
      manager.note_external_host_usage(quality_key, quality_blocks.capacity() * sizeof(compression::BlockQuality));
      const auto raw_quality = reduce_quality(quality_blocks, plan.layout.num_blocks());
      if (me==0 && std::getenv("COMPQSIM_SHADOW_DEBIT"))
        std::fprintf(stderr,"SHADOW_STAGE_N stage=%zu attempt=%u input_energy=%.17g\n",
                     si,proposal.attempt,raw_quality.moments.n);
      const bool stage_gain=stage_gain_enabled && !proposal.exact;
      const bool limits_valid=certified_commit && (proposal.exact || certified_limits.read(context));
      const bool legacy_certified_packet=limits_valid && certified_stage_packet(certified_limits,proposal,raw_quality);
      const auto& moments=raw_quality.moments;
      const bool certified_packet=limits_valid && (stage_gain
          ? raw_quality.valid && moments.n>0. && compression::unified_window::guarded_proposal_accepts(
              {moments.n,moments.o,moments.e},certified_limits.direction,certified_limits.slope,
              certified_limits.lo,certified_limits.hi,0.L)
          : legacy_certified_packet);
      if (options.fidelity_strategy == FidelityStrategy::kRss) {
        std::vector<compression::BlockQuality>().swap(quality_blocks);
        manager.note_external_host_usage(quality_key, 0);
      }
      auto quality = raw_quality;
      auto rejection_quality = raw_quality;
      compression::NormGainQuality norm_gain;
      compression::CompensatedResponse compensated;
      const bool raw_accepted = controller.accepts(raw_quality);
      bool locally_accepted = raw_accepted;
      bool corrected_accepted = false;
      bool invalid_compensation_raw_fallback = false;
      bool norm_gain_active = false;
      const bool compensation_allowed = norm_ablation != PfplNormAblation::kOff;
      const bool response_proposal_compensated =
          compensation_allowed && !proposal.exact && (proposed_compensated || force_compensated);
      const bool stage_gain_keep_raw = stage_gain && legacy_certified_packet && raw_accepted;
      // The certified stage-gain path uses either the verified unscaled packet
      // or its own common gain. Only the legacy gate needs this candidate.
      if (compensation_allowed && !proposal.exact && !stage_gain) {
        const auto amplitudes = plan.layout.num_blocks() * plan.layout.block_amplitudes();
        compensated = compression::make_compensated_response(raw_quality, amplitudes);
        // The ordinary global summaries and prior controller state are common to
        // all ranks, so they agree on the two additional reductions.
        if (probe_tail && raw_quality.valid && !compensated.valid &&
            (response_proposal_compensated || !raw_accepted)) {
          const auto stable_quality = reduce_quality<true>(quality_blocks, plan.layout.num_blocks());
          const auto stable = compression::make_compensated_response(stable_quality, amplitudes);
          if (stable.valid && controller.accepts(stable.quality)) {
            compensated = stable;
          }
        }
      }
      if (options.fidelity_strategy == FidelityStrategy::kTriangle) {
        std::vector<compression::BlockQuality>().swap(quality_blocks);
        manager.note_external_host_usage(quality_key, 0);
      }
      if (stage_gain && !stage_gain_keep_raw) {
        compensated=stage_common_gain(raw_quality,plan.layout.num_blocks()*plan.layout.block_amplitudes(),
            compression::unified_window::stage_gain_target(certified_limits.hi));
      }
      if (!proposal.exact && compensated.valid)
        corrected_accepted = controller.accepts(compensated.quality);
      QualityGateDecision gate;
      if (stage_gain) {
        if (stage_gain_keep_raw) gate = {true, QualityChoice::kRaw};
        else if (corrected_accepted) gate = {true, QualityChoice::kCompensated};
        else gate = {false, QualityChoice::kInvalid};
      } else {
        // An invalid gain cannot turn a projective proposal into a raw one.
        QualityGateInputs gate_inputs;
        gate_inputs.proposal_exact = proposal.exact;
        gate_inputs.compensated_valid = compensated.valid;
        gate_inputs.raw_accepted = raw_accepted;
        gate_inputs.corrected_accepted = corrected_accepted;
        gate_inputs.response_proposal_compensated = response_proposal_compensated;
        gate_inputs.can_use_raw_after_invalid_compensation =
            !proposal.exact && !compensated.valid && response_proposal_compensated &&
            compression::can_use_raw_after_invalid_compensation(
                raw_quality, compensated, response_proposal_compensated);
        gate = decide_quality_gate(gate_inputs);
        if (norm_ablation == PfplNormAblation::kAlways && corrected_accepted)
          gate = {true, QualityChoice::kCompensated};
      }
      locally_accepted = gate.locally_accepted;
      invalid_compensation_raw_fallback =
          gate.choice == QualityChoice::kRawAfterInvalid;
      norm_gain_active = gate.choice == QualityChoice::kCompensated;
      if (gate.choice == QualityChoice::kCompensated) {
        norm_gain = compensated.gain;
        quality = compensated.quality;
        rejection_quality = compensated.quality;
        candidate->set_reconstruction_gain(norm_gain.gain);
      } else if (gate.choice == QualityChoice::kInvalid) {
        quality.valid = rejection_quality.valid = false;
      }
      bool terminal_h_centered = false;
      float terminal_h_original_gain = norm_gain.gain;
      double terminal_h_model_before = 0.0, terminal_h_model_after = 0.0;
      // Re-target only an already feasible final packet which already carries
      // a gain. No codec call, proposal, prefix, payload or future trajectory is
      // changed. This remains a raw-H proposal under the configured angular model.
      if (options.fidelity_strategy == FidelityStrategy::kRss &&
          !stage_gain && si + 1 == plan.stages.size() && !proposal.exact && locally_accepted &&
          norm_gain_active && norm_gain.valid) {
        const auto before = modeled_overlap_interval(controller, quality);
        const auto target = compression::terminal_gain_target(norm_gain.gain, before[0], before[1]);
        if (target.available && target.gain != norm_gain.gain) {
          const auto proposed = compression::make_norm_gain_quality_for_gain(raw_quality,
              plan.layout.num_blocks() * plan.layout.block_amplitudes(), target.gain);
          if (proposed.valid) {
            const auto corrected = compression::compensated_quality(proposed);
            const auto after = modeled_overlap_interval(controller, corrected);
            const double previous_min = std::min(before[0], 2.0 - before[1]);
            const double proposed_min = std::min(after[0], 2.0 - after[1]);
            if (controller.accepts(corrected) && proposed_min > previous_min) {
              terminal_h_centered = true;
              terminal_h_model_before = previous_min; terminal_h_model_after = proposed_min;
              norm_gain = proposed; quality = corrected;
              candidate->set_reconstruction_gain(proposed.gain);
            }
          }
        }
      }
      const auto invalid_reason = controlled && !proposal.exact
          ? compression::invalid_quality_reason(raw_quality, response_proposal_compensated,
                                                compensated.valid)
          : compression::InvalidQualityReason::kNone;
      if (invalid_reason == compression::InvalidQualityReason::kInputNorm)
        throw_protocol(budget_stage_control ? "invalid input norm in budget stage" :
            "invalid input norm cannot be repaired by an ABS retry");
      const bool invalid_retry_needed =
          invalid_reason != compression::InvalidQualityReason::kNone && !invalid_compensation_raw_fallback;
      if (!budget_stage_control && !invalid_retry_needed && !proposal.exact && quality.valid)
        invalid_recovery.observe_valid(absolute_bound);
      if (certified_commit) {
        const auto gain = candidate->reconstruction_gain();
        const auto slots=plan.layout.num_blocks()*plan.layout.block_amplitudes();
        const bool certified_gain=certified_packet && (stage_gain && !stage_gain_keep_raw
            ? certified_stage_common_gain(certified_limits,raw_quality,slots,gain)
            : certified_stage_gain(certified_limits,raw_quality,slots,gain));
        const bool audit=(stage_gain || raw_accepted) && locally_accepted && !invalid_retry_needed;
        if (stage_gain) {
          std::fprintf(stderr,"PROOF_STAGE_GAIN stage=%zu raw=%d gain=%.9g n=%.17g q=%.17g e=%.17g "
              "cap=%.17Lg target=%.17Lg packet=%d gain_ok=%d audit=%d\n",si,int(stage_gain_keep_raw),
              double(gain),moments.n,moments.o,moments.e,
              compression::unified_window::stage_gain_residual_cap(
                  certified_limits.direction,certified_limits.slope,certified_limits.hi),
              compression::unified_window::stage_gain_target(certified_limits.hi),
              int(certified_packet),int(certified_gain),int(audit));
        }
        std::fprintf(stderr,"UNIFIED_CERTIFIED_COMMIT stage=%zu exact=%d packet=%d gain=%d audit=%d retire=%d\n",
            si,int(proposal.exact),int(certified_packet),int(certified_gain),int(audit),int(retire_source));
        if (!certified_packet || !certified_gain || !audit)
          throw_protocol("certified stage proof or final audit failed");
      }
      const bool accepted = certified_commit || root_decision(locally_accepted, me);
      if (final_proof) std::fprintf(stderr,"PROOF_COMMIT stage=%zu trial=%u accepted=%d gain=%.17g exact=%d "
          "blocks=%zu n=%.17g q=%.17g e=%.17g alpha=%.17g\n",si,proposal.attempt,int(accepted),
          double(destination.reconstruction_gain()),int(proposal.exact),std::size_t(plan.layout.num_blocks()),
          raw_quality.moments.n,raw_quality.moments.o,raw_quality.moments.e,quality.alpha);
      if (retire_source && (!accepted || invalid_retry_needed))
        throw_protocol("certified stage failed final quality audit after source retirement");

      CompressionTrialStats trial;
      trial.stage = si; trial.attempt = proposal.attempt;
      trial.feasible = accepted; trial.exact = proposal.exact;
      trial.search_probe = transaction.search_probe();
      trial.tau = proposal.tau; trial.factor = proposal.factor;
      trial.absolute_bound = absolute_bound;
      trial.relative_l2 = quality.relative_l2;
      trial.angle = quality.alpha; trial.log_norm = quality.log_norm;
      trial.unscaled_angle = raw_quality.alpha;
      trial.unscaled_log_norm = raw_quality.log_norm;
      trial.unscaled_relative_l2 = raw_quality.relative_l2;
      trial.norm_gain_active = norm_gain_active;
      trial.terminal_h_centered = terminal_h_centered;
      trial.terminal_h_original_gain = terminal_h_original_gain;
      trial.terminal_h_model_min_before = terminal_h_model_before;
      trial.terminal_h_model_min_after = terminal_h_model_after;
      trial.input_reconstruction_gain = input_reconstruction_gain;
      trial.reconstruction_gain = candidate->reconstruction_gain();

      trial.invalid_quality_reason = static_cast<unsigned>(invalid_reason);
      trial.invalid_compensation_raw_fallback = invalid_compensation_raw_fallback;
      trial.proposal_compensated = response_proposal_compensated;
      trial.forced_compensated = force_compensated && !proposal.exact;
      trial.compensated_quality_valid = compensated.valid;
      if (compensated.valid) {
        trial.compensated_angle = compensated.quality.alpha;
        trial.compensated_log_norm_lower = compensated.quality.log_norm_lower;
        trial.compensated_log_norm_upper = compensated.quality.log_norm_upper;
        trial.compensated_angle_roundoff = compensated.gain.alpha_roundoff;
        trial.compensated_gain = compensated.gain.gain;
      }
      if (norm_gain_active) {
        trial.norm_gain_alpha_roundoff = norm_gain.alpha_roundoff;
        trial.norm_gain_log_norm_lower = norm_gain.log_norm_lower;
        trial.norm_gain_log_norm_upper = norm_gain.log_norm_upper;
        trial.norm_gain_relative_l2_upper = norm_gain.relative_l2_upper;
      }
      if (!budget_stage_control && me == 0) {
        double lower_slack = 0.0, upper_slack = 0.0;
        // Before commit/reject: measure prediction surprise against the actual
        // room left by the previously accepted state at this stage's boundary.
        lower_slack = controller.used_log_norm_lower() +
            2.0 * std::log(std::cos(controller.used_angle())) - std::log1p(-proposal.delta);
        upper_slack = std::log1p(proposal.delta) - controller.used_log_norm_upper();
        compression::DynamicLambdaTrace trace;
        if (proposal.exact) {
          dynamic_state.clear_response();
          compensated_dynamic_state.clear_response();
          trace = dynamic_state.observe(proposal.factor, 0.0, 0.0, true,
              lower_slack, upper_slack, si + 2 >= plan.stages.size());
        } else {
          const auto raw_trace = !raw_quality.valid
              ? dynamic_state.invalidate_response() : dynamic_state.observe(proposal.factor,
              raw_quality.moments.e / raw_quality.moments.n, raw_quality.log_norm,
              raw_accepted, lower_slack, upper_slack, si + 2 >= plan.stages.size());
          const auto compensated_trace = !compensated.valid
              ? compensated_dynamic_state.invalidate_response() : compensated_dynamic_state.observe(proposal.factor,
              compensated.energy, 0.0,
              corrected_accepted,
              lower_slack, upper_slack, si + 2 >= plan.stages.size());
          trial.dynamic_response_compensated = !proposal.exact && !invalid_compensation_raw_fallback &&
              (response_proposal_compensated || norm_gain_active ||
               (!raw_accepted && compensated.valid));
          trace = trial.dynamic_response_compensated ? compensated_trace : raw_trace;
        }

        trial.dynamic_model_valid = trace.model_valid;
        trial.dynamic_budget_feedback_active = trace.budget_feedback_active;
        trial.dynamic_update_reason = trace.reason;
        trial.dynamic_a=trace.a; trial.dynamic_p=trace.p;
        trial.dynamic_lambda_proposal=trace.lambda_proposal;
        trial.dynamic_lambda_before=trace.lambda_before;trial.dynamic_lambda_after=trace.lambda_after;
        trial.dynamic_predicted_energy=trace.predicted_energy;
        trial.dynamic_predicted_log_norm=trace.predicted_log_norm;
        trial.dynamic_observed_energy=trace.observed_energy;trial.dynamic_mismatch=trace.mismatch;
        trial.dynamic_energy_log_error=trace.energy_log_error;
        trial.dynamic_norm_budget_error=trace.norm_budget_error;
        trial.dynamic_lower_slack=trace.lower_slack;
        trial.dynamic_upper_slack=trace.upper_slack;
      }
      trial.raw_bytes = plan.layout.num_blocks() * block_bytes;
      std::uint64_t local_bytes = 0;
      double local_max_bound = 0.0;
      candidate->for_each_held([&](BlockId, const compression::CompressedBlock& block) {
        local_bytes += communication::envelope_header_size(block.meta) + block.meta.payload_len;
        if (const auto* planes = std::get_if<compression::PlanarParams>(&block.meta.params))
          for (const auto& plane : planes->planes)
            local_max_bound = std::max(local_max_bound, plane.error_bound);
        if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params))
          local_max_bound = std::max(local_max_bound, stream->error_bound);
      });
      std::uint64_t counts[3] = {local_bytes, stats.native_compress_calls - native_before,
          stats.native_planes - native_planes_before};
      communication::allreduce_sum_u64_span(counts, 3);
      // The reconstruction gain belongs to the complete state, so count its
      // metadata once after summing block storage across ranks.
      trial.state_metadata_bytes = candidate->state_metadata_bytes();
      trial.stored_bytes = counts[0] + trial.state_metadata_bytes;
      trial.native_compress_calls = counts[1];
      trial.native_planes = counts[2];
      double times[4] = {std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - attempt_start).count(),
          stats.codec_compress_ms - comp_before, stats.codec_validation_ms - validation_before,
          local_max_bound};
      communication::allreduce_max_f64_span(times, 4);
      trial.wall_ms = times[0]; trial.compression_ms = times[1]; trial.validation_ms = times[2];
      if (probe_tail && transaction.search_probe() == 0 && !accepted && !proposal.exact &&
          proposal.factor > 0.0 && std::isfinite(proposal.factor) &&
          (transaction.rejected_tail_factor() == 0.0 ||
           proposal.factor < transaction.rejected_tail_factor()))
        transaction.set_rejected_tail_factor(proposal.factor);
      const double probe_angle = controller.used_angle() + quality.alpha;
      const double probe_log_lower = controller.used_log_norm_lower() +
          (quality.norm_interval ? quality.log_norm_lower : quality.log_norm);
      const double probe_log_upper = controller.used_log_norm_upper() +
          (quality.norm_interval ? quality.log_norm_upper : quality.log_norm);
      const double probe_lower = probe_tail ? std::exp(probe_log_lower) * std::pow(std::cos(probe_angle), 2) : 0.0;
      const double probe_upper = probe_tail ? std::exp(probe_log_upper) : 0.0;
      const bool room_for_probe = accepted && trial.raw_bytes == (1ULL << 31) &&
          trial.stored_bytes >= .005 * trial.raw_bytes && trial.stored_bytes <= (768ULL << 20) &&
          std::min(probe_lower, 2.0 - probe_upper) >= options.fidelity_target() + 2e-5;
      const bool searching = enters_tail_search(
          proposal.exact, probe_tail, transaction.has_best(), room_for_probe);
      bool continue_search = false;
      if (searching) {
        // Feasibility and packet selection are separate. Never debit the ledger
        // for an unselected probe, and never replay from a lossy candidate.
        trial.cumulative_log_norm_lower = probe_log_lower;
        trial.cumulative_log_norm_upper = probe_log_upper;
        trial.certificate_lower = probe_lower;
        trial.certificate_upper = probe_upper;
        const TailProbeDecision next = transaction.consider_probe(
            accepted, candidate, quality, proposal.factor, times[3],
            trial.stored_bytes, stats.compression_trials.size(), trial.raw_bytes,
            initial_abs_bound);
        stats.compression_trials.push_back(trial);
        continue_search = root_decision(next.continue_search, me);
        if (continue_search) {
          transaction.advance_search_probe();
          controller.set_trial_factor(next.next_factor);
          stats.groups = logical_groups_before;
        } else {
          controller.set_trial_factor(transaction.best_factor());
          // Commit exactly one already-validated candidate, possibly an earlier
          // record. Preserve chronological probe records for auditability.
          transaction.commit_best(state);
          current = std::move(next_distribution);
          controller.commit(transaction.best_quality());
          communication::session_barrier();
          stats.compression_trials[transaction.best_trial()].accepted = true;
        }
      } else if (accepted) {
        // All native, persist and exchange work is drained. Any packets still
        // held by the old state survive the swap and the common commit fence.
        std::swap(state, *candidate);
        current = std::move(next_distribution);
        controller.commit(quality);
        if (budget_stage_control) {
          // The accepted moments advance the ledger. A retry scale belongs
          // to this stage only and must not seed the next stage's proposal.
          if (!controller.complete() && !controller.proposal().exact)
            controller.set_trial_factor(1.5);
        } else {
          invalid_recovery.accepted(absolute_bound, proposal.exact);
          if (pfpl_direct) pfpl_direct_anchor.commit(proposal, raw_quality);
          predict_next_response(controller, raw_quality, compensated, proposal, initial_abs_bound, me,
              dynamic_state, compensated_dynamic_state, next_response_compensated, trial);
        }
        communication::session_barrier();
        transaction.record_accepted(times[3], trial.stored_bytes);
        trial.accepted = true;
      } else {
        stats.groups = logical_groups_before;
        if (budget_stage_control) {
          // An invalid reconstruction has no useful response to extrapolate.
          // For a finite failed candidate, the controller shrinks only this
          // stage's dimensionless direction and log-norm offer on retry.
          if (invalid_retry_needed)
            controller.require_exact_fallback();
          else
            controller.reject(rejection_quality);
          trial.retry_factor = controller.proposal().factor;
        } else {
          if (invalid_compensation_raw_fallback) {
            proposed_compensated = false;
            force_compensated = false;
          }
          bool compensated_retry = false;
          const bool can_retry_compensated = !proposal.exact && compensated.valid &&
              !corrected_accepted && (!raw_accepted || response_proposal_compensated);
          if (can_retry_compensated && me == 0)
            compensated_retry = controller.reject_compensated(
                compensated.quality, compensated.gain.alpha_roundoff);
          compensated_retry = root_decision(compensated_retry, me);
          if (compensated_retry && me != 0 && !controller.reject_compensated(
                  compensated.quality, compensated.gain.alpha_roundoff))
            throw_protocol("compensated rejection differs between ranks");
          if (!compensated_retry) controller.reject(rejection_quality);
          if (invalid_retry_needed) {
            // reject() consumed exactly one lossy attempt; only its parameter
            // fallback changes. No ledger update, extra replay, or state copy.
            const auto recovered = invalid_recovery.recover(absolute_bound,
                initial_abs_bound);
            trial.invalid_recovery_applied = true;
            trial.invalid_recovery_origin = recovered.origin;
            trial.recovery_anchor_absolute_bound = recovered.anchor_absolute_bound;
            trial.recovery_invalid_ceiling = recovered.invalid_ceiling;
            if (!controller.proposal().exact) {
              const double recovered_factor = compression::supported_absolute_response_factor(
                  1.5 * (recovered.absolute_bound / initial_abs_bound),
                  controller.proposal().tau, initial_abs_bound);
              if (recovered_factor > 0.0) {
                controller.set_trial_factor(recovered_factor);
                trial.recovery_next_absolute_bound = recovered.absolute_bound;
              } else {
                controller.require_exact_fallback();
              }
            }
            if (me == 0) {
              // Recovery changes the ABS anchor, so discard the stale slopes.
              dynamic_state.invalidate_response();
              compensated_dynamic_state.invalidate_response();
            }
          }
          force_compensated = force_compensated || compensated_retry;
          std::array<double, 2> retry{controller.proposal().factor,
                                      force_compensated ? 1.0 : 0.0};
          std::vector<std::byte> message(sizeof(retry));
          if (me == 0) std::memcpy(message.data(), retry.data(), sizeof(retry));
          communication::broadcast_bytes(message, 0);
          if (message.size() != sizeof(retry)) throw_protocol("invalid compensated retry");
          std::memcpy(retry.data(), message.data(), sizeof(retry));
          force_compensated = retry[1] != 0.0;
          if (!controller.proposal().exact) controller.set_trial_factor(retry[0]);
          trial.compensated_retry = compensated_retry;
          trial.retry_factor = retry[0];
          if (me == 0 && !controller.proposal().exact &&
              !invalid_retry_needed) {
            // Re-anchor both physical response models at this real failed
            // candidate; the controller has already chosen the smaller factor.
            dynamic_state.propose(proposal.factor, retry[0],
                raw_quality.moments.e / raw_quality.moments.n, raw_quality.log_norm);
            if (compensated.valid)
              compensated_dynamic_state.propose(proposal.factor, retry[0], compensated.energy, 0.0);
          }
        }
      }
      if (pfpl_capture && si == 1 && proposal.attempt == 0 && me == 0) {
        const auto& moments = raw_quality.moments;
        std::fprintf(stderr, "PFPL_CAPTURE_MOMENTS input_energy=%.17g output_energy=%.17g "
                     "overlap_re=%.17g overlap_im=%.17g residual=%.17g angle=%.17g "
                     "signed_log_norm=%.17g\n", moments.n, moments.o, moments.d_re, moments.d_im,
                     moments.e, raw_quality.alpha, raw_quality.log_norm);
      }
      if (pfpl_direct && me == 0) {
        const auto* mode = proposal.exact ? "exact" : direct_target_squared > 0.0 ? "target" :
            direct_anchor.factor > 0.0 ? "seed-unrepresentable" : "seed-anchor";
        const double measured_squared = raw_quality.valid
            ? raw_quality.moments.e / raw_quality.moments.n : 0.0;
        std::fprintf(stderr,
            "PFPL_DIRECT_STAGE stage=%zu attempt=%u mode=%s target_squared=%.17g "
            "measured_squared=%.17g raw_relative_l2=%.17g raw_valid=%d "
            "seed_abs=%.17g factor=%.17g anchor_factor=%.17g anchor_relative_l2=%.17g "
            "accepted=%d exact=%d\n",
            si, proposal.attempt, mode, direct_target_squared, measured_squared,
            raw_quality.relative_l2, int(raw_quality.valid), absolute_bound, proposal.factor,
            direct_anchor.factor, direct_anchor.relative_l2, int(trial.accepted), int(proposal.exact));
      }
      if (!searching) {
        trial.cumulative_log_norm_lower = controller.used_log_norm_lower();
        trial.cumulative_log_norm_upper = controller.used_log_norm_upper();
        trial.certificate_lower = std::exp(controller.used_log_norm_lower()) *
                                  std::pow(std::cos(controller.used_angle()), 2);
        trial.certificate_upper = std::exp(controller.used_log_norm_upper());
        stats.compression_trials.push_back(trial);
      }
      if constexpr (kContractChecks) {
        // Pure cross-rank forensic check: it never updates the controller,
        // acceptance or the next proposal, so its broadcasts stay out of the
        // production path.
        verify_shared_controller(controller, me);
      }
      candidate.reset();
      if (!accepted || continue_search) manager.reclaim_idle(true);
    } else {
      current = std::move(next_distribution);
      // Raw stage outputs are the complete state: every block is Raw with the
      // same fixed payload and envelope, so the global stored bytes follow
      // directly from the layout. No per-stage or deferred collective is
      // needed; metadata is a whole-state scalar counted exactly once.
      transaction.record_accepted(
          0.0,
          plan.layout.num_blocks() * (block_bytes + communication::kEnvelopePrefixSize) +
              state.state_metadata_bytes());
    }
    }  // Whole-stage attempt, replayed from the unchanged source on rejection.
    stats.stage_storage.push_back(
        {si, plan.layout.num_blocks() * block_bytes,
         transaction.accepted_storage_bytes()});
    if constexpr (kProfiling) {
      stats.stages++;
    }
    // 每个 Stage 一轮完整重编码的约定误差界(Raw 轮为零);与统计开关
    // 无关,恒记录(D3 数值契约)。
    stats.encode_round_error_bounds.push_back(
        controlled ? transaction.accepted_bound() : 0.0);
  }

  if constexpr (kProfiling) {
    stats.execute_wall_ms = ms_since(t0);
    // 池统计(本地值;口径见 RunStats 字段注释):执行尾采集,驱动级
    // 组合与 simulate 装配同源。
    auto& manager = memory::MemoryManager::instance();
    const memory::Accounting set_acc = manager.set_accounting(state.storage_set());
    stats.persistent_payload_bytes = set_acc.payload_bytes;
    stats.persistent_reserved_bytes = set_acc.reserved_in_use;
    const memory::Accounting host_all = manager.global_accounting(MemoryTier::kHost);
    stats.pool_idle_retained_bytes = host_all.reserved_idle_retained;
    const memory::Accounting device_all = manager.global_accounting(MemoryTier::kDevice);
    stats.device_resident_bytes = device_all.reserved_in_use;
    stats.device_spill_count = manager.device_spill_count();
    // OOM 恢复计量(进程累计;跨 rank 求和见 reduce_global_stats)。
    const memory::DeviceMeters meters = manager.device_meters(-1);
    stats.oom_events = meters.oom_events;
    stats.oom_recovered = meters.oom_recovered;
    stats.oom_spilled = meters.oom_spilled;
    stats.device_reuse_hits = meters.device_reuse_hits;
    stats.device_pool_peak_bytes = meters.device_retained_peak_bytes;
  }

  // 最终分布(空电路 = 初始轮转分布):交给结果构造,查询按持有者路由。
  return current;
}

}  // namespace compqsim
