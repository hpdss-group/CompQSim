#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "compression/dynamic_lambda.hpp"
using compqsim::compression::DynamicLambda;
TEST_CASE("dynamic lambda bootstrap and budget interpolation", "[research][lambda]") {
  DynamicLambda d(0,false,false,false);
  CHECK(d.observe(1.5,1e-8,1e-7,true).lambda_after==.25);
  CHECK(d.propose(2,42,1e-8,1e-7)==12);
  CHECK(d.propose(2,1,1e-8,1e-7)==1);
}
TEST_CASE("dynamic lambda rewards accurate prediction and detects signed reversal", "[research][lambda]") {
  DynamicLambda d(0,false,false,false);d.propose(2,6,1e-6,1e-4);
  auto good=d.observe(2,1e-6,1e-4,true);
  CHECK(good.model_valid);CHECK(good.mismatch<1e-12);CHECK(d.lambda>.6);
  DynamicLambda opposite(0,false,false,false);opposite.propose(2,6,1e-6,1e-4);
  auto bad=opposite.observe(2,1e-6,-1e-4,true);
  CHECK(bad.mismatch>1.99);CHECK(opposite.lambda<.25);
}
TEST_CASE("dynamic lambda rejects never increase confidence or overwrite model", "[research][lambda]") {
  for (double start:{.05,.1,.8}) {
    DynamicLambda d(0,false,false,false);d.lambda=start;d.propose(2,6,1e-6,1e-4);
    auto t=d.observe(2,1e-6,1e-4,false);
    CHECK(d.lambda<=start);CHECK(d.lambda==std::max(.05,.5*start));
    CHECK(t.reason==2);CHECK(d.a==2);CHECK(d.p==6);
  }
}
TEST_CASE("dynamic lambda handles zero and invalid models without growth", "[research][lambda]") {
  DynamicLambda d(0,false,false,false);
  CHECK(d.propose(2,200,0,0)==2);
  CHECK(d.observe(2,0,0,true).lambda_after==.125);
  CHECK(d.propose(2,200,1e-6,std::numeric_limits<double>::infinity())==2);
  CHECK(d.observe(2,1e-6,0,true).lambda_after==.0625);
  CHECK(d.propose(2,200,1e-6,-1000)==2);
  auto t=d.observe(4,1e-6,0,true);
  CHECK_FALSE(t.model_valid);CHECK(d.lambda==.05);
}

TEST_CASE("dynamic lambda bootstrap rejection and model-free tightening", "[research][lambda]") {
  DynamicLambda d(0,false,false,false);
  CHECK(d.observe(1.5,1e-8,1e-7,false).lambda_after==.125);
  CHECK(d.propose(2,1,0,0)==1);
}

TEST_CASE("dynamic lambda caps only the first actually tried upward proposal", "[research][lambda]") {
  DynamicLambda d(3,false,false,false);
  CHECK(d.propose(2,200,1e-8,1e-7)==6);
  CHECK(d.p==200); // Preserve the full budget forecast, not a pre-clipped p.
  CHECK_FALSE(d.first_growth_consumed);
  auto first=d.observe(6,9e-8,1e-6,false);
  CHECK(first.first_growth);CHECK(first.first_growth_capped);
  CHECK(d.first_growth_consumed);
  const double expected=6+d.lambda*(600-6);
  CHECK(d.propose(6,600,1e-8,1e-7)==expected);
  CHECK(expected>3*6);
  auto later=d.observe(expected,1e-6,1e-5,true);
  CHECK_FALSE(later.first_growth);CHECK_FALSE(later.first_growth_capped);
}

TEST_CASE("dynamic first growth is not consumed by tightening equal invalid or host decline", "[research][lambda]") {
  DynamicLambda d(3,false,false,false);
  CHECK(d.propose(2,1,1e-8,1e-7)==1);
  CHECK_FALSE(d.observe(1,1e-8,1e-7,true).first_growth);
  CHECK(d.propose(2,2,1e-8,1e-7)==2);
  CHECK_FALSE(d.observe(2,1e-8,1e-7,true).first_growth);
  CHECK(d.propose(2,200,0,0)==2);
  CHECK_FALSE(d.observe(2,0,0,true).first_growth);
  CHECK(d.propose(2,200,1e-8,1e-7)==6);
  CHECK_FALSE(d.observe(2,1e-8,1e-7,true).first_growth); // Host used its old factor.
  CHECK_FALSE(d.first_growth_consumed);
  CHECK(d.propose(2,200,1e-8,1e-7)==6);
  CHECK(d.observe(6,1e-7,1e-6,true).first_growth);
}

TEST_CASE("dynamic first cap leaves tightening and rejected shrink untouched", "[research][lambda]") {
  DynamicLambda d(3,false,false,false);
  const double first=d.propose(2,200,1e-8,1e-7);
  CHECK(first==6);
  auto rejected=d.observe(first,1e-3,1e-3,false);
  CHECK(rejected.first_growth_capped);
  const double after_reject=d.lambda;
  auto retry=d.observe(1,1e-8,1e-7,true);
  CHECK_FALSE(retry.first_growth);
  CHECK(d.first_growth_consumed);
  CHECK(after_reject<=.125);
  CHECK(d.propose(1,.1,0,0)==.1);
  DynamicLambda unlimited(0,false,false,false);
  CHECK(unlimited.propose(2,200,1e-8,1e-7)==51.5);
}

TEST_CASE("dynamic log interpolation uses geometric progress with exact endpoints", "[research][lambda]") {
  using compqsim::compression::interpolate_growth;
  CHECK(std::abs(interpolate_growth(1e-6,1e-5,.5,true)-std::sqrt(1e-11))<1e-18);
  CHECK(interpolate_growth(1e-6,1e-5,0,true)==1e-6);
  CHECK(interpolate_growth(1e-6,1e-5,1,true)==1e-5);
  DynamicLambda log(0,true,false,false),linear(0,false,false,false);
  const auto geometric=log.propose(2,200,1e-8,1e-7);
  CHECK(std::abs(geometric-2*std::sqrt(10.))<1e-13);
  CHECK(linear.propose(2,200,1e-8,1e-7)==51.5);
  CHECK(geometric<linear.propose(2,200,1e-8,1e-7));
}

TEST_CASE("dynamic log interpolation stays finite across extreme positive endpoints", "[research][lambda]") {
  using compqsim::compression::interpolate_growth;
  const double low=std::numeric_limits<double>::denorm_min();
  const double high=std::numeric_limits<double>::max();
  for (double weight:{0.,.05,.25,.5,.95,1.}) {
    const double value=interpolate_growth(low,high,weight,true);
    CHECK(std::isfinite(value));CHECK(value>=low);CHECK(value<=high);
  }
  CHECK(interpolate_growth(low,high,0,true)==low);
  CHECK(interpolate_growth(low,high,1,true)==high);
}

TEST_CASE("dynamic log scale composes with first growth cap and preserves tightening", "[research][lambda]") {
  DynamicLambda log(3,true,false,false);
  const double initial=log.propose(2,20000,1e-8,1e-7);
  CHECK(initial==6);CHECK(log.p==20000);
  CHECK(log.observe(initial,1e-7,1e-6,true).first_growth_capped);
  CHECK(log.propose(6,.1,0,0)==.1);
  CHECK(log.propose(6,600,0,0)==6); // Zero-response behavior is unchanged.
  CHECK(log.propose(6,600,1e-8,1e-7)>18); // Cap is not reapplied.
  DynamicLambda linear(0,false,false,false),geometric(0,true,false,false);
  linear.propose(2,200,1e-8,1e-7);geometric.propose(2,200,1e-8,1e-7);
  const auto a=linear.observe(4,1e-7,1e-6,false);
  const auto b=geometric.observe(4,1e-7,1e-6,false);
  CHECK(a.mismatch==b.mismatch);CHECK(a.lambda_after==b.lambda_after);
}

TEST_CASE("dynamic constructor honors independent research compile switches", "[research][lambda]") {
  DynamicLambda configured;
  CHECK(configured.first_growth_cap==COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP);
  CHECK(configured.log_interpolation==bool(COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION));
  CHECK(configured.budget_feedback==bool(COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK));
  CHECK(configured.terminal_feedback==bool(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK));
}

TEST_CASE("budget feedback reaches full confidence for an accurate response", "[research][lambda]") {
  DynamicLambda d(0,true,true,false);
  CHECK(d.observe(1.5,1e-8,1e-7,true,1e-3,1e-3).lambda_after==.25);
  d.propose(2,200,1e-6,1e-4);
  const auto good=d.observe(2,1e-6,1e-4,true,2e-4,4e-4);
  REQUIRE(good.model_valid);
  CHECK(good.energy_log_error==0);
  CHECK(good.norm_budget_error<1e-12);
  CHECK(d.lambda>1-1e-12);
  CHECK(d.propose(2,200,1e-6,1e-4)>200-1e-9);
}

TEST_CASE("budget feedback preserves energy error severity across orders of magnitude", "[research][lambda]") {
  double previous=1;
  for (double ratio:{4.,1e2,1e6,1e12}) {
    DynamicLambda d(0,true,true,false);
    d.propose(2,6,1e-12,0);
    const auto trace=d.observe(2,1e-12*ratio,0,true,1e-3,1e-3);
    REQUIRE(trace.model_valid);
    // An energy error of R means an amplitude error of sqrt(R).
    CHECK(std::abs(trace.lambda_after*std::sqrt(ratio)-1)<1e-12);
    CHECK(trace.lambda_after<previous);
    previous=trace.lambda_after;
  }
  DynamicLambda over(0,true,true,false);
  over.propose(2,6,1e-6,0);
  CHECK(std::abs(over.observe(2,1e-12,0,true,1e-3,1e-3).lambda_after-.001)<1e-15);
}

TEST_CASE("budget feedback uses the signed norm residual and matching pretrial slack", "[research][lambda]") {
  DynamicLambda positive(0,true,true,false),negative(0,true,true,false);
  positive.propose(2,6,1e-6,0);negative.propose(2,6,1e-6,0);
  const auto up=positive.observe(2,1e-6,1e-4,true,1e-4,4e-4);
  const auto down=negative.observe(2,1e-6,-1e-4,true,1e-4,4e-4);
  CHECK(std::abs(up.norm_budget_error-.25)<1e-12);
  CHECK(std::abs(down.norm_budget_error-1)<1e-12);
  CHECK(std::abs(up.lambda_after-.8)<1e-12);
  CHECK(std::abs(down.lambda_after-.5)<1e-12);
  CHECK(up.lower_slack==1e-4);CHECK(up.upper_slack==4e-4);

  // A sign reversal must count both the predicted and observed drift.
  DynamicLambda reversal(0,true,true,false);reversal.propose(2,6,1e-6,1e-4);
  const auto reversed=reversal.observe(2,1e-6,-1e-4,true,1e-4,4e-4);
  CHECK(std::abs(reversed.norm_budget_error-2)<1e-12);
  CHECK(std::abs(reversed.lambda_after-1./3)<1e-12);
}

TEST_CASE("budget feedback rejection does not add an unrelated factor of one half", "[research][lambda]") {
  DynamicLambda mild(0,true,true,false);mild.lambda=.7;mild.propose(2,6,1e-6,0);
  CHECK(mild.observe(2,1e-6,0,false,1e-3,1e-3).lambda_after==.7);
  DynamicLambda severe(0,true,true,false);severe.lambda=.7;severe.propose(2,6,1e-6,0);
  const auto rejected=severe.observe(2,1e-2,0,false,1e-3,1e-3);
  CHECK(std::abs(rejected.lambda_after-.01)<1e-15);
  CHECK(rejected.lambda_after<.05);CHECK(rejected.reason==2);
  CHECK(severe.a==2);CHECK(severe.p==6);
}

TEST_CASE("budget feedback rejects missing invalid and zero budget slack", "[research][lambda]") {
  for (double slack:{0.,-1.,std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::quiet_NaN()}) {
    DynamicLambda d(0,true,true,false);d.propose(2,6,1e-6,0);
    const auto lower=d.observe(2,1e-6,0,true,slack,1e-3);
    CHECK_FALSE(lower.model_valid);CHECK(lower.reason==3);CHECK(lower.lambda_after==.125);
    const auto upper=d.observe(2,1e-6,0,true,1e-3,slack);
    CHECK_FALSE(upper.model_valid);CHECK(upper.reason==3);CHECK(upper.lambda_after==.0625);
  }
  DynamicLambda zero(0,true,true,false);zero.propose(2,200,0,0);
  CHECK(zero.observe(2,0,0,true,1e-3,1e-3).lambda_after==.125);
}

TEST_CASE("budget feedback logs avoid energy ratio overflow and preserve legacy policy", "[research][lambda]") {
  const double small=std::numeric_limits<double>::denorm_min();
  DynamicLambda extreme(0,true,true,false);extreme.propose(2,2,small,0);
  const auto trace=extreme.observe(2,std::numeric_limits<double>::max(),0,true,1e-3,1e-3);
  CHECK(trace.model_valid);CHECK(std::isfinite(trace.energy_log_error));
  CHECK(std::isfinite(trace.lambda_after));CHECK(trace.lambda_after>=0);CHECK(trace.lambda_after<1e-300);

  DynamicLambda old(0,true,false,false),with_slacks(0,true,false,false);
  old.propose(2,6,1e-6,1e-4);with_slacks.propose(2,6,1e-6,1e-4);
  const auto a=old.observe(2,1e-3,-1e-4,false);
  const auto b=with_slacks.observe(2,1e-3,-1e-4,false,1e-9,1e-3);
  CHECK(a.lambda_after==b.lambda_after);CHECK(a.mismatch==b.mismatch);
}

TEST_CASE("budget feedback saturates only diagnostic overflow and allows zero confidence", "[research][lambda]") {
  DynamicLambda d(0,true,true,false);
  d.propose(2,6,1e-6,0);
  const auto trace=d.observe(2,1e-6,1,true,1e-3,std::numeric_limits<double>::denorm_min());
  CHECK(trace.model_valid);
  CHECK(trace.norm_budget_error==std::numeric_limits<double>::max());
  CHECK(trace.lambda_after==0);
  CHECK(d.propose(2,200,1e-6,0)==2);
  CHECK_FALSE(d.observe(2,1e-6,0,true,1e-3,1e-3).first_growth);
  CHECK_FALSE(d.first_growth_consumed);
}

TEST_CASE("budget feedback invalid responses never raise low confidence", "[research][lambda]") {
  for (double initial:{0.,.001,.04}) {
    for (bool accepted:{false,true}) {
      DynamicLambda d(0,true,true,false);d.lambda=initial;
      d.propose(2,6,1e-6,0);
      const auto invalid=d.observe(2,0,0,accepted,1e-3,1e-3);
      CHECK_FALSE(invalid.model_valid);CHECK(invalid.reason==3);
      CHECK(invalid.lambda_after==initial*.5);
      const auto missing=d.observe(2,1e-6,0,accepted);
      CHECK_FALSE(missing.model_valid);CHECK(missing.lambda_after==initial*.25);
    }
  }
}

TEST_CASE("terminal budget feedback preserves ordinary stage legacy updates", "[research][lambda]") {
  DynamicLambda terminal(0,true,true,true),legacy(0,true,false,false);
  for (bool accepted:{true,false,true}) {
    const double proposal=terminal.propose(2,200,1e-6,1e-4);
    CHECK(proposal==legacy.propose(2,200,1e-6,1e-4));
    // The legacy ordinary-stage update must not require budget slacks.
    const auto actual=terminal.observe(proposal,1e-5,-1e-4,accepted,0,0,false);
    const auto expected=legacy.observe(proposal,1e-5,-1e-4,accepted);
    CHECK_FALSE(actual.budget_feedback_active);
    CHECK(actual.model_valid==expected.model_valid);
    CHECK(actual.reason==expected.reason);
    CHECK(actual.lambda_before==expected.lambda_before);
    CHECK(actual.lambda_after==expected.lambda_after);
    CHECK(actual.predicted_energy==expected.predicted_energy);
    CHECK(actual.predicted_log_norm==expected.predicted_log_norm);
    CHECK(actual.mismatch==expected.mismatch);
    CHECK(actual.energy_log_error==0);CHECK(actual.norm_budget_error==0);
  }
}

TEST_CASE("terminal budget feedback uses full budget policy only in terminal window", "[research][lambda]") {
  for (bool accepted:{true,false}) {
    DynamicLambda terminal(0,true,true,true),full(0,true,true,false);
    terminal.lambda=.4;full.lambda=.4;
    const double factor=terminal.propose(2,20,1e-6,1e-4);
    CHECK(factor==full.propose(2,20,1e-6,1e-4));
    const auto actual=terminal.observe(factor,1e-5,-1e-4,accepted,2e-4,5e-4,true);
    const auto expected=full.observe(factor,1e-5,-1e-4,accepted,2e-4,5e-4);
    CHECK(actual.budget_feedback_active);CHECK(expected.budget_feedback_active);
    CHECK(actual.model_valid==expected.model_valid);
    CHECK(actual.reason==expected.reason);
    CHECK(actual.lambda_after==expected.lambda_after);
    CHECK(actual.energy_log_error==expected.energy_log_error);
    CHECK(actual.norm_budget_error==expected.norm_budget_error);
    CHECK(terminal.propose(factor,40,1e-5,-1e-4)==full.propose(factor,40,1e-5,-1e-4));
  }
  DynamicLambda disabled(0,true,false,true),legacy(0,true,false,false);
  disabled.propose(2,20,1e-6,0);legacy.propose(2,20,1e-6,0);
  const auto trace=disabled.observe(2,1e-6,0,true,1e-3,1e-3,true);
  CHECK_FALSE(trace.budget_feedback_active);
  CHECK(trace.lambda_after==legacy.observe(2,1e-6,0,true).lambda_after);
}

TEST_CASE("terminal budget invalid observations use the selected policy floor", "[research][lambda]") {
  for (bool terminal_window:{false,true}) {
    for (bool accepted:{false,true}) {
      DynamicLambda d(0,true,true,true);d.lambda=.001;d.propose(2,6,1e-6,0);
      const auto zero=d.observe(2,0,0,accepted,1e-3,1e-3,terminal_window);
      CHECK_FALSE(zero.model_valid);
      CHECK(zero.budget_feedback_active==terminal_window);
      CHECK(zero.lambda_after==(terminal_window?.0005:.05));
      CHECK(zero.reason==3);
      DynamicLambda missing(0,true,true,true);missing.propose(2,6,1e-6,0);
      const auto no_slack=missing.observe(2,1e-6,0,accepted,0,0,terminal_window);
      CHECK(no_slack.model_valid==!terminal_window);
      CHECK(no_slack.budget_feedback_active==terminal_window);
    }
  }
}

TEST_CASE("low response recalibration restores the conservative GHZ proposal without erasing confidence", "[research][lambda][recalibration]") {
  DynamicLambda d(0,true,false,false);
  d.projective_response=true;
  d.mark_low_response();
  CHECK(d.lambda==.25);
  CHECK(d.a==0);
  CHECK_FALSE(d.model);
  constexpr double current=7.806156838, budget=12892.819720;
  const double candidate=d.propose(current,budget,1e-6,0);
  const double expected=current*std::pow(budget/current,.125);
  CHECK(std::abs(candidate-expected)<1e-12);
  CHECK(candidate<34.468071); // The old raw proposal should win this GHZ choice.
  CHECK(current*std::pow(budget/current,.25)>34.468071);
  CHECK(d.proposal_lambda==.125);
  CHECK(d.lambda==.25);
  CHECK(d.recalibration_pending);
  // The actually selected raw factor also gives a real comparison of this
  // compensated response; no additional trial is needed to recalibrate it.
  const double actual=34.468071;
  const double measured=1e-6*std::pow(actual/current,2);
  const auto trace=d.observe(actual,measured,0,true);
  REQUIRE(trace.model_valid);
  CHECK(trace.recalibration_proposal);
  CHECK(trace.recalibration_completed);
  CHECK_FALSE(d.recalibration_pending);
  CHECK(d.lambda>.6);
  d.propose(actual,100,measured,0);
  CHECK(d.proposal_lambda==d.lambda);
}

TEST_CASE("repeated low responses and untried proposals do not compound recalibration", "[research][lambda][recalibration]") {
  DynamicLambda d(0,true,false,false);
  d.projective_response=true;
  d.lambda=.4;
  for (unsigned i=0;i<3;++i) {
    d.mark_low_response();
    CHECK(d.observe(2,0,0,true).lambda_after==.4);
    CHECK(d.recalibration_pending);
  }
  for (unsigned i=0;i<2;++i) {
    CHECK(std::abs(d.propose(2,200,1e-6,0)-2*std::pow(100.,.2))<1e-12);
    CHECK(d.proposal_lambda==.2);
    CHECK(d.lambda==.4);
    CHECK(d.recalibration_pending);
  }
  // A zero response still carries no usable slope, even after an extrapolation.
  const auto zero=d.observe(2,0,0,false);
  CHECK_FALSE(zero.model_valid);
  CHECK_FALSE(zero.recalibration_completed);
  CHECK(d.lambda==.4);
  CHECK(d.recalibration_pending);
}

TEST_CASE("invalid observations preserve pending recalibration while exact reset cancels it", "[research][lambda][recalibration]") {
  DynamicLambda d(0,true,false,false);
  d.mark_low_response();
  d.propose(2,200,1e-6,0);
  const auto invalid=d.invalidate_response();
  CHECK(invalid.reason==4);
  CHECK(invalid.lambda_before==invalid.lambda_after);
  CHECK(d.lambda==.25);
  CHECK(d.recalibration_pending);
  CHECK_FALSE(d.model);
  d.propose(2,200,1e-6,0);
  CHECK(d.proposal_lambda==.125);
  d.clear_response(); // Exact fallback is not a failed lossy response.
  CHECK_FALSE(d.recalibration_pending);
  d.propose(2,200,1e-6,0);
  CHECK(d.proposal_lambda==.25);
}

TEST_CASE("raw and compensated recalibration are independent and rejection resumes measured feedback", "[research][lambda][recalibration]") {
  DynamicLambda raw(0,true,false,false),compensated(0,true,false,false);
  compensated.projective_response=true;
  compensated.mark_low_response();
  CHECK(raw.propose(2,200,1e-6,0)>compensated.propose(2,200,1e-6,0));
  CHECK(raw.proposal_lambda==.25);
  CHECK(compensated.proposal_lambda==.125);
  const auto trace=compensated.observe(4,4e-6,0,false);
  REQUIRE(trace.model_valid);
  CHECK(trace.recalibration_completed);
  CHECK(trace.reason==2);
  CHECK(compensated.lambda==.125);
  CHECK_FALSE(compensated.recalibration_pending);
  CHECK(raw.lambda==.25);
  CHECK_FALSE(raw.recalibration_pending);
}

TEST_CASE("marking an unresolved positive response before observation prevents misleading training", "[research][lambda][recalibration]") {
  for (bool accepted:{false,true}) {
    DynamicLambda d(0,true,false,false);
    d.projective_response=true;
    d.lambda=.4;
    d.propose(2,200,1e-6,0);
    REQUIRE(d.model);
    // Runtime classifies this positive residual as below its response floor.
    // With the old anchor intact it would look like a large prediction miss.
    d.mark_low_response();
    const auto trace=d.observe(4,1e-16,0,accepted);
    CHECK_FALSE(trace.model_valid);
    CHECK_FALSE(trace.recalibration_completed);
    CHECK(trace.observed_energy==1e-16);
    CHECK(d.lambda==.4);
    CHECK(d.recalibration_pending);
    d.propose(4,400,1e-6,0);
    CHECK(d.proposal_lambda==.2);
  }
}

TEST_CASE("participation growth does not masquerade as response mismatch", "[research][lambda][participation]") {
  for (bool terminal : {false, true}) {
    for (bool projective : {false, true}) {
      DynamicLambda d(0, true, true, true);
      d.projective_response = projective;
      double count = 64, energy = 1e-8, linear = projective ? 0 : -2e-8;
      double factor = 2;
      for (double next_count : {512., 4096.}) {
        d.propose(factor, 2 * factor, energy,
                  projective ? 0 : std::log1p(linear + energy), count);
        const double old_confidence = d.lambda;
        const double ratio = next_count / count;
        const double next_factor = factor * 1.5;
        const double scale = 1.5 * std::sqrt(ratio);
        const double next_energy = energy * scale * scale;
        const double next_linear = linear * scale;
        const auto t = d.observe(next_factor, next_energy,
            projective ? 0 : std::log1p(next_linear + next_energy), true,
            1e-3, 1e-3, terminal, next_count);
        REQUIRE(t.model_valid);
        CHECK(t.participation_ratio == ratio);
        CHECK(t.mismatch < 1e-10);
        CHECK(t.lambda_after >= old_confidence);
        CHECK(t.budget_feedback_active == terminal);
        count = next_count; energy = next_energy; linear = next_linear; factor = next_factor;
      }
    }
  }
}

TEST_CASE("fixed full participation matches the legacy response exactly", "[research][lambda][participation]") {
  for (bool terminal : {false, true}) {
    DynamicLambda legacy(0, true, true, true), counted(0, true, true, true);
    CHECK(legacy.propose(2, 20, 1e-6, 1e-7) ==
          counted.propose(2, 20, 1e-6, 1e-7, 4096));
    const auto a = legacy.observe(3, 3e-6, -1e-7, true, 1e-3, 1e-3, terminal);
    const auto b = counted.observe(3, 3e-6, -1e-7, true, 1e-3, 1e-3, terminal, 4096);
    CHECK(a.predicted_energy == b.predicted_energy);
    CHECK(a.predicted_log_norm == b.predicted_log_norm);
    CHECK(a.lambda_after == b.lambda_after);
  }
}

TEST_CASE("zero and unavailable participation do not train or grow a response", "[research][lambda][participation]") {
  for (double observed : {0., -1.}) {
    DynamicLambda d(0, true, true, false);
    d.propose(2, 20, 1e-6, 0, 64);
    const double confidence = d.lambda;
    const auto skipped = d.observe(3, 0, 0, false, 1e-3, 1e-3, false, observed);
    CHECK_FALSE(skipped.model_valid);
    CHECK(skipped.reason == 5);
    CHECK(d.lambda == confidence);
    CHECK(d.participation == 64); // An uninformative rejection cannot replace the anchor.
    CHECK(d.propose(3, 30, 0, 0, 0) == 3);
    CHECK_FALSE(d.model);
    CHECK(d.lambda == confidence);
    CHECK(d.propose(3, 1, 0, 0, 0) == 1);
    d.clear_response();
    CHECK(d.participation == -1);
  }
  DynamicLambda bootstrap(0, true, true, false);
  CHECK(bootstrap.observe(2, 1e-6, 0, true, 1e-3, 1e-3, false, 64).lambda_after == .25);
}

TEST_CASE("rejected participation-aware response reanchors the actual retry", "[research][lambda][participation]") {
  DynamicLambda d(0, true, false, false);
  d.projective_response = true;
  d.propose(2, 20, 1e-6, 0, 64);
  const auto rejected = d.observe(2, 8e-6, 0, false, 0, 0, false, 512);
  REQUIRE(rejected.model_valid);
  CHECK(std::abs(rejected.predicted_energy - 8e-6) < 1e-20);
  CHECK(d.lambda <= .125);
  CHECK(d.participation == 64);
  CHECK(d.propose(2, 1, 8e-6, 0, 512) == 1);
  const auto retried = d.observe(1, 1e-6, 0, true, 0, 0, false, 256);
  REQUIRE(retried.model_valid);
  CHECK(retried.participation_ratio == .5);
  CHECK(std::abs(retried.predicted_energy - 1e-6) < 1e-20);
  CHECK(retried.mismatch < 1e-12);
}
