#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "compression/dynamic_lambda.hpp"
using compqsim::compression::DynamicLambda;
TEST_CASE("dynamic lambda bootstrap and budget interpolation", "[compression][lambda]") {
  DynamicLambda d;
  CHECK(d.observe(1.5,1e-8,1e-7,true).lambda_after==.25);
  CHECK(std::abs(d.propose(2,42,1e-8,1e-7)-2*std::pow(21.,.25))<1e-13);
  CHECK(d.propose(2,1,1e-8,1e-7)==1);
}
TEST_CASE("dynamic lambda rewards accurate prediction and detects signed reversal", "[compression][lambda]") {
  DynamicLambda d;d.propose(2,6,1e-6,1e-4);
  auto good=d.observe(2,1e-6,1e-4,true);
  CHECK(good.model_valid);CHECK(good.mismatch<1e-12);CHECK(d.lambda>.6);
  DynamicLambda opposite;opposite.propose(2,6,1e-6,1e-4);
  auto bad=opposite.observe(2,1e-6,-1e-4,true);
  CHECK(bad.mismatch>1.99);CHECK(opposite.lambda<.25);
}
TEST_CASE("dynamic lambda rejects never increase confidence or overwrite model", "[compression][lambda]") {
  for (double start:{.05,.1,.8}) {
    DynamicLambda d;d.lambda=start;d.propose(2,6,1e-6,1e-4);
    auto t=d.observe(2,1e-6,1e-4,false);
    CHECK(d.lambda<=start);CHECK(d.lambda==std::max(.05,.5*start));
    CHECK(t.reason==2);CHECK(d.a==2);CHECK(d.p==6);
  }
}
TEST_CASE("dynamic lambda handles zero and invalid models without growth", "[compression][lambda]") {
  DynamicLambda d;
  CHECK(d.propose(2,200,0,0)==2);
  CHECK(d.observe(2,0,0,true).lambda_after==.125);
  CHECK(d.propose(2,200,1e-6,std::numeric_limits<double>::infinity())==2);
  CHECK(d.observe(2,1e-6,0,true).lambda_after==.0625);
  CHECK(d.propose(2,200,1e-6,-1000)==2);
  auto t=d.observe(4,1e-6,0,true);
  CHECK_FALSE(t.model_valid);CHECK(d.lambda==.05);
}

TEST_CASE("dynamic lambda bootstrap rejection and model-free tightening", "[compression][lambda]") {
  DynamicLambda d;
  CHECK(d.observe(1.5,1e-8,1e-7,false).lambda_after==.125);
  CHECK(d.propose(2,1,0,0)==1);
}

TEST_CASE("dynamic log interpolation uses geometric progress with exact endpoints", "[compression][lambda]") {
  using compqsim::compression::interpolate_growth;
  CHECK(std::abs(interpolate_growth(1e-6,1e-5,.5)-std::sqrt(1e-11))<1e-18);
  CHECK(interpolate_growth(1e-6,1e-5,0)==1e-6);
  CHECK(interpolate_growth(1e-6,1e-5,1)==1e-5);
  DynamicLambda log;
  CHECK(std::abs(log.propose(2,200,1e-8,1e-7)-2*std::sqrt(10.))<1e-13);
}

TEST_CASE("dynamic log interpolation stays finite across extreme positive endpoints", "[compression][lambda]") {
  using compqsim::compression::interpolate_growth;
  const double low=std::numeric_limits<double>::denorm_min();
  const double high=std::numeric_limits<double>::max();
  for (double weight:{0.,.05,.25,.5,.95,1.}) {
    const double value=interpolate_growth(low,high,weight);
    CHECK(std::isfinite(value));CHECK(value>=low);CHECK(value<=high);
  }
  CHECK(interpolate_growth(low,high,0)==low);
  CHECK(interpolate_growth(low,high,1)==high);
}

TEST_CASE("budget feedback reaches full confidence for an accurate response", "[compression][lambda]") {
  DynamicLambda d;
  CHECK(d.observe(1.5,1e-8,1e-7,true,1e-3,1e-3,true).lambda_after==.25);
  d.propose(2,200,1e-6,1e-4);
  const auto good=d.observe(2,1e-6,1e-4,true,2e-4,4e-4,true);
  REQUIRE(good.model_valid);
  CHECK(good.energy_log_error==0);
  CHECK(good.norm_budget_error<1e-12);
  CHECK(d.lambda>1-1e-12);
  CHECK(d.propose(2,200,1e-6,1e-4)>200-1e-9);
}

TEST_CASE("budget feedback preserves energy error severity across orders of magnitude", "[compression][lambda]") {
  double previous=1;
  for (double ratio:{4.,1e2,1e6,1e12}) {
    DynamicLambda d;
    d.propose(2,6,1e-12,0);
    const auto trace=d.observe(2,1e-12*ratio,0,true,1e-3,1e-3,true);
    REQUIRE(trace.model_valid);
    // An energy error of R means an amplitude error of sqrt(R).
    CHECK(std::abs(trace.lambda_after*std::sqrt(ratio)-1)<1e-12);
    CHECK(trace.lambda_after<previous);
    previous=trace.lambda_after;
  }
  DynamicLambda over;
  over.propose(2,6,1e-6,0);
  CHECK(std::abs(over.observe(2,1e-12,0,true,1e-3,1e-3,true).lambda_after-.001)<1e-15);
}

TEST_CASE("budget feedback uses the signed norm residual and matching pretrial slack", "[compression][lambda]") {
  DynamicLambda positive,negative;
  positive.propose(2,6,1e-6,0);negative.propose(2,6,1e-6,0);
  const auto up=positive.observe(2,1e-6,1e-4,true,1e-4,4e-4,true);
  const auto down=negative.observe(2,1e-6,-1e-4,true,1e-4,4e-4,true);
  CHECK(std::abs(up.norm_budget_error-.25)<1e-12);
  CHECK(std::abs(down.norm_budget_error-1)<1e-12);
  CHECK(std::abs(up.lambda_after-.8)<1e-12);
  CHECK(std::abs(down.lambda_after-.5)<1e-12);
  CHECK(up.lower_slack==1e-4);CHECK(up.upper_slack==4e-4);

  // A sign reversal must count both the predicted and observed drift.
  DynamicLambda reversal;reversal.propose(2,6,1e-6,1e-4);
  const auto reversed=reversal.observe(2,1e-6,-1e-4,true,1e-4,4e-4,true);
  CHECK(std::abs(reversed.norm_budget_error-2)<1e-12);
  CHECK(std::abs(reversed.lambda_after-1./3)<1e-12);
}

TEST_CASE("budget feedback rejection does not add an unrelated factor of one half", "[compression][lambda]") {
  DynamicLambda mild;mild.lambda=.7;mild.propose(2,6,1e-6,0);
  CHECK(mild.observe(2,1e-6,0,false,1e-3,1e-3,true).lambda_after==.7);
  DynamicLambda severe;severe.lambda=.7;severe.propose(2,6,1e-6,0);
  const auto rejected=severe.observe(2,1e-2,0,false,1e-3,1e-3,true);
  CHECK(std::abs(rejected.lambda_after-.01)<1e-15);
  CHECK(rejected.lambda_after<.05);CHECK(rejected.reason==2);
  CHECK(severe.a==2);CHECK(severe.p==6);
}

TEST_CASE("budget feedback rejects missing invalid and zero budget slack", "[compression][lambda]") {
  for (double slack:{0.,-1.,std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::quiet_NaN()}) {
    DynamicLambda d;d.propose(2,6,1e-6,0);
    const auto lower=d.observe(2,1e-6,0,true,slack,1e-3,true);
    CHECK_FALSE(lower.model_valid);CHECK(lower.reason==3);CHECK(lower.lambda_after==.125);
    const auto upper=d.observe(2,1e-6,0,true,1e-3,slack,true);
    CHECK_FALSE(upper.model_valid);CHECK(upper.reason==3);CHECK(upper.lambda_after==.0625);
  }
  DynamicLambda zero;zero.propose(2,200,0,0);
  CHECK(zero.observe(2,0,0,true,1e-3,1e-3,true).lambda_after==.125);
}

TEST_CASE("budget feedback logs avoid energy ratio overflow and preserve legacy policy", "[compression][lambda]") {
  const double small=std::numeric_limits<double>::denorm_min();
  DynamicLambda extreme;extreme.propose(2,2,small,0);
  const auto trace=extreme.observe(2,std::numeric_limits<double>::max(),0,true,1e-3,1e-3,true);
  CHECK(trace.model_valid);CHECK(std::isfinite(trace.energy_log_error));
  CHECK(std::isfinite(trace.lambda_after));CHECK(trace.lambda_after>=0);CHECK(trace.lambda_after<1e-300);

  DynamicLambda old,with_slacks;
  old.propose(2,6,1e-6,1e-4);with_slacks.propose(2,6,1e-6,1e-4);
  const auto a=old.observe(2,1e-3,-1e-4,false);
  const auto b=with_slacks.observe(2,1e-3,-1e-4,false,1e-9,1e-3);
  CHECK(a.lambda_after==b.lambda_after);CHECK(a.mismatch==b.mismatch);
}

TEST_CASE("budget feedback saturates only diagnostic overflow and allows zero confidence", "[compression][lambda]") {
  DynamicLambda d;
  d.propose(2,6,1e-6,0);
  const auto trace=d.observe(2,1e-6,1,true,1e-3,std::numeric_limits<double>::denorm_min(),true);
  CHECK(trace.model_valid);
  CHECK(trace.norm_budget_error==std::numeric_limits<double>::max());
  CHECK(trace.lambda_after==0);
  CHECK(d.propose(2,200,1e-6,0)==2);
}

TEST_CASE("budget feedback invalid responses never raise low confidence", "[compression][lambda]") {
  for (double initial:{0.,.001,.04}) {
    for (bool accepted:{false,true}) {
      DynamicLambda d;d.lambda=initial;
      d.propose(2,6,1e-6,0);
      const auto invalid=d.observe(2,0,0,accepted,1e-3,1e-3,true);
      CHECK_FALSE(invalid.model_valid);CHECK(invalid.reason==3);
      CHECK(invalid.lambda_after==initial*.5);
      const auto missing=d.observe(2,1e-6,0,accepted,0,0,true);
      CHECK_FALSE(missing.model_valid);CHECK(missing.lambda_after==initial*.25);
    }
  }
}

TEST_CASE("terminal budget invalid observations use the selected policy floor", "[compression][lambda]") {
  for (bool terminal_window:{false,true}) {
    for (bool accepted:{false,true}) {
      DynamicLambda d;d.lambda=.001;d.propose(2,6,1e-6,0);
      const auto zero=d.observe(2,0,0,accepted,1e-3,1e-3,terminal_window);
      CHECK_FALSE(zero.model_valid);
      CHECK(zero.budget_feedback_active==terminal_window);
      CHECK(zero.lambda_after==(terminal_window?.0005:.05));
      CHECK(zero.reason==3);
      DynamicLambda missing;missing.propose(2,6,1e-6,0);
      const auto no_slack=missing.observe(2,1e-6,0,accepted,0,0,terminal_window);
      CHECK(no_slack.model_valid==!terminal_window);
      CHECK(no_slack.budget_feedback_active==terminal_window);
    }
  }
}

TEST_CASE("clearing an exact or unavailable response preserves learned confidence", "[compression][lambda]") {
  DynamicLambda d;
  d.lambda=.4;
  d.propose(2,200,1e-6,0);
  REQUIRE(d.model);
  const auto trace=d.invalidate_response();
  CHECK(trace.reason==4);
  CHECK(trace.lambda_after==.4);
  CHECK_FALSE(d.model);
  CHECK(d.a==0);
  CHECK(d.p==0);
  CHECK(d.propose(2,200,0,0)==2);
  CHECK(d.observe(2,0,0,true).lambda_after==.2);
  d.clear_response();
  CHECK(d.observe(2,0,0,true).lambda_after==.2);
}
