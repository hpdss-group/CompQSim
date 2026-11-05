#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <complex>
#include <limits>
#include "compression/error_control.hpp"

namespace {
namespace ec = compqsim::compression;
ec::StageQuality quality(double angle, double scale=1.0) {
  const std::complex<double> u[]={{1.,0.},{0.,0.}};
  const std::complex<double> v[]={{scale*std::cos(angle),0.},{scale*std::sin(angle),0.}};
  return ec::summarize_quality({ec::measure_block_quality(u,v,2)});
}
}

TEST_CASE("budget search grows beyond four with genuine modeled headroom", "[compression][budget]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController c(ec::ControlMode::kFidelityModel,1e-3,.999,4,strategy);
  const auto q=quality(1e-6);const auto accepted=c.proposal();
  REQUIRE(c.accepts(q));c.commit(q);
  const auto before=c.used_angle();
  const auto factor=c.predict_next_factor(q,accepted,true,true);
  CHECK(std::isfinite(factor));CHECK(factor/accepted.factor>4.0);
  CHECK(c.used_angle()==before);CHECK(c.completed_stages()==1);
  CHECK(c.predict_next_factor(q,accepted,true,false)/accepted.factor==2.0);
}

TEST_CASE("budget search obeys analytic remaining positive norm budget", "[compression][budget]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  constexpr double eps=1e-6,loss=.99*(1-.999);
  ec::ErrorController c(ec::ControlMode::kFidelityModel,1e-3,.999,4,strategy);
  const auto q=quality(0.,1.+eps);const auto accepted=c.proposal();
  REQUIRE(c.accepts(q));c.commit(q);
  const auto next=c.proposal();
  const double cap=std::min(.8*(std::log1p(next.delta)-c.used_log_norm()),
                            (std::log1p(loss)-c.used_log_norm())/3.);
  const double actual_eps=(1.+eps)-1.;
  const double expected=std::expm1(cap/2.)/actual_eps;
  const double scale=c.predict_next_factor(q,accepted,true,true)/accepted.factor;
  CHECK(scale>4.);CHECK(std::abs(scale/expected-1.)<1e-8);
}

TEST_CASE("budget search avoids disconnected radial phase-flip island", "[compression][budget]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  constexpr double eps=1e-6,loss=.99*(1-.999);
  ec::ErrorController c(ec::ControlMode::kFidelityModel,1e-3,.999,4,strategy);
  const auto q=quality(0.,1.-eps);const auto accepted=c.proposal();
  REQUIRE(c.accepts(q));c.commit(q);
  const auto next=c.proposal();
  const double min_log=std::max(-.8*(c.used_log_norm()-std::log1p(-next.delta)),
                               (std::log1p(-loss)-c.used_log_norm())/3.);
  const double actual_eps=1.-(1.-eps);
  const double expected=-std::expm1(min_log/2.)/actual_eps;
  const double scale=c.predict_next_factor(q,accepted,true,true)/accepted.factor;
  CHECK(scale>4.);CHECK(scale<1000.);CHECK(std::abs(scale/expected-1.)<1e-8);
  // The remote feasible norm island is near scale 2/eps; it must not be selected.
}

TEST_CASE("budget search keeps zero-error and rejected proposals unchanged", "[compression][budget]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController c(ec::ControlMode::kFidelityModel,1e-3,.999,4,strategy);
  const auto q=quality(0.);const auto accepted=c.proposal();c.commit(q);
  CHECK(c.predict_next_factor(q,accepted,true,true)==accepted.factor);
  const auto bad=quality(.5);REQUIRE_FALSE(c.accepts(bad));c.reject(bad);
  const double reduced=c.proposal().factor;
  CHECK(c.predict_next_factor(quality(1e-6),accepted,true,true)==reduced);
}

TEST_CASE("budget search remains finite for extremely small local error", "[compression][budget]") {
  const auto strategy = GENERATE(compqsim::FidelityStrategy::kTriangle,
                                 compqsim::FidelityStrategy::kRss);
  ec::ErrorController c(ec::ControlMode::kFidelityModel,1e-3,.999,4,strategy);
  const auto q=quality(1e-160);const auto accepted=c.proposal();
  REQUIRE(c.accepts(q));c.commit(q);
  const double predicted=c.predict_next_factor(q,accepted,true,true);
  CHECK(std::isfinite(predicted));CHECK(predicted>0.);
}
