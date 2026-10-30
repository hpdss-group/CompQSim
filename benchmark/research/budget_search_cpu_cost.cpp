#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include "compression/error_control.hpp"
namespace ec=compqsim::compression;
int main() {
  std::cout << std::setprecision(17) << "[";
  const double angles[]={1e-6,.005,0.,0.,1e-160};
  const double scales[]={1.,1.,1.+1e-6,1.-1e-6,1.};
  for(unsigned i=0;i<5;++i) {
    ec::ErrorController controller(ec::ControlMode::kFidelityModel,1e-3,.999,4);
    std::complex<double> u[]={{1.,0.},{0.,0.}};
    std::complex<double> v[]={{scales[i]*std::cos(angles[i]),0.},{scales[i]*std::sin(angles[i]),0.}};
    auto q=ec::summarize_quality({ec::measure_block_quality(u,v,2)});
    auto accepted=controller.proposal();controller.commit(q);
    const unsigned count=i==4 ? 100 : 2000;
    volatile double sink=controller.predict_next_factor(q,accepted,true,true);
    auto start=std::chrono::steady_clock::now();
    for(unsigned k=0;k<count;++k)sink=controller.predict_next_factor(q,accepted,true,true);
    auto end=std::chrono::steady_clock::now();
    double us=std::chrono::duration<double,std::micro>(end-start).count()/count;
    if(i)std::cout << ",";
    std::cout << "{\"fixture\":" << i << ",\"calls\":" << count << ",\"microseconds_per_call\":" << us
              << ",\"predicted_factor\":" << sink << "}";
  }
  std::cout << "]\n";
}
