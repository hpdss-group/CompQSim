#include <hip/hip_runtime.h>
#include <hippfpl/batch_codec.hpp>
#include <hippfpl/rate_probe.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void need(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
struct Device {
  explicit Device(std::size_t size) { check(hipMalloc(&p, size)); }
  ~Device() { (void)hipFree(p); }
  void* p = nullptr;
  float* f() const { return static_cast<float*>(p); }
};
std::uint32_t word(const unsigned char* p) {
  std::uint32_t value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}
void run(bool rice, bool predict, bool defer, hipStream_t stream) {
  ::setenv("COMPQSIM_PFPL_RICE", rice ? "1" : "0", 1);
  ::setenv("COMPQSIM_PFPL_PREDICT", predict ? "1" : "0", 1);
  constexpr unsigned count = 4, n = 131072;
  constexpr float half = 0.000001f;
  hippfpl::BatchCodecF32 codec(hippfpl::CodecKind::kRaw, n, count, stream);
  const auto mem = codec.memory_requirements();
  Device in(count*mem.input_stride), packets(count*mem.packet_stride);
  Device preview(count*mem.input_stride), decoded(count*mem.input_stride);
  need(mem.input_stride == n*sizeof(float), "unexpected fixture stride");
  std::vector<float> x(n*count), before(n*count), after(n*count);
  std::uint32_t rng = 121;
  for (unsigned i=0; i<n; ++i) {
    x[i] = (0.233f + float(int((i/2 + i/317) % 173) - 86))*half;
    x[n+i] = i%5==0 ? 0.f : (float(int(i%35)-17)+0.17f)*half;
    x[2*n+i] = (i%2==0) ? x[i] : 0.f;
    x[3*n+i] = (i%2==1) ? x[i] : 0.f;
    if (i>=n-4096) {
      rng = rng*1664525u+1013904223u;
      std::uint32_t bits=0x41800000u|(rng & 0x807fffffu);
      std::memcpy(&x[n+i], &bits, 4);
    }
  }
  x[n+777]=17.f;
  check(hipMemcpy(in.p,x.data(),x.size()*sizeof(float),hipMemcpyHostToDevice));
  hippfpl::detail::set_dither_grid_scope(true);
  codec.submit_compression(in.f(), packets.p, count, half, preview.f(), defer);
  std::array<std::size_t,count> lengths{};
  codec.finish_compression(lengths.data());
  if (defer) need(codec.materialize_compression(packets.p, stream),"deferred write failed");
  check(hipStreamSynchronize(stream));
  hippfpl::detail::set_dither_grid_scope(false);
  std::vector<unsigned char> wire(count*mem.packet_stride);
  check(hipMemcpy(wire.data(),packets.p,wire.size(),hipMemcpyDeviceToHost));
  codec.submit_decompression(packets.p,lengths.data(),decoded.f(),count);
  codec.finish_decompression();
  check(hipMemcpy(before.data(),preview.p,before.size()*4,hipMemcpyDeviceToHost));
  check(hipMemcpy(after.data(),decoded.p,after.size()*4,hipMemcpyDeviceToHost));
  need(!std::memcmp(before.data(),after.data(),after.size()*4),"shifted preview and reload differ");
  for (unsigned b=0; b<count; ++b) {
    const auto* head=wire.data()+b*mem.packet_stride;
    need((word(head)&0x80000000u)!=0, "fixture was encoded without the shifted grid");
    need((word(head)&0x0fffffffu)==mem.input_stride,"decoded extent or dither flag invalid");
    need(((word(head)&0x40000000u)!=0)==(b==1),"mixed-zero wire flag invalid");
    need(((word(head)&0x20000000u)!=0)==(b==2),"imaginary-zero mask flag invalid");
    need(((word(head)&0x10000000u)!=0)==(b==3),"real-zero mask flag invalid");
  }
  unsigned off_nearest=0;
  for (unsigned i=0; i<x.size(); ++i) {
    need(std::isfinite(after[i]) && std::abs(double(after[i])-x[i])<=
         double(half)+2*std::numeric_limits<float>::epsilon()*std::abs(x[i]),"invalid scalar reconstruction");
    if (x[i]==0.f) need(after[i]==0.f,"true zero lost");
    if (std::abs(x[i])>16.f) need(x[i]==after[i],"raw chunk or literal escape changed");
    if (i<n) {
      const double ordinary=std::round(x[i]/(2*half))*(2*half);
      off_nearest += std::abs(double(after[i])-ordinary)>0.001*half;
    }
  }
  need(off_nearest>n/2,"shifted path reconstructed the nearest grid");
}
}
int main() try {
  ::setenv("COMPQSIM_DITHER_GRID","1",1);
  hipStream_t stream;
  check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
  run(false,false,false,stream);
  run(true,true,true,stream);
  check(hipStreamDestroy(stream));
  std::cout << "DITHER_ROUNDTRIP_PASS\n";
  return 0;
} catch(const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
