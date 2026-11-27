#pragma once

// Count normal BIT/RZE bytes from the QABS labels, without emitting a packet.
// The four bitmap sizes and order match qaoa_rze_delta.hpp.
namespace native_pair_rate {
struct Chunk { unsigned bytes, live; };

template<unsigned Width>
__device__ inline unsigned transitions(const unsigned char* in, unsigned char* out, unsigned lane) {
  unsigned count=0;
  for (unsigned i=lane;i<Width/8u;i+=blockDim.x) {
    unsigned mask=0;
    for (unsigned j=0;j<8u;++j) {
      const unsigned id=8u*i+j;
      const unsigned prev=id ? in[id-1u] : 0u;
      mask|=unsigned(in[id]!=prev)<<j;
    }
    out[i]=static_cast<unsigned char>(mask);
    count+=__popc(mask);
  }
  return count;
}

__global__ __launch_bounds__(TPB) void quote_chunks(const float* source, const unsigned* labels,
                                                  float bound,Chunk* out) {
  constexpr unsigned count=CS/sizeof(float), octets=count/8u;
  __shared__ unsigned packed[2*count], masks[octets], sums[TPB];
  __shared__ unsigned char primary[2048], first[256], second[32], third[4];
  const auto lane=threadIdx.x;
  const auto offset=std::size_t(blockIdx.x)*count;
  unsigned live=0, invalid=0;
  const float inv=labels ? 0.f : .5f/bound;
  for (unsigned i=lane;i<count;i+=blockDim.x) {
    const auto value=source[offset+i];
    const auto word=__float_as_uint(value);
    live|=word&0x7fffffffu;
    if (!labels) {
      packed[i]=word;
      const float rounded=roundf(value*inv);
      invalid|=!isfinite(rounded) || rounded< -2147483648.f || rounded>=2147483648.f;
    }
  }
  const bool nonzero=__syncthreads_or(live!=0u);
  if (!labels && __syncthreads_or(invalid!=0u)) {
    if (!lane) out[blockIdx.x]={0u,2u};
    return;
  }
  if (!nonzero) {
    if (!lane) out[blockIdx.x]={2u,0u};
    return;
  }
  const auto* symbols=labels ? labels+offset : packed+count;
  if (!labels) {
    int extent=CS;
    d_QABS_4(extent,reinterpret_cast<byte*>(packed),reinterpret_cast<byte*>(packed+count),
             bound,std::numeric_limits<float>::infinity());
  }
  __syncthreads();
  unsigned body=0;
  const unsigned first_scalar=8u*lane;
  unsigned planes=0;
  for (unsigned i=0;i<8u;++i) planes|=symbols[first_scalar+i];
  masks[lane]=planes;
  body=__popc(planes);
  __syncthreads();
  for (unsigned i=lane;i<2048u;i+=blockDim.x) {
    const unsigned plane=31u-i/64u;
    const unsigned base=(i%64u)*8u;
    unsigned flags=0;
    for (unsigned b=0;b<8u;++b) flags|=((masks[base+(b^3u)]>>plane)&1u)<<b;
    primary[i]=static_cast<unsigned char>(flags);
  }
  __syncthreads();
  body+=transitions<2048u>(primary,first,lane);
  __syncthreads();
  body+=transitions<256u>(first,second,lane);
  __syncthreads();
  body+=transitions<32u>(second,third,lane);
  sums[lane]=body;
  __syncthreads();
  for (unsigned ext=TPB/2u;ext;ext/=2u) {
    if (lane<ext) sums[lane]+=sums[lane+ext];
    __syncthreads();
  }
  if (!lane) out[blockIdx.x]={sums[0] ? min(unsigned(CS),sums[0]+6u) : 2u,1u};
  return;
}
}  // namespace native_pair_rate
