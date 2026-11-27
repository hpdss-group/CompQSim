constexpr unsigned kPairs = 64, kBits = 16;

struct Spinor { float x, yr, yi; };
struct SpinorCode { std::uint16_t pitch, turn; };
struct Gram { double a,b,r,i; };
static_assert(sizeof(SpinorCode) == 4);

constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kTau = 6.28318530717958647692f;

__device__ Spinor from_code(SpinorCode code) {
  if (!code.pitch) return {1.f,0.f,0.f};
  float x, r, im, re;
  if (code.pitch == 65535u) {
    x = 0.f;
    r = 1.f;
  } else {
    sincosf(code.pitch*(kHalfPi/65535.f),&r,&x);
  }
  sincosf(code.turn*(kTau/65536.f),&im,&re);
  return {x,r*re,r*im};
}

__device__ unsigned expand(unsigned p, unsigned bit) {
  const unsigned low = (1u<<bit)-1u;
  return (p&low) | ((p&~low)<<1u);
}

template<bool Project>
__global__ void pair_model(const float2* x, unsigned bit, double* loss, SpinorCode* spinors, float2* representatives) {
  if constexpr (!Project) bit = blockIdx.y;
  const unsigned slot=blockIdx.x, lane=threadIdx.x;
  const unsigned outer=slot/kPilotTiles;
  const unsigned i=slot%kPilotTiles;
  const unsigned offset=(73u*outer)%(kTiles/kPilotTiles);
  const unsigned tile=Project ? slot : outer*kTiles+i*(kTiles/kPilotTiles)+offset;
  const auto p = tile*kPairs+lane;
  const auto first = expand(p,bit);
  const auto a = x[first], b = x[first | (1u<<bit)];
  const double ar=a.x, ai=a.y, br=b.x, bi=b.y;
  __shared__ Gram reduced[kPairs];
  reduced[lane] = {ar*ar+ai*ai,br*br+bi*bi,ar*br+ai*bi,ar*bi-ai*br};
  __syncthreads();
  for (unsigned stride=kPairs/2;stride;stride/=2u) {
    if (lane < stride) {
      auto& s = reduced[lane];
      const auto& t = reduced[lane+stride];
      s = {s.a+t.a,s.b+t.b,s.r+t.r,s.i+t.i};
    }
    __syncthreads();
  }
  const auto g = reduced[0];
  const double cross = hypot(g.r,g.i);
  const double high = .5*(g.a+g.b+hypot(g.a-g.b,2.*cross));
  if constexpr (!Project) {
    if (!lane) loss[std::size_t(bit)*gridDim.x+slot] =
        high > 0. ? fmax(0.,(g.a*g.b-cross*cross)/high) : 0.;
  } else {
    __shared__ Spinor v;
    if (!lane) {
      // Dominant eigenvector of the two-component input Gram matrix.
      const double first_weight = g.a >= g.b ? high-g.b : cross;
      const double second_weight = g.a >= g.b ? cross : high-g.a;
      const float pitch = first_weight > 0. || second_weight > 0. ?
          float(atan2(second_weight,first_weight)) : 0.f;
      const float turn = cross > 0. ? float(atan2(g.i,g.r)) : 0.f;
      const SpinorCode code{std::uint16_t(__float2int_rn(pitch*(65535.f/kHalfPi))),
                            std::uint16_t(__float2int_rn(turn*(65536.f/kTau)))};
      spinors[tile] = code;
      v = from_code(code);
    }
    __syncthreads();
    representatives[p] = make_float2(v.x*a.x+v.yr*b.x+v.yi*b.y,v.x*a.y+v.yr*b.y-v.yi*b.x);
  }
  return;
}

