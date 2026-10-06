#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define HIP_OK(x) do { hipError_t e=(x); if(e!=hipSuccess) { std::fprintf(stderr,"HIP: %s\n",hipGetErrorString(e)); std::exit(1); } } while(0)
#define RCCL_OK(x) do { ncclResult_t e=(x); if(e!=ncclSuccess) { std::fprintf(stderr,"RCCL: %s\n",ncclGetErrorString(e)); std::exit(1); } } while(0)
int main(int argc,char** argv) {
 int available=0; HIP_OK(hipGetDeviceCount(&available));
 int n=argc>1?std::atoi(argv[1]):available;
 if(n<1 || n>available) { std::fprintf(stderr,"requested %d, visible %d\n",n,available);return 2; }
 const int count=1024;
 std::vector<int> devices(n); std::vector<ncclComm_t> comms(n);
 std::vector<hipStream_t> streams(n); std::vector<float*> send(n),recv(n);
 for(int i=0;i<n;++i)devices[i]=i;
 RCCL_OK(ncclCommInitAll(comms.data(),n,devices.data()));
 for(int i=0;i<n;++i) {
  HIP_OK(hipSetDevice(i)); HIP_OK(hipStreamCreate(&streams[i]));
  HIP_OK(hipMalloc(&send[i],count*sizeof(float))); HIP_OK(hipMalloc(&recv[i],count*sizeof(float)));
  std::vector<float> host(count,float(i+1));
  HIP_OK(hipMemcpy(send[i],host.data(),count*sizeof(float),hipMemcpyHostToDevice));
 }
 RCCL_OK(ncclGroupStart());
 for(int i=0;i<n;++i) {
  HIP_OK(hipSetDevice(i));
  RCCL_OK(ncclAllReduce(send[i],recv[i],count,ncclFloat,ncclSum,comms[i],streams[i]));
 }
 RCCL_OK(ncclGroupEnd());
 bool correct=true; const float expected=float(n*(n+1)/2);
 for(int i=0;i<n;++i) {
  HIP_OK(hipSetDevice(i)); HIP_OK(hipStreamSynchronize(streams[i]));
  std::vector<float> host(count);
  HIP_OK(hipMemcpy(host.data(),recv[i],count*sizeof(float),hipMemcpyDeviceToHost));
  for(float x:host)if(x!=expected)correct=false;
  RCCL_OK(ncclCommDestroy(comms[i])); HIP_OK(hipStreamDestroy(streams[i]));
  HIP_OK(hipFree(send[i]));HIP_OK(hipFree(recv[i]));
 }
 std::printf("AllReduce %d ranks: %s (expected %.1f)\n",n,correct?"PASS":"FAIL",expected);
 return correct?0:1;
}
