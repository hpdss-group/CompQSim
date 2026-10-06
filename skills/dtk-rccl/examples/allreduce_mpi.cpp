#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define MPI_OK(x) do { int e=(x); if(e!=MPI_SUCCESS) { std::fprintf(stderr,"MPI failed\n"); MPI_Abort(MPI_COMM_WORLD,e); std::exit(1); } } while(0)
#define HIP_OK(x) do { hipError_t e=(x); if(e!=hipSuccess) { std::fprintf(stderr,"HIP: %s\n",hipGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD,1); std::exit(1); } } while(0)
#define RCCL_OK(x) do { ncclResult_t e=(x); if(e!=ncclSuccess) { std::fprintf(stderr,"RCCL: %s\n",ncclGetErrorString(e)); MPI_Abort(MPI_COMM_WORLD,1); std::exit(1); } } while(0)
int main(int argc,char** argv) {
 if(MPI_Init(&argc,&argv)!=MPI_SUCCESS)return 1;
 int rank,nranks,localrank; MPI_Comm local;
 MPI_OK(MPI_Comm_rank(MPI_COMM_WORLD,&rank)); MPI_OK(MPI_Comm_size(MPI_COMM_WORLD,&nranks));
 MPI_OK(MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local));
 MPI_OK(MPI_Comm_rank(local,&localrank));
 int available=0;HIP_OK(hipGetDeviceCount(&available));
 // Schedulers may expose one physical card as visible index 0 per process.
 int device=available==1?0:localrank;
 if(available<1 || device>=available) { std::fprintf(stderr,"rank %d invalid visible-device mapping\n",rank);MPI_Abort(MPI_COMM_WORLD,2);return 2; }
 // Launcher must ensure distinct physical cards when one visible card is assigned per process.
 HIP_OK(hipSetDevice(device));
 ncclUniqueId id; if(rank==0)RCCL_OK(ncclGetUniqueId(&id));
 MPI_OK(MPI_Bcast(&id,sizeof(id),MPI_BYTE,0,MPI_COMM_WORLD));
 ncclComm_t comm;RCCL_OK(ncclCommInitRank(&comm,nranks,id,rank));
 hipStream_t stream;HIP_OK(hipStreamCreate(&stream));
 const int count=1024;float *send,*recv;
 HIP_OK(hipMalloc(&send,count*sizeof(float)));HIP_OK(hipMalloc(&recv,count*sizeof(float)));
 std::vector<float> host(count,float(rank+1));
 HIP_OK(hipMemcpy(send,host.data(),count*sizeof(float),hipMemcpyHostToDevice));
 RCCL_OK(ncclAllReduce(send,recv,count,ncclFloat,ncclSum,comm,stream));
 HIP_OK(hipStreamSynchronize(stream));
 HIP_OK(hipMemcpy(host.data(),recv,count*sizeof(float),hipMemcpyDeviceToHost));
 float expected=float(nranks*(nranks+1)/2);int ok=1,allok=0;
 for(float x:host)if(x!=expected)ok=0;
 MPI_OK(MPI_Allreduce(&ok,&allok,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD));
 if(rank==0)std::printf("MPI AllReduce %d ranks: %s\n",nranks,allok?"PASS":"FAIL");
 RCCL_OK(ncclCommDestroy(comm));HIP_OK(hipStreamDestroy(stream));HIP_OK(hipFree(send));HIP_OK(hipFree(recv));
 MPI_OK(MPI_Comm_free(&local));MPI_OK(MPI_Finalize());return allok?0:1;
}
