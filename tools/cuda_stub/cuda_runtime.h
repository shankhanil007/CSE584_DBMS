// Minimal declarations so clang can type-check CUDA host+device code without the CUDA SDK.
#pragma once
#include <stddef.h>
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#include <__clang_cuda_builtin_vars.h>
struct dim3 { unsigned x, y, z; __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
typedef int cudaError_t; enum { cudaSuccess = 0 };
typedef struct CUevent_st* cudaEvent_t; typedef struct CUstream_st* cudaStream_t;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
extern "C" {
__host__ cudaError_t cudaMalloc(void**, size_t);
__host__ cudaError_t cudaFree(void*);
__host__ cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
__host__ cudaError_t cudaMemset(void*, int, size_t);
__host__ cudaError_t cudaDeviceSynchronize(void);
__host__ cudaError_t cudaEventCreate(cudaEvent_t*);
__host__ cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = 0);
__host__ cudaError_t cudaEventSynchronize(cudaEvent_t);
__host__ cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
__host__ const char* cudaGetErrorString(cudaError_t);
__host__ cudaError_t cudaGetLastError(void);
__host__ cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);
}
template <class T> __host__ cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc((void**)p, n); }
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ long long atomicMin(long long*, long long);
__device__ long long atomicMax(long long*, long long);
__device__ unsigned long long __shfl_down_sync(unsigned, unsigned long long, unsigned, int = 32);
__device__ long long __shfl_down_sync(unsigned, long long, unsigned, int = 32);
__device__ void __syncthreads(void);
__device__ unsigned __ballot_sync(unsigned, int);
__device__ int __popc(unsigned);
