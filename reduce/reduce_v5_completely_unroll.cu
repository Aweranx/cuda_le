#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda.h>
#include <sys/time.h>
#include <thrust/device_vector.h>
#include <time.h>
#include <vector>

#define THREAD_PER_BLOCK 256

template <unsigned int blockSize>
__device__ void warpReduce(float *cache, unsigned int tid) {
  if constexpr (blockSize >= 64) {
    cache[tid] += cache[tid + 32];
    __syncwarp();
  }
  if constexpr (blockSize >= 32) {
    if (tid < 16) {
      cache[tid] += cache[tid + 16];
    }
    __syncwarp();
  }
  if constexpr (blockSize >= 16) {
    if (tid < 8) {
      cache[tid] += cache[tid + 8];
    }
    __syncwarp();
  }
  if constexpr (blockSize >= 8) {
    if (tid < 4) {
      cache[tid] += cache[tid + 4];
    }
    __syncwarp();
  }
  if constexpr (blockSize >= 4) {
    if (tid < 2) {
      cache[tid] += cache[tid + 2];
    }
    __syncwarp();
  }
  if constexpr (blockSize >= 2) {
    if (tid < 1) {
      cache[tid] += cache[tid + 1];
    }
  }
}

template <unsigned int blockSize>
__global__ void reduce5(const float *d_in, float *d_out) {
  static_assert(blockSize >= 32 && (blockSize & (blockSize - 1)) == 0,
                "blockSize must be a power of 2 and >= 32");

  // block级共享 block_local
  __shared__ float sdata[blockSize];

  // each thread loads two elements from global to shared mem
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockSize * 2) + threadIdx.x;
  sdata[tid] = d_in[i] + d_in[i + blockSize];
  __syncthreads();

  // OPTIMIZECOMPLETED: 借助模板参数 blockSize 在编译期完全展开循环，消除循环变量与条件分支开销
  if constexpr (blockSize >= 512) {
    if (tid < 256) {
      sdata[tid] += sdata[tid + 256];
    }
    __syncthreads();
  }
  if constexpr (blockSize >= 256) {
    if (tid < 128) {
      sdata[tid] += sdata[tid + 128];
    }
    __syncthreads();
  }
  if constexpr (blockSize >= 128) {
    if (tid < 64) {
      sdata[tid] += sdata[tid + 64];
    }
    __syncthreads();
  }

  if (tid < 32) {
    warpReduce<blockSize>(sdata, tid);
  }
  // write result for this block to global mem
  if (tid == 0) {
    d_out[blockIdx.x] = sdata[0];
  }
}

bool check(std::vector<float> &out, std::vector<float> &res, int n) {
  for (int i = 0; i < n; i++) {
    if (out[i] != res[i])
      return false;
  }
  return true;
}

int main() {
  constexpr int N = 32 * 1024 * 1024;
  std::vector<float> host_in(N);

  constexpr int NUM_PER_BLOCK = 2 * THREAD_PER_BLOCK;
  int block_num = N / NUM_PER_BLOCK;
  std::vector<float> host_out(block_num);
  thrust::device_vector<float> device_out = host_out;
  std::vector<float> res(block_num);

  for (int i = 0; i < N; i++) {
    host_in[i] = 1;
  }
  thrust::device_vector<float> device_in = host_in;

  // 计算每个block加完以后的值
  for (int i = 0; i < block_num; i++) {
    float cur = 0;
    for (int j = 0; j < NUM_PER_BLOCK; j++) {
      cur += host_in[i * NUM_PER_BLOCK + j];
    }
    res[i] = cur;
  }

  // 每个grid有多少个block
  dim3 Grid(block_num, 1);
  // 每个block有多少个thread
  dim3 Block(THREAD_PER_BLOCK, 1);

  reduce5<THREAD_PER_BLOCK><<<Grid, Block>>>(
      thrust::raw_pointer_cast(device_in.data()),
      thrust::raw_pointer_cast(device_out.data()));

  thrust::copy(device_out.begin(), device_out.end(), host_out.begin());
  if (check(host_out, res, block_num))
    printf("the ans is right\n");
  else {
    printf("the ans is wrong\n");
    for (int i = 0; i < block_num; i++) {
      printf("%lf ", host_out[i]);
    }
    printf("\n");
  }
}
