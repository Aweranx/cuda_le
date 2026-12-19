#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

template <unsigned int blockSize, int ELEMENT_PER_THREAD>
__global__ void reduce6(const float *d_in, float *d_out) {
  static_assert(blockSize >= 32 && (blockSize & (blockSize - 1)) == 0,
                "blockSize must be a power of 2 and >= 32");

  // block级共享 block_local
  __shared__ float sdata[blockSize];

  // OPTIMIZECOMPLETED: 调整 block 数量，每个线程在寄存器内累加多个元素，大幅降低同步与 Shared Memory 开销
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockSize * ELEMENT_PER_THREAD) + threadIdx.x;

  float sum = 0.0f;
#pragma unroll 8
  for (int iter = 0; iter < ELEMENT_PER_THREAD; ++iter) {
    sum += d_in[i + iter * blockSize];
  }
  sdata[tid] = sum;
  __syncthreads();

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

void launch_reduce6(int block_num, const float *d_in, float *d_out) {
  dim3 Grid(block_num, 1);
  dim3 Block(THREAD_PER_BLOCK, 1);
  // N = 32M, THREAD_PER_BLOCK = 256 -> block_num * ELEMENT_PER_THREAD = 131072
  switch (block_num) {
  case 32:
    reduce6<THREAD_PER_BLOCK, 4096><<<Grid, Block>>>(d_in, d_out);
    break;
  case 64:
    reduce6<THREAD_PER_BLOCK, 2048><<<Grid, Block>>>(d_in, d_out);
    break;
  case 128:
    reduce6<THREAD_PER_BLOCK, 1024><<<Grid, Block>>>(d_in, d_out);
    break;
  case 256:
    reduce6<THREAD_PER_BLOCK, 512><<<Grid, Block>>>(d_in, d_out);
    break;
  case 512:
    reduce6<THREAD_PER_BLOCK, 256><<<Grid, Block>>>(d_in, d_out);
    break;
  case 1024:
    reduce6<THREAD_PER_BLOCK, 128><<<Grid, Block>>>(d_in, d_out);
    break;
  case 2048:
    reduce6<THREAD_PER_BLOCK, 64><<<Grid, Block>>>(d_in, d_out);
    break;
  case 4096:
    reduce6<THREAD_PER_BLOCK, 32><<<Grid, Block>>>(d_in, d_out);
    break;
  case 8192:
    reduce6<THREAD_PER_BLOCK, 16><<<Grid, Block>>>(d_in, d_out);
    break;
  case 16384:
    reduce6<THREAD_PER_BLOCK, 8><<<Grid, Block>>>(d_in, d_out);
    break;
  case 32768:
    reduce6<THREAD_PER_BLOCK, 4><<<Grid, Block>>>(d_in, d_out);
    break;
  case 65536:
    reduce6<THREAD_PER_BLOCK, 2><<<Grid, Block>>>(d_in, d_out);
    break;
  default:
    fprintf(stderr,
            "Unsupported block_num=%d (choose power of 2 in [32, 65536])\n",
            block_num);
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  constexpr int N = 32 * 1024 * 1024;
  int block_num = (argc > 1) ? std::atoi(argv[1]) : 8192;
  int num_per_block = N / block_num;

  std::vector<float> host_in(N, 1.0f);
  std::vector<float> host_out(block_num);
  std::vector<float> res(block_num);

  thrust::device_vector<float> device_in = host_in;
  thrust::device_vector<float> device_out = host_out;

  // 计算每个block加完以后的值
  for (int i = 0; i < block_num; i++) {
    float cur = 0;
    for (int j = 0; j < num_per_block; j++) {
      cur += host_in[i * num_per_block + j];
    }
    res[i] = cur;
  }

  launch_reduce6(block_num, thrust::raw_pointer_cast(device_in.data()),
                 thrust::raw_pointer_cast(device_out.data()));

  thrust::copy(device_out.begin(), device_out.end(), host_out.begin());
  if (check(host_out, res, block_num))
    printf("block_num=%d, ELEMENT_PER_THREAD=%d: the ans is right\n", block_num,
           num_per_block / THREAD_PER_BLOCK);
  else {
    printf("block_num=%d: the ans is wrong\n", block_num);
    for (int i = 0; i < std::min(block_num, 16); i++) {
      printf("%lf ", host_out[i]);
    }
    printf("\n");
    return 1;
  }
}
