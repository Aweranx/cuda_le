#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda.h>
#include <sys/time.h>
#include <thrust/device_vector.h>
#include <time.h>
#include <vector>

#define THREAD_PER_BLOCK 256

__global__ void reduce1(const float *d_in, float *d_out) {
  // block及共享 blcok_local
  __shared__ float sdata[THREAD_PER_BLOCK];

  // each thread loads one element from global to shared mem
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = d_in[i];
  // OPTIMIZEPOINT
  // 一个block上的所有warp都走到这一步才能继续向下 类似于latch
  __syncthreads();

  for (unsigned int s = 1; s < blockDim.x; s *= 2) {
    // OPTIMIZECOMPLETED:每一轮都只有前几个warp的线程在计算，后面的全都跳过
    // OPTIMIZEPOINT：warp的bank conflict
    // 以bank0为例：第一轮只有0和16线程冲突，第二轮就有0、8、16、24线程冲突
    int index = 2 * s * tid;
    if (index < blockDim.x) {
      sdata[index] += sdata[index + s];
    }
    // OPTIMIZEPOINT
    // 所有的warp都加完一轮，block再推向下一个状态
    __syncthreads();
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

  int block_num = N / THREAD_PER_BLOCK;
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
    for (int j = 0; j < THREAD_PER_BLOCK; j++) {
      cur += host_in[i * THREAD_PER_BLOCK + j];
    }
    res[i] = cur;
  }

  // 每个grid有多少个block
  dim3 Grid(N / THREAD_PER_BLOCK, 1);
  // 每个block有多少个thread
  dim3 Block(THREAD_PER_BLOCK, 1);

  reduce1<<<Grid, Block>>>(thrust::raw_pointer_cast(device_in.data()),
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