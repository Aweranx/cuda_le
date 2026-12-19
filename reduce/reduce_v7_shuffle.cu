#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <sys/time.h>
#include <thrust/device_vector.h>
#include <time.h>
#include <vector>

#define THREAD_PER_BLOCK 256
constexpr unsigned int WARP_SIZE = 32;

template <unsigned int blockSize>
__device__ __forceinline__ float warpReduceSum(float sum) {
  if constexpr (blockSize >= 32)
    sum += __shfl_down_sync(0xffffffff, sum, 16);
  if constexpr (blockSize >= 16)
    sum += __shfl_down_sync(0xffffffff, sum, 8);
  if constexpr (blockSize >= 8)
    sum += __shfl_down_sync(0xffffffff, sum, 4);
  if constexpr (blockSize >= 4)
    sum += __shfl_down_sync(0xffffffff, sum, 2);
  if constexpr (blockSize >= 2)
    sum += __shfl_down_sync(0xffffffff, sum, 1);
  return sum;
}

template <unsigned int blockSize>
__global__ void reduce7(const float *d_in, float *d_out, unsigned int n) {
  static_assert(blockSize >= WARP_SIZE && blockSize <= 1024 &&
                    (blockSize & (blockSize - 1)) == 0,
                "blockSize must be a power of 2 in [32, 1024]");

  float sum = 0.0f;

  // Grid-stride loop：每个线程先在寄存器中累加多个元素
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockSize * 2) + tid;
  unsigned int gridSize = blockSize * 2 * gridDim.x;

  // 每个线程处理32*2=64个数，循环32次，每次2个
  // 循环结束后相当于把32M 个数压缩累加成了 256 × 2048（512K）个局部和，
  // 每个线程自己的寄存器里只留了 1 个 sum
  while (i < n) {
    sum += d_in[i];
    if (i + blockSize < n) {
      sum += d_in[i + blockSize];
    }
    i += gridSize;
  }

  // 每个 Warp 只需 1 个 float 存局部和（仅 32 个 float = 128 B）
  __shared__ float warpLevelSums[WARP_SIZE];
  const unsigned int laneId = tid % WARP_SIZE;
  const unsigned int warpId = tid / WARP_SIZE;

  // OPTIMIZECOMPLETED: 第一级归约 —— 各 Warp 内使用寄存器级 Warp Shuffle
  sum = warpReduceSum<blockSize>(sum);

  // 将整个block管理的元素局部和放到了sharedmemory的前八个地址
  if (laneId == 0) {
    warpLevelSums[warpId] = sum;
  }
  __syncthreads();

  // OPTIMIZECOMPLETED: 第二级归约 —— Warp 0 将所有 Warp 的局部和再 Shuffle 成 1 个值
  // 让 Warp 0 的前 8 个线程把 Shared Memory 里那 8 个 Warp 局部和各自领回自己的寄存器
  sum = (tid < blockSize / WARP_SIZE) ? warpLevelSums[laneId] : 0.0f;
  if (warpId == 0) {
    sum = warpReduceSum<blockSize / WARP_SIZE>(sum);
  }

  // write result for this block to global mem
  if (tid == 0) {
    d_out[blockIdx.x] = sum;
  }
}

int main(int argc, char **argv) {
  constexpr unsigned int N = 32 * 1024 * 1024;
  int block_num = (argc > 1) ? std::atoi(argv[1]) : 2048;

  std::vector<float> host_in(N, 1.0f);
  std::vector<float> host_out(block_num);

  thrust::device_vector<float> device_in = host_in;
  thrust::device_vector<float> device_out(block_num);

  // 用 double 避免 N = 32M > 2^24 时单精度顺序累加精度丢失
  double cpu_sum = 0.0;
  for (unsigned int i = 0; i < N; ++i) {
    cpu_sum += host_in[i];
  }

  dim3 Grid(block_num, 1);
  dim3 Block(THREAD_PER_BLOCK, 1);

  reduce7<THREAD_PER_BLOCK><<<Grid, Block>>>(
      thrust::raw_pointer_cast(device_in.data()),
      thrust::raw_pointer_cast(device_out.data()), N);

  thrust::copy(device_out.begin(), device_out.end(), host_out.begin());

  double gpu_sum = 0.0;
  for (int i = 0; i < block_num; ++i) {
    gpu_sum += host_out[i];
  }

  if (std::fabs(gpu_sum - cpu_sum) < 1e-3) {
    printf("block_num=%d: the ans is right (sum=%.0f)\n", block_num, gpu_sum);
  } else {
    printf("block_num=%d: the ans is wrong (gpu=%.2f, cpu=%.2f)\n", block_num,
           gpu_sum, cpu_sum);
    return 1;
  }
}
