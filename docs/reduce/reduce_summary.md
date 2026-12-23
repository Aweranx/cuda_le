## 教程
https://zhuanlan.zhihu.com/p/426978026
https://github.com/Liu-xiandong/How_to_optimize_in_GPU

## Roofline分析
- reduce是Memory-bound，每访存1个float（4个字节）计算1次加法。
- RTX5060ti的理论显存带宽约 448 GB/s，每秒最多读取 448/4 = 112G 个float，即计算能力理论最高为 0.11 TFLOPS。
- RTX 5060 Ti 的 CUDA Core（FP32 单精度）理论峰值算力约为 24 TFLOPS

## 优化目标
- 数组大小为`134.2MB`(1000进制)，全从DRAM读到shared memory，物理时间下界为300us。
- 将计算操作优化到基本只有20-50us，即总时间为350us。
- DRAM Throughput到90%，意即整个计算过程仅让DRAM空闲10%。
- 优化极限就是读完即算完。

## 优化手段
1. **合并访存**：合并访存看的是**同 Warp（`tid=0..31`）执行同一条指令时**的地址是否连续，而非单线程前后两次读是否相邻。
   - `d_in[i]` 与 `d_in[i + blockSize]`：`tid` 系数为 1，两条指令分别访问 `[0..31]`、`[256..287]`，各自紧挨着铺满 128B（4 个 32B sector），**0 浪费**。
   - 标量 `d_in[2*i]` 与 `d_in[2*i+1]`：`tid` 系数为 2，第 1 条指令访问 `[0, 2, 4, ..., 62]`，跳过奇数却被迫按 32B 整块搬回 256B（8 个 sector），**事务数翻倍**；如需单线程连读相邻元素，改用 `float2`/`float4` 向量化读取。
2. 减少取余等复杂指令的使用。
3. 一个warp里的线程执行同样的分支，减少发散。
4. 改变一个线程处理的元素个数，减少block的数量来优化片上开销。
5. 使用shuffle减少访问shared memory次数。

## summary
写 CUDA kernel 时考虑四个视角：
1. Grid：把整个大任务拆成很多block，在reduce里就是将整个数组拆分成`THREAD_PER_BLOCK * ELEMENT_PER_THREAD `大小的向量。
2. Block：循环的终止条件、shared memory分配、块内线程同步，就是一块kernel的骨架部分。
3. Thread：单线程的具体执行逻辑如条件判断、数据读写和实际计算。
4. warp：验证功能正确后的调优单位（合并访存、分支发散、Bank Conflict、Warp Shuffle）。
