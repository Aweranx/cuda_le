## reduce_v0_baseline
| 指标 | 当前值 | 含义与诊断 |
| --- | --- | --- |
| `Duration` | `693.73 us` | Kernel 耗时。32M 个 `float`（约 135.3 MB 读写），当前有效带宽 ≈ 195 GB/s。 |
| `DRAM Throughput` | `46.65%` | Reduce 算子真正的“进度条”。RTX 5060 Ti 理论显存带宽约 448 GB/s，Reduce 是纯 Memory-bound 算子（读 4 字节只做 1 次加法），终极目标是把它拉到 85%~90%+（耗时压到 ~340 us）。现在只用到不到一半，说明还有 ~2 倍 优化空间。 |
| `Compute (SM) Throughput` | `85.52%` | 第一个瓶颈！ 一个简单求和把 SM 跑到了 85%，不是因为算力打满了，而是你代码里的 `tid % (2 * s) == 0` 造成的：GPU 上整数取模 `%` 非常贵（被编译成一大串指令），加上严重的 Warp Divergence（线程束分化），SM 85% 的时间都在做无用功。 |
| `L1/TEX Cache Throughput` | `85.93%` | 第二个瓶颈！ NVIDIA GPU 里 Shared Memory 和 L1 共享同一套通路，上面 `Memory Throughput = 85.52%` 也是被它顶上去的（不是 DRAM）。每一轮都在 Shared Memory 上反复读写 + 跨步访问，把片上访存通路堵死了。 |