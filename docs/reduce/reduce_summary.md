## Roofline分析
- reduce是Memory-bound，每访存1个float（4个字节）计算1次加法。
- RTX5060ti的理论显存带宽约 448 GB/s，每秒最多读取 448/4 = 112G 个float，即 0.11 TFLOPS。
- RTX 5060 Ti 的 CUDA Core（FP32 单精度）理论峰值算力约为 24 TFLOPS

## 优化目标
- 数组大小为`134.2MB`(1000进制)，全从DRAM读到shared memory，物理时间下界为300us。
- 将计算操作优化到基本只有20-50us，即总时间为350us。
- DRAM Throughput到90%，意即整个计算过程仅让DRAM空闲10%。
- 优化极限就是读完即算完。