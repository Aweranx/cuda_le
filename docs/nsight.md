# Nsight (`ncu`) 测试速查

## 前置条件

- **Release 编译**：`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`
- **WSL2 权限报错 (`ERR_NVGPUCTRPERM`)**：Windows `NVIDIA 控制面板` -> `桌面` -> `启用开发者设置` -> `开发人员` -> `管理 GPU 性能计数器` -> `允许所有用户访问性能计数器`（不生效时在 Windows 执行 `wsl --shutdown`）。

---

## Reduce（Memory-bound）

### 核心指标

| 指标 | `ncu` Metric 名 | 关注点 |
| :--- | :--- | :--- |
| **Duration** | `gpu__time_duration.sum` | Kernel 耗时（越低越好） |
| **DRAM Throughput** | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 显存带宽达峰率（核心进度条，目标 90%+） |
| **DRAM 带宽** | `dram__bytes.sum.per_second` | 显存实际吞吐（GB/s） |
| **Compute (SM)** | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | 片上计算占用（避免抢先打满拖慢 DRAM） |
| **L1/TEX Cache** | `l1tex__throughput.avg.pct_of_peak_sustained_active` | L1 / Shared Memory 通路占用 |

### 测试命令

```bash
ncu --kernel-name regex:reduce \
  --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum.per_second,sm__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_active \
  ./build/reduce/<可执行文件名>
```

### 诊断命令（排查 Bank Conflict 与 `__syncthreads` 停顿）

```bash
ncu --kernel-name regex:reduce \
  --metrics gpu__time_duration.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio \
  ./build/reduce/<可执行文件名>
```

---

## GEMM（Compute-bound）

### 核心指标

| 指标 | `ncu` Metric 名 | 关注点 |
| :--- | :--- | :--- |
| **Duration** | `gpu__time_duration.sum` | Kernel 耗时（计算有效算力 `TFLOPS = 2MNK / Duration` 及 vs cuBLAS 占比） |
| **Compute (SM)** | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | 算力达峰率（主进度条） |
| **FMA 管线活跃率** | `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | SGEMM 中真正做 FP32 乘加的占比 |
| **Tensor 管线活跃率** | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | FP16/BF16 Tensor Core 利用率 |
| **DRAM Throughput** | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 显存带宽占比（做好 Tiling 后不应顶满） |
| **L1/TEX Cache** | `l1tex__throughput.avg.pct_of_peak_sustained_active` | Shared Memory / L1 吞吐 |

### 诊断指标

| 指标 | `ncu` Metric 名 | 关注点 |
| :--- | :--- | :--- |
| **每线程寄存器数** | `launch__registers_per_thread` | 决定 Occupancy 上限（Register Tiling 重点看） |
| **Local Mem 读/写字节** | `l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum` / `..._st.sum` | 非 0 表示发生寄存器 Spill，需立刻排查 |
| **Shared Mem Bank Conflict** | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` / `..._st.sum` | Padding / Swizzle 消除冲突 |
| **Warp 停顿（Wait Global）** | `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` | 等 Global Memory（用 `float4` + 双缓冲 / `cp.async` 缓解） |
| **Warp 停顿（Wait Shared）** | `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio` | 等 Shared Memory（加大寄存器复用缓解） |
| **Warp 停顿（MIO 队列）** | `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio` | Shared Memory 指令队列堵塞（用 `LDS.128` 缓解） |
| **Warp 停顿（Barrier）** | `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` | 等 `__syncthreads()`（用双缓冲缓解） |

### 测试命令

```bash
ncu --kernel-name regex:gemm \
  --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_active \
  ./build/gemm/<可执行文件名>
```

### 诊断命令（排查 Spill、Bank Conflict 与 Warp 停顿）

```bash
ncu --kernel-name regex:gemm \
  --metrics gpu__time_duration.sum,launch__registers_per_thread,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio \
  ./build/gemm/<可执行文件名>
```
