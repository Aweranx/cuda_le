# Nsight 性能测试速查

## 0. 前置条件

- **WSL2 权限（遇到 `ERR_NVGPUCTRPERM` 时）**：在 Windows 打开 **NVIDIA 控制面板** -> 顶部菜单 `桌面` -> 勾选 `启用开发者设置` -> 左侧 `开发人员` -> `管理 GPU 性能计数器` -> 选择 `允许所有用户访问性能计数器` -> 应用（不生效时在 Windows 终端执行 `wsl --shutdown` 重启）。
- **Release 编译**：测性能务必使用 Release 模式（不要加 `-G`）：
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j
  ```

---

## 1. Nsight Compute (`ncu`) —— 单 Kernel 剖析（主力）

### 终端快速查看
```bash
ncu --kernel-name regex:reduce ./build/reduce/reduce_v0_baseline
```
> `--kernel-name regex:<关键词>` 用于过滤（避免同时采集 `thrust` 等内部辅助 kernel）。

### 采集完整报告（用于 GUI 查看与多版本对比）
```bash
ncu --set full --kernel-name regex:reduce -o reduce_v0 -f ./build/reduce/reduce_v0_baseline
```
- 如果程序内有 warmup + 多次循环，用 `-s 1 -c 1` 跳过第 1 次并只采集 1 次：
  ```bash
  ncu --set full --kernel-name regex:reduce -s 1 -c 1 -o reduce_v0 -f ./build/reduce/reduce_v0_baseline
  ```
- **终端回看报告**：
  ```bash
  ncu -i reduce_v0.ncu-rep --page details
  ```
- **GUI 查看与对比**：在 Windows 安装 Nsight Compute，打开 `\\wsl.localhost\Ubuntu24.04\home\ranx\work\AIinfra\operator\cuda_le\reduce_v0.ncu-rep`，可拖入多个 `.ncu-rep` 做 Baseline 对比。
- **源码行级热点**：编译时加 `-lineinfo`（不影响性能），GUI 中即可按源码行定位瓶颈。

### 核心关注指标
- **Reduce（Memory-bound）**：`Duration`、`Memory (DRAM) Throughput [%]`、`Branch Efficiency`、Shared Memory Bank Conflict、`Achieved Occupancy`。
- **GEMM（Compute-bound）**：`Duration`、`Compute (SM) Throughput [%]`、Roofline 位置、L1/L2/Shared Memory 吞吐、Register 占用与 Occupancy。

---

## 2. Nsight Systems (`nsys`) —— 整体时间线与拷贝开销

```bash
nsys profile --stats=true -o reduce_v0_sys --force-overwrite=true ./build/reduce/reduce_v0_baseline
```
- `--stats=true` 会直接在终端汇总 CUDA API、H2D/D2H 内存拷贝与各 Kernel 耗时占比。
