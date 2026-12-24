# CUDA 基础核心笔记

##CUDA 2D 坐标系与切分逻辑

CUDA 的 `dim3(x, y)` 遵循平面坐标系 **`(列, 行)`**，而非矩阵下标 `(行, 列)`；`blockIdx` 与 `threadIdx` 坐标系完全一致：

```text
          x 轴 (col，水平向右) --->
            x = 0            x = 1
        +--------------+--------------+
y = 0   | Block(0, 0)  | Block(1, 0)  |  <- 第 0 行、第 1 列 → (x=1, y=0)
        +--------------+--------------+
y = 1   | Block(0, 1)  | Block(1, 1)  |  <- 第 1 行、第 0 列 → (x=0, y=1)
        +--------------+--------------+
  |
  v  y 轴 (row，垂直向下)
```

- **绑定铁律（保证按行连续的合并访存）**：
  - `x` ↔ `col` ↔ `width`（如 GEMM 的列维度 `N`）
  - `y` ↔ `row` ↔ `height`（如 GEMM 的行维度 `M`）
- **Grid 向上取整通用公式**：
  ```cpp
  dim3 Grid((width  + block_cover_x - 1) / block_cover_x,
            (height + block_cover_y - 1) / block_cover_y);
  ```

---

## 协作搬进 Shared Memory 再分配计算

| 场景类型 | 核心痛点 | 代表算子 |
| :--- | :--- | :--- |
| **1. 存在数据复用** | 同一个数据会被不同线程反复使用多次；直接反复读显存太慢，先搬进片上 Shared Memory 高速复用 | 分块 GEMM、图像 2D 卷积、FlashAttention |
| **2. 搬运队形 != 计算队形** | 按计算逻辑直接读显存会触发跨步非合并访存；先让同 Warp 连续合并搬进 Shared Memory，再在片上按需切分 | 矩阵转置、3 字节交错 `rgb2gray` |
| **3. 需要跨 Warp 线程协作** | 不同 Warp 之间无法直接互读寄存器，必须借助 Shared Memory 汇总中间结果并配合 `__syncthreads()` 同步 | Block 级 Reduce、Softmax、Prefix Sum |

> **工程权衡**：使用 Shared Memory 会引入至少一次 `__syncthreads()` 同步开销，且需注意避免 **Bank Conflict**；对于无数据复用的纯逐元素小算子，是否过 Shared Memory 应结合 `ncu` 实测决定。


## 对齐问题
1. 没有跨行依赖（rgb2gray、ReLU、Add 等逐元素算子）→ 直接 1D 拉直，不占额外显存，几乎 100% 走向量化，只剩全图末尾 0–3 个零头。
2. 有 2D 邻域 / 矩阵结构（2D 卷积滤波、GEMM、矩阵转置，不能跨行混算）→ 行尾补齐 Padding。用 cudaMallocPitch 或把每行补齐到 4 / 16 字节的倍数（未来写 GEMM / Tensor Core 时特别常见）。