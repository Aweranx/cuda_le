## 教程
https://zhuanlan.zhihu.com/p/435908830
https://github.com/Liu-xiandong/How_to_optimize_in_GPU

## Roofline分析
- GEMM是Compute-bound
- 对于`A*B=C`,A、B分别为 `m*k, k*n`,C就是 `m*n`，即C有 `m*n`个元素，AB一次计算需要A的一行 `k`个元素，B的一列 `k` 个元素，总共需要 读取`2kmn`个元素，写入 `mn`。
- 整个矩阵直接计算的话，读取`2k`个元素进行`k`次乘法，`k-1`次加法，会被合并为`k`个FMA,即`2k`次FLOPs，即`0.25FLOP/Byte`，算力上限`0.112TFLOPS`。


## 优化目标
- 

## 优化思想
1. 数据分块
2. 如何在多级存储进行数据搬运，怎么样让数据放在更近的存储上来掩盖计算的延时，从而减少存储墙的影响

- 在global memory层面如何进行分块以及数据搬运
- 在shared memory层面如何进行分块以及数据搬运
- 在register层面如何进行分块以及避免bank冲突
- 如何进行prefetch以更好地掩盖访存时延

## 优化手段
### 符号说明
| 符号组 | 含义 | 对应关系与作用 |
| :--- | :--- | :--- |
| **`m, n, k`** | 原始大矩阵维度 | `A: (m, k)`、`B: (k, n)`、`C: (m, n)` |
| **`bm, bn, bk`** | 单个小矩阵块（Tile）维度 | `A` 块：`(bm, bk)`、`B` 块：`(bk, bn)`、`C` 块：`(bm, bn)`（每个 Block 负责计算一块 `C`） |
| **`M, N, K`** | 分块后的小矩阵网格维度（块数） | `M = m / bm`、`N = n / bn`、`K = k / bk`；`A / B / C` 的块网格分别为 `(M, K)`、`(K, N)`、`(M, N)`，对应 Grid 维度 `(M, N)`，每个 Block 沿 `k` 维迭代 `K` 次（每次加载一块 `(bm, bk)` 的 `A` 和一块 `(bk, bn)` 的 `B` 到 Shared Memory） |
| **`rm, rn`** | 单线程负责的子矩阵维度（Register 分块） | 将每个 Block 的 `C` 块 `(bm, bn)` 进一步划分为多个 `(rm, rn)` 子矩阵，每个线程负责计算一块 `(rm, rn)`（累加结果暂存在 Register 中，沿 `bk` 每次从 Shared Memory 读 `rm` 个 `A` 和 `rn` 个 `B`，Shared Memory 访存量减少为原来的 `(1/rm + 1/rn) / 2`） |
| **`X, Y`** | 单个 Block 内的子矩阵网格维度（线程数） | `X = bm / rm`、`Y = bn / rn`；一个 Block 负责 `(X, Y)` 个 `(rm, rn)` 子矩阵，对应开启 `(X, Y)` 个线程 |

**所以说C的大小`(m,n)`与Block的数量有关，k与一次计算的迭代次数有关。**

### 基础阶段 （shared memory）
A = `(m,k) = (1024,512)`, B = `(k,n) = (512,2048)`, C = `(m,n) = (1024,2048)`.
按照 `(32,32)` 分块，每个block负责计算C的一个tiling，计算出block的数量为 `1024/32 * 2048/32 = 2048`.
`blockDim = (32, 32)`，即每个 Block 有 1024 个线程.
以负责 C 左上角那块（第 0..31 行、第 0..31 列）的 Block(0, 0) 为例,需滑动`k/32 = 16`次。
```
A
列下标:  0      31 32     63             992   1023
       +----------+----------+-----------+----------+  行 0
       |  A(0)    |  A(1)    |   . . .   |  A(31)   |
       |  32×32   |  32×32   |           |  32×32   |
       +----------+----------+-----------+----------+  行 31
        ------> 沿 K 维步进 (t = 0, 1, ..., 31) ------>
A(0)*B(0) + A(1)*B(1) + ... + A(31)*B(31)
B
列下标:  0      31
       +----------+  行 0
       |  B(0)    |
       |  32×32   |
       +----------+  行 31
       |  B(1)    |  行 32
       |  32×32   |
       +----------+  行 63
       |    .     |
       |    .     |
       |    .     |
       +----------+  行 992
       |  B(31)   |
       |  32×32   |
       +----------+  行 1023
            |
            v  沿 K 维步进 (t = 0, 1, ..., 31)
```
#### 分块后的访存计算
- 有 $M \cdot N$ 个 Block，每个 Block 要跑 $K$ 轮迭代。
- 每轮迭代从 Global Memory 读入 $A$ 块（$bm \cdot bk$ 个数）和 $B$ 块（$bk \cdot bn$ 个数）。 
- 因此全局显存总读取量为：
$$\text{Reads}_{\text{tiling}} = M \cdot N \cdot K \cdot (bm \cdot bk + bk \cdot bn)$$
$$ = \frac{m}{bm} \cdot \frac{n}{bn} \cdot \frac{k}{bk} \cdot (bm \cdot bk + bk \cdot bn) $$
$$ = m \cdot n \cdot k \cdot (\frac{bm \cdot bk}{bm \cdot bn \cdot bk} + \frac{bn \cdot bk}{bm \cdot bn \cdot bk}) $$
$$ = m \cdot n \cdot k \cdot (\frac{1}{bn} + \frac{1}{bm}) $$

- 访存量减少为原来naive的：
$$\frac{\text{Reads}_{\text{tiling}}}{\text{Reads}_{\text{naive}}} = \frac{m \cdot n \cdot k \cdot \left(\frac{1}{bm} + \frac{1}{bn}\right)}{2 \cdot m \cdot n \cdot k} = \frac{1}{2} \left( \frac{1}{bm} + \frac{1}{bn} \right)$$

#### 分块后的物理含义
- $A$ 的总读取量 $= (m \cdot k) \times \frac{n}{bn} = \frac{mnk}{bn}$：因为每个 Block 宽为 $bn$，$A$ 搬进来一次能给 $bn$ 列复用，所以整张 $A$ 矩阵只需要被重复读 $N = n/bn$ 遍（而不是 Naive 里的 $n$ 遍）。
- $B$ 的总读取量 $= (k \cdot n) \times \frac{m}{bm} = \frac{mnk}{bm}$：同理，$B$ 搬进来一次能给 $bm$ 行复用，整张 $B$ 只需要被重复读 $M = m/bm$ 遍。
- 在上面的`(32,32)`分块里，相当于把访存量缩小到了原来的 $ \frac{1}{32} $.
- 为什么 $bk$ 在公式里消失了？
因为把 $bk$ 缩小一半时，单次迭代搬运的数据量减半，但循环次数 $K = k/bk$ 翻倍，一乘刚好抵消。这也是为什么工程上常选大 $bm, bn$（如 128）+ 小 $bk$（如 8）：靠大 $bm, bn$ 把全局显存访存量压到极低，靠小 $bk$ 把 Shared Memory 占用省下来。
- 但是要考虑到连续访存的一次32B，所以在FP32上bk最小应为8.
- Naive 恒为每搬运 1 个数据做 1 次浮点运算；而 Tiling 是每搬运 1 个数据做 $\frac{2 \cdot bm \cdot bn}{bm + bn}$ 次浮点运算，所以 $ bm,bn $ 越大，搬运一个数据做的运算越多。


### shared memory读到register
- 一个block计算一个$ (bm,bn) $的分块需要访问shared memory $2*bm*bn*bk$ 次 
- 推导过程和上面的一致，访问shraed memory减少为原来的 $ \frac{1}{2} \left( \frac{1}{rm} + \frac{1}{rn} \right) $
- 分块后一个block启动 $bm/rm * bn/rn$个线程，每个线程每次读取rm和rn个元素（即A的一列和B的一行）进入寄存器，进行$rm * rn$次计算，迭代bk次。共占用 $rm + rn + rm*rn$个寄存器。

### register的bank冲突

### 数据prefetch

## summary
- naive版本相当于每个线程去global取两个数据只用来自己计算。
- tiling相当于每个线程取回来的数据会被自己block的其他线程用来计算。
