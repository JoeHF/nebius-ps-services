# Lab 05：RTX 4090 上的 roofline 对比

日期：2026-12-24  
基线：`main` @ `d6b1f174`

本目录保存课程自带 `05_roofline_microbench.py` 的实验结果，并补充 small/large 的三次 seed 重复。没有修改课程代码，也没有改变该 lab 的两个 workload。

## 环境和口径

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，SM 8.9 |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| CUDA | 13.2 |
| small | 16,000,000 个 float32 向量元素；2048×2048 BF16 GEMM |
| large | 128,000,000 个 float32 向量元素；8192×8192 BF16 GEMM |
| 向量 kernel 算术强度 | 0.1667 FLOP/byte |
| 计时 | CUDA Event，记录 median/min/p90 |
| 正确性 | 所有 JSON 的 `finite_outputs` 为 true |

算术强度来自课程代码：每个向量元素约 2 FLOPs，读 x、y 并写结果共 12 bytes，即 `2 / 12 = 0.1667 FLOP/byte`。

## 已有原始结果

`raw/baseline/` 是之前的运行：seed 17、warmup 5、iterations 20，共 2 个 large 和 1 个 small（都放在当时的 large 目录中）。对应 [`baseline.csv`](baseline.csv)。

| workload | 带宽 kernel / GiB/s | 带宽 kernel / ms | GEMM / TFLOP/s | GEMM / ms |
|---|---:|---:|---:|---:|
| small | 839.9 | 0.2129 | 140.24 | 0.1225 |
| large | 857.6 | 1.6681 | 161.71 | 6.7993 |

## 补充实验：两个 workload × 三个 seed

使用现有 CLI 参数运行：

- workload：`small`、`large`
- seed：`17, 23, 31`
- warmup：10，iterations：50

`raw/sweep/` 保存 6 个 JSON。所有结果 `finite_outputs` 均为 true。

### 结果

每个数字是 3 个 seed 的中位数，见 [`summary.csv`](summary.csv)：

| workload | 带宽 kernel / GiB/s | 带宽 kernel / ms | GEMM / TFLOP/s | GEMM / ms |
|---|---:|---:|---:|---:|
| small | 839.5 | 0.2130 | 139.79 | 0.1229 |
| large | 857.57 | 1.6681 | 164.53 | 6.6826 |

图见 [`roofline.png`](roofline.png)。

baseline 和补充实验整体一致；large GEMM 从 baseline 的约 `161.7` 到补充实验的约 `164.5 TFLOP/s`，有少量运行波动，不影响 roofline 分类。

## Roofline 结论

### 向量加法 kernel：memory-bound

- 算术强度只有 `0.1667 FLOP/byte`。
- 实测有效带宽约 `840–858 GiB/s`，已经接近显存带宽方向的上限；这里的 858 GiB/s 是 Lab 05 最大 workload 的实测值，可作为带宽上限的实测估计，但不是经过证明的绝对峰值。
- 因此它主要受 HBM 字节流量限制。

对这个 kernel：

- 继续优化算术指令数量不会有明显收益；
- 减少读写字节数、改善访存合并、提高有效带宽才是有意义的优化方向。

### BF16 GEMM：compute-bound

- 矩阵乘的算术强度远高于向量加法：2048 约 `683 FLOP/byte`，8192 约 `2731 FLOP/byte`（按 `2N³` 计算量和 `6N²` 字节估算）。
- 实测 large GEMM 约 `164.5 TFLOP/s`，已经接近本实验和 Lab 02 中这张卡的 BF16 实测可持续算力；它同样是实测估计，不是厂商理论峰值。
- 因此它主要受 Tensor Core 计算能力限制。

对 GEMM：

- 单纯减少显存流量通常不是主要优化方向；
- 提高 Tensor Core 利用率、选择合适精度/算法、减少启动和尾部空闲更重要。

按本实验 large 的实测值估算（`164.53 TFLOP/s` 与 `857.57 GiB/s`），roofline 的 empirical ridge point 约为：

\[
164.53\text{ TFLOP/s} \div 857.57\text{ GiB/s}
\approx 179\ \text{FLOP/byte}
\]

向量加法的 `0.1667 FLOP/byte` 远在 ridge point 左侧，GEMM 的算术强度远在右侧。两者对应 roofline 的不同区域，不能只比较绝对耗时。

需要强调：这里的 `179 FLOP/byte` 是 **empirical ridge estimate**。`large` 是 Lab 05 的最大测试 workload，但不是经过证明的绝对带宽/算力峰值；更大的矩阵、不同的 kernel 实现或厂商理论峰值都可能给出更高的上限，从而改变 ridge 的具体数值。使用这个估计是为了判断两个 workload 的相对瓶颈；只要带宽侧和算力侧仍相差数量级，向量加法属于 memory-bound、GEMM 属于 compute-bound 的结论不变。

### small 与 large 的差异

- small 向量 kernel 的带宽和 large 接近，说明它在本次测量中也接近该带宽 roof；这同样不是对硬件绝对峰值的证明。
- small GEMM 只有约 `139.8 TFLOP/s`，低于 large 的 `164.5 TFLOP/s`，因为 2048 矩阵较小、kernel 更短，启动和尾部开销占比更高；它仍属于 compute-oriented workload，但 measured point 低于 large 的 compute roof。

## 复现命令

从本目录执行：

```bash
export COURSE_ALLOW_RTX4090=1
export COURSE_CAPTURE=0
unset OMP_NUM_THREADS

for workload in small large; do
  for seed in 17 23 31; do
    python -B ../../../labs/05_roofline_microbench.py \
      --workload "$workload" \
      --seed "$seed" \
      --warmup 10 \
      --iterations 50 \
      --output-dir raw/sweep
  done
done

uv run --no-project --python 3.12 --with matplotlib python scripts/summarize.py
```

## 文件

- [`raw/baseline/`](raw/baseline)：原有 3 个 JSON（2 个 large、1 个 small）
- [`raw/sweep/`](raw/sweep)：small/large × seed 17/23/31，共 6 个 JSON
- [`baseline.csv`](baseline.csv)、[`summary.csv`](summary.csv)
- [`roofline.png`](roofline.png)
- [`scripts/summarize.py`](scripts/summarize.py)：汇总 CSV 和图表脚本
