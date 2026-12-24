# Lab 02：RTX 4090 上的矩阵精度、Tensor Core 吞吐与数值边界

日期：2026-12-24  
基线：`main` @ `d6b1f174`

本目录保存 Lab 02 在 AutoDL RTX 4090 上的原始结果、补充实验和绘图脚本。原始结果来自 `02_tensor_core_precision.py`；补充实验使用独立脚本，不修改课程原始 lab 代码。

## 环境和口径

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，SM 8.9 |
| CPU | Intel Xeon Platinum 8470Q；torch CPU 线程数 104 |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| CUDA | 13.2 |
| 采样 | `COURSE_CAPTURE=0`；`COURSE_ALLOW_RTX4090=1`；未使用 profiler |
| 参考结果 | FP32 `highest`，GPU 上计算；所有相对误差均以它为参考 |
| 计时 | CUDA Event 计时，原始 `median_ms`、`min_ms`、`p90_ms` |
| 数值口径 | `(output - reference).norm() / reference.norm()`，按整个矩阵计数 |

`--workload small` 默认矩阵 2048，`--workload large` 默认 8192；`--matrix-size N` 可覆盖默认大小。原始结果和尺寸 sweep 默认使用 seed 17、warmup 5、iterations 20。

## 已有原始结果

`raw/baseline/` 有 4 个原始 JSON：2048 和 8192 各两次重复，seed 17。

| matrix | mode | 相对 L2 | TFLOP/s（两次重复的中位数） |
|---:|---|---:|---:|
| 2048 | fp32_highest | 0 | 52.28 |
| 2048 | tf32_high | 2.94e-4 | 74.44 |
| 2048 | fp16 | 3.59e-4 | 136.41 |
| 2048 | bf16 | 2.87e-3 | 140.93 |
| 8192 | fp32_highest | 0 | 54.67 |
| 8192 | tf32_high | 2.95e-4 | 87.62 |
| 8192 | fp16 | 3.60e-4 | 158.49 |
| 8192 | bf16 | 3.11e-3 | 163.56 |

## 补充实验

### 1. 矩阵尺寸 sweep

标准 Lab 02 在 1024、4096、6144、12288 上各跑两次，结合已有 2048/8192 结果。原始 JSON 在 `raw/sweep/`，汇总见 [`size_sweep.csv`](size_sweep.csv)，图见 [`size_sweep.png`](size_sweep.png)。

| matrix | fp32_highest | tf32_high | fp16 | bf16 |
|---:|---:|---:|---:|---:|
| 1024 | 38.14 | 52.06 | 73.55 | 85.57 |
| 2048 | 52.28 | 74.44 | 136.41 | 140.93 |
| 4096 | 54.24 | 79.99 | 157.99 | 144.78 |
| 6144 | 53.41 | 87.34 | 167.03 | 167.12 |
| 8192 | 54.67 | 87.62 | 158.49 | 163.56 |
| 12288 | 53.05 | 86.79 | 161.52 | 162.14 |

单位均为 TFLOP/s。大矩阵下 BF16/FP16 的吞吐接近；两者相对 TF32/FP32 有明显优势。BF16 与 FP16 谁更快并不是固定排序：4096 时 FP16 更高，2048/8192 时 BF16 略高或接近；请不要把单一尺寸的 3% 差异解释为普适结论。

相对误差在 1024–12288 之间保持同一量级：TF32 约 `2.9e-4`，FP16 约 `3.6e-4`–`4.2e-4`，BF16 约 `2.9e-3`–`3.5e-3`。

### 2. 模式顺序和随机种子

对 2048/8192 各用 seed 17、23、31，分别执行正向模式顺序和反向模式顺序（`scripts/lab02_reverse.py`），warmup 10、iterations 30。原始 JSON 在 `raw/order/{forward,reverse}/`，逐轮结果见 [`order_seeds.csv`](order_seeds.csv)。

8192 的中位耗时：

| mode | forward / ms | reverse / ms |
|---|---:|---:|
| fp32_highest | 20.271 | 20.835 |
| tf32_high | 12.595 | 12.589 |
| fp16 | 6.967 | 6.884 |
| bf16 | 6.801 | 6.760 |

BF16 在这组 8192 数据中 forward 和 reverse 均比 FP16 快约 1.8%–2.4%；4096 的顺序对照没有覆盖，因此不能把 BF16/FP16 的大小尺寸排序推广到所有尺寸。正向和反向的 FP32 有约 2.8% 的顺序差异，说明固定顺序的测量需要谨慎解释。

### 3. 数值范围压力测试

`scripts/lab02_stress.py` 对 2048 矩阵使用输入缩放 `1e-6`、`1e-4`、`1e-2`、`1`、`1e2`、`1e3`、`2e4`，并增加一个相消（cancellation）场景。原始输出在 `raw/stress/`，汇总见 [`stress_summary.csv`](stress_summary.csv)，图见 [`stress.png`](stress.png)。

关键观察：

- `fp16` 在输入 `1e-6` 时相对 L2 = `1.0`，输出基本下溢为零；`1e-4` 时为 `0.038`。
- `fp16` 在输入缩放到 `1e2` 及以上时输出出现非有限值；`2e4` 时输入本身已有 8,926 个 `inf`。
- `tf32_high` 和 `bf16` 在这些尺度下保持有限输出；相对误差大致保持在其正常水平。
- 相消场景中 TF32 为 `0.0282`，BF16 为 `0.0492`，FP16 为 `0.0491`，均低于 Lab 02 的 `0.1` 教学容差，但明显高于普通随机矩阵误差。
- 这说明 `0.1` 容差能通过本次所有测试，却不等于低精度模式对极端数值范围安全；训练场景需要单独考虑 FP16 溢出/下溢和 loss scaling。

### 4. CPU/GPU FP32 参考

`scripts/lab02_cpu_reference.py` 在相同的 CPU 生成输入上比较 CPU FP32 GEMM 与 GPU FP32 `highest`，尺寸 512/1024/2048。结果见 [`cpu_reference.csv`](cpu_reference.csv)。

| matrix | torch.equal | allclose 默认 | max abs | 相对 L2 |
|---:|---|---|---:|---:|
| 512 | false | false | 6.10e-5 | 3.40e-7 |
| 1024 | false | false | 1.91e-4 | 5.76e-7 |
| 2048 | false | false | 1.56e-4 | 4.08e-7 |

CPU 和 GPU 的 FP32 GEMM **不是逐位一致**；差异约在 `1e-7` 相对量级，但在默认 `allclose` 容差下也可能判为 false。若之前的“完全一致”是精确相等，应检查实际比较方式；如果是容差比较，则数量级上是接近的。

### 5. PyTorch float32 matmul 精度设置

`scripts/lab02_precision_modes.py` 在 2048 上比较 `torch.set_float32_matmul_precision` 的 `highest`、`high`、`medium`，见 [`precision_modes.csv`](precision_modes.csv)。

| setting | allow_tf32 | median / ms | 相对 L2 |
|---|---|---:|---:|
| highest | false | 0.3285 | 0 |
| high | true | 0.2303 | 2.94e-4 |
| medium | true | 0.2304 | 2.94e-4 |

在这套 PyTorch/4090 环境中，`medium` 与 `high` 都启用了 TF32，结果和耗时也相同；没有观察到 `medium` 切到 BF16 的表现。

### 6. 长时重复和时钟

对 8192 使用 warmup 20、iterations 100、seed 17，保存于 `raw/sustained/`，汇总见 [`sustained.csv`](sustained.csv)。

- 运行前（空闲）：SM 时钟约 210 MHz，19.61 W，37°C
- 运行后：SM 时钟约 2730 MHz，285.91 W，45°C
- 100 次迭代后的中位耗时仍约为：FP32 20.27 ms、TF32 12.80 ms、FP16 7.00 ms、BF16 6.80 ms

本次没有看到长时间运行造成温度失控；但只有一个 100 次迭代样本，不能代替更长的热稳定测试。

## 复现命令

在具备本实验环境的 RTX 4090 主机上，从本目录执行（将 Python 指向带 torch/CUDA 的环境；`COURSE_ALLOW_RTX4090=1` 用于显式允许 4090）：

```bash
export PYTHONPATH=../../../labs
export COURSE_ALLOW_RTX4090=1
export COURSE_CAPTURE=0
unset OMP_NUM_THREADS

# 标准 Lab 02，尺寸 sweep
python -B ../../../labs/02_tensor_core_precision.py \
  --matrix-size 4096 --seed 17 --warmup 5 --iterations 20 \
  --workload small --output-dir raw/sweep

# 反向模式顺序
python -B scripts/lab02_reverse.py \
  --matrix-size 8192 --seed 17 --warmup 10 --iterations 30 \
  --workload small --output-dir raw/order/reverse

# 压力、CPU/GPU、精度设置
python -B scripts/lab02_stress.py \
  --matrix-size 2048 --seed 17 --warmup 0 --iterations 1 \
  --output-dir raw/stress
python -B scripts/lab02_cpu_reference.py \
  --seed 17 --warmup 0 --iterations 1 --output-dir raw/cpu-gpu
python -B scripts/lab02_precision_modes.py \
  --matrix-size 2048 --seed 17 --warmup 5 --iterations 20 \
  --output-dir raw/precision

# 汇总 CSV 和图表
uv run --no-project --python 3.12 --with matplotlib python scripts/summarize.py
```

## 文件

- [`raw/baseline/`](raw/baseline)：4 个原始 Lab 02 JSON
- [`raw/sweep/`](raw/sweep)、[`raw/order/`](raw/order)、[`raw/stress/`](raw/stress)、[`raw/cpu-gpu/`](raw/cpu-gpu)、[`raw/precision/`](raw/precision)、[`raw/sustained/`](raw/sustained)：补充实验原始 JSON
- [`size_sweep.csv`](size_sweep.csv)、[`order_seeds.csv`](order_seeds.csv)、[`stress_summary.csv`](stress_summary.csv)、[`cpu_reference.csv`](cpu_reference.csv)、[`precision_modes.csv`](precision_modes.csv)、[`sustained.csv`](sustained.csv)
- [`size_sweep.png`](size_sweep.png)、[`stress.png`](stress.png)
- [`scripts/`](scripts)：补充实验和汇总脚本
- `raw/sustained/clocks-before.txt`、`clocks-after.txt`：时钟/功耗/温度记录

原始数据没有主机名、实例 ID、文件系统路径或凭据字段。实验没有修改课程 lab 原始脚本；所有结果用于记录 4090 上的实测行为，不替代 H100/H200 的课程结论。
