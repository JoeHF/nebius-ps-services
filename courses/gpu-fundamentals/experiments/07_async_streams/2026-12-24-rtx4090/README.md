# Lab 07：RTX 4090 上的 host enqueue、顺序执行与独立 CUDA streams

日期：2026-12-24  
基线：`main` @ `d6b1f174`

本目录使用课程自带的 `07_async_streams.py` 保存 Lab 07 结果，并补充 small/large 的三次 seed 重复。没有修改课程代码，也没有改变该 lab 原本的两个 workload。

## 环境和口径

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，SM 8.9 |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| CUDA | 13.2 |
| small | 1024×1024 BF16 矩阵，两个独立 GEMM |
| large | 4096×4096 BF16 矩阵，两个独立 GEMM |
| 计时 | CUDA Event 计时设备时间；`perf_counter()` 记录 host enqueue |
| 测量对象 | `sequential_device` 与 `independent_streams_device` 的中位数 |

Lab 07 的两个操作都是：

```python
a @ b
c @ d
```

其中 small 和 large 的矩阵宽度分别为 1024 和 4096。`concurrent()` 路径在独立 stream 上运行两个 GEMM，并包含 event record、`wait_event` 和最后对两个 stream 的 join。

## 已有原始结果

`raw/baseline/` 是之前的运行：seed 17，small 3 次、large 1 次，warmup 5、iterations 20。对应 [`baseline.csv`](baseline.csv)。

| workload | 顺序 device / ms | 独立 streams device / ms | host enqueue / ms |
|---|---:|---:|---:|
| small（1024） | 0.0428 | 0.0640 | 0.0179 |
| large（4096） | 1.791 | 1.794 | 0.0200 |

small 的三次结果都显示独立 streams 更慢；large 一次结果中两者几乎相同。

## 补充实验：两种 workload × 三个 seed

使用现有 CLI 参数运行：

- workload：`small`、`large`
- seed：`17, 23, 31`
- warmup：10，iterations：50

`raw/sweep/` 保存 6 个 JSON。所有结果的 `correctness.allclose` 都是 true。

### 结果

每个数字是 3 个 seed 的中位数：

| workload | 顺序 device / ms | 独立 streams device / ms | independent / sequential | host enqueue / ms |
|---|---:|---:|---:|---:|
| small（1024） | 0.0429 | 0.0635 | 1.480 | 0.0184 |
| large（4096） | 1.8340 | 1.8355 | 1.001 | 0.0205 |

汇总见 [`summary.csv`](summary.csv)，图见 [`streams.png`](streams.png)。

### 结果解读

- **small 下双 stream 明显更慢**：`0.0635 ms` 对比顺序 `0.0429 ms`，约多出 `0.0206 ms`。
- **large 下两者基本相同**：比值 `1.001`，在测量误差范围内。
- 原有 baseline 的方向与新增重复结果一致。
- 没有观察到任何“并行比顺序更快”的尺寸或方向。

## 为什么并行没有提升

### 1. 两个 GEMM 都使用同一套 Tensor Core 算力

两个操作都是 BF16 GEMM，都需要占用同一张 GPU 的 SM 和 Tensor Core。独立 stream 可以让两个 kernel 有机会重叠，但不会增加硬件：

- 大矩阵时，单个（或顺序执行的）GEMM 已接近 Tensor Core 吞吐上限；
- 两个 stream 的 kernel 只能共享同一批计算资源，无法把总算力翻倍。

按两个 GEMM 的总 FLOPs 估算：

- large 顺序执行约 `150 TFLOP/s`，接近 Lab 02 中 8192 BF16 的实测吞吐；
- 双 stream 约为 `149.7 TFLOP/s`，没有额外算力可用。

### 2. small 的 kernel 太短，stream/event 开销占主导

small 两个 GEMM 顺序执行一共只有约 `0.043 ms`，而 `concurrent()` 额外增加：

- event record
- 两个 `wait_event`
- 两次 stream 切换
- 两个 stream 的 join
- 额外的 launch 和分配器开销

最终双 stream 多出约 `0.0206 ms`，说明额外协调开销已经和一次 GEMM 的时间处于同一量级。

### 3. “independent streams”不保证 GPU 真正并行

CUDA stream 只表示任务之间没有依赖；是否真正同时执行，取决于 GPU 调度器、每个 kernel 占用的 SM/寄存器/共享内存，以及 Tensor Core 资源。两个 compute-bound 的 GEMM 并不互补：

- 一个 kernel 已经占满 Tensor Core 时，另一个只能等；
- stream 切换和 event 同步反而会增加开销。

### 4. 当前 Lab 07 没有其他尺寸参数

课程代码的尺寸由 `--workload` 决定：

- `small` → 1024
- `large` → 4096

没有 `--matrix-size`。因此这里只报告课程自带代码的两个 workload，没有另写脱离课程代码的尺寸扫描或 D2H/计算重叠测试。

## 复现命令

从本目录执行：

```bash
export COURSE_ALLOW_RTX4090=1
export COURSE_CAPTURE=0
unset OMP_NUM_THREADS

for workload in small large; do
  for seed in 17 23 31; do
    python -B ../../../labs/07_async_streams.py \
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

- [`raw/baseline/`](raw/baseline)：原有 4 个 JSON（small 3 次、large 1 次）
- [`raw/sweep/`](raw/sweep)：small/large × seed 17/23/31，共 6 个 JSON
- [`baseline.csv`](baseline.csv)、[`summary.csv`](summary.csv)
- [`streams.png`](streams.png)
- [`scripts/summarize.py`](scripts/summarize.py)：汇总 CSV 和图表脚本
