# Lab 03：RTX 4090 上的 H2D 传输与 pinned 内存

日期：2026-12-24  
基线：`main` @ `d6b1f174`

本目录使用课程自带的 `03_transfer_and_pinning.py` 保存并补充 Lab 03 实验。没有修改课程代码，也没有增加课程 Lab 03 之外的传输方向或重叠测试；所有新增数据都来自原有的四种模式。

## 环境和口径

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，SM 8.9 |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| CUDA | 13.2 |
| 模式 | pageable/pinned × blocking/nonblocking |
| 方向 | host → device，float32 |
| 计时 | 每次迭代 `perf_counter()` 包围 `copy_()` 和 `torch.cuda.synchronize()`，取中位数 |
| 吞吐口径 | `size_mib / 1024 / seconds`，原 JSON 字段是 `effective_gib_per_s` |

注意：Lab 03 在每次 `copy_()` 后立即同步，因此这里的 `blocking` 和 `nonblocking` 差异很小是代码测量方式带来的，不能据此判断真实异步重叠是否有效。

## 已有原始结果

`raw/baseline/` 是之前两次运行：seed 17、warmup 5、iterations 20，64 MiB 和 512 MiB 各一次。对应 [`baseline.csv`](baseline.csv)。

| size | mode | ms | GiB/s |
|---:|---|---:|---:|
| 64 MiB | pageable_blocking | 6.4781 | 9.65 |
| 64 MiB | pageable_nonblocking | 6.4911 | 9.63 |
| 64 MiB | pinned_blocking | 5.2201 | 11.97 |
| 64 MiB | pinned_nonblocking | 5.2117 | 11.99 |
| 512 MiB | pageable_blocking | 54.6853 | 9.14 |
| 512 MiB | pageable_nonblocking | 54.8391 | 9.12 |
| 512 MiB | pinned_blocking | 41.6320 | 12.01 |
| 512 MiB | pinned_nonblocking | 41.6219 | 12.01 |

## 补充实验：尺寸 sweep 和多次重复

仅使用现有 CLI 参数运行，共 8 个尺寸 × 3 个 seed：

- 尺寸：`8, 32, 64, 128, 256, 512, 1024, 2048 MiB`
- seed：`17, 23, 31`
- warmup：10，iterations：50
- 模式：仍为课程代码的四项

`raw/sweep/` 保存 24 个 JSON。所有结果的 `correctness.exact_copy` 都是 true。

### 结果

每个数字是 3 个 seed 的中位数（GiB/s）：

| size | pageable_blocking | pageable_nonblocking | pinned_blocking | pinned_nonblocking |
|---:|---:|---:|---:|---:|
| 8 | 10.35 | 10.59 | 11.76 | 11.87 |
| 32 | 11.40 | 11.47 | 11.96 | 11.99 |
| 64 | 9.85 | 10.73 | 12.00 | 12.01 |
| 128 | 9.14 | 9.12 | 12.02 | 12.03 |
| 256 | 8.19 | 8.20 | 12.01 | 12.01 |
| 512 | 8.71 | 8.71 | 12.02 | 12.03 |
| 1024 | 8.94 | 8.88 | 12.03 | 12.03 |
| 2048 | 8.97 | 9.05 | 12.02 | 12.02 |

汇总见 [`size_sweep.csv`](size_sweep.csv)，图见 [`transfer.png`](transfer.png)。

### 结果解读

- **pinned 很稳定**：8–2048 MiB 基本都在 12 GiB/s 左右，三次运行之间差异很小。
- **pageable 更低且波动更大**：中位数约 8.2–11.4 GiB/s，64/128 MiB 等尺寸的运行间范围明显更宽，例如 64 MiB 的 pageable_blocking 三次范围为 8.89–10.81 GiB/s。
- **pinned 优势随尺寸变化**：32 MiB 时两者接近（约 11.47 vs 11.99）；128–2048 MiB 时 pinned 的中位数比 pageable 高约 30%–46%。
- **blocking 和 nonblocking 没有稳定收益方向**：多数尺寸下两者的中位数很接近；64 MiB pageable 的差异较大（9.85 vs 10.73 GiB/s），但三次结果的范围有重叠，而且与 Lab 03 每次拷贝后立即同步的实现一致，不能据此认为 nonblocking 更好。
- **baseline 可复现**：64/512 MiB 的 baseline 与新的三次重复结果方向一致；512 MiB 的 pageable 数值略有差异（约 9.14 vs 8.71 GiB/s），pinned 基本一致（约 12.01 vs 12.02 GiB/s）。

这里没有额外测试 D2H、D2D 或复制与计算重叠；这些不属于课程 `03_transfer_and_pinning.py` 自带的四种模式。

## 复现命令

在具备该 RTX 4090 环境的机器上，从本目录执行：

```bash
export COURSE_ALLOW_RTX4090=1
export COURSE_CAPTURE=0
unset OMP_NUM_THREADS

for size in 8 32 64 128 256 512 1024 2048; do
  for seed in 17 23 31; do
    python -B ../../../labs/03_transfer_and_pinning.py \
      --size-mib "$size" \
      --seed "$seed" \
      --warmup 10 \
      --iterations 50 \
      --workload small \
      --output-dir raw/sweep
  done
done

uv run --no-project --python 3.12 --with matplotlib python scripts/summarize.py
```

## 文件

- [`raw/baseline/`](raw/baseline)：原有 2 个 JSON（64/512 MiB）
- [`raw/sweep/`](raw/sweep)：8 个尺寸 × 3 个 seed，共 24 个 JSON
- [`baseline.csv`](baseline.csv)、[`size_sweep.csv`](size_sweep.csv)
- [`transfer.png`](transfer.png)
- [`scripts/summarize.py`](scripts/summarize.py)：汇总 CSV 和图表脚本
