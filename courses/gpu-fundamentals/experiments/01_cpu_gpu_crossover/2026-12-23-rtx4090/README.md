# Lab 01：RTX 4090 上的 CPU / GPU 向量运算交叉实验

日期：2026-12-23
基线：`main` @ `fb9bc236`（PR #1 合并后的代码）

本目录记录 Lab 01 在 AutoDL RTX 4090 实例上的实测采样、交叉区间和复现脚本。所有结论都来自本目录保留的实测数据；未对未采样区间作外推。

![三种计时方式在 52 个向量规模下的耗时对比](crossover.png)

## 结论

### 常驻显存口径

CPU 与 GPU 常驻显存（CUDA Event 计时）的首次交叉发生在 **32,768 → 32,769** 个元素之间：

| elements | rounds | CPU / µs | GPU 常驻 / µs | 结果 |
|---:|---:|---:|---:|---|
| 32,768 | 6 | 10.35 | 19.65 | CPU 更快 |
| 32,769 | 3 | 51.80 | 19.50 | GPU 更快 |

CPU 在该边界发生明显计时阶跃；32,769 之后 CPU 时间提高，而 GPU 常驻计时仍在约 19–25 µs。该交叉在同机的 3 轮 × 8 规模边界探针中重复出现，不是用插值补出来的。

### 含 H2D/D2H 往返传输口径

CPU 与“GPU + 往返传输”的快慢关系在实测点上出现两次变化：

- **10,000,000 → 11,000,000**：CPU 计时随大尺寸发生阶跃，含传输 GPU 曲线由慢于 CPU 变为快于 CPU。
- **28,000,000 → 30,000,000**：含传输 GPU 时间超过 CPU 时间，快慢关系再次改变。

保留这些变化，没有把传输曲线平滑成单调曲线。

### 波动和次要交叉

- 32768 的 6 轮 CPU 范围为 10.2–10.4 µs；32769 的 3 轮 CPU 范围为 50.6–52.1 µs，阶跃稳定。
- CPU 在大尺寸存在明显的计时区间变化：例如 10M 的 CPU 范围为 2,982–87,229 µs，11M 为 3,267–89,051 µs；因而 10M→11M 的传输交叉对单轮波动较敏感，但按轮次中位数的结论如上。
- CPU 与常驻 GPU 还出现次要快慢变化：**6M→7M** 之间 GPU 常驻耗时上升而 CPU 基本不变；**8M→9M** 之间 CPU 耗时跳升。两者不同于 32K 附近的首次交叉；这里只记录观测差异，不推断未验证的因果。
- 所有图中的节点均为实测点；图中淡色区间只标出相邻实测点之间的快慢反转区间。

## 环境和采样条件

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，compute capability 8.9 |
| CPU | Intel(R) Xeon(R) Platinum 8470Q，2 sockets，52 cores/socket，2 threads/core，208 logical CPUs |
| Torch CPU 线程数 | 104（interop threads 104） |
| 容器 CPU 配额 | `/sys/fs/cgroup/cpu.max` = `2000000 100000` → 按 100000 µs 周期折算为 20 CPU |
| `OMP_NUM_THREADS` | 未设置（unset） |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| PyTorch CUDA | 13.2 |
| 采集 | `COURSE_CAPTURE=0`，未使用 profiler / ncu / nsys |
| 重复 | 每个尺寸集 3 轮；含反向轮。合并重叠尺寸后每个尺寸为 3 或 6 轮，见 CSV `rounds` 列 |
| 原始两点摘录 | `original-fragment.json` 单独保留，不并入扩展轮次统计和图 |

CPU 测量保留原 Lab 01 的 `time.perf_counter` 路径；GPU 常驻测量保留原 CUDA Event 路径；含传输测量保留原 H2D/D2H 往返计时；正确性保留原 `allclose` 检查。

注意：这里的 104 是 torch 报告的线程数，不是 104 核配额；容器 CPU 配额为 20 核。解释大尺寸 CPU 计时阶跃和轮间波动时必须结合这个配额，不能把 104 线程理解为 104 个可用核。

## 运行命令

实际运行使用原 `courses/gpu-fundamentals/labs/01_cpu_gpu_crossover.py` 的独立副本，仅修改 `sizes` 块；其余 CPU、CUDA Event、往返传输和 allclose 路径保持原样。运行模式：

```bash
export PYTHONPATH=courses/gpu-fundamentals/labs
unset OMP_NUM_THREADS
export COURSE_CAPTURE=0
export COURSE_ALLOW_RTX4090=1

COURSE_RUN_ID=<run-id> python -B <lab-copy.py> \
  --warmup 10 --iterations 30 \
  --workload small --seed 17 --output-dir <results-dir>
```

完整原始轮次对应的 run ID：

| run set | 尺寸数 | 轮次顺序 | run IDs |
|---|---:|---|---|
| wide（原始 9 点 + 12 个 16K–1M 几何点） | 21 | forward, reverse, forward | `c0ffee000001`–`c0ffee000003` |
| local-dense（32K 附近 + 18M–30M） | 18 | forward, reverse, forward | `c0ffee000011`–`c0ffee000013` |
| transfer（5M–14M） | 6 | forward, reverse, forward | `c0ffee000021`–`c0ffee000023` |

补充边界探针（`boundary/measurements.txt`，6 轮，只保留 measurement 数组）：

- 32K–40K 边界：`32000, 32767, 32768, 32769, 33000, 34000, 36000, 40000`，3 轮，forward/reverse/forward。
- 5M–15M 传输边界：`5000000` 到 `15000000`（步长 1M），3 轮，forward/reverse/forward。

`boundary/measurements.txt` 中第二组数组的呈现顺序是 forward/forward/reverse；它来自临时 JSON 文件的收集顺序，不代表执行顺序。`probe.txt` 的实际执行顺序为 forward/reverse/forward，`reproduce.py` 按实际执行顺序重建。统计按每个尺寸的样本集合聚合，不依赖数组顺序。

边界探针的原始执行脚本是 `boundary/probe.txt`。在包含 `labs/` 和 `venv-labs/` 的实验根目录下，将脚本放到该目录后重跑：

```bash
PYTHONPATH=$PWD/labs COURSE_CAPTURE=0 COURSE_ALLOW_RTX4090=1 venv-labs/bin/python -B - < probe.txt
```

该脚本把 `PROBE ...` 行打印到 stdout；`boundary/measurements.txt` 是保存下来的紧凑 measurement 数组。具体尺寸列表和完整轮次命令逻辑见 [`reproduce.py`](reproduce.py)。所有完整 raw JSON 的 `correctness.allclose` 均为 `true`。

## 文件

- [`timing.csv`](timing.csv)：按尺寸汇总的实测中位数。列包括 `elements`、参与轮数 `rounds`、`cpu_us`、`resident_us`、`transfer_us`，以及两种 GPU 口径相对 CPU 的胜出轮数。
- [`crossover.png`](crossover.png)：根据 `raw/` 中全部扩展轮次和 `boundary/measurements.txt` 生成的双对数折线图。
- [`plot.py`](plot.py)：绘图和汇总脚本，只读取 `raw/` 的完整轮次和 `boundary/measurements.txt`；排除根目录的 `original-fragment.json` 及无关 JSON。
- [`reproduce.py`](reproduce.py)：自动重建上述 9 个完整轮次和边界探针，输出到独立目录。
- `raw/01_cpu_gpu_crossover-run-*.json`：9 个完整轮次的脱敏 JSON。
- `boundary/measurements.txt`：边界探针的紧凑 measurement 数组。
- `boundary/probe.txt`：边界探针的执行脚本。
- [`original-fragment.json`](original-fragment.json)：原始两点摘录，单独保留。
- `raw/` 中的完整 run JSON 已检查，不含主机名、实例 ID、文件系统路径或凭证字段。

## 复现

在具备相同 torch/CUDA 环境的 RTX 4090 主机上，从本目录执行：

```bash
python reproduce.py --out-dir reproduced
```

该脚本会生成 `reproduced/raw/` 下的 9 个完整轮次和 `reproduced/boundary/measurements.txt`，不会覆盖本目录已提交的数据。当前提交中的图表由已提交的 `raw/` 和 `boundary/measurements.txt` 生成；重新生成可执行：

```bash
uv run --no-project --python 3.12 --with matplotlib python plot.py
```

`plot.py` 使用双对数坐标比较 CPU、GPU 常驻显存和 GPU 含往返传输三条曲线；`timing.csv` 和 `crossover.png` 是本目录中的实际版本。


### 绘制新一轮结果

绘图脚本从当前工作目录读取 `raw/` 与 `boundary/`，并在当前工作目录写出 `timing.csv` 和 `crossover.png`；自动选择可用的中文字体，找不到中文字体时回退到英文标签。在 GPU 主机上完成复测后，把整个 `reproduced/` 目录传回 Mac，放到本文件旁边。在本文件所在目录执行以下命令，新的图表和 CSV 会保存在 `reproduced/` 内。

```bash
(cd reproduced && uv run --no-project --python 3.12 --with matplotlib python ../plot.py)
```
