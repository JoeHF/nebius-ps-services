# Lab 12：RTX 4090 只读健康快照

日期：2026-12-24  
基线：`main` @ `d6b1f174`

本目录保存课程自带 `12_read_only_health.py` 的一次只读健康检查结果。该实验不是性能基准，而是记录当前这块 GPU 的驱动、温度、功耗、时钟和可见管理字段。

## 环境和运行条件

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，49,140 MiB，SM 8.9 |
| Python | 3.12.3 |
| torch | 2.14.0+cu132 |
| CUDA | 13.2 |
| 运行条件 | 单卡；设置 `COURSE_ALLOW_RTX4090=1` |
| 性质 | 只读；`configuration_changed=false` |
| 正确性 | `single_full_gpu=true`，`read_only=true` |

运行前需要确认使用的是当前 `main` 的代码：旧版 Lab 12 使用的是只接受完整 H100/H200 的 `gpu_family()`，在 RTX 4090 上会直接报错；当前版改用 `observed_gpu_family()`，并识别 `COURSE_ALLOW_RTX4090=1`。

## 结果

原始 JSON 在 [`raw/`](raw/)，字段表在 [`snapshot.csv`](snapshot.csv)。

| 字段 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 |
| Driver | 580.105.08 |
| Temperature | 27 °C |
| Power draw | 19.00 W |
| SM clock | 210 MHz |
| P-state | P8 |
| Compute mode | Default |
| Throttle reasons | `0x0000000000000001` |
| ECC uncorrected volatile total | `[N/A]` |
| Retired pages pending | `[N/A]` |
| MIG mode | `[N/A]` |

其他检查字段：

- `configuration_changed`: `false`
- `sharing_evidence.full_or_mig`: `MIG mode unavailable or unrecognized`
- `sharing_evidence.mps`: 不能从一个非侵入式、按进程查询的结果推断
- `sharing_evidence.time_slicing`: 需要调度器策略证据
- `xid_history`: 需要另行授权的系统事件来源
- `dcgm_health`: 需要可用的 DCGM 只读流程

## 解读

- 本次快照确认：当前可见的是一张完整 RTX 4090，采集过程是只读的，没有修改 GPU 配置。
- 温度 27 °C、功耗 19 W、SM 时钟 210 MHz、P-state P8，说明快照是在 **空闲状态** 下采集的。
- `clocks_throttle_reasons.active = 0x1` 对应 GPU idle 位，与 P8、210 MHz 的空闲状态一致；不能把它当作负载下的热/功耗限频判断。
- RTX 4090 是 GeForce 卡，ECC、MIG、retired pages 等字段返回 `[N/A]`；这些字段缺失不等于“没有健康风险”，只能说明该设备/驱动不提供这些查询结果。
- 这次结果只能证明单个可见 GPU 和基础只读字段；它无法单独证明 GPU 没有被时间片共享或 MPS 共享，也无法替代 Xid/DCGM 等外部健康证据。

如果要在负载状态下检查温度和限频，需要另一次在计算运行期间采集的快照；这属于后续实验，不是本次 Lab 12 自带的一次静态检查。

## 复现命令

从具备该环境的 RTX 4090 主机执行：

```bash
export COURSE_ALLOW_RTX4090=1
export COURSE_CAPTURE=0
unset OMP_NUM_THREADS

python -B ../../../labs/12_read_only_health.py \
  --workload small \
  --output-dir raw
```

## 文件

- [`raw/12_read_only_health-run-74c324a1ed51.json`](raw/12_read_only_health-run-74c324a1ed51.json)
- [`snapshot.csv`](snapshot.csv)
