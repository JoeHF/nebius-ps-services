# Lab 02: synchronization trap

This lab compares two ways of reducing a sequence of per-step means:

```python
# per-step host synchronization
for _ in range(steps):
    total += (x.square().mean()).item()

# delayed host synchronization
values = []
for _ in range(steps):
    values.append(x.square().mean())
total = float(torch.stack(values).sum().item())
```

The mathematical work is the same. The difference is when the host waits for
the accelerator and reads a scalar back into Python.

## Results by platform

### Ascend 910B2

Run date: 2026-12-25  
Result directory: [`ascend-910b2/2026-12-25/`](ascend-910b2/2026-12-25/)

| workload | steps | per-step `.item()` | delayed reduction | per-step / delayed |
|---|---:|---:|---:|---:|
| small | 25 | 3.6266 ms | 1.4524 ms | 2.50× |
| large | 200 | 26.9289 ms | 8.8333 ms | 3.05× |

Both runs passed the `equivalent_sum` correctness check.

### NVIDIA RTX 4090

The 4090 comparison has not been recorded yet. When available, place it under
`nvidia-rtx4090/<date>/` and add its results to this table.

## Interpretation

- `synchronized_loop` calls `.item()` once per step, so the host repeatedly
  waits for device work and reads a scalar back.
- `delayed_loop` keeps the per-step results on the device, stacks them, sums
  them, and performs only one host readback at the end.
- The delayed reduction is therefore faster even though it performs the same
  arithmetic.

The large run shows the effect more clearly because it has more reduction
steps. The result is about synchronization and readback placement, not about
changing the numerical answer.
