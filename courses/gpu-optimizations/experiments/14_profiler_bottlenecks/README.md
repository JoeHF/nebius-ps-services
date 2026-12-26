# Lab 14: profiler bottlenecks

This lab provides controlled examples of four bottleneck classes. The Ascend
record here is a recursive-self-improvement (RSI) experiment on the `launch`
case, starting from the scheduled baseline and using the previous round's
profile/measurements to choose the next change.

## Current records

### Ascend 910B2 — launch RSI

Run date: 2026-12-26

Result directory:
[`ascend-910b2/2026-12-26/`](ascend-910b2/2026-12-26/)

Final validation (final harness version):

| candidate | median | speedup vs baseline |
|---|---:|---:|
| baseline eager chain | 1.09962 ms | 1.00× |
| `graph_addcmul` | 0.16153 ms | 6.81× |

The final winner uses in-place graph capture plus fused `mul+add`:

- stable input tensor used directly as the graph input;
- captured dependencies strongly retained by the replay closure;
- NPU graph replay removes host launch gaps;
- per-step multiplication and addition are combined with `addcmul`.

Both final runs passed the fixed `allclose` and `finite` checks. The graph
candidate passed additional reallocation and input-change/restore checks.

Detailed methodology, the ten rounds, failure rollbacks, and profile
interpretation are in the
[run README](ascend-910b2/2026-12-26/README.md).

### NVIDIA RTX 4090

The 4090 version has not been recorded yet. When available, place it under
`nvidia-rtx4090/<date>/`.
