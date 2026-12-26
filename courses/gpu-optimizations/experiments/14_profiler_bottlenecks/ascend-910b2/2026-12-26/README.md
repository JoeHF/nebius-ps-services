# Lab 14 launch RSI on Ascend 910B2 — 2026-12-26

This record is a recursive-self-improvement (RSI) experiment on the Lab 14
`launch` bottleneck. Each round uses the previous profile or measurement to
pick one change, then keeps or rolls it back against a fixed workload and
correctness gate.

## Fixed experiment

```text
device:    Ascend910B2, 64 GB HBM
input:     262144 float32 values, seed 17
operation: 12 iterations of tanh(x * 1.001 + 0.01)
timing:    torch.npu.Event, warmup 5, measured iterations 20
correctness: torch.allclose(rtol=1e-5, atol=1e-6) against baseline
```

The runtime was:

```text
torch        2.10.0+cpu
torch_npu    2.10.0
CANN         9.0.0
```

For the `compile_npu` rounds, `packaging` and `protobuf` were provided from
the isolated directory `/data/ascend-rsi/deps`; the CANN `PYTHONPATH` was
preserved. No driver or machine configuration was changed.

## Profile feedback

Final baseline profile (`profile/final_baseline_trace.json`):

- 2817 trace events
- 108 device kernels for 3 profiled calls: 36 `Mul`, 36 `Add`, 36 `Tanh`
- 36 device kernels per call, i.e. 3 kernels per chain step
- 468 `cpu_op` events

The baseline is therefore launch- and elementwise-kernel-count dominated: the
chain performs 36 small device launches per call.

Final winner profile (`profile/final_graph_addcmul_trace.json`):

- 1423 trace events
- 75 device kernels for 3 profiled calls: 36 `Addcmul`, 36 in-place `Tanh`,
  3 in-place copies
- 25 device kernels per call, including one input copy
- no `cpu_op` events in the graph replay profile

The graph candidate removes host-side launch pressure and combines the
multiply and add into `addcmul`. The kernel count per call falls from 36 to
25, while event timing falls from 1.09962 ms to 0.16153 ms.

## RSI rounds

Exploratory rounds used intermediate harness versions; their recorded
`harness_sha256` values are retained in the raw JSON. Rounds 3 and 5 were
later invalidated by the dependency-lifetime bug described below and are
kept only as failure evidence. Round 4 failed during graph capture.

| round | hypothesis / change | median | result | decision |
|---|---|---:|---|---|
| 0 | baseline eager chain | 1.09954 ms | 108 kernels / 3 calls; profile feedback | start |
| 1 | fuse multiply+add with pre-created scalar constants and in-place `addcmul` | 0.46214 ms | 2.38×; correctness passed | keep as intermediate |
| 2 | compile the chain with the Ascend `npu` backend | 0.43081 ms | 2.55×; compile 15.44 s | keep as alternate |
| 3 | capture in-place chain in an NPU graph | 0.22239 ms | 4.94× pre-fix; invalidated by source-clone lifetime bug | retain as pre-fix evidence only |
| 4 | capture `addcmul` in an NPU graph | failed | scalar host-to-device creation inside capture was rejected | roll back; pre-create constants |
| 5 | `addcmul` graph with constants created before capture | 0.17287 ms | looked like 6.36×; later invalidated by dependency lifetime bug | retain as pre-fix evidence only |
| 6 | compile with `aot_eager` | 1.49468 ms | 0.74×; slower than baseline | reject |
| 7 | compile `addcmul` with `aot_eager` | 1.07893 ms | 1.02×; no meaningful gain | reject |
| 8 | compile `addcmul` with the `npu` backend | 0.39542 ms | 2.78×; slower than graph candidates | reject as winner |
| 9 | in-place chain without graph | 0.74681 ms | 1.47×; still 36 kernels | reject |

The experiments ran from 07:10 to 07:17 UTC, within the 10-round / 60-minute
budget.

## Dependency lifetime bug and fix

An independent reviewer reproduced a blocking bug with `probegraph.py`:

```text
initial True
realloc False
new False
```

Cause: the graph replay closure retained only `graph` and `output`. The input
`source = values.clone()` and the scalar `addend`/`scale` constants were freed
after `build_npu_graph` returned; later allocations could reuse their device
memory. The graph also captured a clone, so changing the input tensor did not
change the graph result.

Fix in `rsi_launch.py`:

- use the stable input `values` directly as the graph input instead of a
  temporary clone;
- pin `values`, `output`, `graph`, `addend`, and `scale` in the replay
  closure;
- add graph regression checks for:
  - initial replay correctness;
  - forced allocation / reallocation churn;
  - changed input values and comparison against a rebuilt baseline;
  - restoration of the original input;
  - restored-output correctness.

After the fix the probe reports:

```text
initial True
realloc True
new True
```

Final graph checks:

```json
{
  "initial": true,
  "reallocation": true,
  "input_change": true,
  "input_restored": true,
  "restored_output": true
}
```

## Final validation

The final harness was rerun uniformly for the baseline and the winner. These
are the only authoritative final timings; the earlier graph results are
pre-fix and are not used.

| candidate | run id | median | min | p90 | speedup |
|---|---|---:|---:|---:|---:|
| baseline | `071658Z` | 1.09962 ms | 1.02968 ms | 1.14860 ms | 1.00× |
| `graph_addcmul` | `071717Z` | 0.16153 ms | 0.14704 ms | 0.16946 ms | 6.81× |

Both final runs passed `allclose` and `finite`; maximum absolute error was
0.0. Final harness SHA-256:

```text
1175464bb1630b2a5d82e38f089cecd6922428170ee4cb5bbb50d13cfed6b944
```

## Raw data

- Final baseline: [`raw/final/lab14-launch-baseline-20261226T071658Z.json`](raw/final/lab14-launch-baseline-20261226T071658Z.json)
- Final winner: [`raw/final/lab14-launch-graph_addcmul-20261226T071717Z.json`](raw/final/lab14-launch-graph_addcmul-20261226T071717Z.json)
- Exploratory rounds, including the failed graph attempt and the invalid
  pre-fix graph results: [`raw/pre-fix/`](raw/pre-fix/)
- Final profile traces: [`profile/final_baseline_trace.json`](profile/final_baseline_trace.json) and [`profile/final_graph_addcmul_trace.json`](profile/final_graph_addcmul_trace.json)
- Pre-fix profile traces: [`profile/pre-fix/`](profile/pre-fix/)
- Machine-readable round summary: [`summary.csv`](summary.csv)

## Reproduce

Run from the harness directory with the CANN environment loaded:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/data/ascend-rsi/deps:${PYTHONPATH}

python3 rsi_launch.py \
  --candidate baseline \
  --profile-file profile/final_baseline_trace.json \
  --output-dir raw/final

python3 rsi_launch.py \
  --candidate graph_addcmul \
  --profile-file profile/final_graph_addcmul_trace.json \
  --output-dir raw/final
```

The graph candidates fail the run unless all dependency-stability checks
pass. No production Lab 14 code was changed by this experiment.
