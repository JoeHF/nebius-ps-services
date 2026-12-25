# Lab 02 on Ascend 910B2 — 2026-12-25

## Environment

| Item | Value |
|---|---|
| Device | Ascend910B2 |
| Device family | Ascend 910B |
| NPU memory | 61.0 GiB |
| CANN | 9.0.0 |
| Driver / npu-smi | 25.5.6 |
| PyTorch | 2.10.0+cpu |
| torch_npu | 2.10.0 |
| Backend | npu |
| Host | aarch64 Linux |

## Commands

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.0.0/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

cd courses/gpu-optimizations/labs_ascend

python3 -B 02_sync_trap.py \
  --workload small \
  --warmup 5 \
  --iterations 20 \
  --output-dir results

python3 -B 02_sync_trap.py \
  --workload large \
  --warmup 5 \
  --iterations 20 \
  --output-dir results
```

The experiment body is shared with the CUDA path through
[`labs_shared/lab02_sync_trap.py`](../../../../labs_shared/lab02_sync_trap.py).

## Results

Both runs passed the `equivalent_sum` check.

| workload | steps | per-step `.item()` | delayed reduction | per-step / delayed | run id |
|---|---:|---:|---:|---:|---|
| small | 25 | 3.6266 ms | 1.4524 ms | 2.50× | `8bc2b3403b8b` |
| large | 200 | 26.9289 ms | 8.8333 ms | 3.05× | `75b2bb207e4c` |

Raw files:

- [`raw/02_sync_trap-run-8bc2b3403b8b.json`](raw/02_sync_trap-run-8bc2b3403b8b.json) — small
- [`raw/02_sync_trap-run-75b2bb207e4c.json`](raw/02_sync_trap-run-75b2bb207e4c.json) — large

Machine-readable summary: [`summary.csv`](summary.csv).

## Notes

- The large run has 200 steps, so it exposes the per-step synchronization
  overhead more clearly.
- The result measures host-visible reduction time, not just a single kernel.
- `equivalent_sum` is true for both runs.

## Provenance caveat

Both raw files record:

```text
implementation_sha256 = 70e153740d9970b1c216f58b4b0d7d09f99b9545029c383396eecb02a9a0c252
```

That fingerprint was produced by an intermediate uncommitted version of the
Ascend implementation, before the Lab 07/14 backend additions and before
shared-source provenance was added. It does not match the current HEAD.

No matching source snapshot was found in the local worktree, remote copy,
unreachable git objects, or available filesystem snapshots. Reconstructing the
pre-Lab-07/14 variant also did not reproduce the recorded hash, so the exact
acquisition revision is unknown.

Impact: these measurements remain historical records, but their fingerprint
cannot verify a rerun against the current implementation. Re-run the lab to
produce a current result fingerprint. The raw JSON files were not modified.
