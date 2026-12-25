# Lab 01 on Ascend 910B2 — 2026-12-25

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

The run used the Ascend labs directory with the CANN environment loaded:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-9.0.0/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

cd courses/gpu-optimizations/labs_ascend

python3 -B 01_timing_basics.py \
  --workload small \
  --warmup 5 \
  --iterations 20 \
  --output-dir results

python3 -B 01_timing_basics.py \
  --workload large \
  --warmup 5 \
  --iterations 20 \
  --output-dir results
```

The remote working copy used during the run was synchronized from the
[`labs_ascend/`](../../../../labs_ascend/) sources and the shared
[`labs_shared/`](../../../../labs_shared/) core; the required unmodified
helpers came from [`labs/common.py`](../../../../labs/common.py).

## Results

Both runs passed the `finite_output` check.

| workload | matrix | host_without_sync | host_with_sync | device event median | device event min | device event p90 |
|---|---:|---:|---:|---:|---:|---:|
| small | 2048 | 0.0217 ms | 0.1200 ms | 0.1033 ms | 0.0665 ms | 0.1170 ms |
| large | 8192 | 0.0235 ms | 3.7728 ms | 3.7714 ms | 3.6759 ms | 3.9823 ms |

Raw files:

- [`raw/01_timing_basics-run-dff5e0f0a98f.json`](raw/01_timing_basics-run-dff5e0f0a98f.json) — small
- [`raw/01_timing_basics-run-ad99c063e4ef.json`](raw/01_timing_basics-run-ad99c063e4ef.json) — large

Machine-readable summary: [`summary.csv`](summary.csv).

## Notes

- The device is `Ascend910B2`; the result environment records the family as
  `Ascend 910B`.
- The current raw files use the shared core and include both
  `device_events` and the compatibility alias `npu_events`.
- The earlier pre-refactor files are preserved under
  [`raw/pre-shared-core/`](raw/pre-shared-core/) and use `npu_events` only.
- The two JSON files have different run ids, so they remain separate records
  for `small` and `large`.

## Provenance caveat

Both current raw files record:

```text
implementation_sha256 = 6a0ddbf7a3f6226a42bd7322f275a3b0cc29f544cfd0e986d043cf10ca607ffa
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
