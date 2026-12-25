# Shared lab cores

The files in this directory contain backend-neutral experiment bodies. Each
platform keeps its own thin entry point and accelerator backend:

```text
labs/          CUDA entry points + cuda_backend.py
labs_ascend/   Ascend entry points + npu_backend.py
labs_shared/   shared experiment logic and Backend contract
```

The current shared cores are:

- `lab01_timing_basics.py`
- `lab02_sync_trap.py`
- `lab07_profile_workload.py`
- `lab14_profiler_bottlenecks.py`

They use only the operations defined by `Backend` and the original
backend-neutral helpers from `labs/common.py`.

`provenance.py` writes results and fingerprints the entry point, accelerator
backend, backend-neutral helpers, shared Backend contract, and the matching
shared lab core for both CUDA and Ascend.

The CUDA and Ascend backends still provide their own device validation,
seeding, synchronization, event timing, result provenance, and accelerator
environment fields. This keeps platform-specific code out of the experiment
logic while preserving the existing CUDA result fields and services.
