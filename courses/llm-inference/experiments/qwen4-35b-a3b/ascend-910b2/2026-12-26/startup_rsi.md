# Qwen4-35B-A3B startup RSI log (stage 0)

RSI here means recursive self-improvement: each startup change is selected
from the previous round's evidence, and every round is judged by a fixed
startup/health check before the next change.

No vLLM startup round has been attempted yet because the model checkpoint and
the official image are still incomplete. This file records the actual
preflight evidence and the startup hypotheses that will be tested once the
artifacts are complete. It contains no invented startup success or failure.

## Round protocol

Each future round records:

1. observed symptom and error excerpt;
2. evidence gathered (image/files, command, log, health endpoint);
3. one hypothesis;
4. one minimal change;
5. result after restart;
6. decision: keep, roll back, or continue with a narrower test.

The fixed startup health gate is:

```text
process stays alive
-> model loads
-> /v1/models returns the served model
-> one non-streaming chat request returns content
-> one streaming request reaches [DONE]
```

No change is considered successful until this gate passes.

## Preflight status

| ID | Stage | Observation | Evidence | Decision |
|---|---|---|---|---|
| P0 | artifacts | ModelScope checkpoint and official OCI layers are incomplete | background downloads in progress; not yet extracted | wait; no startup attempt |
| P1 | runtime shape | Host has CANN 9.0.0, torch 2.10.0+cpu, torch_npu 2.10.0 and no vLLM | host package inspection | use the official image's CANN/Python/vLLM environment, not the host Python |
| P2 | container runtime | Docker is unavailable; proot static binary is available | host tool inspection | run extracted image userspace with proot and host NPU driver bind |
| P3 | model memory | 45.56 GiB W4A8 checkpoint must fit a single 64 GB 910B2 with KV/activations/overhead | model size and HBM capacity | first try TP1, 8192 context, one sequence, Engram CPU offload, `--enforce-eager` |
| P4 | compatibility risk | image CANN 9.3 userspace must work with host driver 25.5.6 | image config and host driver version | verify with `npu-smi` and a minimal torch_npu import before starting vLLM |

## Planned first-round hypotheses

These are pending experiments, not results:

1. **TP1 fits**: reduce context to 8192 and concurrency to one; if the first
   load fails for HBM, lower context/sequence settings and inspect the exact
   allocation error.
2. **Engine flags**: try the first launch with no `--enable-expert-parallel` or
   graph capture. Add flags only when the evidence identifies the missing
   capability.
3. **CANN/driver compatibility**: if driver/CANN initialization fails, capture
   the exact missing library or version error before changing any environment.
4. **Graph capture latency**: after a stable eager boot, try the documented
   decode graph configuration as a separate round; roll back if it fails.
5. **Vision memory fallback**: if full multimodal model loading OOMs while the
   text workload is the target, evaluate `--language-model-only` as a
   separate measured configuration, never as a silent substitution.

## Commands staged for the first attempt

```bash
# after digest files are complete and extracted
/data/ascend-rsi/qwen4/start_vllm.sh
```

The service is loopback-only. No public bind address, API key, or credential
is part of the startup log.
