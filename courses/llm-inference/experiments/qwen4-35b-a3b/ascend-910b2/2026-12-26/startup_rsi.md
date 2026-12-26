# Qwen4-35B-A3B startup RSI log — 2026-12-26

RSI means recursive self-improvement here: each round selects one change from
the previous round's evidence, and the service must pass a fixed health gate
before that change is kept. This file records the actual round history,
including failed attempts and the final native fix.

## Health gate

```text
process stays alive
-> model loads
-> /v1/models returns Qwen4-35B-A3B
-> one real non-thinking request returns content
-> one streaming request completes
```

Final status: **passed** with the native OPP path. The measured baseline is in
[`baseline_results.md`](baseline_results.md).

## Preflight

| Item | Evidence | Decision |
|---|---|---|
| Weights | `Eco-Tech/Qwen4-35B-A3B-w4a8`, 46 GB, 14 safetensors, no `.incomplete` | ready |
| OCI image | arm64 manifest 8.7 GB, all 18 digests verified, extracted rootfs 22 GB | ready |
| Host runtime | host CANN 9.0; image userspace CANN 9.3; no Docker; proot available | run image userspace with host NPU driver bind |
| Hardware | one 910B2, 64 GB HBM; host driver 25.5.6 | TP1, 8192 context, one sequence; do not change host driver |
| Service | initial native boot reached `/v1/models`; first real request then failed | start RSI |

## Round 1 — original native FLA, first real request

- **Symptom**: `POST /v1/chat/completions` returned HTTP 500 after
  `EngineCore` error.
- **First real error**:
  `fla_npu(stable): aclnnCausalConv1dGetWorkspaceSize failed: 561002`, with
  `convStatesShapePtr is nullptr` in built-in `CausalConv1d` tiling.
- **Evidence**: `/data/ascend-rsi/qwen4/rsi-round1-eager-opp-default.log`;
  failure preserved before any fallback experiment.
- **Hypothesis**: CANN 9.3's built-in `CausalConv1d` schema was shadowing
  `fla_npu`'s custom schema. Built-in expects `conv_states` at input index 2;
  the custom proto has optional `bias` at index 2 and `conv_states` at index 3.
- **Decision**: do not treat `/v1/models` or a successful model load as usable.

## Round 2 — environment and library priority diagnosis

- `ASCEND_CUSTOM_OPP_PATH` was already populated by
  `fla_npu_opp_env.pth` before Python imported torch. Explicitly exporting the
  original site-packages vendor did not change the failure.
- Minimal repro `repro_causal_conv1d_maps.py` with shared `(56, 8192)` input,
  `(4, 8192)` weight, `(8, 3, 8192)` state reproduced the same built-in tiling
  error.
- Built-in `aclnnCausalConv1dFn` was also attempted; the A2 image lacked the
  dynamic kernel JSON for that built-in path.
- A temporary rename of the built-in tiling name made the error change to
  “tiling function does not exist”; the rename was immediately rolled back.
- Library mapping showed both the built-in and custom libraries were loaded,
  but the built-in schema/tiling was selected.
- **Decision**: solve the custom-vs-built-in OPP discovery, not the model
  weights or compute path.

## Round 3 — compatibility fallback (reverted)

A PyTorch NPU multiply-add causal-conv fallback was tested because it is
mathematically equivalent to the reference and avoids grouped convolution. It
was validated against CPU for prefill and decode (state exact; BF16 output max
difference one to two ULPs; head-first prefill output required for Qwen4).

The service then got past causal convolution but failed at
`ChunkGatedDeltaRuleFwdPrepare` tiling with the same built-in shadowing class of
error. The fallback was **not accepted**. Original `gdn.py` and related runtime
changes were restored; the fallback module is not active in the final service.

## Round 4 — native FLA probe and QsaUnionInputs

The reviewer discovered that copying the FLA vendor to an external,
proot-visible path and adding it to both environment variables allowed the
native CausalConv1d minimal repro to pass:

```bash
cp -a <rootfs>/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer \
      /data/q4-review/fla_probe
export ASCEND_CUSTOM_OPP_PATH=/data/q4-review/fla_probe
export LD_LIBRARY_PATH=/data/q4-review/fla_probe/op_api/lib:$LD_LIBRARY_PATH
```

Minimal native repro passed; the full service then failed at
`QsaUnionInputs` tiling. The `custom_transformer` vendor had the same discovery
problem. Evidence:
`/data/ascend-rsi/qwen4/rsi-round6-native-fla-qsa-missing.log`.

## Round 5 — both native vendors copied (kept)

The `custom_transformer` vendor was copied to `/data/q4-review/custom_transformer`
and both vendors were placed in both environment variables before Python:

```bash
export ASCEND_CUSTOM_OPP_PATH=/data/q4-review/custom_transformer:/data/q4-review/fla_probe
export LD_LIBRARY_PATH=/data/q4-review/custom_transformer/op_api/lib:/data/q4-review/fla_probe/op_api/lib:$LD_LIBRARY_PATH
```

The full service then loaded and passed the health gate. A real non-thinking
request returned:

```text
content = "OK"
reasoning = null
reasoning_tokens = 0
finish_reason = "stop"
```

The same service also passed the independent reviewer's two acceptance
requests and the complete baseline matrix. No host driver or image file was
modified.

## Native verification

Command, after setting the two vendor variables inside the extracted-image
shell:

```bash
python3 /data/ascend-rsi/qwen4/verify_native_causal_conv.py
```

Result with non-empty state slot 1:

```text
output shape (64, 56, 128)
relative_l2 0.001662375289015472
finite True
state_matches True
NATIVE_CAUSAL_CONV_OK
```

The independent reviewer's comparison measured relative L2 `0.0016663` and
matched state on the same native operator path.

The reviewer's raw evidence is `/data/q4-review/checkop.sh`,
`/data/q4-review/checkop.log` (contains `OK`), and
`/data/q4-review/compare.py`; the comparison used non-empty state slot 1.

## Native fix recipe

1. Copy both vendors into a path visible inside and outside proot:
   ```bash
   bash scripts/setup_native_opp.sh
   ```
2. Set both `ASCEND_CUSTOM_OPP_PATH` and `LD_LIBRARY_PATH` as above **before**
   Python starts. [`scripts/start_vllm.sh`](scripts/start_vllm.sh) does this by
   default.
3. Start vLLM on `127.0.0.1:8000` and wait for `/v1/models`.
4. Run a non-thinking request and a streaming request.
5. Run the native operator check and the baseline client.

## Failure log naming retained on the instance

- `rsi-round1-eager-opp-default.log`
- `rsi-round3-fallback-layout.log`
- `rsi-round4-fallback-causal-chunk-conflict.log`
- `rsi-round5-fallback-triton-attempt.log`
- `rsi-round6-native-fla-qsa-missing.log`

All are under `/data/ascend-rsi/qwen4/`. The final service log is
`/data/logs/qwen4-vllm.log`.
