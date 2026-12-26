#!/usr/bin/env python3
"""Verify the native FLA CausalConv1d output against a CPU reference.

Run inside the extracted-image shell after sourcing CANN and after setting
ASCEND_CUSTOM_OPP_PATH/LD_LIBRARY_PATH to the copied native OPP vendors.

The non-empty state slot 1 is used so that test 0 stays empty; the script
compares both the head-first output and the in-place conv-state update.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import causal_conv1d_fn


def main() -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    tokens, dim, width = 56, 8192, 4
    cache_lines = 8
    x = torch.randn((tokens, dim), dtype=dtype, device="npu")
    weight = torch.randn((width, dim), dtype=dtype, device="npu")
    state = torch.zeros((cache_lines, width - 1, dim), dtype=dtype, device="npu")
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device="npu")
    cache_indices = torch.tensor([1], dtype=torch.int32, device="npu")
    has_initial_state = torch.tensor([False], dtype=torch.bool, device="npu")

    print("ASCEND_CUSTOM_OPP_PATH", os.environ.get("ASCEND_CUSTOM_OPP_PATH"))
    print(
        "shapes",
        tuple(x.shape),
        tuple(weight.shape),
        tuple(state.shape),
        "cache_index",
        int(cache_indices.item()),
        flush=True,
    )

    out = causal_conv1d_fn(
        x,
        weight,
        None,
        conv_states=state,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
        pad_slot_id=-1,
        null_block_id=0,
        head_num=64,
    )
    torch.npu.synchronize()

    padded = F.pad(x.cpu().float(), (0, 0, width - 1, 0))
    weight_cpu = weight.cpu().float()
    reference = F.silu(
        sum(padded[k : k + tokens] * weight_cpu[k] for k in range(width))
    )
    observed = out.cpu().float().transpose(0, 1).reshape(tokens, dim)
    relative_l2 = float(torch.linalg.norm(observed - reference) / torch.linalg.norm(reference))
    state_matches = torch.equal(state[1].cpu(), x[-3:].cpu())
    print("output_shape", tuple(out.shape))
    print("relative_l2", relative_l2)
    print("finite", bool(torch.isfinite(observed).all().item()))
    print("state_matches", state_matches)
    assert relative_l2 < 0.01, f"unexpected relative L2: {relative_l2}"
    assert state_matches, "conv-state update does not match the input tail"
    print("NATIVE_CAUSAL_CONV_OK")


if __name__ == "__main__":
    main()
