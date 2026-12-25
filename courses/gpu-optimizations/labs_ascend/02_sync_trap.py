"""Compare per-step .item() synchronization with one delayed reduction.

Ascend 910B/torch_npu port of the CUDA Lab 02 synchronization experiment.
The experiment body is shared through labs_shared/lab02_sync_trap.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_GPU_OPTIMIZATIONS = Path(__file__).resolve().parent.parent
if str(_GPU_OPTIMIZATIONS) not in sys.path:
    sys.path.insert(0, str(_GPU_OPTIMIZATIONS))

from ascend_common import annotated_operation  # noqa: E402
from labs_shared.lab02_sync_trap import main  # noqa: E402
from npu_backend import backend  # noqa: E402


if __name__ == "__main__":
    annotated_operation(lambda: main(backend), "lab_workload")()
