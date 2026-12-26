#!/usr/bin/env python3
"""Wait for all arm64 OCI layer digest files, then extract the image."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REVIEW = Path(os.environ.get("Q4_REVIEW_DIR", "/data/q4-review"))
EXTRACT = Path(
    os.environ.get(
        "Q4_EXTRACT_SCRIPT",
        str(Path(__file__).with_name("extract_q4_image.py")),
    )
)


def main() -> None:
    index = json.loads((REVIEW / "manifest.json").read_text())
    arm = next(
        item
        for item in index["manifests"]
        if item["platform"]["architecture"] == "arm64"
    )
    manifest_path = REVIEW / arm["digest"].removeprefix("sha256:")
    while not manifest_path.is_file():
        print("waiting for arm64 manifest", flush=True)
        time.sleep(30)
    manifest = json.loads(manifest_path.read_text())
    required = [manifest["config"], *manifest["layers"]]
    while True:
        missing = [
            item["digest"].removeprefix("sha256:")
            for item in required
            if not (REVIEW / item["digest"].removeprefix("sha256:")).is_file()
        ]
        if not missing:
            break
        print(f"waiting for {len(missing)} digest files", flush=True)
        time.sleep(30)
    print("all digest files present", flush=True)
    subprocess.run([sys.executable, str(EXTRACT)], check=True)


if __name__ == "__main__":
    main()
