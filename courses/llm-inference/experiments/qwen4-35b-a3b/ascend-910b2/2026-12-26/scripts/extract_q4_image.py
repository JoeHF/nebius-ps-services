#!/usr/bin/env python3
"""Verify and extract the arm64 Qwen4 vLLM-Ascend OCI image without Docker."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

REVIEW = Path(os.environ.get("Q4_REVIEW_DIR", "/data/q4-review"))
ROOT = Path(os.environ.get("Q4_ROOTFS_DIR", "/data/vllm-ascend/rootfs"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def layer_path(digest: str) -> Path:
    return REVIEW / digest.removeprefix("sha256:")


def safe_target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise RuntimeError(f"Refusing unsafe layer path: {name}")
    return target


def apply_whiteouts(root: Path, members: list[tarfile.TarInfo]) -> None:
    for member in members:
        basename = Path(member.name).name
        if not basename.startswith(".wh."):
            continue
        parent = Path(member.name).parent
        if basename == ".wh..wh..opq":
            target = safe_target(root, parent.as_posix())
            if target.is_dir():
                for child in target.iterdir():
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            continue
        removed = basename.removeprefix(".wh.")
        target = safe_target(root, (parent / removed).as_posix())
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()


def extract_layer(root: Path, path: Path) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        apply_whiteouts(root, members)
        selected = [
            member
            for member in members
            if not Path(member.name).name.startswith(".wh.")
        ]
        archive.extractall(
            path=root,
            members=selected,
            numeric_owner=True,
            filter="fully_trusted",
        )


def main() -> None:
    index = json.loads((REVIEW / "manifest.json").read_text())
    arm = next(
        item
        for item in index["manifests"]
        if item["platform"]["architecture"] == "arm64"
    )
    manifest_path = layer_path(arm["digest"])
    if not manifest_path.is_file():
        raise SystemExit(f"Missing arm64 manifest: {manifest_path}")
    if sha256_file(manifest_path) != arm["digest"].removeprefix("sha256:"):
        raise SystemExit("Image manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text())
    layers = [manifest["config"], *manifest["layers"]]
    total = sum(int(item["size"]) for item in layers)
    print(f"layers={len(layers)} total_bytes={total}", flush=True)
    for item in layers:
        path = layer_path(item["digest"])
        if not path.is_file():
            raise SystemExit(f"Missing layer: {path}")
        actual = path.stat().st_size
        if actual != int(item["size"]):
            raise SystemExit(
                f"Layer size mismatch for {path.name}: {actual} != {item['size']}"
            )
        if sha256_file(path) != item["digest"].removeprefix("sha256:"):
            raise SystemExit(f"Layer digest mismatch: {path.name}")
        print(f"verified {path.name} {actual}", flush=True)

    if ROOT.exists():
        if not str(ROOT).startswith("/data/vllm-ascend/rootfs"):
            raise SystemExit(f"Refusing to remove unexpected root: {ROOT}")
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)
    for item in manifest["layers"]:
        path = layer_path(item["digest"])
        print(f"extracting {path.name} {item['size']}", flush=True)
        extract_layer(ROOT, path)
    print(f"EXTRACTED {ROOT}", flush=True)


if __name__ == "__main__":
    main()
