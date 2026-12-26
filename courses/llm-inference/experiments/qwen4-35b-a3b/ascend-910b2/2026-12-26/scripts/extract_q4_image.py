#!/usr/bin/env python3
"""Verify and extract the arm64 Qwen4 vLLM-Ascend OCI image without Docker.

The image digests and sizes are verified before the target rootfs is touched.
An existing target is refused by default. Passing ``--rebuild-rootfs`` is the
only way to replace it, and only the exact trusted target is eligible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

REVIEW = Path(os.environ.get("Q4_REVIEW_DIR", "/data/q4-review"))
TRUSTED_ROOT = Path("/data/vllm-ascend/rootfs")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def layer_path(review: Path, digest: str) -> Path:
    return review / digest.removeprefix("sha256:")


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


def configured_root() -> Path:
    """Return the exact trusted target; an env override cannot widen it."""
    raw = os.environ.get("Q4_ROOTFS_DIR")
    if raw is None:
        return TRUSTED_ROOT
    candidate = Path(raw)
    if candidate != TRUSTED_ROOT:
        raise SystemExit(
            f"Refusing Q4_ROOTFS_DIR={raw!r}: only the exact trusted target "
            f"{TRUSTED_ROOT} is permitted"
        )
    return TRUSTED_ROOT


def _assert_no_symlink_components(path: Path) -> None:
    """Reject a non-absolute handle, traversal, and any symlink path component."""
    if not path.is_absolute():
        raise SystemExit(f"Refusing non-absolute rootfs target: {path}")
    if ".." in path.parts:
        raise SystemExit(f"Refusing path traversal in rootfs target: {path}")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        if part in {"", "."}:
            continue
        if part == "..":
            raise SystemExit(f"Refusing path traversal in rootfs target: {path}")
        current = current / part
        if current.is_symlink():
            raise SystemExit(f"Refusing symlink rootfs path component: {current}")


def prepare_root(target: Path, trusted_root: Path, *, rebuild: bool) -> None:
    """Validate the exact target, then create it or explicitly rebuild it."""
    if target != trusted_root:
        raise SystemExit(
            f"Refusing rootfs target {target}: trusted target is exactly {trusted_root}"
        )
    _assert_no_symlink_components(trusted_root)
    if target.is_symlink():
        raise SystemExit(f"Refusing symlink rootfs target: {target}")
    if target.exists():
        if not target.is_dir():
            raise SystemExit(f"Refusing non-directory rootfs target: {target}")
        if not rebuild:
            raise SystemExit(
                f"Refusing to overwrite existing rootfs {target}; "
                "pass --rebuild-rootfs after verifying the image"
            )
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)


def verify_image(review: Path) -> dict:
    """Verify the arm64 manifest, config, and every layer before target access."""
    index = json.loads((review / "manifest.json").read_text())
    arm = next(
        item
        for item in index["manifests"]
        if item["platform"]["architecture"] == "arm64"
    )
    manifest_path = layer_path(review, arm["digest"])
    if not manifest_path.is_file():
        raise SystemExit(f"Missing arm64 manifest: {manifest_path}")
    if sha256_file(manifest_path) != arm["digest"].removeprefix("sha256:"):
        raise SystemExit("Image manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text())
    layers = [manifest["config"], *manifest["layers"]]
    total = sum(int(item["size"]) for item in layers)
    print(f"layers={len(layers)} total_bytes={total}", flush=True)
    for item in layers:
        path = layer_path(review, item["digest"])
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
    return manifest


def extract_image(
    review: Path,
    target: Path,
    *,
    trusted_root: Path = TRUSTED_ROOT,
    rebuild: bool = False,
) -> None:
    """Verify the image first, then handle the exact target, then extract."""
    manifest = verify_image(review)
    prepare_root(target, trusted_root, rebuild=rebuild)
    for item in manifest["layers"]:
        path = layer_path(review, item["digest"])
        print(f"extracting {path.name} {item['size']}", flush=True)
        extract_layer(target, path)
    print(f"EXTRACTED {target}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-rootfs",
        action="store_true",
        help="Delete and recreate the exact trusted rootfs target. Default: refuse an existing target.",
    )
    args = parser.parse_args(argv)
    target = configured_root()
    extract_image(REVIEW, target, trusted_root=target, rebuild=args.rebuild_rootfs)


if __name__ == "__main__":
    main()
