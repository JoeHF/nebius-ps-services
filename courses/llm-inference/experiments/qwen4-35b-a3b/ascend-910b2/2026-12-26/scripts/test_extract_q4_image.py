"""Offline temporary-directory regression tests for the OCI extractor."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_q4_image as extractor  # noqa: E402


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_layer() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in ("usr", "usr/local"):
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            archive.addfile(info)
        payload = b"hello from the synthetic layer\n"
        info = tarfile.TarInfo("usr/local/hello.txt")
        info.size = len(payload)
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _make_review(base: Path) -> Path:
    review = base / "review"
    review.mkdir()
    config = b'{"synthetic": true}\n'
    layer = _make_layer()
    config_hex, layer_hex = _digest(config), _digest(layer)
    (review / config_hex).write_bytes(config)
    (review / layer_hex).write_bytes(layer)

    manifest = {
        "config": {"digest": f"sha256:{config_hex}", "size": len(config)},
        "layers": [{"digest": f"sha256:{layer_hex}", "size": len(layer)}],
    }
    manifest_bytes = json.dumps(manifest).encode()
    manifest_hex = _digest(manifest_bytes)
    (review / manifest_hex).write_bytes(manifest_bytes)
    index = {
        "manifests": [
            {
                "platform": {"architecture": "arm64"},
                "digest": f"sha256:{manifest_hex}",
            }
        ]
    }
    (review / "manifest.json").write_text(json.dumps(index))
    return review


class ExtractionSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tempdir.cleanup)
        self.base = Path(self._tempdir.name).resolve()

    def _target(self, name: str = "rootfs") -> Path:
        return self.base / name

    def test_existing_directory_refused_by_default(self) -> None:
        target = self._target()
        target.mkdir()
        sentinel = target / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(SystemExit):
            extractor.prepare_root(target, target, rebuild=False)
        self.assertTrue(sentinel.exists())

    def test_explicit_rebuild_removes_existing_directory(self) -> None:
        target = self._target()
        target.mkdir()
        (target / "keep.txt").write_text("keep")
        extractor.prepare_root(target, target, rebuild=True)
        self.assertTrue(target.is_dir())
        self.assertEqual(list(target.iterdir()), [])

    def test_same_prefix_backup_is_not_a_trusted_target(self) -> None:
        trusted = self._target()
        trusted.mkdir()
        backup = self._target("rootfs-backup")
        backup.mkdir()
        sentinel = backup / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(SystemExit):
            extractor.prepare_root(backup, trusted, rebuild=True)
        self.assertTrue(sentinel.exists())

    def test_path_traversal_is_rejected(self) -> None:
        trusted = self._target()
        trusted.mkdir()
        traversal = self.base / "rootfs" / ".." / "rootfs"
        with self.assertRaises(SystemExit):
            extractor.prepare_root(traversal, trusted, rebuild=True)

    def test_symlink_target_is_rejected(self) -> None:
        real = self.base / "real-rootfs"
        real.mkdir()
        sentinel = real / "keep.txt"
        sentinel.write_text("keep")
        link = self._target()
        link.symlink_to(real, target_is_directory=True)
        with self.assertRaises(SystemExit):
            extractor.prepare_root(link, link, rebuild=True)
        self.assertTrue(sentinel.exists())

    def test_symlink_parent_is_rejected(self) -> None:
        real_parent = self.base / "real-parent"
        target = real_parent / "rootfs"
        target.mkdir(parents=True)
        sentinel = target / "keep.txt"
        sentinel.write_text("keep")
        link_parent = self.base / "link-parent"
        link_parent.symlink_to(real_parent, target_is_directory=True)
        link_target = link_parent / "rootfs"
        with self.assertRaises(SystemExit):
            extractor.prepare_root(link_target, link_target, rebuild=True)
        self.assertTrue(sentinel.exists())

    def test_environment_cannot_widen_the_target(self) -> None:
        with mock.patch.dict(
            os.environ, {"Q4_ROOTFS_DIR": str(self._target("rootfs-backup"))}
        ):
            with self.assertRaises(SystemExit):
                extractor.configured_root()
        with mock.patch.dict(
            os.environ, {"Q4_ROOTFS_DIR": str(extractor.TRUSTED_ROOT)}
        ):
            self.assertEqual(extractor.configured_root(), extractor.TRUSTED_ROOT)

    def test_image_is_verified_before_existing_target_is_touched(self) -> None:
        target = self._target()
        target.mkdir()
        sentinel = target / "keep.txt"
        sentinel.write_text("keep")
        review = self.base / "bad-review"
        review.mkdir()
        (review / "manifest.json").write_text(
            json.dumps(
                {
                    "manifests": [
                        {
                            "platform": {"architecture": "arm64"},
                            "digest": "sha256:" + "0" * 64,
                        }
                    ]
                }
            )
        )
        with self.assertRaises(SystemExit):
            extractor.extract_image(
                review, target, trusted_root=target, rebuild=True
            )
        self.assertTrue(sentinel.exists())

    def test_valid_image_refuses_existing_target_by_default(self) -> None:
        review = _make_review(self.base)
        target = self._target()
        target.mkdir()
        sentinel = target / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(SystemExit):
            extractor.extract_image(
                review, target, trusted_root=target, rebuild=False
            )
        self.assertTrue(sentinel.exists())

    def test_explicit_rebuild_extracts_after_verification(self) -> None:
        review = _make_review(self.base)
        target = self._target()
        target.mkdir()
        (target / "keep.txt").write_text("keep")
        extractor.extract_image(review, target, trusted_root=target, rebuild=True)
        self.assertFalse((target / "keep.txt").exists())
        self.assertEqual(
            (target / "usr/local/hello.txt").read_bytes(),
            b"hello from the synthetic layer\n",
        )

    def test_wait_wrapper_does_not_enable_rebuild_by_default(self) -> None:
        review = self.base / "wait-review"
        review.mkdir()
        config_hex = "a" * 64
        (review / config_hex).write_text("{}")
        manifest = {
            "config": {"digest": f"sha256:{config_hex}"},
            "layers": [],
        }
        manifest_bytes = json.dumps(manifest).encode()
        manifest_hex = _digest(manifest_bytes)
        (review / manifest_hex).write_bytes(manifest_bytes)
        (review / "manifest.json").write_text(
            json.dumps(
                {
                    "manifests": [
                        {
                            "platform": {"architecture": "arm64"},
                            "digest": f"sha256:{manifest_hex}",
                        }
                    ]
                }
            )
        )
        args_file = self.base / "wait-args.json"
        fake_extractor = self.base / "fake_extractor.py"
        fake_extractor.write_text(
            "import json, os, sys\n"
            "open(os.environ['WAIT_ARGS_FILE'], 'w').write(json.dumps(sys.argv[1:]))\n"
        )
        env = os.environ.copy()
        env["Q4_REVIEW_DIR"] = str(review)
        env["Q4_EXTRACT_SCRIPT"] = str(fake_extractor)
        env["WAIT_ARGS_FILE"] = str(args_file)
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("wait_extract_q4.py"))],
            env=env,
            check=True,
            timeout=10,
        )
        self.assertEqual(json.loads(args_file.read_text()), [])


if __name__ == "__main__":
    unittest.main()
