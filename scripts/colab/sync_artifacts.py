#!/usr/bin/env python3
"""Incremental artifact sync and export bundling for QuantLeak Colab runs.

Stdlib-only helper for copying results, checkpoints, logs, and diagnostics to
persistent storage (e.g. Google Drive) and producing verifiable export bundles.
Model weight files (*.gguf, *.gguf.part, *.bin, *.safetensors) are always
excluded. Existing destination files are never deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from typing import Any

CHUNK_SIZE = 1024 * 1024
EXCLUDED_SUFFIXES = (".gguf", ".gguf.part", ".bin", ".safetensors")
EXCLUDED_DIR_NAMES = {".git", "__pycache__", ".ipynb_checkpoints"}


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_excluded(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if part in EXCLUDED_DIR_NAMES:
            return True
    name_lower = rel_path.name.lower()
    return any(name_lower.endswith(suffix) for suffix in EXCLUDED_SUFFIXES)


def _iter_eligible_files(source_dir: Path) -> list[Path]:
    files: list[Path] = []
    for root, dirs, filenames in os.walk(source_dir):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIR_NAMES)
        root_path = Path(root)
        for filename in sorted(filenames):
            full = root_path / filename
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(source_dir)
            if _is_excluded(rel):
                continue
            files.append(rel)
    return sorted(files)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{dst.name}.",
            suffix=".tmp",
            dir=dst.parent,
            delete=False,
        ) as out:
            tmp_path = Path(out.name)
            with src.open("rb") as inp:
                while True:
                    chunk = inp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        raise


def sync_directory(source_dir: Path, dest_dir: Path) -> dict[str, Any]:
    """Incrementally copy eligible files from source_dir to dest_dir without deleting anything."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, Any]] = []
    skipped_unchanged: list[str] = []
    total_bytes_copied = 0

    for rel in _iter_eligible_files(source_dir):
        src = source_dir / rel
        dst = dest_dir / rel
        src_size = src.stat().st_size
        src_sha = _sha256_file(src)

        if dst.is_file() and dst.stat().st_size == src_size and _sha256_file(dst) == src_sha:
            skipped_unchanged.append(rel.as_posix())
            continue

        _atomic_copy(src, dst)
        copied.append(
            {
                "path": rel.as_posix(),
                "size_bytes": src_size,
                "sha256": src_sha,
            }
        )
        total_bytes_copied += src_size

    return {
        "action": "sync",
        "source": str(source_dir),
        "destination": str(dest_dir),
        "copied_count": len(copied),
        "skipped_unchanged_count": len(skipped_unchanged),
        "total_bytes_copied": total_bytes_copied,
        "copied": copied,
    }


def create_export_bundle(
    source_dir: Path,
    output_path: Path,
    *,
    prefix: str = "quantleak-results",
) -> dict[str, Any]:
    """Create a .tar.gz export bundle + .sha256 with an embedded BUNDLE_MANIFEST.json."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rel_files = _iter_eligible_files(source_dir)
    manifest_entries: list[dict[str, Any]] = []

    tmp_archive: Path | None = None
    tmp_sha: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as fh:
            tmp_archive = Path(fh.name)
            with tarfile.open(fileobj=fh, mode="w:gz") as tf:
                for rel in rel_files:
                    full = source_dir / rel
                    size = full.stat().st_size
                    sha = _sha256_file(full)
                    arcname = f"{prefix}/{rel.as_posix()}"
                    tf.add(full, arcname=arcname, recursive=False)
                    manifest_entries.append(
                        {
                            "path": rel.as_posix(),
                            "size_bytes": size,
                            "sha256": sha,
                        }
                    )

                manifest_doc = {
                    "schema_version": 1,
                    "file_count": len(manifest_entries),
                    "excluded_weight_suffixes": list(EXCLUDED_SUFFIXES),
                    "files": manifest_entries,
                }
                manifest_bytes = (json.dumps(manifest_doc, indent=2) + "\n").encode("utf-8")
                info = tarfile.TarInfo(name=f"{prefix}/BUNDLE_MANIFEST.json")
                info.size = len(manifest_bytes)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(manifest_bytes))

            fh.flush()
            os.fsync(fh.fileno())

        os.chmod(tmp_archive, 0o644)
        bundle_sha = _sha256_file(tmp_archive)
        bundle_size = tmp_archive.stat().st_size

        sha_path = Path(f"{output_path}.sha256")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{sha_path.name}.",
            suffix=".tmp",
            dir=sha_path.parent,
            delete=False,
        ) as sfh:
            tmp_sha = Path(sfh.name)
            sfh.write(f"{bundle_sha}  {output_path.name}\n")
            sfh.flush()
            os.fsync(sfh.fileno())

        os.chmod(tmp_sha, 0o644)
        os.replace(tmp_archive, output_path)
        tmp_archive = None
        os.replace(tmp_sha, sha_path)
        tmp_sha = None
    finally:
        for leftover in (tmp_archive, tmp_sha):
            if leftover is not None:
                try:
                    leftover.unlink()
                except FileNotFoundError:
                    pass

    return {
        "action": "bundle",
        "source": str(source_dir),
        "bundle_path": str(output_path),
        "sha256_file": f"{output_path}.sha256",
        "bundle_size_bytes": bundle_size,
        "bundle_sha256": bundle_sha,
        "file_count": len(manifest_entries),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync QuantLeak Colab results to persistent storage or build an export bundle."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser(
        "sync",
        help="Incrementally copy results/logs from --source to --dest without deleting existing files.",
    )
    p_sync.add_argument("--source", type=Path, required=True, help="Local working results/logs directory.")
    p_sync.add_argument("--dest", type=Path, required=True, help="Persistent destination directory (e.g. Drive).")
    p_sync.add_argument("--json", dest="emit_json", action="store_true", help="Emit JSON summary.")

    p_bundle = sub.add_parser(
        "bundle",
        help="Create a verifiable .tar.gz + .sha256 export bundle excluding model weights.",
    )
    p_bundle.add_argument("--source", type=Path, required=True, help="Directory of results/logs to bundle.")
    p_bundle.add_argument("--output", type=Path, required=True, help="Output .tar.gz bundle path.")
    p_bundle.add_argument("--prefix", type=str, default="quantleak-results", help="Top-level directory inside tarball.")
    p_bundle.add_argument("--json", dest="emit_json", action="store_true", help="Emit JSON summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "sync":
            summary = sync_directory(args.source, args.dest)
        else:
            summary = create_export_bundle(args.source, args.output, prefix=args.prefix)
    except (OSError, ValueError, tarfile.TarError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.emit_json:
        print(json.dumps(summary, indent=2))
    elif args.command == "sync":
        print(
            f"synced {summary['copied_count']} file(s) "
            f"({summary['total_bytes_copied']} bytes), "
            f"skipped {summary['skipped_unchanged_count']} unchanged -> {summary['destination']}"
        )
    else:
        print(
            f"bundle: {summary['bundle_path']} ({summary['file_count']} files, "
            f"sha256={summary['bundle_sha256']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
