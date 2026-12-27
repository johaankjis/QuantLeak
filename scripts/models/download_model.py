#!/usr/bin/env python3
"""Download and verify pinned QuantLeak GGUF model artifacts.

Uses only the Python standard library. Supports both single-artifact (v1)
manifests (configs/model-manifest.json) and multi-artifact (v2) manifests
(configs/models/qwen3-8b.json), resumable HTTP Range downloads into a sibling
.part file, pre-download disk-space checks, byte-size + GGUF magic + SHA-256
verification, optional bounded GGUF chat-template verification, and atomic
publication via os.replace.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import sys
import tempfile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

GGUF_MAGIC = b"GGUF"
GGUF_MAGIC_HEX = GGUF_MAGIC.hex()
CHUNK_SIZE = 1024 * 1024  # 1 MiB
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_DISK_MARGIN_BYTES = 512 * 1024 * 1024  # 512 MiB cap
USER_AGENT = "QuantLeak-Model-Downloader/2.0"

_HEX_40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ModelError(Exception):
    """Base error for model manifest, download, and verification failures."""


class ManifestError(ModelError):
    """Raised when the model manifest is missing or malformed."""


class VerificationError(ModelError):
    """Raised when a model file fails integrity or format verification."""


class DownloadError(ModelError):
    """Raised when downloading the model artifact fails."""


class DiskSpaceError(DownloadError):
    """Raised when the destination filesystem lacks free space for the download."""


@dataclass(frozen=True)
class ModelArtifact:
    artifact_id: str
    repo_id: str
    license_name: str
    revision: str
    filename: str
    quantization: str
    artifact_format: str
    gguf_magic: bytes
    size_bytes: int
    sha256: str
    default_path: Path
    repository_url: str
    download_url: str
    checksum_source: str | None = None
    chat_template_sha256: str | None = None


@dataclass(frozen=True)
class VerificationResult:
    path: Path
    size_bytes: int
    sha256: str
    gguf_magic_hex: str
    gguf_version: int | None
    chat_template_sha256: str | None = None


def find_repo_root() -> Path:
    """Resolve the QuantLeak checkout root relative to this script."""
    return Path(__file__).resolve().parents[2]


def default_manifest_path() -> Path:
    return find_repo_root() / "configs" / "model-manifest.json"


def _require_nonempty_str(mapping: dict[str, Any], key: str, *, prefix: str = "artifact") -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"Manifest field '{prefix}.{key}' must be a non-empty string.")
    return value


def _validate_url(url: str, field_name: str, *, require_revision: str | None = None) -> None:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if scheme == "https":
        if not host:
            raise ManifestError(f"Manifest field '{field_name}' must include a hostname.")
    elif scheme == "http" and host in _LOOPBACK_HOSTS:
        pass
    else:
        raise ManifestError(
            f"Manifest field '{field_name}' must use https:// (or loopback http:// for local tests)."
        )

    if require_revision is not None and require_revision not in parsed.path:
        raise ManifestError(
            f"Manifest field '{field_name}' must pin revision '{require_revision}' in its URL path."
        )


def _parse_artifact_entry(
    artifact_data: dict[str, Any],
    *,
    defaults: dict[str, Any] | None = None,
    prefix: str = "artifact",
) -> ModelArtifact:
    merged: dict[str, Any] = {}
    if defaults:
        merged.update(defaults)
    merged.update(artifact_data)

    artifact_id = _require_nonempty_str(merged, "id", prefix=prefix)
    repo_id = _require_nonempty_str(merged, "repo_id", prefix=prefix)
    license_name = _require_nonempty_str(merged, "license", prefix=prefix)
    revision = _require_nonempty_str(merged, "revision", prefix=prefix)
    filename = _require_nonempty_str(merged, "filename", prefix=prefix)
    quantization = _require_nonempty_str(merged, "quantization", prefix=prefix)
    artifact_format = _require_nonempty_str(merged, "format", prefix=prefix)
    gguf_magic_hex = _require_nonempty_str(merged, "gguf_magic_hex", prefix=prefix).lower()
    sha256 = _require_nonempty_str(merged, "sha256", prefix=prefix).lower()
    default_path_raw = _require_nonempty_str(merged, "default_path", prefix=prefix)
    repository_url = _require_nonempty_str(merged, "repository_url", prefix=prefix)
    download_url = _require_nonempty_str(merged, "download_url", prefix=prefix)

    checksum_source_raw = merged.get("checksum_source")
    checksum_source: str | None = None
    if checksum_source_raw is not None:
        if not isinstance(checksum_source_raw, str) or not checksum_source_raw.strip():
            raise ManifestError(f"Manifest field '{prefix}.checksum_source' must be a non-empty string.")
        checksum_source = checksum_source_raw

    chat_template_sha_raw = merged.get("chat_template_sha256")
    chat_template_sha256: str | None = None
    if chat_template_sha_raw is not None:
        if not isinstance(chat_template_sha_raw, str) or not _HEX_64_RE.match(chat_template_sha_raw.lower()):
            raise ManifestError(
                f"Manifest field '{prefix}.chat_template_sha256' must be a 64-character hex digest."
            )
        chat_template_sha256 = chat_template_sha_raw.lower()

    if not _HEX_40_RE.match(revision):
        raise ManifestError(
            f"Manifest field '{prefix}.revision' must be a 40-character lowercase hex commit SHA: {revision!r}."
        )

    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise ManifestError(f"Manifest field '{prefix}.filename' must be a plain filename: {filename!r}.")

    if artifact_format != "gguf":
        raise ManifestError(f"Manifest field '{prefix}.format' must be 'gguf': {artifact_format!r}.")

    if gguf_magic_hex != GGUF_MAGIC_HEX:
        raise ManifestError(
            f"Manifest field '{prefix}.gguf_magic_hex' must be '{GGUF_MAGIC_HEX}' (ASCII GGUF): {gguf_magic_hex!r}."
        )

    size_bytes = merged.get("size_bytes")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < len(GGUF_MAGIC):
        raise ManifestError(
            f"Manifest field '{prefix}.size_bytes' must be an integer >= {len(GGUF_MAGIC)}: {size_bytes!r}."
        )

    if not _HEX_64_RE.match(sha256):
        raise ManifestError(
            f"Manifest field '{prefix}.sha256' must be a 64-character lowercase hex digest: {sha256!r}."
        )

    default_path = Path(default_path_raw)
    if default_path.is_absolute() or ".." in default_path.parts:
        raise ManifestError(
            f"Manifest field '{prefix}.default_path' must be a safe relative path: {default_path_raw!r}."
        )

    _validate_url(repository_url, f"{prefix}.repository_url", require_revision=revision)
    _validate_url(download_url, f"{prefix}.download_url", require_revision=revision)

    return ModelArtifact(
        artifact_id=artifact_id,
        repo_id=repo_id,
        license_name=license_name,
        revision=revision,
        filename=filename,
        quantization=quantization,
        artifact_format=artifact_format,
        gguf_magic=bytes.fromhex(gguf_magic_hex),
        size_bytes=size_bytes,
        sha256=sha256,
        default_path=default_path,
        repository_url=repository_url,
        download_url=download_url,
        checksum_source=checksum_source,
        chat_template_sha256=chat_template_sha256,
    )


def load_manifest_artifacts(manifest_path: Path) -> list[ModelArtifact]:
    """Load and strictly validate a v1 (single) or v2 (multi-artifact) manifest."""
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"Failed to read manifest '{manifest_path}': {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Invalid JSON in manifest '{manifest_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestError("Manifest root must be a JSON object.")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in (1, 2):
        raise ManifestError(
            f"Unsupported manifest schema_version: {schema_version!r} (expected 1 or 2)."
        )

    if schema_version == 1:
        artifact_data = data.get("artifact")
        if not isinstance(artifact_data, dict):
            raise ManifestError("Manifest must contain an 'artifact' object.")
        return [_parse_artifact_entry(artifact_data, prefix="artifact")]

    artifacts_data = data.get("artifacts")
    if not isinstance(artifacts_data, list) or not artifacts_data:
        raise ManifestError("Manifest schema_version 2 must contain a non-empty 'artifacts' list.")

    metadata = data.get("metadata")
    shared_defaults: dict[str, Any] = {}
    for key in ("repo_id", "license", "revision", "repository_url", "checksum_source"):
        if key in data:
            shared_defaults[key] = data[key]
    if isinstance(metadata, dict) and "chat_template_sha256" in metadata:
        shared_defaults["chat_template_sha256"] = metadata["chat_template_sha256"]

    artifacts: list[ModelArtifact] = []
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()
    for idx, entry in enumerate(artifacts_data):
        if not isinstance(entry, dict):
            raise ManifestError(f"Manifest entry 'artifacts[{idx}]' must be an object.")
        parsed = _parse_artifact_entry(
            entry, defaults=shared_defaults, prefix=f"artifacts[{idx}]"
        )
        if parsed.artifact_id in seen_ids:
            raise ManifestError(f"Duplicate artifact id in manifest: {parsed.artifact_id!r}.")
        if parsed.filename in seen_filenames:
            raise ManifestError(f"Duplicate artifact filename in manifest: {parsed.filename!r}.")
        seen_ids.add(parsed.artifact_id)
        seen_filenames.add(parsed.filename)
        artifacts.append(parsed)
    return artifacts


def load_manifest(manifest_path: Path) -> ModelArtifact:
    """Load and strictly validate a single-artifact model manifest."""
    artifacts = load_manifest_artifacts(manifest_path)
    if len(artifacts) != 1:
        raise ManifestError(
            f"Manifest '{manifest_path}' contains {len(artifacts)} artifacts; "
            f"select one with --artifact or use --all."
        )
    return artifacts[0]


def select_artifacts(
    artifacts: list[ModelArtifact],
    selectors: list[str] | None = None,
    *,
    select_all: bool = False,
) -> list[ModelArtifact]:
    """Select artifacts from a loaded manifest by id, quantization, or filename."""
    if select_all:
        return list(artifacts)
    if not selectors:
        if len(artifacts) == 1:
            return list(artifacts)
        available = ", ".join(f"{a.artifact_id} ({a.quantization})" for a in artifacts)
        raise ManifestError(
            f"Manifest contains multiple artifacts ({available}); pass --artifact <id|quant> or --all."
        )

    selected: list[ModelArtifact] = []
    seen: set[str] = set()
    for raw_sel in selectors:
        token = raw_sel.strip().lower()
        matches = [
            a
            for a in artifacts
            if token in {a.artifact_id.lower(), a.quantization.lower(), a.filename.lower()}
        ]
        if not matches:
            available = ", ".join(f"{a.artifact_id} ({a.quantization})" for a in artifacts)
            raise ManifestError(
                f"Unknown artifact selector {raw_sel!r}; available: {available}."
            )
        if len(matches) > 1:
            names = ", ".join(a.artifact_id for a in matches)
            raise ManifestError(f"Ambiguous artifact selector {raw_sel!r}; matches: {names}.")
        art = matches[0]
        if art.artifact_id not in seen:
            selected.append(art)
            seen.add(art.artifact_id)
    return selected


def default_disk_margin_bytes(size_bytes: int) -> int:
    return min(size_bytes // 10, DEFAULT_MAX_DISK_MARGIN_BYTES)


def check_disk_space(
    directory: Path,
    required_bytes: int,
    *,
    margin_bytes: int | None = None,
) -> int:
    """Verify sufficient free space exists on the filesystem hosting directory."""
    probe = directory
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    usage = shutil.disk_usage(probe)
    margin = default_disk_margin_bytes(required_bytes) if margin_bytes is None else margin_bytes
    needed = max(0, required_bytes) + max(0, margin)
    if usage.free < needed:
        raise DiskSpaceError(
            f"Insufficient disk space in '{probe}': need at least {needed} bytes "
            f"({required_bytes} remaining + {margin} margin), only {usage.free} bytes free."
        )
    return usage.free


def verify_model_file(
    path: Path,
    artifact: ModelArtifact,
    *,
    verify_chat_template: bool = False,
) -> VerificationResult:
    """Verify an existing model file against size, GGUF magic, SHA-256, and optional chat template."""
    if not os.path.lexists(path):
        raise VerificationError(f"Model file does not exist: {path}")

    try:
        st = path.stat()
    except OSError as exc:
        raise VerificationError(f"Unable to stat model file '{path}': {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        raise VerificationError(f"Model path is not a regular file: {path}")

    actual_size = st.st_size
    errors: list[str] = []

    if actual_size != artifact.size_bytes:
        errors.append(
            f"byte size mismatch (expected {artifact.size_bytes}, got {actual_size})"
        )

    try:
        with path.open("rb") as fh:
            header = fh.read(8)
            actual_magic = header[: len(artifact.gguf_magic)]
            if actual_magic != artifact.gguf_magic:
                errors.append(
                    f"invalid GGUF magic (expected 0x{artifact.gguf_magic.hex()}, "
                    f"got 0x{actual_magic.hex() if actual_magic else 'empty'})"
                )

            if errors:
                raise VerificationError(f"Verification failed for '{path}': {'; '.join(errors)}.")

            gguf_version: int | None = None
            if len(header) >= 8:
                (gguf_version,) = struct.unpack("<I", header[4:8])

            hasher = hashlib.sha256()
            hasher.update(header)
            total_read = len(header)

            while True:
                chunk = fh.read(CHUNK_SIZE)
                if not chunk:
                    break
                hasher.update(chunk)
                total_read += len(chunk)
    except VerificationError:
        raise
    except OSError as exc:
        raise VerificationError(f"Failed to read model file '{path}': {exc}") from exc

    if total_read != artifact.size_bytes:
        raise VerificationError(
            f"Verification failed for '{path}': file size changed during read "
            f"(expected {artifact.size_bytes}, read {total_read})."
        )

    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != artifact.sha256:
        raise VerificationError(
            f"Verification failed for '{path}': SHA-256 mismatch "
            f"(expected {artifact.sha256}, got {actual_sha256})."
        )

    observed_template_sha: str | None = None
    if verify_chat_template:
        import gguf_inspect

        try:
            header_info = gguf_inspect.inspect_gguf_file(path)
        except gguf_inspect.GgufInspectError as exc:
            raise VerificationError(
                f"Chat template inspection failed for '{path}': {exc}"
            ) from exc
        observed_template_sha = header_info.chat_template_sha256
        if artifact.chat_template_sha256 is not None:
            if observed_template_sha != artifact.chat_template_sha256:
                raise VerificationError(
                    f"Verification failed for '{path}': chat_template SHA-256 mismatch "
                    f"(expected {artifact.chat_template_sha256}, got {observed_template_sha})."
                )

    return VerificationResult(
        path=path,
        size_bytes=total_read,
        sha256=actual_sha256,
        gguf_magic_hex=artifact.gguf_magic.hex(),
        gguf_version=gguf_version,
        chat_template_sha256=observed_template_sha,
    )


def _fsync_directory(directory: Path) -> None:
    """Best-effort fsync of the parent directory after atomic rename."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _format_bytes(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    return f"{mib:.1f} MiB ({num_bytes} bytes)"


def _parse_content_range(header: str) -> tuple[int, int, int | None]:
    match = _CONTENT_RANGE_RE.match(header.strip())
    if not match:
        raise DownloadError(f"Invalid Content-Range header: {header!r}.")
    start = int(match.group(1))
    end = int(match.group(2))
    total_str = match.group(3)
    total = None if total_str == "*" else int(total_str)
    if end < start:
        raise DownloadError(f"Malformed Content-Range bounds: {header!r}.")
    return start, end, total


def _resumable_part_path(output_path: Path) -> Path:
    return output_path.parent / f"{output_path.name}.part"


def _download_resumable_part(
    artifact: ModelArtifact,
    output_path: Path,
    *,
    timeout: float,
    quiet: bool,
    min_free_margin_bytes: int | None,
) -> Path:
    """Download artifact into deterministic sibling .part file supporting HTTP Range resume."""
    parent_dir = output_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    part_path = _resumable_part_path(output_path)

    existing_bytes = 0
    if part_path.exists():
        if not part_path.is_file():
            raise VerificationError(f"Staging path is not a regular file: {part_path}")
        existing_bytes = part_path.stat().st_size
        if existing_bytes > artifact.size_bytes:
            part_path.unlink()
            existing_bytes = 0
        elif existing_bytes == artifact.size_bytes:
            try:
                verify_model_file(part_path, artifact)
                os.chmod(part_path, 0o644)
                return part_path
            except VerificationError:
                part_path.unlink()
                existing_bytes = 0
        elif existing_bytes >= len(artifact.gguf_magic):
            with part_path.open("rb") as fh:
                magic = fh.read(len(artifact.gguf_magic))
            if magic != artifact.gguf_magic:
                part_path.unlink()
                existing_bytes = 0

    remaining_bytes = artifact.size_bytes - existing_bytes
    check_disk_space(parent_dir, remaining_bytes, margin_bytes=min_free_margin_bytes)

    headers = {"User-Agent": USER_AGENT}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        if not quiet:
            print(
                f"Resuming {artifact.repo_id}@{artifact.revision} ({artifact.filename}) "
                f"from {_format_bytes(existing_bytes)}...",
                file=sys.stderr,
            )
    elif not quiet:
        print(
            f"Downloading {artifact.repo_id}@{artifact.revision} ({artifact.filename})...",
            file=sys.stderr,
        )

    request = Request(artifact.download_url, headers=headers, method="GET")
    delete_part_on_error = False

    try:
        with urlopen(request, timeout=timeout) as response:
            status_code = getattr(response, "status", 200)
            if existing_bytes > 0 and status_code == 206:
                cr_header = response.headers.get("Content-Range")
                if cr_header is None:
                    raise DownloadError(
                        f"Server returned 206 Partial Content without Content-Range for '{artifact.download_url}'."
                    )
                start, end, total = _parse_content_range(cr_header)
                if start != existing_bytes or (total is not None and total != artifact.size_bytes):
                    delete_part_on_error = True
                    raise VerificationError(
                        f"Remote Content-Range mismatch for '{artifact.download_url}': "
                        f"expected start={existing_bytes}, total={artifact.size_bytes}, got {cr_header!r}."
                    )
                if end >= artifact.size_bytes:
                    delete_part_on_error = True
                    raise VerificationError(
                        f"Remote Content-Range end ({end}) exceeds expected size ({artifact.size_bytes})."
                    )
                open_mode = "ab"
                bytes_written = existing_bytes
            elif status_code == 200:
                content_length_header = response.headers.get("Content-Length")
                if content_length_header is not None:
                    try:
                        declared_length = int(content_length_header.strip())
                    except ValueError as exc:
                        raise DownloadError(
                            f"Invalid Content-Length header: {content_length_header!r}."
                        ) from exc
                    if declared_length != artifact.size_bytes:
                        delete_part_on_error = True
                        raise VerificationError(
                            f"Remote Content-Length mismatch for '{artifact.download_url}': "
                            f"expected {artifact.size_bytes} bytes, got {declared_length}."
                        )
                if existing_bytes > 0:
                    check_disk_space(parent_dir, artifact.size_bytes, margin_bytes=min_free_margin_bytes)
                open_mode = "wb"
                bytes_written = 0
            else:
                raise DownloadError(
                    f"Unexpected HTTP status {status_code} while downloading '{artifact.download_url}'."
                )

            magic_buf = bytearray()
            if open_mode == "ab" and bytes_written >= len(artifact.gguf_magic):
                magic_buf.extend(artifact.gguf_magic)

            next_progress_pct = ((bytes_written * 100) // artifact.size_bytes // 10 + 1) * 10
            with part_path.open(open_mode) as part_file:
                try:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        if len(magic_buf) < len(artifact.gguf_magic):
                            need = len(artifact.gguf_magic) - len(magic_buf)
                            magic_buf.extend(chunk[:need])
                            if (
                                len(magic_buf) == len(artifact.gguf_magic)
                                and bytes(magic_buf) != artifact.gguf_magic
                            ):
                                delete_part_on_error = True
                                raise VerificationError(
                                    f"Downloaded stream has invalid GGUF magic "
                                    f"(expected 0x{artifact.gguf_magic.hex()}, got 0x{bytes(magic_buf).hex()})."
                                )
                        if bytes_written + len(chunk) > artifact.size_bytes:
                            delete_part_on_error = True
                            raise VerificationError(
                                f"Downloaded stream exceeded expected size of {artifact.size_bytes} bytes."
                            )
                        part_file.write(chunk)
                        bytes_written += len(chunk)

                        if not quiet and artifact.size_bytes > 0:
                            pct = (bytes_written * 100) // artifact.size_bytes
                            if pct >= next_progress_pct:
                                print(
                                    f"  {pct:3d}% ({_format_bytes(bytes_written)})",
                                    file=sys.stderr,
                                )
                                next_progress_pct = ((pct // 10) + 1) * 10
                finally:
                    part_file.flush()
                    os.fsync(part_file.fileno())

            if bytes_written < artifact.size_bytes:
                raise DownloadError(
                    f"Incomplete download: received {bytes_written} of {artifact.size_bytes} bytes "
                    f"(partial file kept at '{part_path}' for --resume)."
                )
    except HTTPError as exc:
        if exc.code == 416:
            try:
                part_path.unlink()
            except FileNotFoundError:
                pass
        raise DownloadError(
            f"HTTP error {exc.code} while downloading '{artifact.download_url}': {exc.reason}"
        ) from exc
    except URLError as exc:
        raise DownloadError(
            f"Network error while downloading '{artifact.download_url}': {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise DownloadError(
            f"Timed out after {timeout}s while downloading '{artifact.download_url}'."
        ) from exc
    except BaseException:
        if delete_part_on_error:
            try:
                part_path.unlink()
            except FileNotFoundError:
                pass
        raise

    os.chmod(part_path, 0o644)
    return part_path


def _download_to_temp_file(
    artifact: ModelArtifact,
    output_path: Path,
    *,
    timeout: float,
    quiet: bool,
    min_free_margin_bytes: int | None,
) -> Path:
    """Stream artifact into a sibling .gguf.part temp file with early corruption checks."""
    parent_dir = output_path.parent
    check_disk_space(parent_dir, artifact.size_bytes, margin_bytes=min_free_margin_bytes)
    parent_dir.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{output_path.stem}.",
            suffix=".gguf.part",
            dir=parent_dir,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            request = Request(
                artifact.download_url,
                headers={"User-Agent": USER_AGENT},
                method="GET",
            )

            if not quiet:
                print(
                    f"Downloading {artifact.repo_id}@{artifact.revision} ({artifact.filename})...",
                    file=sys.stderr,
                )

            try:
                with urlopen(request, timeout=timeout) as response:
                    status_code = getattr(response, "status", None)
                    if status_code is not None and status_code != 200:
                        raise DownloadError(
                            f"Unexpected HTTP status {status_code} while downloading '{artifact.download_url}'."
                        )

                    content_length_header = response.headers.get("Content-Length")
                    if content_length_header is not None:
                        try:
                            declared_length = int(content_length_header.strip())
                        except ValueError as exc:
                            raise DownloadError(
                                f"Invalid Content-Length header: {content_length_header!r}."
                            ) from exc
                        if declared_length != artifact.size_bytes:
                            raise VerificationError(
                                f"Remote Content-Length mismatch for '{artifact.download_url}': "
                                f"expected {artifact.size_bytes} bytes, got {declared_length}."
                            )

                    bytes_written = 0
                    magic_buf = bytearray()
                    hasher = hashlib.sha256()
                    next_progress_pct = 10

                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break

                        if len(magic_buf) < len(artifact.gguf_magic):
                            need = len(artifact.gguf_magic) - len(magic_buf)
                            magic_buf.extend(chunk[:need])
                            if (
                                len(magic_buf) == len(artifact.gguf_magic)
                                and bytes(magic_buf) != artifact.gguf_magic
                            ):
                                raise VerificationError(
                                    f"Downloaded stream has invalid GGUF magic "
                                    f"(expected 0x{artifact.gguf_magic.hex()}, got 0x{bytes(magic_buf).hex()})."
                                )

                        if bytes_written + len(chunk) > artifact.size_bytes:
                            raise VerificationError(
                                f"Downloaded stream exceeded expected size of {artifact.size_bytes} bytes."
                            )

                        tmp_file.write(chunk)
                        hasher.update(chunk)
                        bytes_written += len(chunk)

                        if not quiet and artifact.size_bytes > 0:
                            pct = (bytes_written * 100) // artifact.size_bytes
                            if pct >= next_progress_pct:
                                print(
                                    f"  {pct:3d}% ({_format_bytes(bytes_written)})",
                                    file=sys.stderr,
                                )
                                next_progress_pct = ((pct // 10) + 1) * 10
            except HTTPError as exc:
                raise DownloadError(
                    f"HTTP error {exc.code} while downloading '{artifact.download_url}': {exc.reason}"
                ) from exc
            except URLError as exc:
                raise DownloadError(
                    f"Network error while downloading '{artifact.download_url}': {exc.reason}"
                ) from exc
            except TimeoutError as exc:
                raise DownloadError(
                    f"Timed out after {timeout}s while downloading '{artifact.download_url}'."
                ) from exc

            if bytes_written != artifact.size_bytes:
                raise VerificationError(
                    f"Downloaded payload size mismatch: expected {artifact.size_bytes} bytes, "
                    f"received {bytes_written}."
                )

            if bytes(magic_buf) != artifact.gguf_magic:
                raise VerificationError(
                    f"Downloaded payload has invalid GGUF magic "
                    f"(expected 0x{artifact.gguf_magic.hex()}, got 0x{bytes(magic_buf).hex() if magic_buf else 'empty'})."
                )

            stream_sha256 = hasher.hexdigest()
            if stream_sha256 != artifact.sha256:
                raise VerificationError(
                    f"Downloaded payload SHA-256 mismatch: expected {artifact.sha256}, "
                    f"got {stream_sha256}."
                )

            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.chmod(tmp_path, 0o644)
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        raise


def prepare_model(
    artifact: ModelArtifact,
    output_path: Path,
    *,
    check_only: bool = False,
    force: bool = False,
    resume: bool = False,
    verify_chat_template: bool = False,
    min_free_margin_bytes: int | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    quiet: bool = False,
) -> tuple[str, VerificationResult]:
    """Verify, reuse, or download and atomically publish the pinned model artifact."""
    if check_only:
        result = verify_model_file(
            output_path, artifact, verify_chat_template=verify_chat_template
        )
        return ("verified", result)

    if os.path.lexists(output_path):
        if force:
            if output_path.is_dir() and not output_path.is_symlink():
                raise VerificationError(
                    f"Cannot overwrite directory '{output_path}' with model file."
                )
        else:
            try:
                result = verify_model_file(
                    output_path, artifact, verify_chat_template=verify_chat_template
                )
            except VerificationError as exc:
                raise VerificationError(
                    f"Existing destination failed verification ({exc}). "
                    f"Remove the corrupt file or rerun with --force to replace it."
                ) from exc
            return ("reused", result)

    if resume:
        tmp_path = _download_resumable_part(
            artifact,
            output_path,
            timeout=timeout,
            quiet=quiet,
            min_free_margin_bytes=min_free_margin_bytes,
        )
    else:
        tmp_path = _download_to_temp_file(
            artifact,
            output_path,
            timeout=timeout,
            quiet=quiet,
            min_free_margin_bytes=min_free_margin_bytes,
        )

    try:
        # Verify the closed, fsynced staging file on disk before atomic publication.
        verified_tmp = verify_model_file(
            tmp_path, artifact, verify_chat_template=verify_chat_template
        )
        os.replace(tmp_path, output_path)
        _fsync_directory(output_path.parent)
    except BaseException:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise

    return (
        "downloaded",
        VerificationResult(
            path=output_path,
            size_bytes=verified_tmp.size_bytes,
            sha256=verified_tmp.sha256,
            gguf_magic_hex=verified_tmp.gguf_magic_hex,
            gguf_version=verified_tmp.gguf_version,
            chat_template_sha256=verified_tmp.chat_template_sha256,
        ),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download and verify pinned QuantLeak GGUF model artifacts from a "
            "single-artifact (v1) or multi-artifact (v2) manifest."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_manifest_path(),
        help="Path to the model manifest JSON (default: configs/model-manifest.json).",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        help="Artifact id, quantization (e.g. Q4_K_M), or filename to select (repeatable).",
    )
    parser.add_argument(
        "--all",
        dest="select_all",
        action="store_true",
        help="Select every artifact listed in the manifest.",
    )
    parser.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="List artifacts in the manifest without downloading or checking files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Destination file path for a single selected artifact. Defaults to "
            "<repo_root>/<artifact.default_path>."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory for one or more selected artifacts (places each at DIR/<filename>).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing file(s) without downloading or writing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and atomically replace destination even if a file already exists.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Use a deterministic sibling .part file and HTTP Range requests to resume partial downloads.",
    )
    parser.add_argument(
        "--verify-chat-template",
        action="store_true",
        help="Inspect the GGUF header (<= 32 MiB) and verify tokenizer.chat_template SHA-256 against the manifest.",
    )
    parser.add_argument(
        "--min-free-bytes",
        type=int,
        default=None,
        help="Extra free disk-space safety margin in bytes required beyond remaining download size.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Network socket timeout in seconds (default: {int(DEFAULT_TIMEOUT_SECONDS)}).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress download progress output on stderr.",
    )
    parser.add_argument(
        "--json",
        dest="emit_json",
        action="store_true",
        help="Print structured JSON verification summary to stdout.",
    )
    return parser


def _artifact_payload(
    artifact: ModelArtifact, status: str, result: VerificationResult
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": status,
        "artifact_id": artifact.artifact_id,
        "repo_id": artifact.repo_id,
        "license": artifact.license_name,
        "revision": artifact.revision,
        "filename": artifact.filename,
        "quantization": artifact.quantization,
        "path": str(result.path),
        "size_bytes": result.size_bytes,
        "sha256": result.sha256,
        "gguf_magic_hex": result.gguf_magic_hex,
        "gguf_version": result.gguf_version,
    }
    if artifact.checksum_source is not None:
        payload["checksum_source"] = artifact.checksum_source
    if result.chat_template_sha256 is not None:
        payload["chat_template_sha256"] = result.chat_template_sha256
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_only and args.force:
        parser.error("--check-only cannot be combined with --force.")
    if args.output is not None and args.output_dir is not None:
        parser.error("--output cannot be combined with --output-dir.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number.")
    if args.output is not None and not args.output.strip():
        parser.error("--output must not be empty.")
    if args.output_dir is not None and not args.output_dir.strip():
        parser.error("--output-dir must not be empty.")
    if args.min_free_bytes is not None and args.min_free_bytes < 0:
        parser.error("--min-free-bytes must be non-negative.")

    try:
        all_artifacts = load_manifest_artifacts(args.manifest)
        if args.list_only:
            listing = [
                {
                    "artifact_id": a.artifact_id,
                    "quantization": a.quantization,
                    "filename": a.filename,
                    "size_bytes": a.size_bytes,
                    "sha256": a.sha256,
                    "checksum_source": a.checksum_source,
                    "default_path": str(a.default_path),
                }
                for a in all_artifacts
            ]
            if args.emit_json:
                print(json.dumps({"artifacts": listing}, indent=2))
            else:
                for item in listing:
                    print(
                        f"{item['artifact_id']}  {item['quantization']}  "
                        f"{item['filename']}  {item['size_bytes']} bytes  {item['sha256']}"
                    )
            return 0

        selected = select_artifacts(
            all_artifacts, args.artifact, select_all=args.select_all
        )
        if args.output is not None and len(selected) > 1:
            parser.error("--output can only be used with a single artifact; use --output-dir.")

        results: list[tuple[ModelArtifact, str, VerificationResult]] = []
        for artifact in selected:
            if args.output is not None:
                output_path = Path(args.output)
            elif args.output_dir is not None:
                output_path = Path(args.output_dir) / artifact.filename
            else:
                output_path = find_repo_root() / artifact.default_path

            status, result = prepare_model(
                artifact,
                output_path,
                check_only=args.check_only,
                force=args.force,
                resume=args.resume,
                verify_chat_template=args.verify_chat_template,
                min_free_margin_bytes=args.min_free_bytes,
                timeout=args.timeout,
                quiet=args.quiet,
            )
            results.append((artifact, status, result))
    except (ModelError, OSError, ValueError, HTTPException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted by user.", file=sys.stderr)
        return 1

    if len(results) == 1 and not args.select_all:
        artifact, status, result = results[0]
        payload = _artifact_payload(artifact, status, result)
        if args.emit_json:
            print(json.dumps(payload, indent=2))
        else:
            version_suffix = (
                f" (version {result.gguf_version})" if result.gguf_version is not None else ""
            )
            print(f"status: {status}")
            print(f"path: {result.path}")
            print(f"repo: {artifact.repo_id}@{artifact.revision} ({artifact.license_name})")
            print(f"size_bytes: {result.size_bytes}")
            print(f"gguf_magic: 0x{result.gguf_magic_hex}{version_suffix}")
            print(f"sha256: {result.sha256}")
            if result.chat_template_sha256 is not None:
                print(f"chat_template_sha256: {result.chat_template_sha256}")
        return 0

    payloads = [_artifact_payload(a, s, r) for a, s, r in results]
    if args.emit_json:
        print(json.dumps({"artifacts": payloads}, indent=2))
    else:
        for item in payloads:
            print(
                f"{item['status']}: {item['artifact_id']} -> {item['path']} "
                f"({item['size_bytes']} bytes, sha256={item['sha256']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
