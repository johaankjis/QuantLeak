#!/usr/bin/env python3
"""Inspect a GGUF header from a bounded prefix (local file or HTTP range read).

Uses only the Python standard library. Reads at most MAX_HEADER_BYTES (32 MiB)
to parse GGUF v2/v3 metadata, extract key fields (including
tokenizer.chat_template), and hash the chat template without downloading an
entire model file.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

GGUF_MAGIC = b"GGUF"
MAX_HEADER_BYTES = 32 * 1024 * 1024  # 32 MiB hard upper bound
DEFAULT_INITIAL_RANGE_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_TIMEOUT_SECONDS = 30.0
USER_AGENT = "QuantLeak-GGUF-Inspector/1.0"

_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# GGUF metadata value type IDs (gguf_type).
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


class GgufInspectError(Exception):
    """Base error for GGUF header inspection failures."""


class HeaderTruncatedError(GgufInspectError):
    """Raised when the bounded prefix ended before metadata parsing finished."""


@dataclass(frozen=True)
class GgufHeaderInfo:
    source: str
    bytes_read: int
    gguf_version: int
    tensor_count: int
    metadata_kv_count: int
    architecture: str | None
    model_name: str | None
    context_length: int | None
    chat_template: str | None
    chat_template_sha256: str | None
    chat_template_bytes: int | None
    header_complete: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "bytes_read": self.bytes_read,
            "gguf_version": self.gguf_version,
            "tensor_count": self.tensor_count,
            "metadata_kv_count": self.metadata_kv_count,
            "architecture": self.architecture,
            "model_name": self.model_name,
            "context_length": self.context_length,
            "chat_template_present": self.chat_template is not None,
            "chat_template_sha256": self.chat_template_sha256,
            "chat_template_bytes": self.chat_template_bytes,
            "header_complete": self.header_complete,
        }


class _BufferReader:
    """Fast bounds-checked reader over a prefix buffer."""

    def __init__(self, data: bytes) -> None:
        self._buf = memoryview(data)
        self._len = len(data)
        self.offset = 0

    def _need(self, count: int) -> None:
        if count < 0 or self.offset + count > self._len:
            raise HeaderTruncatedError(
                f"Need {count} byte(s) at offset {self.offset}, but prefix has only {self._len} byte(s)."
            )

    def read_bytes(self, count: int) -> bytes:
        self._need(count)
        out = bytes(self._buf[self.offset : self.offset + count])
        self.offset += count
        return out

    def skip(self, count: int) -> None:
        self._need(count)
        self.offset += count

    def unpack(self, fmt: str, size: int) -> Any:
        self._need(size)
        val = struct.unpack_from(fmt, self._buf, self.offset)[0]
        self.offset += size
        return val

    def read_u32(self) -> int:
        return int(self.unpack("<I", 4))

    def read_u64(self) -> int:
        return int(self.unpack("<Q", 8))

    def read_string_bytes(self) -> bytes:
        length = self.read_u64()
        return self.read_bytes(length)

    def skip_string(self) -> None:
        length = self.read_u64()
        self.skip(length)

    def skip_value(self, value_type: int, depth: int = 0) -> None:
        if depth > 8:
            raise GgufInspectError("Nested GGUF array depth exceeded limit.")
        scalar = _SCALAR_STRUCTS.get(value_type)
        if scalar is not None:
            self.skip(scalar[1])
            return
        if value_type == GGUF_TYPE_STRING:
            self.skip_string()
            return
        if value_type == GGUF_TYPE_ARRAY:
            elem_type = self.read_u32()
            count = self.read_u64()
            elem_scalar = _SCALAR_STRUCTS.get(elem_type)
            if elem_scalar is not None:
                self.skip(count * elem_scalar[1])
                return
            if elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    self.skip_string()
                return
            if elem_type == GGUF_TYPE_ARRAY:
                for _ in range(count):
                    self.skip_value(elem_type, depth + 1)
                return
            raise GgufInspectError(f"Unsupported GGUF array element type: {elem_type}.")
        raise GgufInspectError(f"Unsupported GGUF value type: {value_type}.")

    def read_scalar_or_string(self, value_type: int) -> Any:
        scalar = _SCALAR_STRUCTS.get(value_type)
        if scalar is not None:
            return self.unpack(scalar[0], scalar[1])
        if value_type == GGUF_TYPE_STRING:
            return self.read_string_bytes()
        self.skip_value(value_type)
        return None


def _validate_max_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 24:
        raise GgufInspectError(f"max_bytes must be an integer >= 24, got {max_bytes!r}.")
    if max_bytes > MAX_HEADER_BYTES:
        raise GgufInspectError(
            f"max_bytes ({max_bytes}) exceeds hard limit of {MAX_HEADER_BYTES} bytes (32 MiB)."
        )
    return max_bytes


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        if not host:
            raise GgufInspectError("URL must include a hostname.")
    elif scheme == "http" and host in _LOOPBACK_HOSTS:
        pass
    else:
        raise GgufInspectError(
            "URL must use https:// (or loopback http:// for local tests)."
        )


def parse_gguf_header_prefix(
    data: bytes,
    *,
    source: str = "<memory>",
    allow_partial: bool = False,
) -> GgufHeaderInfo:
    """Parse GGUF header metadata from a bounded prefix byte buffer."""
    reader = _BufferReader(data)
    try:
        magic = reader.read_bytes(4)
    except HeaderTruncatedError as exc:
        raise GgufInspectError(f"Input too short to contain GGUF magic: {exc}") from exc

    if magic != GGUF_MAGIC:
        raise GgufInspectError(
            f"Invalid GGUF magic: expected 0x{GGUF_MAGIC.hex()}, got 0x{magic.hex()}."
        )

    version = reader.read_u32()
    if version not in (2, 3):
        raise GgufInspectError(f"Unsupported GGUF version: {version} (expected 2 or 3).")

    tensor_count = reader.read_u64()
    kv_count = reader.read_u64()

    architecture: str | None = None
    model_name: str | None = None
    context_lengths: dict[str, int] = {}
    chat_template_bytes: bytes | None = None
    header_complete = True

    try:
        for _ in range(kv_count):
            raw_key = reader.read_string_bytes()
            key = raw_key.decode("utf-8", errors="replace")
            value_type = reader.read_u32()

            if key == "general.architecture" and value_type == GGUF_TYPE_STRING:
                architecture = reader.read_string_bytes().decode("utf-8", errors="replace")
            elif key == "general.name" and value_type == GGUF_TYPE_STRING:
                model_name = reader.read_string_bytes().decode("utf-8", errors="replace")
            elif key == "tokenizer.chat_template" and value_type == GGUF_TYPE_STRING:
                chat_template_bytes = reader.read_string_bytes()
            elif key.endswith(".context_length") and value_type in (
                GGUF_TYPE_UINT32,
                GGUF_TYPE_INT32,
                GGUF_TYPE_UINT64,
                GGUF_TYPE_INT64,
            ):
                val = int(reader.read_scalar_or_string(value_type))
                if val > 0:
                    context_lengths[key] = val
            else:
                reader.skip_value(value_type)
    except HeaderTruncatedError:
        header_complete = False
        if not allow_partial:
            raise

    context_length: int | None = None
    if architecture is not None:
        context_length = context_lengths.get(f"{architecture}.context_length")
    if context_length is None and context_lengths:
        context_length = next(iter(context_lengths.values()))

    chat_template: str | None = None
    chat_template_sha256: str | None = None
    chat_template_len: int | None = None
    if chat_template_bytes is not None:
        chat_template = chat_template_bytes.decode("utf-8", errors="strict")
        chat_template_sha256 = hashlib.sha256(chat_template_bytes).hexdigest()
        chat_template_len = len(chat_template_bytes)

    return GgufHeaderInfo(
        source=source,
        bytes_read=len(data),
        gguf_version=version,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        architecture=architecture,
        model_name=model_name,
        context_length=context_length,
        chat_template=chat_template,
        chat_template_sha256=chat_template_sha256,
        chat_template_bytes=chat_template_len,
        header_complete=header_complete,
    )


def inspect_gguf_file(path: Path, *, max_bytes: int = MAX_HEADER_BYTES) -> GgufHeaderInfo:
    """Read at most max_bytes (<= 32 MiB) from a local GGUF file and parse metadata."""
    cap = _validate_max_bytes(max_bytes)
    try:
        with path.open("rb") as fh:
            prefix = fh.read(cap)
    except OSError as exc:
        raise GgufInspectError(f"Failed to read '{path}': {exc}") from exc

    try:
        return parse_gguf_header_prefix(prefix, source=str(path), allow_partial=False)
    except HeaderTruncatedError:
        info = parse_gguf_header_prefix(prefix, source=str(path), allow_partial=True)
        if info.chat_template_sha256 is not None:
            return info
        raise GgufInspectError(
            f"GGUF metadata in '{path}' exceeded bounded prefix limit of {cap} bytes before "
            f"tokenizer.chat_template was found."
        )


def _fetch_http_prefix(url: str, num_bytes: int, *, timeout: float) -> bytes:
    """Fetch at most num_bytes from byte 0 of url using an HTTP Range request."""
    _validate_url(url)
    cap = _validate_max_bytes(num_bytes)
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes=0-{cap - 1}",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status not in (200, 206):
                raise GgufInspectError(
                    f"Unexpected HTTP status {status} while reading header from '{url}'."
                )
            # Strictly bound reads even if server ignores Range and returns 200 OK.
            chunks: list[bytes] = []
            remaining = cap
            while remaining > 0:
                chunk = response.read(min(remaining, 256 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)
    except HTTPError as exc:
        raise GgufInspectError(
            f"HTTP error {exc.code} while reading GGUF header from '{url}': {exc.reason}"
        ) from exc
    except URLError as exc:
        raise GgufInspectError(
            f"Network error while reading GGUF header from '{url}': {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise GgufInspectError(
            f"Timed out after {timeout}s while reading GGUF header from '{url}'."
        ) from exc


def inspect_gguf_url(
    url: str,
    *,
    initial_bytes: int = DEFAULT_INITIAL_RANGE_BYTES,
    max_bytes: int = MAX_HEADER_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> GgufHeaderInfo:
    """Inspect GGUF header over HTTP via progressive bounded Range reads (<= 32 MiB)."""
    cap = _validate_max_bytes(max_bytes)
    window = min(_validate_max_bytes(max(initial_bytes, 24)), cap)

    total_transferred = 0
    while True:
        prefix = _fetch_http_prefix(url, window, timeout=timeout)
        total_transferred += len(prefix)
        try:
            info = parse_gguf_header_prefix(prefix, source=url, allow_partial=False)
            return GgufHeaderInfo(
                source=info.source,
                bytes_read=len(prefix),
                gguf_version=info.gguf_version,
                tensor_count=info.tensor_count,
                metadata_kv_count=info.metadata_kv_count,
                architecture=info.architecture,
                model_name=info.model_name,
                context_length=info.context_length,
                chat_template=info.chat_template,
                chat_template_sha256=info.chat_template_sha256,
                chat_template_bytes=info.chat_template_bytes,
                header_complete=info.header_complete,
            )
        except HeaderTruncatedError:
            partial = parse_gguf_header_prefix(prefix, source=url, allow_partial=True)
            if partial.chat_template_sha256 is not None:
                return partial
            if len(prefix) < window or window >= cap:
                raise GgufInspectError(
                    f"GGUF metadata at '{url}' exceeded bounded prefix limit of {cap} bytes "
                    f"(read {len(prefix)} bytes, total transferred {total_transferred} bytes)."
                )
            window = min(window * 4, cap)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect a GGUF file header from a bounded prefix (<= 32 MiB) "
            "to extract metadata and hash tokenizer.chat_template."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="Local GGUF file path to inspect.")
    source.add_argument("--url", type=str, help="HTTP(S) URL of GGUF file to inspect via Range read.")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_HEADER_BYTES,
        help=f"Maximum prefix bytes to read (hard cap: {MAX_HEADER_BYTES} = 32 MiB).",
    )
    parser.add_argument(
        "--initial-bytes",
        type=int,
        default=DEFAULT_INITIAL_RANGE_BYTES,
        help=f"Initial HTTP Range read size in bytes (default: {DEFAULT_INITIAL_RANGE_BYTES}).",
    )
    parser.add_argument(
        "--expected-template-sha256",
        type=str,
        default=None,
        help="Optional expected 64-hex SHA-256 of tokenizer.chat_template; exits 1 on mismatch.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP socket timeout in seconds (default: {int(DEFAULT_TIMEOUT_SECONDS)}).",
    )
    parser.add_argument("--json", dest="emit_json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number.")
    if args.max_bytes < 24 or args.max_bytes > MAX_HEADER_BYTES:
        parser.error(f"--max-bytes must be between 24 and {MAX_HEADER_BYTES}.")
    if args.initial_bytes < 24 or args.initial_bytes > args.max_bytes:
        parser.error(f"--initial-bytes must be between 24 and --max-bytes ({args.max_bytes}).")
    expected_sha: str | None = None
    if args.expected_template_sha256 is not None:
        expected_sha = args.expected_template_sha256.strip().lower()
        if not _HEX_64_RE.match(expected_sha):
            parser.error("--expected-template-sha256 must be a 64-character hex digest.")

    try:
        if args.file is not None:
            info = inspect_gguf_file(args.file, max_bytes=args.max_bytes)
        else:
            info = inspect_gguf_url(
                args.url,
                initial_bytes=args.initial_bytes,
                max_bytes=args.max_bytes,
                timeout=args.timeout,
            )
    except (GgufInspectError, OSError, ValueError, HTTPException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    template_match: bool | None = None
    if expected_sha is not None:
        if info.chat_template_sha256 is None:
            print("error: tokenizer.chat_template not found in GGUF header.", file=sys.stderr)
            return 1
        template_match = info.chat_template_sha256 == expected_sha

    payload = info.to_dict()
    if expected_sha is not None:
        payload["expected_chat_template_sha256"] = expected_sha
        payload["chat_template_matches"] = template_match

    if args.emit_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"source: {info.source}")
        print(f"bytes_read: {info.bytes_read}")
        print(f"gguf_version: {info.gguf_version}")
        print(f"architecture: {info.architecture or 'unknown'}")
        print(f"model_name: {info.model_name or 'unknown'}")
        print(f"context_length: {info.context_length if info.context_length is not None else 'unknown'}")
        print(f"chat_template_sha256: {info.chat_template_sha256 or 'absent'}")
        if template_match is not None:
            print(f"chat_template_matches: {template_match}")

    if template_match is False:
        print(
            f"error: chat_template SHA-256 mismatch (expected {expected_sha}, got {info.chat_template_sha256}).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
