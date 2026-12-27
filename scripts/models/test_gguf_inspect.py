#!/usr/bin/env python3
"""Unit tests for scripts/models/gguf_inspect.py using synthetic GGUF headers
and a local loopback HTTP server (no real downloads or external network calls).
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inspect as gi


def _pack_gguf_string(text: str | bytes) -> bytes:
    raw = text.encode("utf-8") if isinstance(text, str) else text
    return struct.pack("<Q", len(raw)) + raw


def build_synthetic_gguf(
    *,
    version: int = 3,
    architecture: str = "qwen3",
    model_name: str = "Test Qwen3",
    context_length: int = 40960,
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
    vocab_tokens: list[str] | None = None,
    trailing_tensor_bytes: int = 4096,
) -> bytes:
    entries: list[bytes] = []

    def add_str(key: str, val: str) -> None:
        entries.append(
            _pack_gguf_string(key) + struct.pack("<I", gi.GGUF_TYPE_STRING) + _pack_gguf_string(val)
        )

    def add_u32(key: str, val: int) -> None:
        entries.append(
            _pack_gguf_string(key) + struct.pack("<II", gi.GGUF_TYPE_UINT32, val)
        )

    def add_str_array(key: str, items: list[str]) -> None:
        body = b"".join(_pack_gguf_string(item) for item in items)
        entries.append(
            _pack_gguf_string(key)
            + struct.pack("<IIQ", gi.GGUF_TYPE_ARRAY, gi.GGUF_TYPE_STRING, len(items))
            + body
        )

    add_str("general.architecture", architecture)
    add_str("general.name", model_name)
    add_u32(f"{architecture}.context_length", context_length)
    if vocab_tokens is not None:
        add_str_array("tokenizer.ggml.tokens", vocab_tokens)
    if chat_template is not None:
        add_str("tokenizer.chat_template", chat_template)

    header = b"GGUF" + struct.pack("<IQQ", version, 1, len(entries)) + b"".join(entries)
    return header + (b"\x00" * trailing_tensor_bytes)


class _RangeHttpServer:
    def __init__(self, payload: bytes, *, ignore_range: bool = False) -> None:
        self.payload = payload
        self.ignore_range = ignore_range
        self.range_headers: list[str | None] = []
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                rng = self.headers.get("Range")
                with server_ref._lock:
                    server_ref.range_headers.append(rng)
                data = server_ref.payload
                if rng and not server_ref.ignore_range and rng.startswith("bytes="):
                    start_s, end_s = rng[len("bytes=") :].split("-", 1)
                    start = int(start_s)
                    end = min(int(end_s), len(data) - 1) if end_s else len(data) - 1
                    chunk = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/model.gguf"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = gi.main(argv)
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


class TestGgufInspect(unittest.TestCase):
    def test_local_file_extracts_and_hashes_chat_template(self) -> None:
        template = "<|im_start|>user\n{{ content }}<|im_end|>"
        expected_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        payload = build_synthetic_gguf(
            chat_template=template,
            vocab_tokens=["<pad>", "hello", "world"] * 20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.gguf"
            path.write_bytes(payload)

            code, stdout, stderr = run_cli(
                [
                    "--file",
                    str(path),
                    "--expected-template-sha256",
                    expected_sha,
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=stderr)
            data = json.loads(stdout)
            self.assertEqual(data["architecture"], "qwen3")
            self.assertEqual(data["context_length"], 40960)
            self.assertEqual(data["chat_template_sha256"], expected_sha)
            self.assertTrue(data["chat_template_matches"])
            self.assertTrue(data["header_complete"])

            # Mismatch returns exit 1.
            code, _, stderr = run_cli(
                [
                    "--file",
                    str(path),
                    "--expected-template-sha256",
                    "0" * 64,
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("mismatch", stderr)

    def test_http_range_progressive_expansion_and_cap(self) -> None:
        template = "template-after-large-vocab"
        expected_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        # Put a ~12 KiB token array before tokenizer.chat_template so initial 1024-byte
        # range read must expand progressively via Range headers.
        payload = build_synthetic_gguf(
            chat_template=template,
            vocab_tokens=["token_" + ("x" * 24)] * 400,
            trailing_tensor_bytes=64 * 1024,
        )
        server = _RangeHttpServer(payload)
        try:
            info = gi.inspect_gguf_url(server.url, initial_bytes=1024, max_bytes=65536)
            self.assertEqual(info.chat_template_sha256, expected_sha)
            self.assertLessEqual(info.bytes_read, 65536)
            self.assertGreaterEqual(len(server.range_headers), 2)
            self.assertEqual(server.range_headers[0], "bytes=0-1023")
        finally:
            server.close()

    def test_http_server_ignoring_range_is_still_strictly_bounded(self) -> None:
        template = "bounded-template"
        expected_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        payload = build_synthetic_gguf(
            chat_template=template,
            trailing_tensor_bytes=128 * 1024,
        )
        server = _RangeHttpServer(payload, ignore_range=True)
        try:
            info = gi.inspect_gguf_url(server.url, initial_bytes=4096, max_bytes=8192)
            self.assertEqual(info.chat_template_sha256, expected_sha)
            self.assertEqual(info.bytes_read, 4096)
        finally:
            server.close()

    def test_rejects_above_32_mib_cap_and_bad_headers(self) -> None:
        with self.assertRaises(gi.GgufInspectError):
            gi.parse_gguf_header_prefix(b"NOPE" + b"\x00" * 32)
        with self.assertRaises(gi.GgufInspectError):
            gi.parse_gguf_header_prefix(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))
        with self.assertRaises(gi.GgufInspectError):
            gi.inspect_gguf_file(Path("/dev/null"), max_bytes=gi.MAX_HEADER_BYTES + 1)

        code, _, stderr = run_cli(
            ["--file", "/dev/null", "--max-bytes", str(gi.MAX_HEADER_BYTES + 1)]
        )
        self.assertEqual(code, 2)
        self.assertIn("--max-bytes", stderr)


if __name__ == "__main__":
    unittest.main()
