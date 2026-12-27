#!/usr/bin/env python3
"""Unit tests for scripts/models/download_model.py.

Uses only the Python standard library and a loopback HTTP test server so all
download, verification, check-only, corruption, reuse, and atomic publication
paths are exercised deterministically without external network calls.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import download_model


TEST_REVISION = "23749fefcc72300e3a2ad315e1317431b06b590a"
TEST_FILENAME = "Qwen3-0.6B-Q8_0.gguf"


def make_gguf_payload(body_size: int = 4096, *, version: int = 3, seed_byte: int = 0x5A) -> bytes:
    """Create a deterministic synthetic payload starting with a GGUF header."""
    header = b"GGUF" + struct.pack("<I", version)
    body = bytes((seed_byte + i) % 256 for i in range(body_size))
    return header + body


class _StubModelServer:
    """Loopback HTTP server serving configurable responses and counting requests."""

    def __init__(self) -> None:
        self.routes: dict[str, dict[str, object]] = {}
        self.request_count = 0
        self._lock = threading.Lock()

        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                with server_ref._lock:
                    server_ref.request_count += 1
                    spec = server_ref.routes.get(self.path)

                if spec is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                status = int(spec.get("status", 200))
                headers = dict(spec.get("headers", {}))
                body = spec.get("body", b"")
                assert isinstance(body, bytes)

                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(str(key), str(value))

                if spec.get("omit_content_length"):
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                    return

                declared_length = spec.get("content_length", len(body))
                self.send_header("Content-Length", str(declared_length))
                self.send_header("Connection", "close")
                self.end_headers()
                if body:
                    self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def reset_count(self) -> None:
        with self._lock:
            self.request_count = 0

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def write_manifest(
    directory: Path,
    *,
    download_url: str,
    payload: bytes,
    overrides: dict[str, object] | None = None,
) -> Path:
    artifact: dict[str, object] = {
        "id": "qwen3-0.6b-q8_0",
        "repo_id": "Qwen/Qwen3-0.6B-GGUF",
        "license": "Apache-2.0",
        "revision": TEST_REVISION,
        "filename": TEST_FILENAME,
        "quantization": "Q8_0",
        "format": "gguf",
        "gguf_magic_hex": "47475546",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "default_path": f"models/{TEST_FILENAME}",
        "repository_url": f"https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/{TEST_REVISION}",
        "download_url": download_url,
    }
    if overrides:
        artifact.update(overrides)

    manifest_path = directory / "model-manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "artifact": artifact}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        try:
            code = download_model.main(argv)
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestCheckedInManifest(unittest.TestCase):
    def test_repo_manifest_matches_m1_contract(self) -> None:
        manifest_path = download_model.default_manifest_path()
        artifact = download_model.load_manifest(manifest_path)

        self.assertEqual(artifact.repo_id, "Qwen/Qwen3-0.6B-GGUF")
        self.assertEqual(artifact.license_name, "Apache-2.0")
        self.assertEqual(artifact.revision, "23749fefcc72300e3a2ad315e1317431b06b590a")
        self.assertEqual(artifact.filename, "Qwen3-0.6B-Q8_0.gguf")
        self.assertEqual(artifact.quantization, "Q8_0")
        self.assertEqual(artifact.artifact_format, "gguf")
        self.assertEqual(artifact.gguf_magic, b"GGUF")
        self.assertEqual(artifact.size_bytes, 639446688)
        self.assertEqual(
            artifact.sha256,
            "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        )
        self.assertEqual(artifact.default_path, Path("models/Qwen3-0.6B-Q8_0.gguf"))
        self.assertEqual(
            artifact.repository_url,
            "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a",
        )
        self.assertEqual(
            artifact.download_url,
            "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf",
        )


class TestManifestValidation(unittest.TestCase):
    def test_rejects_invalid_manifest_fields(self) -> None:
        payload = make_gguf_payload(128)
        cases = [
            ("non_hex_revision", {"revision": "main"}),
            ("bad_sha256", {"sha256": "not-a-sha"}),
            ("bad_magic", {"gguf_magic_hex": "deadbeef"}),
            ("non_positive_size", {"size_bytes": 0}),
            ("bool_size", {"size_bytes": True}),
            ("remote_http_url", {"download_url": f"http://example.com/{TEST_REVISION}/{TEST_FILENAME}"}),
            ("unpinned_url", {"download_url": f"https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/{TEST_FILENAME}"}),
            ("unsafe_default_path", {"default_path": "../escape.gguf"}),
            ("path_in_filename", {"filename": "nested/model.gguf"}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, overrides in cases:
                with self.subTest(case=name):
                    manifest_path = write_manifest(
                        tmp_dir,
                        download_url=f"http://127.0.0.1:9999/resolve/{TEST_REVISION}/{TEST_FILENAME}",
                        payload=payload,
                        overrides=overrides,
                    )
                    with self.assertRaises(download_model.ManifestError):
                        download_model.load_manifest(manifest_path)

    def test_rejects_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = Path(tmp) / "bad.json"
            bad_manifest.write_text("{not json", encoding="utf-8")
            with self.assertRaises(download_model.ManifestError):
                download_model.load_manifest(bad_manifest)


class TestDownloadVerifyReuseAndCorruption(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _StubModelServer()
        self.payload = make_gguf_payload(8192, version=3)
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.resolve_path = f"/resolve/{TEST_REVISION}/{TEST_FILENAME}"
        self.cdn_path = "/cdn/blob"
        self.manifest_path = write_manifest(
            self.tmp_dir,
            download_url=f"{self.server.base_url}{self.resolve_path}",
            payload=self.payload,
        )

    def tearDown(self) -> None:
        self.server.close()
        self.tmp.cleanup()

    def _configure_valid_redirect(self) -> None:
        self.server.routes = {
            self.resolve_path: {
                "status": 302,
                "headers": {"Location": f"{self.server.base_url}{self.cdn_path}"},
                "body": b"",
            },
            self.cdn_path: {
                "status": 200,
                "body": self.payload,
            },
        }

    def _part_files(self, directory: Path) -> list[Path]:
        if not directory.exists():
            return []
        return sorted(directory.glob("*.gguf.part"))

    def test_download_verify_check_only_and_reuse(self) -> None:
        self._configure_valid_redirect()
        out_path = self.tmp_dir / "nested" / "models" / TEST_FILENAME

        # 1. check-only before download fails cleanly without creating directories/files.
        code, stdout, stderr = run_cli(
            ["--manifest", str(self.manifest_path), "--output", str(out_path), "--check-only"]
        )
        self.assertEqual(code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("does not exist", stderr)
        self.assertFalse(out_path.parent.exists())
        self.assertEqual(self.server.request_count, 0)

        # 2. Fresh download follows redirect, verifies, publishes atomically, leaves no .part files.
        code, stdout, stderr = run_cli(
            [
                "--manifest",
                str(self.manifest_path),
                "--output",
                str(out_path),
                "--quiet",
                "--json",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        data = json.loads(stdout)
        self.assertEqual(data["status"], "downloaded")
        self.assertEqual(data["path"], str(out_path))
        self.assertEqual(data["size_bytes"], len(self.payload))
        self.assertEqual(data["sha256"], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(data["gguf_magic_hex"], "47475546")
        self.assertEqual(data["gguf_version"], 3)
        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.read_bytes(), self.payload)
        self.assertEqual(self._part_files(out_path.parent), [])
        self.assertEqual(self.server.request_count, 2)  # 302 + CDN GET

        # 3. check-only passes on verified file without network calls.
        self.server.reset_count()
        code, stdout, stderr = run_cli(
            [
                "--manifest",
                str(self.manifest_path),
                "--output",
                str(out_path),
                "--check-only",
                "--json",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(json.loads(stdout)["status"], "verified")
        self.assertEqual(self.server.request_count, 0)

        # 4. Rerun reuses verified existing file without network calls or rewriting inode.
        stat_before = out_path.stat()
        code, stdout, stderr = run_cli(
            [
                "--manifest",
                str(self.manifest_path),
                "--output",
                str(out_path),
                "--quiet",
                "--json",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(json.loads(stdout)["status"], "reused")
        self.assertEqual(self.server.request_count, 0)
        stat_after = out_path.stat()
        self.assertEqual(stat_before.st_ino, stat_after.st_ino)
        self.assertEqual(stat_before.st_mtime_ns, stat_after.st_mtime_ns)

    def test_corrupt_existing_files_fail_cleanly_in_check_only_and_default_mode(self) -> None:
        self._configure_valid_redirect()

        corrupt_same_size_bad_sha = bytearray(self.payload)
        corrupt_same_size_bad_sha[-1] ^= 0x01

        corrupt_same_size_bad_magic = b"NOPE" + self.payload[4:]
        corrupt_truncated = self.payload[:-10]

        cases = [
            ("truncated", corrupt_truncated, "byte size mismatch"),
            ("bad_magic", corrupt_same_size_bad_magic, "invalid GGUF magic"),
            ("bad_sha256", bytes(corrupt_same_size_bad_sha), "SHA-256 mismatch"),
            ("empty", b"", "byte size mismatch"),
        ]

        for name, content, expected_error in cases:
            with self.subTest(case=name):
                self.server.reset_count()
                out_path = self.tmp_dir / f"{name}.gguf"
                out_path.write_bytes(content)

                # --check-only fails cleanly.
                code, _, stderr = run_cli(
                    ["--manifest", str(self.manifest_path), "--output", str(out_path), "--check-only"]
                )
                self.assertEqual(code, 1)
                self.assertIn(expected_error, stderr)
                self.assertEqual(self.server.request_count, 0)

                # Default mode fails cleanly without touching the network or overwriting the file.
                code, _, stderr = run_cli(
                    ["--manifest", str(self.manifest_path), "--output", str(out_path), "--quiet"]
                )
                self.assertEqual(code, 1)
                self.assertIn(expected_error, stderr)
                self.assertEqual(self.server.request_count, 0)
                self.assertEqual(out_path.read_bytes(), content)

        # Broken symlink at output path fails cleanly in check-only and default mode.
        broken_link = self.tmp_dir / "broken.gguf"
        broken_link.symlink_to(self.tmp_dir / "nonexistent-target.gguf")
        code, _, stderr = run_cli(
            ["--manifest", str(self.manifest_path), "--output", str(broken_link), "--check-only"]
        )
        self.assertEqual(code, 1)
        self.assertIn("Unable to stat", stderr)

        code, _, stderr = run_cli(
            ["--manifest", str(self.manifest_path), "--output", str(broken_link), "--quiet"]
        )
        self.assertEqual(code, 1)
        self.assertIn("failed verification", stderr)

        # Directory at output path fails cleanly.
        dir_path = self.tmp_dir / "as_dir.gguf"
        dir_path.mkdir()
        code, _, stderr = run_cli(
            ["--manifest", str(self.manifest_path), "--output", str(dir_path), "--check-only"]
        )
        self.assertEqual(code, 1)
        self.assertIn("not a regular file", stderr)

    def test_force_replaces_corrupt_file_atomically_and_preserves_on_failed_download(self) -> None:
        out_path = self.tmp_dir / "replaceable.gguf"
        original_corrupt = b"BAD!" + self.payload[4:]
        out_path.write_bytes(original_corrupt)

        # First, remote returns corrupt payload: --force must fail cleanly and leave original intact.
        bad_remote = bytearray(self.payload)
        bad_remote[-1] ^= 0xFF
        self.server.routes = {
            self.resolve_path: {"status": 200, "body": bytes(bad_remote)},
        }
        code, _, stderr = run_cli(
            [
                "--manifest",
                str(self.manifest_path),
                "--output",
                str(out_path),
                "--force",
                "--quiet",
            ]
        )
        self.assertEqual(code, 1)
        self.assertIn("SHA-256 mismatch", stderr)
        self.assertEqual(out_path.read_bytes(), original_corrupt)
        self.assertEqual(self._part_files(out_path.parent), [])

        # Next, remote serves valid payload: --force downloads, verifies, and replaces atomically.
        self._configure_valid_redirect()
        code, stdout, stderr = run_cli(
            [
                "--manifest",
                str(self.manifest_path),
                "--output",
                str(out_path),
                "--force",
                "--quiet",
                "--json",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(json.loads(stdout)["status"], "downloaded")
        self.assertEqual(out_path.read_bytes(), self.payload)
        self.assertEqual(self._part_files(out_path.parent), [])

    def test_corrupt_remote_downloads_fail_cleanly_without_publishing(self) -> None:
        bad_sha_payload = bytearray(self.payload)
        bad_sha_payload[16] ^= 0x80

        cases: list[tuple[str, dict[str, object], str]] = [
            (
                "wrong_content_length",
                {"status": 200, "body": self.payload[:-5], "content_length": len(self.payload) - 5},
                "Content-Length mismatch",
            ),
            (
                "truncated_stream",
                {"status": 200, "body": self.payload[:-100], "omit_content_length": True},
                "size mismatch",
            ),
            (
                "oversized_stream",
                {"status": 200, "body": self.payload + b"extra", "omit_content_length": True},
                "exceeded expected size",
            ),
            (
                "bad_magic_stream",
                {"status": 200, "body": b"<htm" + self.payload[4:]},
                "invalid GGUF magic",
            ),
            (
                "bad_sha256_stream",
                {"status": 200, "body": bytes(bad_sha_payload)},
                "SHA-256 mismatch",
            ),
            (
                "http_404",
                {"status": 404, "body": b""},
                "HTTP error 404",
            ),
        ]

        for name, route_spec, expected_error in cases:
            with self.subTest(case=name):
                self.server.routes = {self.resolve_path: route_spec}
                out_path = self.tmp_dir / f"remote_{name}.gguf"
                code, stdout, stderr = run_cli(
                    [
                        "--manifest",
                        str(self.manifest_path),
                        "--output",
                        str(out_path),
                        "--quiet",
                    ]
                )
                self.assertEqual(code, 1)
                self.assertEqual(stdout, "")
                self.assertIn(expected_error, stderr)
                self.assertFalse(out_path.exists())
                self.assertEqual(self._part_files(out_path.parent), [])

    def test_cli_rejects_conflicting_or_invalid_flags(self) -> None:
        code, _, stderr = run_cli(["--check-only", "--force"])
        self.assertEqual(code, 2)
        self.assertIn("cannot be combined", stderr)

        code, _, stderr = run_cli(["--timeout", "0"])
        self.assertEqual(code, 2)
        self.assertIn("positive finite", stderr)

        code, _, stderr = run_cli(["--output", "   "])
        self.assertEqual(code, 2)
        self.assertIn("must not be empty", stderr)


def _pack_gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def make_gguf_with_template(template: str, body_size: int = 4096) -> bytes:
    """Build a minimal GGUF v3 file containing tokenizer.chat_template metadata."""
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)  # version
    header += struct.pack("<Q", 0)  # tensor_count
    header += struct.pack("<Q", 2)  # kv_count
    # KV 1: general.architecture = "qwen3"
    header += _pack_gguf_string("general.architecture")
    header += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    header += _pack_gguf_string("qwen3")
    # KV 2: tokenizer.chat_template = template
    header += _pack_gguf_string("tokenizer.chat_template")
    header += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    header += _pack_gguf_string(template)
    body = bytes((0x33 + i) % 256 for i in range(body_size))
    return bytes(header) + body


class _RangeCapableServer:
    """Loopback HTTP server supporting Range requests, simulated drops, and 200 fallbacks."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.truncate_first_once: dict[str, int] = {}
        self.ignore_range_paths: set[str] = set()
        self.seen_ranges: list[str | None] = []
        self._lock = threading.Lock()

        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                with server_ref._lock:
                    data = server_ref.files.get(self.path)
                    range_hdr = self.headers.get("Range")
                    server_ref.seen_ranges.append(range_hdr)
                    truncate_at = server_ref.truncate_first_once.pop(self.path, None)
                    ignore_range = self.path in server_ref.ignore_range_paths

                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return

                total = len(data)
                if range_hdr and not ignore_range and range_hdr.startswith("bytes="):
                    spec = range_hdr[len("bytes=") :]
                    start_s, end_s = spec.split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else total - 1
                    if start >= total:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        return
                    end = min(end, total - 1)
                    chunk = data[start : end + 1]
                    if truncate_at is not None:
                        chunk = chunk[:truncate_at]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                chunk = data[:truncate_at] if truncate_at is not None else data
                self.send_response(200)
                if truncate_at is None:
                    self.send_header("Content-Length", str(total))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class TestQwen38BManifestAndMultiArtifact(unittest.TestCase):
    def test_qwen3_8b_manifest_matches_m4a_contract(self) -> None:
        repo_root = download_model.find_repo_root()
        manifest_path = repo_root / "configs" / "models" / "qwen3-8b.json"
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema_version"], 2)
        self.assertEqual(raw["repo_id"], "Qwen/Qwen3-8B-GGUF")
        self.assertEqual(raw["license"], "apache-2.0")
        self.assertEqual(raw["revision"], "7c41481f57cb95916b40956ab2f0b139b296d974")
        self.assertEqual(raw["base_model"]["repo_id"], "Qwen/Qwen3-8B")
        self.assertFalse(raw["base_model"]["revision_pinned_by_gguf_repo"])
        self.assertEqual(
            raw["base_model"]["observed_revision"],
            "b968826d9c46dd6066d109eabc6255188de91218",
        )
        self.assertEqual(raw["optional_absent_quantizations"]["F16"]["status"], "absent")
        self.assertEqual(raw["metadata"]["context_length"], 40960)
        self.assertEqual(raw["metadata"]["eos_token"], "<|im_end|>")
        expected_tpl_sha = "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361"
        self.assertEqual(raw["metadata"]["chat_template_sha256"], expected_tpl_sha)

        artifacts = download_model.load_manifest_artifacts(manifest_path)
        self.assertEqual(len(artifacts), 3)
        by_quant = {a.quantization: a for a in artifacts}
        self.assertEqual(set(by_quant.keys()), {"Q4_K_M", "Q5_K_M", "Q8_0"})
        self.assertEqual(by_quant["Q4_K_M"].size_bytes, 5027783488)
        self.assertEqual(
            by_quant["Q4_K_M"].sha256,
            "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
        )
        self.assertEqual(by_quant["Q5_K_M"].size_bytes, 5851112224)
        self.assertEqual(
            by_quant["Q5_K_M"].sha256,
            "068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738",
        )
        self.assertEqual(by_quant["Q8_0"].size_bytes, 8709518112)
        self.assertEqual(
            by_quant["Q8_0"].sha256,
            "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
        )
        for art in artifacts:
            self.assertEqual(art.checksum_source, "huggingface_hub_lfs_oid")
            self.assertEqual(art.chat_template_sha256, expected_tpl_sha)

        # CLI --list works with no network access.
        code, stdout, stderr = run_cli(["--manifest", str(manifest_path), "--list", "--json"])
        self.assertEqual(code, 0, msg=stderr)
        listed = json.loads(stdout)["artifacts"]
        self.assertEqual([item["quantization"] for item in listed], ["Q4_K_M", "Q5_K_M", "Q8_0"])

    def test_resumable_download_multi_artifact_and_chat_template(self) -> None:
        template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        template_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        payload_q4 = make_gguf_with_template(template, body_size=8192)
        payload_q8 = make_gguf_with_template(template, body_size=6144)

        path_q4 = f"/resolve/{TEST_REVISION}/Model-Q4_K_M.gguf"
        path_q8 = f"/resolve/{TEST_REVISION}/Model-Q8_0.gguf"
        server = _RangeCapableServer({path_q4: payload_q4, path_q8: payload_q8})
        self.addCleanup(server.close)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest_path = tmp_dir / "multi-manifest.json"
            manifest_doc = {
                "schema_version": 2,
                "repo_id": "Example/Model-GGUF",
                "license": "apache-2.0",
                "revision": TEST_REVISION,
                "repository_url": f"https://huggingface.co/Example/Model-GGUF/tree/{TEST_REVISION}",
                "checksum_source": "huggingface_hub_lfs_oid",
                "artifacts": [
                    {
                        "id": "model-q4",
                        "quantization": "Q4_K_M",
                        "filename": "Model-Q4_K_M.gguf",
                        "format": "gguf",
                        "gguf_magic_hex": "47475546",
                        "size_bytes": len(payload_q4),
                        "sha256": hashlib.sha256(payload_q4).hexdigest(),
                        "default_path": "models/Model-Q4_K_M.gguf",
                        "download_url": f"{server.base_url}{path_q4}",
                        "chat_template_sha256": template_sha,
                    },
                    {
                        "id": "model-q8",
                        "quantization": "Q8_0",
                        "filename": "Model-Q8_0.gguf",
                        "format": "gguf",
                        "gguf_magic_hex": "47475546",
                        "size_bytes": len(payload_q8),
                        "sha256": hashlib.sha256(payload_q8).hexdigest(),
                        "default_path": "models/Model-Q8_0.gguf",
                        "download_url": f"{server.base_url}{path_q8}",
                        "chat_template_sha256": template_sha,
                    },
                ],
            }
            manifest_path.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
            out_dir = tmp_dir / "models"

            # 1. Interrupted download with --resume preserves deterministic .part file.
            split_at = 2048
            server.truncate_first_once[path_q4] = split_at
            code, _, stderr = run_cli(
                [
                    "--manifest",
                    str(manifest_path),
                    "--artifact",
                    "Q4_K_M",
                    "--output-dir",
                    str(out_dir),
                    "--resume",
                    "--quiet",
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("Incomplete download", stderr)
            part_file = out_dir / "Model-Q4_K_M.gguf.part"
            self.assertTrue(part_file.is_file())
            self.assertEqual(part_file.stat().st_size, split_at)
            self.assertFalse((out_dir / "Model-Q4_K_M.gguf").exists())

            # 2. Second --resume call sends HTTP Range header, completes, verifies template, publishes.
            code, stdout, stderr = run_cli(
                [
                    "--manifest",
                    str(manifest_path),
                    "--artifact",
                    "Q4_K_M",
                    "--output-dir",
                    str(out_dir),
                    "--resume",
                    "--verify-chat-template",
                    "--quiet",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=stderr)
            res = json.loads(stdout)
            self.assertEqual(res["status"], "downloaded")
            self.assertEqual(res["chat_template_sha256"], template_sha)
            self.assertIn(f"bytes={split_at}-", server.seen_ranges)
            self.assertFalse(part_file.exists())
            self.assertEqual((out_dir / "Model-Q4_K_M.gguf").read_bytes(), payload_q4)

            # 3. --resume when server ignores Range (returns 200) still succeeds cleanly.
            server.ignore_range_paths.add(path_q8)
            q8_part = out_dir / "Model-Q8_0.gguf.part"
            q8_part.write_bytes(payload_q8[:512])
            code, stdout, stderr = run_cli(
                [
                    "--manifest",
                    str(manifest_path),
                    "--all",
                    "--output-dir",
                    str(out_dir),
                    "--resume",
                    "--verify-chat-template",
                    "--quiet",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=stderr)
            items = json.loads(stdout)["artifacts"]
            self.assertEqual([i["status"] for i in items], ["reused", "downloaded"])
            self.assertEqual((out_dir / "Model-Q8_0.gguf").read_bytes(), payload_q8)

            # 4. --verify-chat-template catches a mismatched template hash.
            bad_manifest = tmp_dir / "bad-template.json"
            manifest_doc["artifacts"][0]["chat_template_sha256"] = "0" * 64
            bad_manifest.write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
            code, _, stderr = run_cli(
                [
                    "--manifest",
                    str(bad_manifest),
                    "--artifact",
                    "Q4_K_M",
                    "--output-dir",
                    str(out_dir),
                    "--check-only",
                    "--verify-chat-template",
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("chat_template SHA-256 mismatch", stderr)

            # 5. Disk-space check refuses download when free space is below required + margin.
            fresh_dir = tmp_dir / "no_space"
            code, _, stderr = run_cli(
                [
                    "--manifest",
                    str(manifest_path),
                    "--artifact",
                    "Q8_0",
                    "--output-dir",
                    str(fresh_dir),
                    "--min-free-bytes",
                    str(10**18),
                    "--quiet",
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("Insufficient disk space", stderr)


if __name__ == "__main__":
    unittest.main()
