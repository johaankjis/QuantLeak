#!/usr/bin/env python3
"""Unit tests for Colab scripts, cmake/git_revision.cmake, and quantleak_m4_colab.ipynb."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent

sys.path.insert(0, str(SCRIPT_DIR))
import sync_artifacts


def _find_cmake() -> str | None:
    found = shutil.which("cmake")
    if found:
        return found
    candidate = Path("/home/node/projects/QuantLeak/.quantleak-local/toolchain/bin/cmake")
    if candidate.is_file():
        return str(candidate)
    return None


def _init_temp_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "QuantLeak Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "QuantLeak Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True, env=env)
    (repo_dir / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("sample\n", encoding="utf-8")
    subprocess.run(["git", "add", "CMakeLists.txt", "README.md"], cwd=repo_dir, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo_dir, check=True, env=env)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    return sha


def _parse_kv_output(stdout: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip()
    return result


class TestSourceArchiveAndGitRevision(unittest.TestCase):
    def test_make_and_verify_archive_and_dirty_rejection(self) -> None:
        make_sh = SCRIPT_DIR / "make_source_archive.sh"
        verify_sh = SCRIPT_DIR / "verify_source_archive.sh"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo_dir = tmp_dir / "repo"
            out_dir = tmp_dir / "out"
            commit_sha = _init_temp_git_repo(repo_dir)

            # 1. Clean repo succeeds.
            proc = subprocess.run(
                ["bash", str(make_sh), "--repo", str(repo_dir), "--output-dir", str(out_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            info = _parse_kv_output(proc.stdout)
            archive_path = Path(info["archive"])
            sha_path = Path(info["sha256_file"])
            self.assertEqual(info["commit"], commit_sha)
            self.assertEqual(info["dirty"], "false")
            self.assertTrue(archive_path.is_file())
            self.assertTrue(sha_path.is_file())

            # Verify archive unpacks cleanly with valid SOURCE_REVISION.
            extract_dir = tmp_dir / "unpacked"
            vproc = subprocess.run(
                [
                    "bash",
                    str(verify_sh),
                    "--archive",
                    str(archive_path),
                    "--expected-commit",
                    commit_sha,
                    "--extract-dir",
                    str(extract_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            vinfo = _parse_kv_output(vproc.stdout)
            self.assertEqual(vinfo["verified"], "true")
            self.assertEqual(vinfo["commit"], commit_sha)
            self.assertEqual(vinfo["dirty"], "false")
            source_dir = Path(vinfo["source_dir"])
            self.assertTrue((source_dir / "SOURCE_REVISION").is_file())
            self.assertFalse((source_dir / ".git").exists())

            # Wrong expected commit fails.
            bad_commit = subprocess.run(
                [
                    "bash",
                    str(verify_sh),
                    "--archive",
                    str(archive_path),
                    "--expected-commit",
                    "0" * 40,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_commit.returncode, 0)
            self.assertIn("embedded commit mismatch", bad_commit.stderr)

            # Tampered archive fails SHA-256 verification.
            tampered = tmp_dir / "tampered.tar.gz"
            tampered.write_bytes(archive_path.read_bytes() + b"\x00")
            bad_sha = subprocess.run(
                [
                    "bash",
                    str(verify_sh),
                    "--archive",
                    str(tampered),
                    "--sha256-file",
                    str(sha_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_sha.returncode, 0)
            self.assertIn("SHA-256 mismatch", bad_sha.stderr)

            # 2. Dirty tracked file is refused.
            (repo_dir / "README.md").write_text("modified\n", encoding="utf-8")
            dirty_proc = subprocess.run(
                ["bash", str(make_sh), "--repo", str(repo_dir), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dirty_proc.returncode, 0)
            self.assertIn("dirty working tree", dirty_proc.stderr)

            # Restore tracked file, add untracked file -> also refused.
            subprocess.run(["git", "checkout", "--", "README.md"], cwd=repo_dir, check=True)
            (repo_dir / "untracked.txt").write_text("oops\n", encoding="utf-8")
            untracked_proc = subprocess.run(
                ["bash", str(make_sh), "--repo", str(repo_dir), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(untracked_proc.returncode, 0)
            self.assertIn("dirty working tree", untracked_proc.stderr)

    def test_cmake_git_revision_reads_git_and_source_revision_fallback(self) -> None:
        cmake = _find_cmake()
        if cmake is None:
            self.skipTest("cmake not available on PATH")

        git_rev_cmake = REPO_ROOT / "cmake" / "git_revision.cmake"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo_dir = tmp_dir / "git_repo"
            repo_sha = _init_temp_git_repo(repo_dir)
            out_hdr = tmp_dir / "git_revision.hpp"

            def run_cmake_rev(source_dir: Path) -> str:
                if out_hdr.exists():
                    out_hdr.unlink()
                subprocess.run(
                    [
                        cmake,
                        f"-DSOURCE_DIR={source_dir}",
                        f"-DOUTPUT={out_hdr}",
                        "-P",
                        str(git_rev_cmake),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return out_hdr.read_text(encoding="utf-8")

            # 1. Clean Git checkout.
            hdr = run_cmake_rev(repo_dir)
            self.assertIn(f'#define QUANTLEAK_GIT_REVISION "{repo_sha}"', hdr)
            self.assertIn("#define QUANTLEAK_GIT_DIRTY 0", hdr)

            # 2. Dirty Git checkout.
            (repo_dir / "README.md").write_text("dirty\n", encoding="utf-8")
            hdr = run_cmake_rev(repo_dir)
            self.assertIn(f'#define QUANTLEAK_GIT_REVISION "{repo_sha}"', hdr)
            self.assertIn("#define QUANTLEAK_GIT_DIRTY 1", hdr)

            # 3. Unpacked archive outside Git with SOURCE_REVISION.
            archive_sha = "a" * 40
            unpacked = tmp_dir / "unpacked_archive"
            unpacked.mkdir()
            (unpacked / "SOURCE_REVISION").write_text(
                f"commit={archive_sha}\ndirty=false\n", encoding="utf-8"
            )
            hdr = run_cmake_rev(unpacked)
            self.assertIn(f'#define QUANTLEAK_GIT_REVISION "{archive_sha}"', hdr)
            self.assertIn("#define QUANTLEAK_GIT_DIRTY 0", hdr)

            # 4. Unpacked archive nested INSIDE another Git repo must report its own SOURCE_REVISION.
            nested = repo_dir / "nested_archive"
            nested.mkdir()
            nested_sha = "b" * 40
            (nested / "SOURCE_REVISION").write_text(
                f"commit={nested_sha}\ndirty=false\n", encoding="utf-8"
            )
            hdr = run_cmake_rev(nested)
            self.assertIn(f'#define QUANTLEAK_GIT_REVISION "{nested_sha}"', hdr)
            self.assertIn("#define QUANTLEAK_GIT_DIRTY 0", hdr)

            # 5. SOURCE_REVISION marked dirty=true yields dirty=1.
            (unpacked / "SOURCE_REVISION").write_text(
                f"commit={archive_sha}\ndirty=true\n", encoding="utf-8"
            )
            hdr = run_cmake_rev(unpacked)
            self.assertIn(f'#define QUANTLEAK_GIT_REVISION "{archive_sha}"', hdr)
            self.assertIn("#define QUANTLEAK_GIT_DIRTY 1", hdr)

    def test_build_cuda_dry_run(self) -> None:
        build_sh = SCRIPT_DIR / "build_cuda.sh"
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    "bash",
                    str(build_sh),
                    "--source-dir",
                    str(REPO_ROOT),
                    "--build-dir",
                    str(Path(tmp) / "build"),
                    "--cuda-arch",
                    "native",
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("-G Ninja", proc.stdout)
            self.assertIn("-DQUANTLEAK_ENABLE_CUDA=ON", proc.stdout)
            self.assertIn("-DQUANTLEAK_CUDA_ARCHITECTURES=native", proc.stdout)


class TestSyncArtifactsAndNotebook(unittest.TestCase):
    def test_sync_and_bundle_exclude_weights_and_never_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "results"
            dst = tmp_dir / "drive_results"
            (src / "matrix").mkdir(parents=True)
            (src / "gpu-diagnostics.json").write_text('{"ok": true}\n', encoding="utf-8")
            (src / "matrix" / "r1.json").write_text('{"trials": []}\n', encoding="utf-8")
            (src / "accidental.gguf").write_bytes(b"GGUFweightdata")
            (src / "partial.gguf.part").write_bytes(b"GGUFpart")

            # Pre-existing file in destination must survive sync.
            dst.mkdir(parents=True)
            (dst / "prior-run.json").write_text('{"keep": true}\n', encoding="utf-8")

            first = sync_artifacts.sync_directory(src, dst)
            self.assertEqual(first["copied_count"], 2)
            self.assertEqual(first["skipped_unchanged_count"], 0)
            self.assertTrue((dst / "prior-run.json").is_file())
            self.assertTrue((dst / "matrix" / "r1.json").is_file())
            self.assertFalse((dst / "accidental.gguf").exists())
            self.assertFalse((dst / "partial.gguf.part").exists())

            # Second sync with unchanged files copies 0 and skips 2.
            second = sync_artifacts.sync_directory(src, dst)
            self.assertEqual(second["copied_count"], 0)
            self.assertEqual(second["skipped_unchanged_count"], 2)

            # Export bundle contains manifest + eligible files, no .gguf, valid .sha256.
            bundle_path = tmp_dir / "export.tar.gz"
            bsum = sync_artifacts.create_export_bundle(src, bundle_path)
            self.assertEqual(bsum["file_count"], 2)
            self.assertTrue(bundle_path.is_file())
            sha_file = Path(bsum["sha256_file"])
            self.assertTrue(sha_file.is_file())
            actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
            self.assertEqual(bsum["bundle_sha256"], actual_sha)
            self.assertTrue(sha_file.read_text(encoding="utf-8").startswith(actual_sha))

            with tarfile.open(bundle_path, "r:gz") as tf:
                names = tf.getnames()
                self.assertIn("quantleak-results/BUNDLE_MANIFEST.json", names)
                self.assertIn("quantleak-results/gpu-diagnostics.json", names)
                self.assertIn("quantleak-results/matrix/r1.json", names)
                self.assertFalse(any(n.endswith((".gguf", ".gguf.part")) for n in names))
                manifest = json.loads(
                    tf.extractfile("quantleak-results/BUNDLE_MANIFEST.json").read().decode("utf-8")
                )
                self.assertEqual(manifest["file_count"], 2)

    def test_colab_notebook_structure_syntax_and_constraints(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "quantleak_m4_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 8)

        all_source = []
        for idx, cell in enumerate(nb["cells"]):
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            src = "".join(cell["source"])
            all_source.append(src)
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                # Ensure every code cell is valid Python syntax.
                ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")

        joined = "\n".join(all_source)
        for required_ref in (
            "make_source_archive.sh",
            "verify_source_archive.sh",
            "diagnose_gpu.py",
            "build_cuda.sh",
            "download_model.py",
            "validate_result.py",
            "run_matrix.py",
            "m4-qwen3-8b.json",
            "sync_artifacts.py",
            "--backend",
            "--dry-run",
        ):
            self.assertIn(required_ref, joined)

        # Must not contain tokens or Python LLM inference libraries.
        self.assertIsNone(re.search(r"\b(ghp_|github_pat_|hf_[A-Za-z0-9]{10,})\b", joined))
        for forbidden in ("import torch", "import transformers", "import vllm", "import llama_cpp"):
            self.assertNotIn(forbidden, joined)


if __name__ == "__main__":
    unittest.main()
