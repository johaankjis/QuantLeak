# Model Artifacts

QuantLeak pins official GGUF model artifacts in JSON manifests under `configs/`.
Model weights and partial staging files are never committed to Git.

## Pinned Artifacts

### 1. Local Development and Smoke-Test Model (`configs/model-manifest.json`, v1)

| Field | Value |
| --- | --- |
| Repository | `Qwen/Qwen3-0.6B-GGUF` |
| License | `Apache-2.0` |
| Revision | `23749fefcc72300e3a2ad315e1317431b06b590a` |
| File | `Qwen3-0.6B-Q8_0.gguf` (`Q8_0`) |
| Exact size | `639,446,688` bytes |
| GGUF magic | `GGUF` (`0x47475546`) |
| Publisher SHA-256 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Default path | `models/Qwen3-0.6B-Q8_0.gguf` |
| Publisher repository | <https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a> |

### 2. Milestone 4 Study Models (`configs/models/qwen3-8b.json`, v2)

- **Repository**: `Qwen/Qwen3-8B-GGUF` (license `apache-2.0`)
- **Pinned GGUF revision**: `7c41481f57cb95916b40956ab2f0b139b296d974`
- **Base model provenance gap**: `base_model` is `Qwen/Qwen3-8B`, which is **not** pinned to a commit SHA by the `Qwen/Qwen3-8B-GGUF` repository. At the time `configs/models/qwen3-8b.json` was recorded, `Qwen/Qwen3-8B` `HEAD` was `b968826d9c46dd6066d109eabc6255188de91218` (`revision_pinned_by_gguf_repo: false`).
- **Checksum source**: `huggingface_hub_lfs_oid` (LFS SHA-256 digests published by the Hub for revision `7c41481f57cb95916b40956ab2f0b139b296d974`).
- **Metadata**: `architecture: qwen3`, `context_length: 40960`, `eos_token: <|im_end|>`, `chat_template_sha256: 57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361` (from Hub GGUF metadata; identical to `Qwen3-0.6B-GGUF`). Per-file GGUF header verification is recorded as `pending` until download time (use `--verify-chat-template` or `scripts/models/gguf_inspect.py`).
- **Absent optional quantization (`F16`)**: The official `Qwen/Qwen3-8B-GGUF` repository publishes no F16 or BF16 GGUF artifact; F16 is omitted from the comparison and documented under `optional_absent_quantizations.F16`.

| Quantization | Filename | Size (bytes) | LFS SHA-256 (`huggingface_hub_lfs_oid`) |
| --- | --- | --- | --- |
| `Q4_K_M` | `Qwen3-8B-Q4_K_M.gguf` | `5,027,783,488` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `Q5_K_M` | `Qwen3-8B-Q5_K_M.gguf` | `5,851,112,224` | `068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738` |
| `Q8_0` | `Qwen3-8B-Q8_0.gguf` | `8,709,518,112` | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |

## Storage and Git Ignore Policy

By default, `scripts/models/download_model.py` stores weights under `models/` relative to the repository root (or `--output-dir DIR` / `--output PATH`).

The repository `.gitignore` ignores `/models/`, `*.gguf`, and `*.gguf.part`. Model weights and staging files must never be committed to Git.

## Usage (`scripts/models/download_model.py`)

The downloader uses only the Python 3 standard library and supports both single-artifact (v1) and multi-artifact (v2) manifests.

### List artifacts in a manifest (no network)

```bash
python3 scripts/models/download_model.py --manifest configs/models/qwen3-8b.json --list
```

### Download (or reuse verified) default small model

```bash
python3 scripts/models/download_model.py
```

If `models/Qwen3-0.6B-Q8_0.gguf` already exists and passes verification, it is reused without contacting the network (`status: reused`).

### Download selected Qwen3-8B artifacts with resume and chat-template verification

```bash
python3 scripts/models/download_model.py \
  --manifest configs/models/qwen3-8b.json \
  --artifact Q4_K_M --artifact Q5_K_M \
  --output-dir /path/to/models \
  --resume \
  --verify-chat-template
```

Use `--all` to select every artifact in a multi-artifact manifest.

### Verify existing files without downloading (`--check-only`)

```bash
python3 scripts/models/download_model.py --check-only
python3 scripts/models/download_model.py \
  --manifest configs/models/qwen3-8b.json \
  --artifact Q4_K_M \
  --output-dir /path/to/models \
  --check-only \
  --verify-chat-template
```

`--check-only` performs no network requests and writes no files or directories. Pass `--json` for machine-readable output on stdout.

### Replace a corrupt existing file (`--force`)

If a file already exists at the destination and fails verification, default mode exits with status `1` and leaves the file untouched. To re-download and atomically replace it:

```bash
python3 scripts/models/download_model.py --force --output /path/to/models/Qwen3-0.6B-Q8_0.gguf
```

## Bounded GGUF Header Inspector (`scripts/models/gguf_inspect.py`)

`scripts/models/gguf_inspect.py` reads at most a bounded prefix (hard cap `32 MiB`) of a local GGUF file or remote HTTP URL (via progressive `Range` requests) to extract metadata (`general.architecture`, `*.context_length`, `tokenizer.chat_template`) and compute the UTF-8 SHA-256 of `tokenizer.chat_template` without downloading the full weight file:

```bash
# Inspect a local GGUF file
python3 scripts/models/gguf_inspect.py --file models/Qwen3-0.6B-Q8_0.gguf --json

# Inspect a remote GGUF header (<= 32 MiB HTTP range read) and verify template SHA-256
python3 scripts/models/gguf_inspect.py \
  --url https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf \
  --expected-chat-template-sha256 57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361 \
  --json
```

## Verification, Resume, Disk-Space Checks, and Atomic Publication

Before downloading, `download_model.py` checks free disk space (`shutil.disk_usage`) against the remaining bytes plus a safety margin (`--min-free-bytes`, default `min(10% of remaining, 512 MiB)`).

Every verification pass checks:

1. The target path exists and is a regular file.
2. Its byte length equals the manifest's `size_bytes`.
3. Its first 4 bytes equal the ASCII `GGUF` magic (`0x47475546`).
4. Its streaming SHA-256 digest matches the manifest's `sha256`.
5. When `--verify-chat-template` is passed, its GGUF header `tokenizer.chat_template` SHA-256 matches the manifest's `chat_template_sha256`.

Downloads stream into a sibling `.gguf.part` file, `fsync` to disk, verify the persisted file on disk, and only then publish atomically via `os.replace`. With `--resume`, interrupted downloads retain the deterministic `<filename>.part` file and resume with HTTP `Range` requests (falling back cleanly to byte `0` if the server returns `200 OK`, and deleting corrupt `.part` files automatically).

Exit codes:
- `0`: Artifact(s) verified (`verified`, `reused`, or `downloaded`) or listed (`--list`).
- `1`: Manifest, disk-space, network, I/O, or integrity verification failure.
- `2`: Invalid CLI invocation.

## Running Model Tooling Tests

The unit test suite uses local synthetic GGUF files and a loopback HTTP server and requires no external network access:

```bash
python3 -B -m unittest discover -s scripts/models -p 'test_*.py' -v
```
