# Google Colab Native CUDA Workflow

QuantLeak runs Milestone 4 GPU experiments on Google Colab using the **native C++20 `quantleak` binary** compiled against the pinned `llama.cpp` revision (`7b923e60af99239b876f33c192b736623ab573cf`).

Design constraints:
- **No GitHub push and no tokens**: source moves to Colab as a local SHA-256-verified `.tar.gz` archive created from a clean Git commit.
- **No Python LLM inference libraries**: Python is used only for orchestration, downloads, validation, diagnostics, and artifact syncing.
- **No MCP dependency**: the notebook (`notebooks/quantleak_m4_colab.ipynb`) runs standalone in standard Colab.
- **No model weights in Git, Drive backups, or export bundles**: `.gguf` and `.gguf.part` files stay on Colab's local scratch disk.

## 1. Create a Verifiable Source Archive Locally

Commit all changes first. `scripts/colab/make_source_archive.sh` refuses dirty working trees (modified, staged, or unignored untracked files) and refuses archives containing `.gguf` files:

```bash
./scripts/colab/make_source_archive.sh --output-dir /tmp/quantleak-archive
```

Outputs:
- `/tmp/quantleak-archive/quantleak-src-<short-sha>.tar.gz`
- `/tmp/quantleak-archive/quantleak-src-<short-sha>.tar.gz.sha256`

Inside the archive root, `make_source_archive.sh` embeds `SOURCE_REVISION`:

```text
commit=<40-hex-sha>
dirty=false
```

When compiled on Colab (where there is no `.git` directory), `cmake/git_revision.cmake` reads `SOURCE_REVISION` so every benchmark and reliability checkpoint records the exact clean source commit and `dirty: false` (required for `--resume` in `docs/milestones/m4a-contract.md` §5).

## 2. Verify and Unpack on Colab

Upload both the `.tar.gz` and `.tar.gz.sha256` files to Colab (or Google Drive) and verify them:

```bash
./scripts/colab/verify_source_archive.sh \
  --archive /content/quantleak_work/archives/quantleak-src-<short-sha>.tar.gz \
  --extract-dir /content/quantleak_work/src
```

`verify_source_archive.sh` checks the archive SHA-256, rejects path traversal (`..` / absolute paths) and `.gguf` files, and validates `SOURCE_REVISION` (`commit=<40-hex>` and `dirty=false`, plus optional `--expected-commit`).

## 3. Inspect Environment, GPU, Driver, and CUDA Toolkit

```bash
python3 scripts/gpu/diagnose_gpu.py --output /content/quantleak_work/results/gpu-diagnostics.json
```

Confirm before building:
- A single NVIDIA GPU is detected with enough VRAM for the planned quantization (`Q4_K_M` ~4.7 GiB, `Q5_K_M` ~5.5 GiB, `Q8_0` ~8.1 GiB, plus KV cache and runtime overhead).
- `nvcc` is available (`cuda_toolkit_available: true`).
- Free local disk space covers downloaded GGUF files plus build artifacts and logs.

## 4. Build `quantleak` Natively with CUDA

```bash
./scripts/colab/build_cuda.sh \
  --source-dir /content/quantleak_work/src/quantleak-<short-sha> \
  --build-dir /content/quantleak_work/build-cuda \
  --cuda-arch native
```

This runs:

```bash
cmake -G Ninja -S <source> -B <build> \
  -DCMAKE_BUILD_TYPE=Release \
  -DQUANTLEAK_ENABLE_CUDA=ON \
  -DQUANTLEAK_CUDA_ARCHITECTURES=native \
  -DQUANTLEAK_BUILD_TESTS=OFF
cmake --build <build> --target quantleak --parallel "$(nproc)"
```

`cmake/llama.cmake` fetches pinned `llama.cpp` revision `7b923e60af99239b876f33c192b736623ab573cf` and verifies `URL_HASH SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0`. Pass `--dry-run` to preview commands without executing.

## 5. Download Models, Run Smoke Test, Preliminary Benchmark, and Matrix

Follow `notebooks/quantleak_m4_colab.ipynb` in order:

1. **Download & verify models** with `--resume --verify-chat-template`:
   - `configs/model-manifest.json` (`Qwen3-0.6B-Q8_0.gguf`) for the CUDA smoke test.
   - `configs/models/qwen3-8b.json` (`Q4_K_M`, `Q5_K_M`, `Q8_0`) for Milestone 4.
2. **Small-model CUDA smoke test**: `quantleak benchmark --backend cuda --gpu-layers all` on `Qwen3-0.6B-Q8_0.gguf`, validated by `scripts/results/validate_result.py`.
3. **Preliminary Qwen3-8B benchmark**: `quantleak benchmark --backend cuda --gpu-layers all --context-length 4096 --max-tokens 64` on `Qwen3-8B-Q4_K_M.gguf` to verify full offload and measure VRAM/latency.
4. **Reliability matrix dry-run & execution**:
   ```bash
   python3 scripts/experiments/run_matrix.py \
     --config configs/experiments/m4-qwen3-8b.json \
     --models-dir /content/quantleak_work/models \
     --output-dir /content/quantleak_work/results/matrix \
     --dry-run
   ```
   Remove `--dry-run` after verifying the plan.

## 6. Incremental Persistence and Export Bundle

Colab runtimes are ephemeral. Sync results and logs incrementally to Google Drive (non-destructive, atomic file writes, always excluding `*.gguf` and `*.gguf.part`):

```bash
python3 scripts/colab/sync_artifacts.py sync \
  --source /content/quantleak_work/results \
  --dest /content/drive/MyDrive/QuantLeak-M4/results \
  --json
```

When finished (or before ending a session), build a verifiable export bundle:

```bash
python3 scripts/colab/sync_artifacts.py bundle \
  --source /content/quantleak_work/results \
  --output /content/quantleak_work/quantleak-m4-export.tar.gz \
  --json
```

This writes `quantleak-m4-export.tar.gz` (containing `BUNDLE_MANIFEST.json` with per-file SHA-256s and zero model weights) and `quantleak-m4-export.tar.gz.sha256`.

## Resuming After a Colab Disconnect

Per `docs/experiments/m4-protocol.md` §8:
- Never pool results collected on different GPU models (for example, T4 vs. L4 vs. A100).
- On a fresh runtime, re-run `diagnose_gpu.py` and confirm the GPU model and driver match the original run before copying checkpoints back from Drive and re-running `run_matrix.py`.

## Validation Status (Milestone 4A)

In Milestone 4A, Colab scripts (`make_source_archive.sh`, `verify_source_archive.sh`, `build_cuda.sh --dry-run`, `sync_artifacts.py`), `cmake/git_revision.cmake`, and notebook structure/syntax (`notebooks/quantleak_m4_colab.ipynb`) are verified locally via automated tests (`scripts/colab/test_colab_scripts.py`). Live execution on a Colab GPU runtime is not performed in Milestone 4A.
