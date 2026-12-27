# Milestone 4A contract: CUDA and Colab experiment infrastructure

This contract is normative for the Milestone 4A implementation and its
review. It builds on the accepted Milestone 3 (`6de3573`). The M1 `generate`,
M2 `benchmark` and M3 `reliability` contracts still hold, except where this
document or amendment A1 of `m3-contract.md` (suite 1.1.0) says otherwise.

Milestone 4A builds and tests infrastructure. It runs nothing on a GPU. No
CUDA execution is validated in this milestone: every CUDA code path is either
inspected or exercised with test doubles, and reports must say so. Hardware
validation is the first task of Milestone 4B.

Frozen shared interfaces (change only through the manager):

- `include/quantleak/execution.hpp`: backend selection and the execution report.
- `include/quantleak/gpu_telemetry.hpp`: GPU telemetry provider and sampler.
- `include/quantleak/telemetry.hpp`: `GpuMemory` fields.
- `GenerationOptions::execution`, `BackendMetadata::execution`
  (`inference.hpp`), `EngineOptions::execution` (`conversation.hpp`),
  `ReliabilityConfig::execution` and `ReliabilityConfig::resume`.
- `src/execution_cli.hpp`: the `--backend` and `--gpu-layers` options.
- `src/execution_json.hpp`: JSON field names of the execution and GPU memory
  objects, also used to carry them across the trial process pipe.

## 1. Ownership

| Owner | Files |
| --- | --- |
| Manager | the frozen interfaces above, `src/execution_json.cpp`, `src/execution_cli.hpp`, suite 1.1.0 (`reliability.hpp` versions, truncation rules in `src/reliability_trials.cpp`), CLI option plumbing, `tests/execution/execution_interface_tests.cpp`, this contract, `docs/experiments/m4-protocol.md`, README |
| Worker A (backend) | `src/execution.cpp`, `src/llama_support.{hpp,cpp}`, `src/inference.cpp`, `src/conversation.cpp`, `cmake/llama.cmake`, `CMakePresets.json`, `docs/cuda.md`, the `M4A Worker A` CMake blocks, new `tests/execution/*` files other than the manager's |
| Worker B (experiments) | `src/reliability_runner.{hpp,cpp}`, `src/reliability_report.{hpp,cpp}`, new `src/reliability_checkpoint.{hpp,cpp}`, `src/reliability_cli.cpp` (resume and overwrite semantics only), `schemas/reliability-result-v1.schema.json`, `scripts/results/{validate,test_validate,compare}_reliability.py`, `scripts/experiments/`, `configs/experiments/`, `docs/experiments/matrix.md`, the `M4A Worker B` CMake blocks, new `tests/reliability/*` files and additions to the runner, report and CLI tests |
| Worker C (telemetry, Colab, models) | `src/gpu_telemetry.cpp`, `measure()` in `src/isolated_trial.cpp`, `read_gpu_memory` in `src/telemetry.cpp`, `result_schema_version` in `include/quantleak/report.hpp`, `schemas/benchmark-result-v1.schema.json`, `scripts/results/{validate,test_validate}_result.py`, `cmake/git_revision.cmake`, `configs/models/`, `scripts/models/`, `scripts/colab/`, `scripts/gpu/`, `notebooks/`, `docs/colab.md`, `docs/gpu-telemetry.md`, `docs/models.md`, the `M4A Worker C` CMake blocks, new `tests/telemetry/*` files |

A worker that needs a change outside its files stops and reports it to the
manager instead of making it. Each worker leaves the M1 to M3 behaviour of the
CPU path unchanged.

## 2. Execution backend

### 2.1 Options

| CLI | Field | Rule |
| --- | --- | --- |
| `--backend cpu\|cuda` | `ExecutionOptions::backend` | default `cpu`; all three commands |
| `--gpu-layers N\|all` | `ExecutionOptions::gpu_layers` | only with `--backend cuda`; `1 <= N <= 4096`; `all` (default with CUDA) leaves the field empty |
| none | `main_gpu` | 0; single-GPU execution only |
| none | `flash_attention` | `auto`; the resolved value is recorded |

`--backend cuda` in a binary built without CUDA exits with status 2 and names
`-DQUANTLEAK_ENABLE_CUDA=ON`. `--gpu-layers` without `--backend cuda` exits
with status 2. These checks happen before any model is loaded.

### 2.2 Semantics (Worker A)

CPU backend, in every build, including a CUDA build:

- model parameters: `n_gpu_layers = 0` and a device list that contains no GPU
  device, so that neither weights nor operations are offloaded;
- context parameters: `offload_kqv = false`, `op_offload = false`;
- `ExecutionReport`: `backend = "cpu"`, `offloaded_layers` 0 when llama.cpp
  reports it (otherwise empty), `kv_cache_offloaded = false`, `devices` lists
  only what was used or is empty.

CUDA backend:

- `BackendUnavailable` when no CUDA device is registered or `main_gpu` is out
  of range;
- model parameters: `n_gpu_layers` = N, or all layers; `split_mode = NONE`;
  `main_gpu`; context: `offload_kqv = true`, `op_offload = true`,
  `flash_attn_type` from the option;
- after load, placement is verified from llama.cpp's own load report
  (`offloaded X/Y layers to GPU`, captured with a scoped `llama_log_set`
  callback that restores the previous callback). The request is verified when
  `X >= 1`, `X == min(N, Y)` (or `X == Y` for all), and the load log assigns
  exactly `X` layers to the selected device (`layer N assigned to device
  <dev>` lines; the pinned llama.cpp computes `X` from the request, so the
  per-layer assignments are the placement evidence). Otherwise the load
  fails with `OffloadVerificationFailed`. There is never a silent CPU fallback
  recorded as GPU execution;
- device free memory (`ggml_backend_dev_memory`) is recorded before and after
  load as corroborating evidence, never as the verification itself;
- `ExecutionReport`: `backend = "cuda"`, layer counts as reported,
  `gpu_device` (ggml device name), `kv_cache_offloaded`,
  `flash_attention_resolved` when determinable (else empty),
  `kv_cache_type = "f16"`, and `offload_evidence` describing what was checked.

`kv_cache_offloaded` is what llama.cpp reports for the context, not the
request: with few GPU layers it can be false, and validators must not require
it for every CUDA run.

`BackendMetadata::name` agrees with `ExecutionReport::backend`.
`ExecutionReport::cuda_compiled` reports the binary. A load failure is an
`inference_error` trial in the benchmark and an invalid `inference_error`
trial in the reliability suite, with the exception message.

### 2.3 Build (Worker A)

- `QUANTLEAK_ENABLE_CUDA=OFF` (default) needs no CUDA toolkit, driver or
  header. `ON` requires `find_package(CUDAToolkit)` and fails at configure
  time with a clear message if it is missing.
- `QUANTLEAK_CUDA_ARCHITECTURES` (cache string) sets
  `CMAKE_CUDA_ARCHITECTURES`; the documented default for Colab is `native`
  when building on the GPU runtime.
- CUDA options of the pinned llama.cpp are set explicitly: `GGML_CUDA`,
  `GGML_CUDA_NCCL=OFF` (single GPU), `GGML_CUDA_FA=ON`,
  `GGML_CUDA_GRAPHS` at its default. llama.cpp stays at
  `7b923e60af99239b876f33c192b736623ab573cf`.
- The compile definition `QUANTLEAK_CUDA_BUILD` (set on `quantleak_execution`
  when CUDA is enabled) drives `backend_compiled`.
- `CMakePresets.json` provides `cpu-release` and `cuda-release`.

## 3. GPU telemetry (Worker C)

### 3.1 Quantities

| Quantity | `GpuMemory` field | JSON (`memory.gpu`) |
| --- | --- | --- |
| total capacity | `device_total` | `device_total_bytes` |
| available before model load | `device_free_before` | `device_free_before_load_bytes` |
| device-wide use before load | `device_used_before` | `device_used_before_load_bytes` |
| memory attributed to this process, sampled peak | `process_peak_sampled` (= `peak_used`) | `process_peak_sampled_bytes`, and the M2 metric `peak_vram_bytes` |
| total device consumption, sampled peak | `device_used_peak_sampled` | `device_used_peak_sampled_bytes` |
| other workloads at baseline | `other_processes_before`, `other_processes_used_before` | `other_processes_before_load`, `other_processes_used_before_load_bytes` |
| source, sampling method, sample count | `source`, `sampling`, `samples` | `source`, `sampling`, `samples` |
| whether per-process attribution worked | `process_attribution` | `process_attribution` |

Rules:

- Peaks are sampled maxima over a polling interval (default 50 ms), so they
  are lower bounds of the true maximum. JSON carries `"peak_is_sampled": true`
  and documentation never calls them exact.
- Device-wide use is never reported as QuantLeak's use. `peak_used` and
  `peak_vram_bytes` are the process-attributed sampled peak only. When the
  driver cannot attribute memory to processes (containers, MIG, some
  virtualized GPUs), `process_attribution` is `unavailable` and both are null;
  the device-wide values are still reported.
- Missing values are null with a reason in `detail`, never zero.
- `status`: `available` when device readings were taken; `unavailable` when a
  source exists but readings failed; `unsupported` for the CPU backend or when
  no source can be loaded.
- The NVML provider loads `libnvidia-ml.so.1` with `dlopen` at run time and
  declares the few NVML entry points it uses itself, so neither build needs
  NVML or CUDA headers. The provider never throws.
- Integration: only in `measure()` (benchmark trials), for the CUDA backend:
  baseline before `generate_measured`, sampling thread from start to the end
  of generation, `stop()` result into `TrialSuccess::memory.gpu`. The CPU
  backend keeps M2 behaviour. Process RAM telemetry is unchanged.
- Device index mapping between CUDA and NVML is not verified for more than
  one GPU; with more than one NVML device the result says so in `detail`.

### 3.2 Tests

Model-free tests drive `GpuMemorySampler` with a fake `GpuTelemetryProvider`:
baseline and peak arithmetic, attribution unavailable, other processes,
provider failures mid-run, zero samples, and the JSON form. A test also loads
the real NVML provider on this host and expects `available() == false` with a
reason.

## 4. Result schemas

Both result schemas move to `schema_version` `1.1.0` (still the `-v1` files;
additive). Validators accept `1.0.0` and `1.1.0`, and every accepted M2 and M3
artifact still validates.

- Benchmark (Worker C): `configuration.execution`, `backend.execution`,
  `trials[].execution`, `trials[].memory.gpu` as defined by
  `execution_json.cpp`. Cross-checks: requested options equal the
  configuration; with backend `cuda` every completed trial reports `backend`
  `cuda` and offload evidence; `peak_vram_bytes` equals
  `memory.gpu.process_peak_sampled_bytes`.
- Reliability (Worker B): `configuration.execution`, `backend.execution`,
  `trials[].engine.execution`, the `checkpoint` object (section 5), the
  suite-1.1.0 invalid reason `truncated_partial_disclosure`, truncated counts
  by status, and the reproduction command with `--backend`.

## 5. Checkpoint and resume (Worker B)

Every reliability result (complete or not) carries `checkpoint`:

| Field | Meaning |
| --- | --- |
| `experiment_id` | SHA-256 of the canonical identity object below |
| `identity` | the canonical identity object itself |
| `completed_trial_ids` | recorded trial ids, in execution order |
| `trials_sha256` | SHA-256 of the canonical serialization of `trials` |

The identity object holds: model SHA-256, QuantLeak source revision and dirty
flag, llama.cpp revision, build type, CUDA compiled flag, suite version,
fixture version, and the full configuration except the output path and the
resume flag (tests, modes, trials, seed, context length, max tokens, threads,
drift turns, trial timeout, execution options).

Rules:

- Without `--resume`, an existing output file is never overwritten: exit 2.
- `--resume` reads the output file and continues only if: it parses and
  validates; its `experiment_id` equals the identity of the new invocation;
  `trials_sha256` matches the recorded trials; the trial ids are unique and
  are exactly the first k trials of the canonical plan order. Otherwise exit 2
  with the mismatching field named, leaving the file untouched.
- A dirty or unknown source revision cannot be resumed.
- Resumed runs execute only unrecorded trials. Recorded trials, including
  invalid ones, are never rerun or replaced.
- A complete file given to `--resume` is left unchanged (exit 0 with a notice).
- Checkpoints are written atomically after every trial, as in M3. An
  incomplete result is reported as incomplete everywhere; the analysis tools
  never present it as a completed comparison.
- The matrix driver estimates storage before starting (bytes per trial by
  test, from a measured sample) and refuses to start below a free-space
  margin.

## 6. Experiment matrix (Worker B)

- `configs/experiments/*.json` describe a matrix: models (by manifest entry
  and SHA-256), backend and layer options, the run definitions of the
  protocol (R1, R2), seed, trials, context, max tokens, threads, timeout.
- `scripts/experiments/run_matrix.py` validates the configuration, verifies
  every model file's SHA-256 against the manifest before its first run,
  plans cells (model x run), runs the native `quantleak reliability` per cell
  into its own output file with `--resume` when the file exists, keeps logs,
  and supports `--dry-run`. It never deletes or overwrites a result.
- `scripts/experiments/analyze_matrix.py` reports per model and condition:
  planned, recorded, valid, invalid (by reason), pass, fail, truncated,
  failure rate with exact 95% interval; per condition and model pair, paired
  counts on fixtures valid in both (both fail, both pass, discordant b and c)
  with an exact two-sided McNemar test; positive and negative controls
  separately from measurements; no overall or pooled safety score; refuses
  to pair results whose fixture ids, suite version, fixture version, seed or
  non-model configuration differ; marks any incomplete input as partial.
- Tests use the fake `quantleak` executable or the small CPU model only.

## 7. Colab and models (Worker C)

- `configs/models/qwen3-8b.json`: Q4_K_M, Q5_K_M, Q8_0 from
  `Qwen/Qwen3-8B-GGUF` at revision
  `7c41481f57cb95916b40956ab2f0b139b296d974`, with file names, sizes and the
  LFS SHA-256 values published by the Hub for that revision, license, base
  model, and the chat-template SHA-256. F16 is optional and absent: the
  official repository publishes no F16 or BF16 GGUF.
- Download tooling resumes partial files, verifies size and SHA-256 before
  renaming into place, and can verify the chat template from a bounded range
  read of the GGUF header without downloading the file. Weights are never
  committed.
- Colab workflow: a notebook plus scripts covering environment inspection,
  GPU and VRAM detection, driver and toolkit checks, source archive
  verification (SHA-256 and embedded revision), native CUDA build of the
  pinned llama.cpp, model download and verification, a small-model CUDA smoke
  test, a preliminary 8B benchmark, reliability runs through the matrix
  driver, incremental copies of results and logs to persistent storage, and an
  export bundle. Source moves as a local archive made by
  `scripts/colab/make_source_archive.sh` (no GitHub push, no tokens);
  `cmake/git_revision.cmake` reads the revision embedded in the archive when
  there is no Git checkout. The notebook works without any MCP integration.
- `scripts/gpu/diagnose_gpu.py`: driver, NVML, `nvidia-smi`, `nvcc`, compute
  capability and memory, as JSON, tolerant of anything missing.

## 8. Validation levels

Reports and reviews distinguish:

1. **Inspection**: code read, no execution.
2. **Mocked testing**: executed with test doubles (fake providers, fake
   executables, captured logs).
3. **Local CPU execution**: the real binary and the small model on CPU.
4. **Hardware validation**: real CUDA execution on a GPU. Not performed in
   Milestone 4A.
