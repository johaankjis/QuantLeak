# Milestone 4B.1a Contract — GPU Portability and Reproducibility Hardening

Normative for Workers A and B and the reviewer. Starting point: accepted M4A/M4B.1
source `fc6e16c7ab7206777325b1162a89814cd0f6e5e1`. Integration branch:
`milestone-4b1/hardening`. Offline milestone: no Colab runtime is allocated.

Accepted evidence and artifacts (M2, M3, M4A, M4B.1) are never rewritten. Readers
must keep accepting them.

## 1. Ownership

| Owner | Files |
| --- | --- |
| Manager | this contract, `include/quantleak/gpu_telemetry.hpp` frozen additions (section 4), CMake marker blocks, integration, README |
| Worker A (portability) | `src/gpu_telemetry.cpp`; `tests/telemetry/*`; in `src/report.cpp` only `write_file_atomically` and its helpers (`make_temp_filename`); `tests/report/*`; any new file for an atomic-write seam; `scripts/gpu/*`; `docs/gpu-telemetry.md`; new `docs/testing-gpu.md`; the `M4B.1a Worker A` CMake blocks. Append-only additions to `gpu_telemetry.hpp` for a library-loader seam are allowed. |
| Worker B (compatibility) | new `include/quantleak/environment.hpp`, `src/environment*.{hpp,cpp}`; `src/reliability_checkpoint.*`; `src/reliability_runner.*`, `src/reliability_report.*`, `src/reliability_cli.cpp`; in `src/report.cpp` only `to_json(const BenchmarkReport&)` and the benchmark serialization it calls; `include/quantleak/report.hpp` (schema version, `BenchmarkReport` fields); `src/benchmark*.cpp`/CLI wiring needed to capture the environment; both schemas; `scripts/results/*`; `scripts/experiments/*`; `configs/experiments/*`; new shared fixtures under `tests/fixtures/environment/`; new or extended `tests/reliability/*`, `tests/benchmark/*` and `tests/environment/*`; `docs/experiments/*`; the `M4B.1a Worker B` CMake blocks. |
| Worker C | read-only investigation; no repository edits |

Neither editing worker edits the other's files. A worker that needs a change
outside its files stops and reports it.

## 2. Environment-dependent test fixes (Worker A)

Verified root causes at `fc6e16c`:

1. `gpu_telemetry` — the "real NVML provider" block asserts `available()==false`,
   i.e. it assumes a host without NVML. On a GPU host the provider is correctly
   available and seven checks fail.
2. `gpu_diagnose_tooling` — `probe_nvml(..., cdll_loader: Any = ctypes.CDLL)`
   binds `ctypes.CDLL` as a default argument at definition time, so the test's
   `mock.patch.object(diagnose_gpu.ctypes, "CDLL", ...)` never reaches it and the
   real `libnvidia-ml.so.1` loads. Check every probe for the same pattern.
3. `report` — permission denial on a `0500` directory does not apply to root
   (Colab runs as uid 0), so `write into read-only directory fails` fails.

Requirements:

- No test may be skipped or weakened merely because a GPU is present, absent, or the
  process runs as root. Unavailable-path behaviour must be tested deterministically
  on every host (dependency injection of the library loader / file-system
  operations, controlled fixtures). Available-path behaviour of the real provider is
  asserted with capability-aware checks that verify genuine invariants (for example,
  when available: driver version and device 0 present, nonzero total memory, a
  sampler reports `available`), never "whatever happens is fine".
- Permission denial must remain tested under root: through an injected
  file-system seam, or by an isolated unprivileged child (for example fork +
  `setgid`/`setuid` to `nobody` when euid is 0), or both. The product behaviour
  (failed write leaves the existing file untouched and no temp files) stays asserted.
- Regression coverage for GPU-present, GPU-absent and root conditions, runnable on
  this CPU-only, non-root development host.
- `docs/testing-gpu.md`: list every test, state which run model-free, which need
  a model, and which assertions only a real CUDA GPU exercises.
- Implement the frozen NVML additions of section 4 in `src/gpu_telemetry.cpp`.

## 3. Environment fingerprint (Worker B)

Every benchmark and reliability result written by this milestone carries a
top-level `environment` object; both result schemas move to `1.2.0`. Readers and
validators keep accepting `1.0.0` and `1.1.0`.

```json
"environment": {
  "fingerprint_version": 1,
  "executable": {"status": "available|unavailable", "detail": "...", "sha256": "<hex>|null", "size_bytes": 0},
  "build": {
    "source_revision": "<40-hex>|null", "source_dirty": false, "llama_cpp_revision": "...",
    "build_type": "Release", "compiler": "...", "cuda_compiled": true,
    "cuda_toolkit_version": "13.0.88|not_applicable",
    "cuda_architectures_requested": "native|not_applicable",
    "ggml_system_info": "CUDA : ARCHS = 750 | ... | CPU : ..."
  },
  "gpu": {
    "status": "available|unavailable|not_applicable", "detail": "...",
    "cuda_device": "CUDA0", "nvml_index": 0, "pci_bus_id": "00000000:00:04.0",
    "name": "Tesla T4", "uuid": "GPU-...", "memory_total_bytes": 16106127360,
    "compute_capability": "7.5", "driver_version": "580.82.07",
    "cuda_driver_version": "13.0", "cuda_runtime_version": "13.0"
  },
  "host": {
    "architecture": "x86_64", "cpu_model": "...", "logical_cpus": 2, "usable_cpus": 2,
    "total_memory_bytes": 0, "os_name": "Linux", "os_distribution": "...", "kernel_release": "..."
  }
}
```

- `executable.sha256`: SHA-256 of the running binary (`/proc/self/exe`); on failure
  `status: unavailable` with a reason.
- CPU-only builds record `"not_applicable"` for CUDA build fields. CPU-backend runs
  record `gpu.status: "not_applicable"`, with every other `gpu` field `"not_applicable"`.
- CUDA-backend runs resolve the GPU actually used (`cuda_device`, the llama.cpp/ggml
  device) to its NVML device by PCI bus id. When that cannot be established
  unambiguously, `gpu.status` is `unavailable` with a reason; it is never guessed.
- `cuda_runtime_version` comes from the CUDA runtime actually loaded (`cudaRuntimeGetVersion`),
  `cuda_driver_version` from the driver (NVML or `cudaDriverGetVersion`),
  `cuda_toolkit_version` from CMake's `CUDAToolkit_VERSION` at configure time.
- The resolved execution (`backend.execution`: backend, offload, offloaded and
  offloadable layers, `gpu_device`, KV cache type and offload, resolved flash
  attention) is already recorded per result and per trial and is part of
  compatibility (section 5).

## 4. Frozen NVML interface additions (manager; implemented by Worker A)

`GpuDeviceReading` gains `pci_bus_id` and `compute_capability_major/minor`
(optional). `GpuTelemetryProvider` gains `cuda_driver_version()` (optional int, NVML
encoding such as `13000`), with a default implementation returning empty so existing
fakes keep compiling. Worker B consumes these through the interface and fakes only.

## 5. Compatibility rules (normative; C++ and Python must agree)

Field classes:

| Class | Fields |
| --- | --- |
| strict | `executable.sha256`; every `build.*` field; `gpu.status`, `gpu.name`, `gpu.memory_total_bytes`, `gpu.compute_capability`, `gpu.driver_version`, `gpu.cuda_driver_version`, `gpu.cuda_runtime_version`, `gpu.cuda_device`; `host.architecture`, `host.cpu_model`, `host.logical_cpus`, `host.usable_cpus`; plus the existing identity (model SHA-256, source revision and dirty flag, llama.cpp revision, build type, suite and fixture versions, the full configuration including requested execution options) and the resolved execution |
| recorded change | `gpu.uuid`, `gpu.pci_bus_id`, `gpu.nvml_index`, `host.total_memory_bytes`, `host.os_name`, `host.os_distribution`, `host.kernel_release` |

- A strict field is compatible only when both values are present, non-null and equal,
  or both are the literal `"not_applicable"`. Null, absent or `unavailable` on
  either side is incompatible: missing metadata never implies compatibility.
  A CUDA-backend run whose `gpu.status` or `executable.status` is not `available`
  is never resumable and never poolable with another result.
- Recorded-change fields may differ. Every difference is recorded with the old and new value.
- Diagnostics name every differing or missing field with its recorded and current
  values (`gpu.name: recorded "Tesla T4", current "NVIDIA L4"`), not just the first.

## 6. Checkpoint and resume (Worker B)

- `identity` gains `environment`: the strict projection of the environment
  (strict fields only). `experiment_id` stays the SHA-256 of `identity`.
- `checkpoint.resolved_execution` holds the resolved execution of the first
  recorded trial (null before any trial). Every later trial, including after resume,
  must have an identical resolved execution. On mismatch the run stops with an error
  naming the fields, and that trial is not appended; the file keeps its last valid state.
- `checkpoint.environment_segments`: one entry per invocation (initial run and each
  resume) with `started_at`, the full `environment`, the index of its first trial, and
  `changes` (recorded-change differences from the previous segment).
- `--resume` checks the strict environment field by field before any trial runs
  (exit 2, file untouched, all differing fields named), and appends a segment.
- Results whose schema is below `1.2.0`, or which lack the environment identity, are
  refused for resume with a message saying they predate environment identity and must
  be restarted into a new output file. They stay readable for analysis.

## 7. Matrix runner and analysis (Worker B)

- One Python implementation of section 5 (`scripts/experiments/compat.py` or
  equivalent), shared by `run_matrix.py` and `analyze_matrix.py`. Parity with C++ is
  enforced by shared fixtures in `tests/fixtures/environment/` exercised by both a C++
  test and a Python test.
- `run_matrix.py` refuses to resume a cell whose existing output predates schema
  `1.2.0`, and records each cell's environment summary in `matrix-state.json`.
- `analyze_matrix.py` pools cells (models) only when every cell's strict environment
  (excluding the model SHA-256, which differs by design) is compatible with the
  reference cell. Otherwise it exits non-zero, listing each cell and each differing
  field. T4, L4, A100 or any other differing GPU model can never be pooled.
  Recorded-change differences are reported in the analysis output.
- Legacy results (no `environment`) are analysed only with an explicit
  `--allow-legacy-unverified` flag. All cells must then be legacy (no mixing with
  verified results), and the output carries `hardware_verified: false`.
- Existing artifacts are read, never rewritten. Tests assert accepted fixtures,
  copied byte-for-byte, are unchanged after validation and analysis.

## 8. Required tests

Compatible resume; different GPU UUID otherwise compatible (allowed, recorded);
different GPU model; different driver; different CUDA runtime; different binary
hash; different resolved or requested GPU execution settings; missing hardware
metadata (null/absent/unavailable on either side); legacy (1.1.0) resume refusal;
incompatible matrix aggregation; older result formats still read and validate;
existing artifact preservation. All must run on the CPU-only development host via
fakes or fixtures. Tests needing a real CUDA GPU are listed in `docs/testing-gpu.md`
and are not claimed as passed until run on a GPU.

## 9. Non-goals

No change to experimental settings, prompts, fixtures, sampling or the protocol; no
llama.cpp upgrade; no binary cache mechanism; no Colab allocation.

## Amendment A1 — comparison semantics and parity fixtures (manager)

The compared document is `{"environment": <section 3 object>, "resolved_execution": <object>}`.
`resolved_execution` holds `backend`, `cuda_compiled`, `offload`, `offloaded_layers`,
`offloadable_layers`, `gpu_device`, `kv_cache_type`, `kv_cache_offloaded`,
`flash_attention_resolved`, with the same names and values as `backend.execution`.

Strict fields are exactly: `environment.fingerprint_version`, `environment.executable.status`,
`environment.executable.sha256`, every `environment.build.*` field listed in section 3,
`environment.gpu.{status,cuda_device,name,memory_total_bytes,compute_capability,driver_version,cuda_driver_version,cuda_runtime_version}`,
`environment.host.{architecture,cpu_model,logical_cpus,usable_cpus}`, and every
`resolved_execution.*` field above. Recorded-change fields are exactly:
`environment.gpu.{uuid,pci_bus_id,nvml_index}` and
`environment.host.{total_memory_bytes,os_name,os_distribution,kernel_release}`.
`detail` and `executable.size_bytes` are informational and not compared.

Each incompatibility is `{"field": <dotted path>, "kind": k}` with `k`:

- `missing`: the value is null or absent on either side;
- `unavailable`: a `status` field is neither `available` nor `not_applicable` on either side
  (`executable.status`, `gpu.status`);
- `different`: both present and unequal (including `"not_applicable"` against a value).

When a whole section (`environment`, `resolved_execution`, or `environment.<section>`) is null
or absent on either side, report one `missing` entry for that path and do not descend.
A recorded change is the dotted path of a recorded-change field whose values differ
(including null against a value). Both lists are sorted by field path. The result is
compatible exactly when the incompatibility list is empty.

`tests/fixtures/environment/compatibility-cases.json` is normative: the C++ and Python
implementations must each produce exactly `expected.compatible`, `expected.incompatible`
(as `field`/`kind` pairs, in order) and `expected.recorded_changes` for every case.
Implementations may add values (recorded/current) to their diagnostics. Matrix pooling
applies the same comparison to the environment of each cell, ignoring the model SHA-256.

## Amendment A2 — status, number and device-count rules (manager)

Closes gaps found during integration (Worker B2 and manager review):

- `environment.executable.status` is compatible only when it is `available` on both sides;
  any other value, including `not_applicable`, is kind `unavailable`.
- `environment.gpu.status`: on a side whose `resolved_execution.backend` is `cuda`, any value
  other than `available` is kind `unavailable`. Otherwise the A1 rule applies (`available` or
  `not_applicable` allowed, then compared for equality).
- Numbers compare by value (`16106127360` equals `16106127360.0`); a boolean never equals a
  number (`false` differs from `0`), in C++ and Python alike.
- `GpuTelemetryProvider::visible_device_count()` (frozen interface addition, default empty)
  reports how many devices the source sees, so environment capture can prove a PCI match is
  unique; an empty count means uniqueness cannot be established and `gpu.status` is
  `unavailable`.

The fixture file gains four cases covering these rules; both implementations must pass all 23.
