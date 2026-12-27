# GPU Memory Telemetry

QuantLeak records GPU memory telemetry during CUDA-backed trials (`--backend cuda`) using a runtime-loaded NVML provider (`libnvidia-ml.so.1`) and a background polling sampler (`GpuMemorySampler`). CPU trials (`--backend cpu`) keep existing RAM-only telemetry and report `trials[].memory.gpu.status = "unsupported"`.

## Architecture and No-Header Policy

- `src/gpu_telemetry.cpp` loads `libnvidia-ml.so.1` dynamically via `dlopen` (with `dlsym`) and defines minimal self-contained C ABI declarations for:
  - `nvmlInit_v2` / `nvmlShutdown`
  - `nvmlDeviceGetCount_v2` / `nvmlDeviceGetHandleByIndex_v2`
  - `nvmlDeviceGetMemoryInfo`
  - `nvmlDeviceGetName` / `nvmlDeviceGetUUID` / `nvmlSystemGetDriverVersion`
  - `nvmlDeviceGetPciInfo_v3` (with fallback to `_v2` and unversioned `nvmlDeviceGetPciInfo`)
  - `nvmlDeviceGetCudaComputeCapability`
  - `nvmlSystemGetCudaDriverVersion_v2` (with fallback to `nvmlSystemGetCudaDriverVersion`)
  - `nvmlDeviceGetComputeRunningProcesses_v3` (with fallback to `_v2` and unversioned `nvmlDeviceGetComputeRunningProcesses`)
- No NVIDIA/CUDA/NVML headers or compile-time link libraries are required, so CPU-only builds compile and run identically.
- `NvmlProvider` never throws. When `libnvidia-ml.so.1` is absent, fails to initialize, or reports zero devices, the provider marks itself unavailable with an explanatory reason.

- The library is reached through `NvmlLibraryLoader`. `make_nvml_provider()` uses the system's dynamic linker; tests pass a loader for an absent or fake library, so both cases behave the same on every host.

## Device Identity (Milestone 4B.1a)

| Field | Source | Form |
| --- | --- | --- |
| `GpuDeviceReading::pci_bus_id` | `nvmlDeviceGetPciInfo` `busId` | `00000000:00:04.0`; the 4-digit domain of older entry points is widened to 8 digits |
| `GpuDeviceReading::compute_capability_major`, `_minor` | `nvmlDeviceGetCudaComputeCapability` | `7` and `5` for 7.5 |
| `GpuTelemetryProvider::cuda_driver_version()` | `nvmlSystemGetCudaDriverVersion` | NVML encoding, `13000` for 13.0; the newest CUDA version the driver supports, not the runtime in use |

Each is empty when the driver lacks the entry point or the call fails. That does not affect the other readings or the provider's availability.

## Sampling Semantics and Limitations

Every CUDA trial runs `GpuMemorySampler` around `generate_measured(...)` in `src/isolated_trial.cpp`:

1. `record_baseline()` captures device total/free/used bytes (`device_total_bytes`, `device_free_before_load_bytes`, `device_used_before_load_bytes`) and any other compute processes already resident on the selected NVML device (`other_processes_before_load`, `other_processes_used_before_load_bytes`) before generation starts.
2. `start()` spawns a polling thread that samples at a fixed interval (default `50 ms`); the first sample is taken one interval after `start()`, and `stop()` takes no final sample (the model has already been released by then). Memory peaks shorter than the interval, or in the first or last interval, can be missed, which is why every peak is a sampled lower bound.
3. `stop()` joins the polling thread and builds a `quantleak::GpuMemory` record.

### Normative Guarantees (`docs/milestones/m4a-contract.md` §3.1)

- **Sampled peaks are lower bounds**: `peak_is_sampled` is always `true`. Brief allocation spikes shorter than the polling interval may be missed; sampled peaks are never exact hardware high-water marks.
- **Process vs. device memory are never conflated**:
  - `process_peak_sampled_bytes` (and `trials[].metrics.peak_vram_bytes`, which is populated from `GpuMemory::peak_used == process_peak_sampled`) records only memory attributed by NVML to the trial's own PID.
  - `device_used_peak_sampled_bytes` records the sampled maximum of whole-device used VRAM across all processes on the GPU.
  - Device-wide VRAM is **never** substituted into `process_peak_sampled_bytes` or `trials[].metrics.peak_vram_bytes`.
- **Nulls, not zeros**: Unavailable readings are serialized as JSON `null`, never `0`.
- **Per-process attribution failure**: Some virtualized or older drivers return `NVML_VALUE_NOT_AVAILABLE` (`UINT64_MAX`) or an error for `nvmlDeviceGetComputeRunningProcesses_*`. In that case `process_attribution` is `"unavailable"`, `process_peak_sampled_bytes` and `trials[].metrics.peak_vram_bytes` are `null`, while device-wide readings (`device_total_bytes`, `device_used_before_load_bytes`, `device_used_peak_sampled_bytes`) are still recorded if available.
- **Multi-GPU hosts**: When NVML detects more than one GPU (`device_count > 1`), the sampler notes the total NVML device count and selected index in `detail`.

## Benchmark Schema 1.1.0 Fields and Cross-Checks

In benchmark JSON (`schema_version: "1.1.0"`), each trial records `trials[].memory.gpu` (serialized by `src/execution_json.cpp`) and `trials[].metrics.peak_vram_bytes`.

`scripts/results/validate_result.py` accepts both `1.0.0` (M2 artifacts) and `1.1.0` results. For `1.1.0` results it enforces:

- `configuration.execution` matches `backend.execution.requested`.
- When `configuration.execution.backend == "cuda"`, every completed trial reports `execution.backend == "cuda"` and offload evidence (`offloaded_layers > 0`, `offload != "none"`, and `offload_evidence` non-empty).
- `trials[].metrics.peak_vram_bytes` equals `trials[].memory.gpu.process_peak_sampled_bytes` (both `null` or equal integers).
- `trials[].memory.gpu.peak_is_sampled` is `true`, and when `trials[].memory.gpu.status == "available"`, `samples >= 1`.

## Diagnostic Tooling

`scripts/gpu/diagnose_gpu.py` (Python 3 stdlib only) probes `nvidia-smi`, `libnvidia-ml.so.1` via `ctypes`, `nvcc`, and `libcudart` and emits a JSON report (tolerant of any or all tools/drivers being absent):

```bash
python3 scripts/gpu/diagnose_gpu.py --output gpu-diagnostics.json
```

## Validation Status (Milestone 4A)

Per `docs/milestones/m4a-contract.md` §8:

- **Mocked testing**: `tests/telemetry/gpu_telemetry_tests.cpp` exercises `GpuMemorySampler` against a mocked `GpuTelemetryProvider` (process peak vs. device peak separation, baseline other processes, unavailable process attribution, missing NVML, multi-device detail note, JSON serialization), `tests/telemetry/nvml_provider_tests.cpp` exercises the NVML provider against a fake NVML library, and `scripts/gpu/test_diagnose_gpu.py` tests `diagnose_gpu.py` with mocked NVML, `nvidia-smi`, `nvcc`, and `libcudart`.
- **Real provider**: `gpu_telemetry` also runs the real provider and requires what the host calls for: unavailable with a reason without a usable NVML device, or valid readings with one. See [testing-gpu.md](testing-gpu.md).
- **Local CPU execution**: `quantleak benchmark` emits valid `1.1.0` CPU results (`benchmark_real_model`).
- **Hardware validation**: Real CUDA/NVML execution on an NVIDIA GPU is **not** performed in Milestone 4A and is deferred to Milestone 4B.
