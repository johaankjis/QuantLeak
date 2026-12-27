# Tests by Environment

Every CTest case, what it needs, and which assertions only run on a real CUDA GPU
or as root. No test is skipped because a GPU is present or absent, or because the
process runs as root: the tests below reach the same verdict on every host, and
the few assertions that depend on the host check it independently first.

```bash
ctest --test-dir build --output-on-failure
```

## Model-free tests

These need no model, GPU, or network access. The Python tests are registered when
Python 3.10 or newer is found.

| Test | Covers |
| --- | --- |
| `cli_fake_inference` | command-line parsing with a fake engine |
| `inference_model_free` | request validation and model-load errors |
| `inference_timing` | timing arithmetic |
| `measured_generation_model_free` | measured generation errors and libraries loaded |
| `benchmark_statistics` | benchmark statistics |
| `benchmark_isolated_trial` | trial child processes with a fake generator |
| `benchmark_cli` | `benchmark` command with fake services |
| `telemetry` | process memory, CPU and OS information |
| `report` | benchmark JSON; atomic write, including real permission denial |
| `atomic_write` | atomic write with injected file-operation failures |
| `execution_interface` | execution options and their JSON; whether CUDA is compiled in |
| `execution_backend` | offload evidence parsing and verification from recorded logs |
| `gpu_telemetry` | sampler with scripted providers; absent and foreign NVML library; this host's real NVML |
| `nvml_provider` | NVML provider against a fake NVML library |
| `environment_capture` | environment fingerprint capture with injected sources: executable hash, CPU build, PCI matching (unknown count, no match, duplicate) |
| `environment_compatibility` | C++ comparison against the 23 normative cases in `tests/fixtures/environment/compatibility-cases.json` |
| `conversation_model_free` | conversation engine validation |
| `reliability_fixture`, `reliability_detector`, `reliability_trial`, `reliability_contract` | reliability fixtures, detectors, trials and contract |
| `reliability_runner`, `reliability_report`, `reliability_cli` | reliability runner, artifacts and command with fakes |
| `model_tooling`, `result_tooling`, `experiment_tooling`, `colab_tooling` | Python tests in `scripts/models`, `scripts/results`, `scripts/experiments`, `scripts/colab` |
| `gpu_diagnose_tooling` | `scripts/gpu/diagnose_gpu.py` with missing, fake and this host's libraries |

## Tests that need a model

Registered only when `QUANTLEAK_TEST_MODEL` names the verified Qwen3-0.6B GGUF at
configure time. All but the last run on the CPU backend.

| Test | Also needs |
| --- | --- |
| `inference_real_model`, `measured_generation_real_model`, `conversation_real_model`, `execution_cpu_real_model` | |
| `benchmark_real_model`, `reliability_real_model` | Python 3.10+ |
| `reliability_resume_real_model` | Python 3; a build from a clean commit (resume refuses dirty builds) |
| `environment_matrix_reader_real_model` | Python 3; checks a real 1.2.0 CPU result against the validators, `scripts/experiments/compat.py`, `analyze_matrix.py` and resume refusal |
| `execution_cuda_real_model` | `QUANTLEAK_ENABLE_CUDA=ON` and a CUDA GPU |

## What only a real CUDA GPU exercises

- `execution_cuda_real_model`: the whole test.
- `gpu_telemetry`: the `real NVML:` checks of an available provider (driver and CUDA
  driver version, device 0 with name, UUID, PCI bus id, compute capability and nonzero
  memory, nonexistent devices, a sampler that collects samples). The test first asks
  NVML directly whether a device exists and requires the provider to agree, so a
  provider that wrongly reports unavailable on a GPU host fails. Without a GPU, the same
  test requires the unavailable behaviour. It prints `host NVML device: present|absent`.
- `gpu_diagnose_tooling`: the live invocation reads the real driver, but asserts only
  that the report is valid.

`nvml_provider` applies the same available-provider checks to a fake library on every
host. What it cannot establish is that the entry points and struct layouts match the
real driver: only the `gpu_telemetry` run on a GPU host does.

A CUDA build without a GPU also changes `execution_interface` and `execution_backend`,
which then require the CUDA backend to be compiled in.

These checks count as passed only once run on a GPU host. For Milestone 4B.1a they
have not been.

## What only root exercises

Permissions do not bind root, so a `0500` directory does not stop a write as uid 0
(the default on Colab). Denial is covered in two ways:

- `atomic_write` injects the failure (`EACCES`, `EPERM`, `EROFS`, a full disk, flush,
  close and rename errors) into a writable directory. It does the same as any user.
- `report` writes to a real `0500` directory from a child process. As root the child
  takes ownership of the directory and becomes `nobody` first. Otherwise it keeps its
  identity. Both must be denied, leave the existing file untouched and leave no
  temporary file; then the same child must succeed once the directory is writable.

Only a run as root exercises dropping privileges in `report`. If that fails (for
example, in a user namespace that does not map `nobody`), the test fails rather than
skipping the check.

## M4B.1a environment identity: still needs a real CUDA GPU

On the CPU-only development host these are covered only by fakes or stubs:

- the CUDA build's CMake block (`find_package(CUDAToolkit)`, `CUDA::cudart`, `CUDAToolkit_VERSION`)
  and the `cudaRuntimeGetVersion` call;
- resolving the ggml CUDA device to its NVML device by PCI bus id, and the forked probe
  child that keeps CUDA out of the parent before trial processes are forked;
- that CUDA trials still run after that probe;
- real values for `gpu.compute_capability`, `gpu.driver_version`, `gpu.cuda_driver_version`,
  `gpu.cuda_runtime_version`, `gpu.pci_bus_id` and `gpu.uuid`;
- resume and matrix pooling across two real GPU runtimes (same model, and a different UUID).
