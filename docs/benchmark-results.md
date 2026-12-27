# Benchmark Results

`quantleak benchmark` writes a versioned UTF-8 JSON file (currently schema
version `1.2.0`) describing the build, model artifact, hardware and operating
system, configuration, per-trial measurements, and aggregate statistics.

The authoritative definitions of all fields, boundaries, null rules, and CLI
semantics live in the [Milestone 2 benchmark contract](milestones/m2-contract.md)
and the normative [JSON Schema](../schemas/benchmark-result-v1.schema.json).

## Format Overview

- **Compatibility**: Consumers should accept any `1.x` result. Minor versions
  may add fields; unknown keys are permitted by the schema.
- **Privacy**: Result files omit absolute paths, hostnames, user names, serial
  numbers, and environment variables. Only the model's bare filename, byte size,
  and SHA-256 digest are recorded.
- **Structure**:
  - Top-level metadata (`quantleak`, `llama_cpp`, `started_at`, `completed_at`,
    `model`, `hardware`, `operating_system`, `environment`, `backend`, `configuration`,
    `measurement_availability`).
  - `aggregate`: summary statistics (`count`, `median`, `min`, `max`) over
    completed measured trials only.
  - `trials` and `warmup_trials`: per-trial records. Each trial is either
    `completed` (with `metrics`, `memory`, `output`, and `error: null`) or
    `failed` (with `error` and null measurement sections).
- **Output encoding**: `output.text` holds the unmodified generated text. If
  stopping at `--max-tokens` splits a multi-byte UTF-8 character, invalid bytes
  are replaced with U+FFFD in `output.text` and the exact raw bytes are stored
  in `output.text_base64`; otherwise `output.text_base64` is `null`.

## Environment (schema 1.2.0)

`environment` identifies the binary, build, GPU and host that produced the
result. The normative definition is section 3 of the
[Milestone 4B.1a contract](milestones/m4b1a-contract.md). `null` always means
missing metadata, and missing metadata is never compatible with anything;
`"not_applicable"` means the field cannot exist for this build or run.

| Section | Contents |
| --- | --- |
| `fingerprint_version` | `1` |
| `executable` | `sha256` and `size_bytes` of the running binary (`/proc/self/exe`). If it cannot be read, `status` is `unavailable`, `detail` holds the reason and both are `null`. |
| `build` | Source revision and dirty flag, llama.cpp revision, build type, compiler, `cuda_compiled`, `cuda_toolkit_version` and `cuda_architectures_requested` (both `not_applicable` in CPU-only builds), and `ggml_system_info`, llama.cpp's own feature report. The requested architectures are comma-separated, or `default` when none were given to CMake. |
| `gpu` | The GPU used by the CUDA backend. With the CPU backend every field, including `status`, is `not_applicable`, also in a CUDA build. |
| `host` | Architecture, CPU model, logical and usable CPUs, memory, OS name, distribution and kernel. |

For the CUDA backend, `gpu.cuda_device` is the ggml device. It is matched to an
NVML device by PCI bus id, written as `00000000:00:04.0` (eight-digit domain,
lowercase). `gpu.status` is `unavailable`, with a reason in `detail`, unless
exactly one device matches, NVML reports how many devices it sees and every one
of them has a readable PCI bus id. The device is never guessed from its index.
`driver_version` and `cuda_driver_version` (such as `13.0`) come from NVML;
`cuda_runtime_version` comes from the CUDA runtime loaded by the binary. A single
reading that the driver does not provide is `null`.

ggml, CUDA and NVML are queried in a short-lived child process, because CUDA
cannot be used in trial processes forked after it was initialized. If that
process fails, `ggml_system_info` is `null` and the GPU is `unavailable`.

From 1.2.0, `backend.execution` and `trials[].execution` of a CPU run hold
`"not_applicable"` for `gpu_device`, and for `offloaded_layers` and
`offloadable_layers` when llama.cpp reports none. Earlier versions wrote `null`.

## Metric Meanings and Limits

- **Per-trial isolation**: Every warmup and measured trial runs in its own child
  process and loads the model fresh. Pre-run SHA-256 hashing and warmup trials
  populate the OS page cache, so measured `model_load_ms` reflects warm-cache
  loading rather than cold disk I/O.
- **Timing boundaries**: Durations come from `std::chrono::steady_clock` and are
  reported in fractional milliseconds. `time_to_first_token_ms` excludes model
  loading (add `model_load_ms` for cold-start latency). `generation_ms` starts
  after the first sampled token, so `generation_tokens_per_second` divides
  `generated_tokens - 1` by `generation_ms`.
- **Nulls instead of zeros**: Undefined metrics are `null` — for example,
  `time_to_first_token_ms` when no token was generated, `generation_ms` and
  `generation_tokens_per_second` when fewer than two tokens were generated, or
  either token rate when its divisor duration is not positive.
- **Process memory**: All byte counts belong to a single trial process. On Linux
  they come from `/proc/self/status` (`VmRSS`, `RssAnon`, `RssFile`, `VmHWM`).
  Resident pages of the memory-mapped GGUF count as file pages and may be shared
  or reclaimed by the kernel, and kernel RSS counters are updated in per-CPU
  batches (so readings can differ by a few pages). Model file size is not an RSS
  estimate.
- **GPU memory**: `peak_vram_bytes` measures device memory only; RSS never
  substitutes for it. CPU runs report `null` with `measurement_availability.gpu_memory.status`
  set to `unsupported`.
- **Aggregates**: Warmup trials and failed measured trials are excluded from
  metric statistics. When no measured trial completes, model metadata, `backend`,
  effective thread counts, and all statistic values are `null`, and every
  `measurement_availability` entry is `unavailable`.

## Validating a Result File

Validate any result JSON file against the schema and contract invariants using
the standard-library Python validator:

```bash
python3 scripts/results/validate_result.py path/to/result.json
```

Pass `--schema FILE` to check against a custom schema path. The validator exits
`0` when valid and `1` with diagnostics on `stderr` otherwise.

Run the validator's unit test suite with:

```bash
python3 -B -m unittest discover -s scripts/results -p 'test_*.py' -v
```
