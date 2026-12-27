# Milestone 2 benchmark contract

`quantleak benchmark` runs repeated generations and writes a versioned JSON
result. The Milestone 1 `generate` contract is unchanged. The public headers in
`include/quantleak/` are the shared interfaces. This document defines what their
values mean.

## Command

```text
quantleak benchmark --model FILE --prompt TEXT --output FILE
  [--repetitions N] [--warmup N] [--context-length N] [--max-tokens N]
  [--seed N] [--threads N]
quantleak benchmark --help
```

| Option | Default | Range |
| --- | --- | --- |
| `--repetitions` | 5 | 1–1000 |
| `--warmup` | 1 | 0–100 |
| `--context-length` | 2048 | 1–32768 |
| `--max-tokens` | 64 | 1–context length |
| `--seed` | 42 | 0–4294967294 |
| `--threads` | llama.cpp default | 1–512 |

Options appear at most once and take unsigned base-ten integers where numeric.
The prompt must be valid UTF-8. `--output` must not name a directory or the
model file, including through a link.

Exit status 0 means that every warmup and measured trial completed and the
result was written. Status 2 means an invalid invocation, detected before any
trial runs. Status 1 covers a missing or unreadable model, any failed trial, and
a failed write. A run with failed trials still writes its result. Progress and
errors go to stderr. A short human-readable summary goes to stdout.

## Trial lifecycle

A trial is one complete `generate_measured` call in its own child process. Every
trial, warmup or measured, loads the model, creates a new context, batch and
sampler with the configured seed, generates, and exits. No model, context,
sampler or conversation state survives into another trial. Model loading is
measured in every trial and is not amortized.

The parent process hashes the model before the first trial and never calls the
inference API. Hashing and warmup trials populate the operating system page
cache, so measured load times are warm-cache times. Because trials do not share
a process, warmup affects only system state such as the page cache and CPU
frequency.

Trials run one at a time. A failed trial is recorded and the run continues.
There is no trial timeout.

## Time metrics

All durations use `std::chrono::steady_clock`. They are stored in nanoseconds
and reported as fractional milliseconds. Timestamps use the system clock and are
never used for durations.

The boundaries, in the order in which they occur in a trial:

| Boundary | Instant |
| --- | --- |
| `trial_start` | immediately before `generate_measured` is called |
| `load_start` | immediately before the model file is opened, after option validation and backend initialization |
| `load_end` | the model is loaded and accepted |
| `tokenize_end` | the chat template is applied, the prompt is tokenized, and capacity is checked |
| `setup_end` | the context, batch and sampler exist |
| `prompt_end` | the whole prompt is decoded and `llama_synchronize` has returned |
| `first_token` | the first token has been sampled and is not an end-of-generation token |
| `last_token` | the last token has been sampled and is not an end-of-generation token |
| `trial_end` | `generate_measured` has returned, including release of the model and context |

| Metric | Definition |
| --- | --- |
| `model_load_ms` | `load_end - load_start` |
| `tokenization_ms` | `tokenize_end - load_end` |
| `context_setup_ms` | `setup_end - tokenize_end` |
| `prompt_evaluation_ms` | `prompt_end - setup_end` |
| `time_to_first_token_ms` | `first_token - load_end` |
| `generation_ms` | `last_token - first_token` |
| `total_ms` | `trial_end - trial_start` |
| `prompt_tokens_per_second` | `prompt_tokens / prompt_evaluation` |
| `generation_tokens_per_second` | `(generated_tokens - 1) / generation` |

Time to first token is the latency of a request against a loaded model. It
includes tokenization, context creation, prompt evaluation and the first sample,
and excludes model loading. Add `model_load_ms` for the cold-start latency.

`generation_ms` starts when the first token exists, so it spans
`generated_tokens - 1` token intervals and contains no prompt work. That is why
the rate uses `generated_tokens - 1`.

`first_token` and `last_token` are read immediately after sampling and the
end-of-generation test, before the token is converted to text. With one
generated token they are the same reading. `total_ms` excludes creating and
reaping the trial process. `total_ms` also covers work outside the other
metrics: backend initialization, the end-of-generation step, the memory reading
taken while the model is loaded, and resource release.

Undefined values are null, never zero:

- No generated token: `time_to_first_token_ms` is null.
- Fewer than two generated tokens: `generation_ms` and
  `generation_tokens_per_second` are null.
- A duration that is not positive: the rate that divides by it is null.

## Token counts

`prompt_tokens` counts the tokens decoded for the prompt after the chat template
is applied, including template and special tokens. `generated_tokens` counts
sampled tokens other than the end-of-generation token. Thinking markers are
generated text and are counted. `stop_reason` is `end_of_generation` or
`token_limit`.

## Memory metrics

All values are bytes and belong to one trial process.

- **RSS** is the physical memory mapped by the process at one instant. On Linux
  it is `VmRSS` in `/proc/self/status`. It is the sum of anonymous pages, file
  pages and shared memory. Resident pages of the memory-mapped model count as
  file pages, and the kernel can share or reclaim them.
- **Peak RSS** is the highest RSS since the process was created. On Linux it is
  `VmHWM`. A forked process starts from its own current RSS, so this value does
  not include earlier trials or the parent's peak. It covers the whole trial,
  including model loading.
- **Model file size** is the length of the GGUF file. It is neither RSS nor an
  estimate of it.
- **Peak VRAM** is memory allocated on a GPU device. RSS never substitutes for
  it. A CPU backend reports null with status `unsupported`.

A trial records RSS before inference and again after the last token while the
model and context are resident. It reads the peak at both points and once more
after inference, and reports the highest, so peak RSS is never below a recorded
RSS. The kernel updates these counters in batches, so values can be off by a
small number of pages per CPU.

Each reading has a status: `available`, `unavailable` when a supported reading
failed or was not taken, or `unsupported` when no implementation exists for the
platform or backend. A missing reading does not fail the trial.

## Aggregates

Aggregates use measured trials only. Warmup trials are kept separately. Each
statistic reports `count`, `median`, `min` and `max` over completed trials that
define the metric. With an even count the median is the mean of the two middle
values. With a count of zero the other values are null. Failed trials contribute
only to `failed_trials`.

## JSON result

Keys appear in the order shown, and every key is always present. The comments
below state types. A trial has either measurements or an error; the other is
null. Strings are UTF-8.

```jsonc
{
  "schema_version": "1.0.0",
  "quantleak": {
    "version": "0.2.0",
    "git_revision": "<40 hex>",       // or null outside a checkout
    "git_dirty": false,               // or null
    "compiler": "GNU 14.4.0",
    "build_type": "Release"
  },
  "llama_cpp": { "revision": "<40 hex>" },
  "started_at": "2026-01-01T00:00:00.000Z",
  "completed_at": "2026-01-01T00:00:00.000Z",
  "model": {
    "filename": "model.gguf",         // no directory
    "size_bytes": 0,
    "sha256": "<64 hex>",
    "name": "…",                      // or null
    "architecture": "…",              // or null
    "quantization": "Q8_0"            // or null when no trial completed
  },
  "hardware": {
    "architecture": "x86_64",
    "cpu_model": "…",                 // this and the rest: or null
    "physical_cores": 0,
    "logical_cpus": 0,
    "usable_cpus": 0,
    "total_memory_bytes": 0,
    "available_memory_bytes": 0,      // before the first trial
    "load_average_1m": 0.0            // before the first trial
  },
  "operating_system": {
    "name": "Linux",
    "distribution": "…",              // or null
    "kernel_release": "…"             // or null
  },
  "backend": {                        // null when no trial completed
    "name": "cpu",
    "gpu_offload_supported": false,
    "system_info": "…"
  },
  "configuration": {
    "prompt": "…",
    "repetitions": 5,
    "warmup": 1,
    "context_length": 2048,
    "max_tokens": 64,
    "seed": 42,
    "threads_requested": null,        // or the --threads value
    "threads": 4,                     // effective, or null when no trial completed
    "batch_threads": 4,               // effective, or null when no trial completed
    "sampling": { "top_k": 20, "top_p": 0.8, "temperature": 0.7 },
    "trial_isolation": "process",
    "model_load": "per_trial"
  },
  "measurement_availability": {
    "timing": { "status": "available", "detail": "…" },
    "process_memory": { "status": "available", "detail": "…" },
    "gpu_memory": { "status": "unsupported", "detail": "…" }
  },
  "aggregate": {
    "completed_trials": 5,
    "failed_trials": 0,
    "metrics": {
      "model_load_ms": { "count": 5, "median": 0.0, "min": 0.0, "max": 0.0 }
      // then, with the same shape: tokenization_ms, context_setup_ms,
      // prompt_evaluation_ms, prompt_tokens_per_second,
      // time_to_first_token_ms, generation_ms, generation_tokens_per_second,
      // total_ms, prompt_tokens, generated_tokens, peak_rss_bytes,
      // peak_vram_bytes
    }
  },
  "trials": [
    {
      "index": 0,
      "status": "completed",          // or "failed"
      "metrics": {                    // null when failed
        "model_load_ms": 0.0
        // then the other metric names above, in the same order; number or null
      },
      "memory": {                     // null when failed
        "rss_before_bytes": 0,        // every value in this object: or null
        "rss_loaded_bytes": 0,
        "rss_loaded_anonymous_bytes": 0,
        "rss_loaded_file_bytes": 0
      },
      "output": {                     // null when failed
        "text": "…",
        "text_base64": null,
        "stop_reason": "end_of_generation"
      },
      "error": null
      // when failed:
      // { "kind": "invalid_request", "message": "…", "exit_code": null, "signal": null }
    }
  ],
  "warmup_trials": []                 // same shape as trials
}
```

`error.kind` is `invalid_request`, `inference_error`, `process_terminated` or
`launch_error`.

`output.text` is the model's unmodified text, including thinking markers.
Stopping at the token limit can cut a multi-byte character. In that case only,
`text` replaces the invalid bytes with U+FFFD and `text_base64` holds the exact
bytes. Otherwise `text_base64` is null. Error messages also replace invalid
bytes.

`measurement_availability` describes the first completed measured trial. With no
such trial, every status is `unavailable`. `process_memory` refers to peak RSS.
`model.name`, `model.architecture`, `model.quantization`, `backend`, `threads`
and `batch_threads` come from that same trial.

The result holds no model or output path, hostname, user name or environment
variable. The prompt and generated text are stored verbatim.
A consumer must accept any 1.x result. A field is added in a minor version and
removed or redefined only in a major version.

`quantization` is the file type name that llama.cpp reports for the GGUF, such as
`Q8_0` or `Q4_K - Medium`. llama.cpp prefixes it with `(guessed) ` when the file
does not declare its type.

`schemas/benchmark-result-v1.schema.json` is the normative JSON Schema.
