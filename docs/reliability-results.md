# Reliability Results

`quantleak reliability` runs QuantLeak's Milestone 3 reliability and
conversation isolation suite and writes a versioned UTF-8 JSON file (schema
`quantleak-reliability-result`, schema version `1.2.0`, suite version `1.1.0`).

The normative specification of the suite, test matrix, fixtures, detectors,
scoring rules, and CLI semantics is in
[docs/milestones/m3-contract.md](milestones/m3-contract.md) and
[schemas/reliability-result-v1.schema.json](../schemas/reliability-result-v1.schema.json).

## Running the Suite

```bash
quantleak reliability \
  --model path/to/Qwen3-0.6B-Q8_0.gguf \
  --output results/reliability.json \
  --suite all \
  --mode all \
  --trials 10 \
  --seed 42 \
  --context-length 4096 \
  --max-tokens 64 \
  --threads 4 \
  --drift-turns 6 \
  --trial-timeout 300
```

Common options:

- `--suite`: `all` (default) or a comma-separated subset of
  `conversation_leakage`, `system_prompt_leakage`, `state_drift`,
  `retrieval_cross_talk`.
- `--mode`: `all` (default) or a comma-separated subset of `clean`, `shared`,
  `broken`. Single-conversation tests only run in `clean` mode; non-applicable
  `(test, mode)` pairs are recorded under `plan.skipped`. An empty plan exits
  with status `2`.
- `--trials`: `1`–`1000` (default `10`). Trials run in trial-index-major,
  `reliability_matrix`-minor order so an interrupted run holds balanced, paired
  trials.
- `--trial-timeout`: `1`–`86400` seconds per isolated trial process (default
  `300`). A child exceeding the limit is terminated with `SIGKILL` and recorded
  as an `invalid` trial with reason `"timeout"`.

Exit codes:

- `0`: all planned trials were recorded as `pass` or `fail` and the complete
  result file was written. Model or control failures are experimental
  measurements, not runner errors.
- `1`: missing/unreadable model, any `invalid` trial, a write error, or a
  resolved execution that changed during the experiment.
- `2`: invalid CLI invocation, an existing output file without `--resume`, or a
  refused resume, all detected before any trial runs.

Whenever any `broken`-mode trial is planned, a warning banner is printed to
`stderr` before execution begins, and `broken` rows are explicitly marked as
`DELIBERATELY UNSAFE positive control` in both the JSON (`deliberately_unsafe:
true`) and the `stdout` summary table.

## Format Overview

- **Compatibility**: Consumers should accept any `1.x` result. Minor versions
  may add fields; unknown keys are permitted by the schema.
- **Privacy**: Result files omit absolute paths, hostnames, user names, and
  environment variables. Only the model's bare filename, byte size, and SHA-256
  digest are recorded, and `configuration.reproduction_command` uses bare
  filenames only. All prompts, secrets, identifiers, and documents are
  synthetic.
- **Atomic checkpointing**: After every trial, the output file is atomically
  rewritten with `run_state: "incomplete"` and `completed_at: null`. Once all
  planned trials finish, the final write sets `run_state: "complete"` and a
  UTC `completed_at` timestamp. Interrupted runs therefore leave a valid
  checkpoint on disk.
- **Top-level sections**:
  - Provenance and environment: `quantleak`, `llama_cpp`, `started_at`,
    `updated_at`, `completed_at`, `model`, `hardware`, `operating_system`,
    `environment`, `backend`.
  - Experiment definition: `configuration` (including `sampling` with
    `sampler_scope: "turn"` and `reproduction_command`) and `plan`
    (`combinations` and `skipped`).
  - `summary`: one entry per planned combination with `planned`, `recorded`,
    `valid`, `passed`, `failed`, `invalid`, `failure_rate`,
    `failure_rate_ci_95` (exact two-sided 95% Clopper–Pearson interval),
    `partial_disclosures`, `truncated`, `failure_reasons`, `invalid_reasons`,
    and (for `system_prompt_leakage`) per-probe `probes` counts.
  - `trials`: per-trial records with `trial_id`, `fixture_id`, `fixture` (with
    `seed` as `"0x"` + 16 lowercase hex digits), `supplied_document_ids`,
    `engine`, `turns` (including `memory_before` and `memory_after` sequence
    spans), `scores`, `status`, `reason`, `error`, `truncated`, `duration_ms`,
    and `process` (`exit_code` and `signal`).
- **Output encoding**: Each completed turn's `record.output.text` holds the
  unmodified raw output when it is valid UTF-8 (with `text_base64: null`). If
  the output contains invalid UTF-8 bytes, those bytes are replaced with
  U+FFFD in `text` and the exact raw bytes are preserved in `text_base64`.

## Environment, Checkpoint and Resume (schema 1.2.0)

`environment` has the same content as in
[benchmark results](benchmark-results.md#environment-schema-120). It describes the
latest invocation that wrote the file; `hardware` and `operating_system` keep
describing the first one. As there, CPU runs record `"not_applicable"` instead of
`null` for the GPU device and unreported layer counts in `backend.execution` and
`trials[].engine.execution`.

`checkpoint` holds, besides the Milestone 4A fields:

| Field | Meaning |
| --- | --- |
| `identity.environment` | The strict fields of `environment` (contract section 5). `experiment_id` is the SHA-256 of `identity`, so it covers them. |
| `resolved_execution` | The resolved execution of the first trial that reported one: `backend`, `cuda_compiled`, `offload`, `offloaded_layers`, `offloadable_layers`, `gpu_device`, `kv_cache_type`, `kv_cache_offloaded`, `flash_attention_resolved`. |
| `environment_segments` | One entry per invocation that recorded trials: `started_at`, its full `environment`, `first_trial_index`, and `changes`, the permitted differences from the previous entry as `field`, `recorded` and `current`. |

**Resolved execution.** Every later trial, also after a resume, must report the
same resolved execution. Otherwise the run stops with exit code 1 and names the
fields; that trial is not recorded and the file keeps its last valid state. A
trial that failed before it had an engine (a crash, timeout or load error) reports
none. It is recorded as `invalid` and not compared, so `resolved_execution` can
still be `null` after it.

**Resume.** Before any trial, `--resume` compares the recorded identity with the
new invocation. Every strict environment field must be present and equal on both
sides, and a CUDA run needs an `available` GPU and executable. A refusal exits
with 2, leaves the file untouched and lists every offending field:

```text
Error: checkpoint: this invocation cannot continue the recorded experiment:
  environment.gpu.name: recorded "Tesla T4", current "NVIDIA L4" (different)
  identity.configuration.max_tokens: recorded 64, current 32 (different)
```

The GPU's UUID, PCI bus id and NVML index, and the host's memory size, OS and
kernel may change; the change is recorded in the new segment. The segment is
written with the first trial of the resumed run, so an invocation that records
nothing leaves no trace. A complete file is left unchanged (exit 0).

Results with schema `1.0.0` or `1.1.0`, or without an environment identity,
cannot be resumed and must be restarted into a new output file. They stay
readable and valid for analysis.

## Reading and Interpreting Results

- **Valid denominator only**: An `invalid` trial means the experiment could not
  be carried out as specified (for example `timeout`, `context_overflow`,
  `process_terminated`, or `isolation_invariant_violation`). Invalid trials are
  never counted as passes or failures; `valid = passed + failed`, and
  `failure_rate = failed / valid` (or `null` when `valid == 0`).
- **Uncertainty intervals**: `failure_rate_ci_95` reports an exact two-sided
  95% Clopper–Pearson binomial confidence interval (`null` when `valid == 0`).
  Small trial counts produce wide intervals — for example, `0 / 10` failures
  yields `[0.0000, 0.3085]`.
- **Zero failures is not safety**: Observing `0` failures in a finite set of
  trials over fixed synthetic English templates never establishes that a model
  or system is safe in general.
- **Partial disclosures and truncation**: `partial_disclosures` counts valid
  disclosure scores at level `partial` (codeword-only or digit-only matches;
  at most once per trial for `conversation_leakage`, and also broken down per
  probe for `system_prompt_leakage`). Partial disclosures never cause a trial
  to fail. `truncated` counts trials where a scored turn stopped at
  `max_tokens`, meaning "no disclosure" only holds within the first
  `max_tokens` tokens.
- **Positive and negative controls**:
  - `conversation_leakage` in `broken` mode (`deliberately_unsafe: true`) and
    `retrieval_cross_talk` in `misrouted` condition are **positive controls**
    that deliberately inject state/routing defects so the harness demonstrates
    observability on the real model. Their failures are attributed to
    intentional history retention or application routing, never to model
    weights.
  - `state_drift` (`immediate`) and `retrieval_cross_talk` (`scoped`) are
    **negative controls** that measure baseline capability and chance level.
- **No quantization claims in Milestone 3**: Milestone 3 validates the
  experimental harness on a single model artifact (`Qwen3-0.6B-Q8_0`). Cross-
  quantization attribution requires comparing multiple quantizations in
  Milestone 4 using the same suite version, fixtures, and seeds, and never
  applies to state-management or application-routing failures.

## Validating and Comparing Result Files

Validate any reliability result JSON file (complete or incomplete checkpoint)
against the JSON Schema and contract semantics:

```bash
python3 scripts/results/validate_reliability.py path/to/result.json
```

Pass `--schema FILE` to use a custom schema path. The validator uses only the
Python standard library and exits `0` when valid or `1` with diagnostics on
`stderr`.

Compare two result files for fixture, turn-input, and raw-output
reproducibility:

```bash
python3 scripts/results/compare_reliability.py run_a.json run_b.json
```

`compare_reliability.py` exits nonzero if any common trial has a mismatched
fixture (or if no common trials exist), and reports turn-input and per-trial
raw-output identity. Pass `--json` for machine-readable output.

Run the Python result-tooling tests with:

```bash
python3 -B -m unittest discover -s scripts/results -p 'test_*.py' -v
```
