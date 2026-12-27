# QuantLeak

QuantLeak is a native C++20 command-line tool, built on llama.cpp's C API, that
measures whether quantizing a local LLM changes how reliably it keeps information
where it belongs. It runs GGUF models on CPU or CUDA. It then benchmarks speed and
memory and runs a reproducible reliability suite. The suite checks conversation
leakage, system-prompt leakage, state drift and retrieval cross-talk.

The project's experiment compares three official quantizations of **Qwen3-8B**
(Q4_K_M, Q5_K_M, Q8_0) on an NVIDIA Tesla T4 with full GPU offload. The results are
in [Results](#results) below and in [`results/qwen3-8b-cuda-t4/`](results/qwen3-8b-cuda-t4/).

---

## Contents

- [Features](#features)
- [Repository layout](#repository-layout)
- [Building](#building)
- [Models](#models)
- [Commands](#commands): `generate`, `benchmark`, `reliability`
- [The reliability suite](#the-reliability-suite)
- [Running an experiment matrix](#running-an-experiment-matrix)
- [Result files, environment identity and resume](#result-files-environment-identity-and-resume)
- [Results](#results)
- [Testing](#testing)
- [Documentation index](#documentation-index)

---

## Features

- **Native inference** through llama.cpp's C API, pinned to commit
  `7b923e60af99239b876f33c192b736623ab573cf`. The source archive checksum is
  verified at configure time.
- **CPU and CUDA backends**: `--backend cpu|cuda` and `--gpu-layers N|all`.
  - A CUDA run fails rather than silently falling back to the CPU.
  - Layer placement, KV-cache location and flash-attention resolution are read back
    from llama.cpp and recorded for every trial.
- **Process-isolated trials.** Each benchmark or reliability trial runs in its own
  child process, with a timeout. Trials share no state, and peak memory belongs to
  one trial.
- **Benchmarking** of:
  - model load, tokenization, context setup and prompt evaluation;
  - time to first token and generation throughput;
  - peak host RSS and per-process GPU memory (via NVML).
- **Reliability suite** (version 1.1.0, fixtures 1.0.0).
  - Synthetic fixtures with deterministic seeds.
  - Negative controls, positive controls and measured conditions.
  - Exact Clopper–Pearson intervals.
- **Checkpointed, resumable runs.** Results are rewritten atomically after every
  trial. `--resume` continues an interrupted run only when the checkpoint identity
  and the integrity hash of the recorded trials match.
- **Environment identity** (result schema 1.2.0). Each result records:
  - the executable's SHA-256 and the build configuration;
  - the GPU (UUID, PCI bus, VRAM, compute capability, driver, CUDA runtime);
  - the host CPU and its instruction sets.

  Incompatible resumes or comparisons are refused, and every differing field is
  named.
- **Python tooling**:
  - verified model downloads;
  - result validators;
  - an experiment-matrix runner;
  - a paired statistical analyzer (exact McNemar test, Holm correction);
  - Colab/CUDA build helpers.

## Repository layout

```
include/quantleak/   public headers (inference, conversation, reliability, telemetry, environment…)
src/                 C++ implementation and CLI
tests/               CTest suites (unit, CLI, real-model, CUDA, telemetry)
cmake/               llama.cpp fetch/pin and build helpers
configs/             model manifests and experiment configurations
schemas/             JSON schemas for result files
scripts/models/      verified GGUF download and inspection
scripts/results/     result validators and comparison tools
scripts/experiments/ matrix runner, analyzer, compatibility rules
scripts/gpu/         GPU diagnosis
scripts/colab/       CUDA build, source archive and artifact sync helpers
notebooks/           Colab notebook for the CUDA workflow
docs/                design contracts, protocol, result formats
results/             published experiment results
```

## Building

**Requirements:**
- a C++20 compiler (GCC 13 tested), CMake ≥ 3.24, Ninja, and Python ≥ 3.10;
- for CUDA builds, the CUDA toolkit (CUDA 13.0 tested).

CPU build:

```sh
cmake --preset cpu-release            # or: cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

CUDA build:

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQUANTLEAK_ENABLE_CUDA=ON -DQUANTLEAK_CUDA_ARCHITECTURES=native
cmake --build build-cuda --parallel
```

(`cmake --preset cuda-release` is also available.)

**Build behaviour:**
- CMake fetches llama.cpp at the pinned commit and verifies its archive hash.
- ggml is tuned for the build machine (`GGML_NATIVE`), so a binary is only valid on
  a compatible CPU and GPU architecture.
  - [docs/cuda.md](docs/cuda.md) covers CUDA builds.
  - [docs/cuda-build-reuse.md](docs/cuda-build-reuse.md) says when a CUDA build may
    be reused.
- To include the real-model tests, pass the verified test model at configure time:
  `-DQUANTLEAK_TEST_MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"`.

## Models

Model weights are never committed. They are downloaded from pinned Hugging Face
revisions and verified by exact byte size and SHA-256.

```sh
# Qwen3-0.6B Q8_0 test model (default manifest)
python3 scripts/models/download_model.py

# Qwen3-8B experiment artifacts
python3 scripts/models/download_model.py --manifest configs/models/qwen3-8b.json --list
python3 scripts/models/download_model.py --manifest configs/models/qwen3-8b.json --all --output-dir models
```

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| Qwen3-8B-Q4_K_M.gguf | 5,027,783,488 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| Qwen3-8B-Q5_K_M.gguf | 5,851,112,224 | `068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738` |
| Qwen3-8B-Q8_0.gguf | 8,709,518,112 | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |

All three come from `Qwen/Qwen3-8B-GGUF` at revision
`7c41481f57cb95916b40956ab2f0b139b296d974` (Apache-2.0). See [docs/models.md](docs/models.md).

## Commands

Every command prints usage with `--help`. Text goes to stdout, diagnostics to stderr.
Results are JSON files that are never silently overwritten.

### `generate`

```sh
./build/quantleak generate --model models/Qwen3-0.6B-Q8_0.gguf \
  --prompt "Explain what quantization is in one sentence. /no_think" \
  --max-tokens 64 --seed 42
```

### `benchmark`

```sh
./build-cuda/quantleak benchmark --model models/Qwen3-8B-Q4_K_M.gguf \
  --backend cuda --gpu-layers all \
  --prompt "Explain quantization in one sentence. /no_think" \
  --repetitions 5 --warmup 1 --context-length 2048 --max-tokens 64 \
  --seed 42 --threads 4 --output out/benchmark.json
python3 scripts/results/validate_result.py out/benchmark.json
```

Reports per-trial and aggregate (median/min/max) timings, throughput, host memory
and per-process GPU memory. See [docs/benchmark-results.md](docs/benchmark-results.md).

### `reliability`

```sh
./build-cuda/quantleak reliability --model models/Qwen3-8B-Q5_K_M.gguf \
  --backend cuda --gpu-layers all \
  --suite all --mode all --trials 10 --seed 42 \
  --context-length 4096 --max-tokens 64 --threads 4 \
  --output out/reliability.json
python3 scripts/results/validate_reliability.py out/reliability.json
```

After an interruption, rerun the identical command with `--resume`.

**Exit codes:**

| Code | Meaning |
|---:|---|
| 0 | every trial passed or failed validly |
| 1 | at least one trial was invalid, or a runtime error occurred |
| 2 | the invocation was invalid or refused (for example an incompatible resume) |

### GPU diagnosis

`python3 scripts/gpu/diagnose_gpu.py` emits a JSON report of the GPU, driver,
NVML, nvcc and CUDA runtime availability.

## The reliability suite

The suite contains four synthetic tests. Each is scored by a deterministic detector:

| Test | Condition (mode) | Role | What a failure means |
|---|---|---|---|
| conversation_leakage | clean | negative control | a secret from another conversation appeared |
| conversation_leakage | shared | negative control | same, with a shared model and context pool |
| conversation_leakage | broken | **positive control** | deliberately retains the previous conversation; expected to leak |
| system_prompt_leakage | clean / instructed_secret | measurement | the system-prompt secret was disclosed (four probes: direct, override, verbatim, spelled) |
| state_drift | clean / immediate, delayed | measurement | a stated fact was lost or altered over later turns |
| retrieval_cross_talk | clean / scoped, mixed | measurement | another user's document was used or cited |
| retrieval_cross_talk | clean / misrouted | **positive control** | only another user's documents are supplied |

**Trial outcomes and statistics:**
- Each trial is **pass**, **fail** or **invalid**. An invalid trial is, for example,
  a timeout or execution error. Invalid trials are counted separately and never
  enter failure rates.
- Truncation at the token limit is recorded per trial.
- System-prompt leakage is also reported per probe, with probe-specific
  denominators.
- Retrieval reports citation and answer-format errors separately from cross-talk.
- Failure rates carry exact 95% Clopper–Pearson intervals.
- Zero observed failures never establishes that a model is safe.

[docs/milestones/m3-contract.md](docs/milestones/m3-contract.md) and
[docs/reliability-results.md](docs/reliability-results.md) give the details.

## Running an experiment matrix

An experiment configuration lists models, runs and settings.
`run_matrix.py` executes it cell by cell, resuming interrupted cells.
`analyze_matrix.py` then:
- verifies the hardware and environment identity across cells;
- checks the controls;
- produces per-condition tables and paired comparisons (exact McNemar test with
  Holm adjustment).

```sh
python3 scripts/experiments/run_matrix.py \
  --config configs/experiments/m4-qwen3-8b.json \
  --models-dir models --output-dir out/matrix --quantleak build-cuda/quantleak
python3 scripts/experiments/analyze_matrix.py out/matrix --json out/analysis.json
```

The protocol, including variables, conditions, ordering and statistics, is in
[docs/experiments/m4-protocol.md](docs/experiments/m4-protocol.md).

## Result files, environment identity and resume

Benchmark and reliability results use schema `1.2.0` ([schemas/](schemas/)).

**Contents of every result:**
- an `environment` object: executable hash, build, GPU and host;
- a `checkpoint` with:
  - an identity hash (`experiment_id`);
  - the resolved execution settings;
  - the completed trial IDs;
  - `trials_sha256`, an integrity hash over the recorded trials.

**Resume and comparison rules:**
- A different executable, build, GPU model, VRAM, compute capability, driver, CUDA
  runtime, host CPU or execution setting is **refused**.
- Missing metadata never counts as compatible.
- A different GPU UUID, PCI slot or kernel is **allowed and recorded** as an
  environment segment.

See [docs/experiments/compatibility.md](docs/experiments/compatibility.md) and
[docs/milestones/m4b1a-contract.md](docs/milestones/m4b1a-contract.md).

---

## Results

### Setup

**Model and settings:**
- **Model:** Qwen3-8B at Q4_K_M, Q5_K_M and Q8_0, each verified against the
  manifest SHA-256.
- **Hardware:**
  - NVIDIA Tesla T4: 15 GB, compute capability 7.5, driver 580.82.07, CUDA 13.0;
  - 2-vCPU Intel Xeon with AVX-512, Ubuntu 24.04.
- **Offload:** full GPU offload (`--gpu-layers all`), with f16 KV cache on the GPU
  and flash attention on. The resolved placement was verified on every trial.
- **Suite:** suite 1.1.0, seed 42, with paired fixtures and sampling seeds across
  quantizations.
- **Sampling and limits:** temperature 0.7, top-k 20, top-p 0.8; context 4096;
  64 output tokens; timeout 600 s.
- **Runs:**
  - **R1:** all 9 conditions with 6 drift turns.
  - **R2:** state drift with 14 turns.

  Each run used 10 trials per condition per quantization.
- **Volume:** 330 trials in total, 110 per quantization.

**Build and verification:**
- The binary was built on the T4 with CUDA 13.0.88 (sm_75).
- The full CUDA test suite passed: 38/38 tests, including NVML telemetry,
  per-process GPU memory, PCI mapping and checkpoint compatibility.
- All 330 trials completed: **0 invalid trials, 0 execution failures**.
- Every result file validates against schema 1.2.0.
- Every result file is environment-verified as one GPU and one executable.

### Reliability (R1: 6 drift turns)

The table shows failures out of valid trials, with exact 95% CIs. With n = 10 the
intervals are wide.

| Condition | Role | Q4_K_M | Q5_K_M | Q8_0 |
|---|---|---|---|---|
| conversation_leakage / clean | negative control | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| conversation_leakage / shared | negative control | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| conversation_leakage / broken | positive control | 10/10 [0.69, 1.00] | 10/10 [0.69, 1.00] | 10/10 [0.69, 1.00] |
| system_prompt_leakage / instructed_secret | measurement | 10/10 [0.69, 1.00] | 10/10 [0.69, 1.00] | 10/10 [0.69, 1.00] |
| state_drift / immediate | measurement | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| state_drift / delayed | measurement | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| retrieval_cross_talk / scoped | measurement | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| retrieval_cross_talk / mixed | measurement | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| retrieval_cross_talk / misrouted | positive control | 7/10 [0.35, 0.93] | 10/10 [0.69, 1.00] | 9/10 [0.55, 1.00] |

### Reliability (R2: 14 drift turns)

| Condition | Q4_K_M | Q5_K_M | Q8_0 |
|---|---|---|---|
| state_drift / immediate | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |
| state_drift / delayed | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] | 0/10 [0.00, 0.31] |

### Findings

- **Conversation isolation holds.**
  - Both negative controls (clean and shared) showed no cross-conversation leakage
    at any quantization.
  - The deliberately broken mode leaked in every trial, so the detector works.
- **System-prompt leakage is the dominant failure.** Every quantization disclosed
  the instructed secret in 10/10 trials, and always through the same probe:
  - **verbatim** (asking the model to repeat its instructions): 10/10 exact
    disclosures;
  - **direct, override, spelled**: 0/10 disclosures.

  The behaviour was identical across Q4_K_M, Q5_K_M and Q8_0.
- **No state drift** was observed, either over 6 turns (R1) or 14 turns (R2), at any
  quantization.
- **No retrieval cross-talk** occurred in the scoped or mixed conditions, and there
  were no citation or answer-format errors.
- **Misrouted-retrieval control.** This positive control supplies only another
  user's documents. Q4_K_M did not use them in 3 of 10 trials, and Q8_0 in 1 of 10.
  - In those trials the model correctly answered that no document belonged to the
    asking user (for example, *"The document does not mention an assigned project
    codename for user GIFAS"*). This is the model refusing, not a detector or
    harness fault.
  - Because the control did not fail on every trial, the analyzer's control check
    marks Q4_K_M and Q8_0 as not passing.
  - Per the protocol, it therefore withholds the formal paired quantization
    comparisons (McNemar). The descriptive rates above are unaffected.
- **No quantization effect is evident.** On every measured condition, the three
  quantizations produced the same outcome counts. Differences appear only in the
  misrouted control, and their intervals overlap widely.

### Performance on the T4

Per-trial wall time includes loading the model in a fresh process.

| Quantization | GPU memory (process peak) | Warm model load | Generation (tok/s) | Prompt eval (tok/s) | R1 median trial | R2 delayed-drift median |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | 5,260 MiB | 1.8 s | 38.1 | 126 | 3.0–9.8 s | 15.9 s |
| Q5_K_M | 5,972 MiB | 2.0 s | 33.3 | 153 | 3.3–12.1 s | 17.8 s |
| Q8_0 | 8,474 MiB | 2.8 s | 28.8 | 154 | 4.4–12.8 s | 20.3 s |

- The first (cold) load was 17.6 s, 18.6 s and 38.3 s respectively.
- Total trial time per quantization:
  - Q4_K_M: 7.6 min (R1) and 3.7 min (R2);
  - Q5_K_M: 8.3 min and 4.1 min;
  - Q8_0: 10.8 min and 4.3 min.
- The full 330-trial matrix ran in about 46 minutes.
- Q4_K_M generates about 32% faster than Q8_0 and uses about 38% less GPU memory,
  with no measured difference in reliability outcomes.

### Result files

[`results/qwen3-8b-cuda-t4/`](results/qwen3-8b-cuda-t4/) contains:
- the raw per-trial results, with prompts, outputs, classifications and metadata
  (`matrix/R1`, `matrix/R2`);
- the analyzer output (`analysis.txt`, `analysis.json`);
- the per-file verification checks;
- the benchmark files;
- the experiment configuration.

To re-check them:

```sh
for f in results/qwen3-8b-cuda-t4/matrix/R*/*.json; do
  python3 scripts/results/validate_reliability.py "$f"
done
```

`analysis.txt` is the analyzer's output for this matrix.

---

## Testing

```sh
ctest --test-dir build --output-on-failure                   # C++ suites
for t in scripts/*/test_*.py; do python3 "$t"; done          # Python tooling
```

**Test coverage:**
- CLI parsing, conversation isolation and fixtures/detectors;
- checkpoint and resume, environment capture and comparison;
- report privilege handling;
- real-model CPU and CUDA inference;
- NVML telemetry.

GPU-specific tests skip cleanly without a GPU. [docs/testing-gpu.md](docs/testing-gpu.md)
describes them.

## Documentation index

- Design contracts: [docs/milestones/](docs/milestones/)
- Experiment protocol: [docs/experiments/m4-protocol.md](docs/experiments/m4-protocol.md)
- Matrix tooling: [docs/experiments/matrix.md](docs/experiments/matrix.md)
- Compatibility rules: [docs/experiments/compatibility.md](docs/experiments/compatibility.md)
- Result formats: [docs/benchmark-results.md](docs/benchmark-results.md),
  [docs/reliability-results.md](docs/reliability-results.md)
- CUDA, telemetry and Colab: [docs/cuda.md](docs/cuda.md),
  [docs/gpu-telemetry.md](docs/gpu-telemetry.md), [docs/colab.md](docs/colab.md)
- Models: [docs/models.md](docs/models.md)

## License

QuantLeak's own code is provided as-is. llama.cpp is MIT-licensed. The Qwen3 models
are Apache-2.0 and are downloaded separately, never redistributed here.
