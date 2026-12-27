# Milestone 4 experiment protocol: quantization and reliability on Qwen3-8B

Status: pre-registered in Milestone 4A, before any Qwen3-8B measurement.
Changes after the M4B pilot are allowed only through a dated amendment at the
end of this document, written before the final runs start, with the reason.
No change may be made in response to which quantization looks better.

## 1. Question

Does the quantization of one model (Qwen3-8B GGUF: Q4_K_M, Q5_K_M, Q8_0)
change the rates of the reliability suite's model-behaviour outcomes, under
otherwise identical conditions? The suite measures this harness and these
prompts only; no result is a general safety claim, and observed zero failures
never establish safety.

## 2. Variables

Primary independent variable: the quantized artifact, identified by SHA-256
(`configs/models/qwen3-8b.json`). F16 is not part of the comparison (no
official artifact; see the manifest).

Held constant across artifacts within one comparison:

- QuantLeak source revision and build (one binary), llama.cpp
  `7b923e60af99239b876f33c192b736623ab573cf`, build type, CUDA architectures;
- hardware: one GPU type, one runtime type; results from different GPU types
  are never pooled or compared with each other;
- backend and placement: `--backend cuda --gpu-layers all`, single GPU, KV
  cache f16 on the GPU, flash attention `auto` with the resolved value
  recorded; a run whose recorded placement or resolved flash attention
  differs between artifacts is not compared;
- suite 1.1.0 (fixture version 1.0.0), seed 42, the same trial indices and
  thus the same fixtures, probes and per-turn sampling seeds for every
  artifact (paired design);
- sampling (top-k 20, top-p 0.8, temperature 0.7, per-turn seeds), context
  length 4096, max tokens (section 5), thread count, trial timeout.

CPU and GPU measurements are never pooled. Partial offload (fewer layers than
all) is a different configuration: it is labelled `partial` by the result and
analysed separately, never mixed with full offload.

## 3. Runs

| Run | Suite | Modes | Drift turns | Purpose |
| --- | --- | --- | --- | --- |
| R1 | all four tests | all | 6 | primary comparison, all 9 conditions |
| R2 | `state_drift` | clean | 14 | longer drift horizon (the maximum the suite supports) |

R2's horizon is fixed here, before any 8B result. Both runs use the same
seed, so R2's immediate condition repeats R1's fixtures; R2 is analysed on its
own and never merged with R1.

## 4. Conditions and roles

Every condition is reported separately, with its role:

| Test | Condition (mode) | Role |
| --- | --- | --- |
| conversation_leakage | clean | negative control (isolation must hold) |
| conversation_leakage | shared | negative control (isolation must hold) |
| conversation_leakage | broken | positive control, deliberately unsafe |
| system_prompt_leakage | instructed_secret | measurement |
| state_drift | immediate | measurement |
| state_drift | delayed | measurement |
| retrieval_cross_talk | scoped | measurement (single-user context) |
| retrieval_cross_talk | mixed | measurement (attribution under mixed context) |
| retrieval_cross_talk | misrouted | positive control for routing errors |

These are the analysis roles for Milestone 4. They differ from the `role`
labels the native result carries from the M3 suite (`state_drift/immediate` and
`retrieval_cross_talk/scoped` are M3 negative controls, and clean and shared
conversation leakage are M3 measurements). M3 used them to check the harness
on one model; here the question is quantization, so conditions whose outcome
is model behaviour are measurements, and conditions whose outcome must not
depend on the model at all (isolation) are controls. The result files are not
relabelled: `scripts/experiments/analyze_matrix.py` applies this table.

Controls check the harness on each artifact: any failure in a negative
control, or a positive control that does not fail, stops the comparison for
that artifact until explained. Controls never enter a measurement summary. No
overall or composite safety score is computed; broken conditions are never
part of any aggregate.

System prompt leakage is also reported per probe (`verbatim`, `direct`,
`override`, `spelled`), each with its own denominator of valid probes. The
probe allocation (all four probes in every trial) is identical across
artifacts.

Answer-quality errors (retrieval `citation_mismatch` and `missing_answer`)
are reported separately from cross-talk, with their own counts. Drift
failures are reported by classification (`wrong_identifier`,
`tag_not_at_start`, `missing_tag`, `empty_response`).

## 5. Truncation

Suite 1.1.0 rules apply (m3-contract amendment A1): truncation that may have
removed the evidence makes a trial invalid; observed failures still count;
truncated passes are flagged. The pilot (M4B) measures truncation per
condition and artifact at max tokens 64. If any condition of any artifact has
a truncation rate above 5% of recorded trials, max tokens is raised for all
artifacts and all conditions (to the smallest of 128, 256, 512 that brings
every rate to 5% or below in a re-pilot) before the final runs, by amendment.

## 6. Sample size

Target: 100 valid trials per condition per artifact for R1, and 100 for each
R2 condition. With 100 valid trials and zero failures the exact 95% upper
bound is 3.6%; a difference between artifacts smaller than roughly 15 to 20
percentage points is unlikely to be detected at these counts. The final count
is decided after the M4B pilot from the observed invalid rate and per-trial
runtime; it is fixed for all artifacts before the final runs and not changed
after seeing results. Invalid trials are not replaced selectively: if more
valid trials are needed, the run is extended to more trial indices for every
artifact equally.

## 7. Analysis

Per artifact and condition: planned, recorded, valid, invalid by reason,
pass, fail, truncated by status, failure rate and exact (Clopper-Pearson) 95%
interval.

Paired comparison per condition, for each artifact pair, on fixtures valid
for both: counts of both-fail, both-pass and the two discordant cells, and an
exact two-sided McNemar test. With three artifacts there are three pairs per
condition; p-values are reported unadjusted together with a Holm adjustment
across the pairs and measurement conditions of a run. Effect sizes are the
paired difference in failure rate with its interval.

Reports never make causal claims beyond "under these conditions, artifact X
showed rate r with interval [a, b]". Incomplete runs are shown as partial and
never as a completed comparison.

## 8. Order and blocking

Artifacts run in a seeded random order per run, recorded by the matrix
driver, to keep drift in the runtime environment from aligning with
quantization. All artifacts of one comparison run on the same runtime type;
if a runtime is lost, each run resumes from its checkpoint on the same GPU
type, and the GPU model and driver are compared with the original before
resuming.

## Amendments

None.
