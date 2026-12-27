# Environment compatibility

Matrix analysis compares each loaded cell with a reference cell using the M4B.1a Amendment A1 fingerprint and resolved execution. The reference is the first loaded cell for the requested reference model, or the first loaded cell when no model is specified. Model hashes intentionally differ and are not compared. Suite, fixture, configuration, checkpoint identity, execution placement and trial matching remain separate pairing checks.

Strict fields include fingerprint version, executable status and SHA-256, all specified build fields, GPU status, device, model, memory, compute capability, driver and CUDA versions, host architecture, CPU and CPU counts, and the resolved execution fields. A strict value must be present, non-null and equal; `not_applicable` matches itself. A status other than `available` or `not_applicable` is unavailable. Missing sections are reported once without descending into them. Missing, unavailable and different values prevent pooling, even when both cells have the same missing metadata. Each offending cell and field is printed, for example:

```text
R1/b: environment.gpu.name: recorded "Tesla T4", current "NVIDIA L4" (different)
```

GPU UUID, PCI bus ID and NVML index, plus host memory, OS and kernel, are recorded-change fields. Differences are allowed and appear with both values in the JSON and Markdown reports. Informational detail and executable size are not compared. Thus different GPU models, driver or CUDA runtime versions, executable hashes, and resolved execution settings cannot be pooled; changing only GPU UUID can be pooled and is reported.

Results with schema 1.0.0 or 1.1.0 and no environment require `--allow-legacy-unverified`. The entire analysis must be legacy; mixing with newer results is refused. The report marks `hardware_verified: false`. A 1.2.0 result missing metadata is refused rather than treated as legacy. The matrix runner refuses to resume old results or results without checkpoint environment identity: start a new output directory. Existing result files are read without modification by analysis.

The Python tests use CPU-only fakes and the shared comparison cases. Real 1.2.0 CPU output from the binary is checked end to end by the `environment_matrix_reader_real_model` ctest (validators, this comparator, `analyze_matrix.py` and resume refusal). A real CUDA GPU is still needed to validate GPU-to-NVML mapping, actual driver/runtime and compute capability capture, and resume and pooling across real GPU invocations; no real-GPU validation is claimed by these tests.
