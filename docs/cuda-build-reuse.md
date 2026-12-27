# Reusing a CUDA Build Across Colab Runtimes

Status: recommendation (M4B.1a). No binary cache exists, and none may be used unless the
procedure below is followed. Source: Worker C investigation of the pinned llama.cpp build
files and the M4B.1 evidence (`artifacts/m4b1/`).

## 1. What M4B.1 retained

Nothing reusable. The run-2 executable was hashed
(`402be0be24f7d184c3fc6987b7bcff570d915207636d344910aeabac88cb0ee7`, 66,887,776 B) but not
retrieved; the evidence bundle holds logs and results only. M4B.1a also changes C++
sources, so that binary would be stale anyway. **The next GPU milestone needs one CUDA
build** (about 70 minutes on a 2-vCPU T4 runtime).

Rebuilding the same commit is not guaranteed to reproduce the same executable SHA-256, and
`environment.executable.sha256` is a strict resume field
(`docs/milestones/m4b1a-contract.md` section 5). Retrieve the verified bundle below as soon
as the build finishes, so a lost runtime does not make its checkpoint unresumable.

## 2. Linking model

- QuantLeak, llama and ggml are static archives linked into one executable
  (`BUILD_SHARED_LIBS=OFF`, `GGML_BACKEND_DL=OFF`, `GGML_STATIC=OFF`).
- Dynamic dependencies: `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` (toolkit);
  `libcuda.so.1` (driver; VMM APIs); `libgomp.so.1` (OpenMP); `libstdc++`, `libgcc_s`,
  glibc. `libnvidia-ml.so.1` is `dlopen`ed at run time for telemetry.
- `GGML_STATIC=ON` is unsuitable on Linux: it adds a global `-static`, incompatible with the
  driver libraries.

Record on every runtime that builds or reuses a binary:

```bash
ldd quantleak
readelf -d quantleak | grep -E 'NEEDED|RPATH|RUNPATH'
objdump -p quantleak | grep -E 'NEEDED|GLIBC|GLIBCXX'
for l in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do p=$(ldd quantleak | awk -v l=$l '$1==l{print $3}'); realpath "$p"; sha256sum "$(realpath "$p")"; done
```

## 3. Compatibility limits of the M4B.1-style build

| Aspect | Build setting | Consequence |
| --- | --- | --- |
| GPU | `CMAKE_CUDA_ARCHITECTURES=75-real` (SASS only, no PTX) | Runs only on compute capability 7.5 (Tesla T4). L4 (8.9), A100 (8.0) and others fail to find kernels. |
| CUDA | nvcc 13.0.88, CUDA 13 SONAMEs | Needs a driver supporting CUDA ≥ 13.0 (R580+); the strict fingerprint additionally requires identical driver and runtime versions for resume and pooling. |
| CPU | `GGML_NATIVE=ON` → `-march=native` on an AVX-512 Xeon | May crash (`SIGILL`) on a host CPU without AVX-512 whenever CPU kernels run. `host.cpu_model` and `build.ggml_system_info` are strict, so such hosts are already refused. |
| Libraries | glibc 2.39 / GCC 13.3 (Ubuntu 24.04.5) | Target must provide equal or newer glibc/libstdc++. |

Options for wider CPU portability (decide before a build, never mid-experiment, because any
flag change alters the executable and therefore the experiment identity):
`GGML_NATIVE=OFF` (AVX2-class baseline, single static binary), or
`GGML_CPU_ALL_VARIANTS=ON` with `GGML_BACKEND_DL=ON` and shared libraries (runtime CPU
dispatch, about 15 shared libraries to package). For fully offloaded CUDA runs the CPU
kernel choice has little performance impact.

## 4. Verified bundle (recommended)

Contents of `quantleak-bin-<short-sha>-sm75-cuda<version>.tar.gz` (+ `.sha256`):

- `bin/quantleak`;
- `BUILD_MANIFEST.json`: source commit and `dirty=false`, llama.cpp revision, CMake flags and
  the filtered cache (`BUILD_SHARED_LIBS`, `GGML_*`, resolved CUDA architectures), nvcc/gcc/
  cmake/ninja versions, build host OS, glibc, CPU flags, GPU, driver, the `ldd`/`readelf`/
  `objdump` captures above, and per-file SHA-256.

Rely on the Colab image's CUDA libraries (bundle about 25–35 MB compressed). Bundling
`libcudart`/`libcublas`/`libcublasLt` would add roughly 250–380 MB compressed and still
cannot remove the driver/CPU constraints. Never bundle `libcuda.so.1`, `libnvidia-ml.so.1`
or glibc.

## 5. Verification before any reuse

1. Archive SHA-256 and per-file SHA-256 against the manifest; reject unsafe paths and model
   weights (as `scripts/colab/verify_source_archive.sh` does).
2. `scripts/gpu/diagnose_gpu.py`, `lscpu`, `ldd --version`: GPU is Tesla T4 (7.5), driver and
   CUDA versions equal the manifest, CPU flags include every compiled ISA extension.
3. `ldd bin/quantleak` has no `not found`; library targets match the manifest.
4. `bin/quantleak --help` exits 0 (does not prove CPU-kernel safety).
5. Real-model CUDA smoke benchmark on the verified Qwen3-0.6B-Q8_0 with `--backend cuda
   --gpu-layers all`: schema-valid result, `offload: full`, `kv_cache_offloaded: true`,
   nonzero CUDA0 model buffer, and `environment.executable.sha256` equal to the manifest.

Reuse is forbidden, and a rebuild is required, when the source commit, dirty state,
llama.cpp revision or any build option changes; when any check above fails; when the GPU is
not compute capability 7.5; or when the CUDA SONAME, driver, glibc or CPU ISA no longer
match. The environment fingerprint will refuse resume and pooling across such changes in
any case.

## 6. Limitations

Colab image updates can change the driver or CUDA runtime between sessions; a reused binary
may still run, but strict fingerprint checks will refuse to resume or pool across the change,
as intended. The procedure has not yet been exercised on a GPU runtime.
