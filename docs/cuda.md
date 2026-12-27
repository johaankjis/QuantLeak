# CPU and CUDA execution

> **CUDA execution has not been validated on hardware in Milestone 4A.** No
> CUDA build has been compiled and no model has run on a GPU. The CUDA code
> paths were read, and their pure parts (log parsing, the placement decision,
> the llama.cpp parameters) were tested without a GPU. Hardware validation is
> the first task of Milestone 4B.

The semantics are normative in
[the Milestone 4A contract](milestones/m4a-contract.md), section 2.

## CPU build

Needs a C++20 compiler, CMake 3.24 or later and Ninja. It needs no CUDA
toolkit, driver or header.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel 4
ctest --preset cpu-release
./build-cpu-release/quantleak generate \
  --model models/Qwen3-0.6B-Q8_0.gguf --prompt "Hello" --backend cpu
```

`--backend cpu` is the default. To add the real-model tests, configure with
`-DQUANTLEAK_TEST_MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"`.

## CUDA build

Also needs the NVIDIA CUDA Toolkit, with `nvcc` on `PATH` or
`CUDAToolkit_ROOT` set, and a host compiler that toolkit version supports.
Running needs an NVIDIA driver and GPU. On the machine with the GPU:

```sh
cmake --preset cuda-release \
  -DQUANTLEAK_TEST_MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"
cmake --build --preset cuda-release --parallel "$(nproc)"
ctest --preset cuda-release
./build-cuda-release/quantleak generate \
  --model models/Qwen3-0.6B-Q8_0.gguf --prompt "Hello" \
  --backend cuda --gpu-layers all
```

Without the preset:

```sh
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DQUANTLEAK_ENABLE_CUDA=ON -DQUANTLEAK_CUDA_ARCHITECTURES=native
```

Configuration stops with an error when the toolkit is missing. A CUDA build
contains both backends, and still uses the CPU unless `--backend cuda` is given.

| Setting | Value |
| --- | --- |
| `QUANTLEAK_ENABLE_CUDA` | `OFF` by default |
| `QUANTLEAK_CUDA_ARCHITECTURES` | sets `CMAKE_CUDA_ARCHITECTURES`; empty leaves llama.cpp's default |
| `GGML_CUDA_NCCL` | `OFF`, single GPU only |
| `GGML_CUDA_FA` | `ON`, flash attention kernels |
| `GGML_CUDA_GRAPHS` | llama.cpp's default |

`native` builds for the GPUs present at configure time, so it works only on a
machine with a GPU. To build elsewhere, name the architectures, for example
`-DQUANTLEAK_CUDA_ARCHITECTURES="75;80;89"`.

## Google Colab

Select a GPU runtime before building. Build with `native`, and rebuild from an
empty build directory when Colab assigns a different GPU type.

| GPU | Architecture | Memory | Note |
| --- | --- | --- | --- |
| T4 | 75 | 16 GB | the tightest fit; use a smaller context or `--gpu-layers N` if a load runs out of memory |
| L4 | 89 | 24 GB | |
| A100 | 80 | 40 GB or more | |

Usable memory is lower than the nominal size. Before building, check:

```sh
nvidia-smi
nvcc --version || ls /usr/local/cuda/bin/nvcc
cmake --version   # 3.24 or later
ninja --version
```

If `nvcc` exists but is not found, add `/usr/local/cuda/bin` to `PATH`.

## Options

| Option | Meaning |
| --- | --- |
| `--backend cpu` | no weights, operations or KV cache on a GPU, also in a CUDA build |
| `--backend cuda` | device 0, single GPU |
| `--gpu-layers all` | every layer (the default with `cuda`) |
| `--gpu-layers N` | N layers, 1 to 4096; more than the model has means all |

llama.cpp counts the output layer, so a model with 28 layers has 29 offloadable
ones, and the output layer is offloaded first. Each layer's KV cache stays with
its layer: `--gpu-layers 1` offloads only the output layer and leaves the whole
KV cache in host memory.

## What is verified at run time

With `--backend cuda`:

1. A CUDA device must exist, otherwise inference fails with `BackendUnavailable`.
2. After the model loads, llama.cpp's log line `offloaded X/Y layers to GPU` is
   read. The load is accepted only if `X >= 1` and `X` equals the smaller of the
   requested count and `Y`, or `Y` for `all`. A different count, or no such
   line, fails with `OffloadVerificationFailed`. There is no fallback to the CPU.

The result records the evidence as `execution.offload_evidence`. These parts
corroborate the placement and never decide it: the layers that the load log
assigns to the device, the size of the device's model buffer, and the device's
free memory before and after the load. Other processes also change free memory.

The pinned llama.cpp computes `X` from the requested layer count, so the line
shows that the load accepted the request and finished placing layers. It does
not measure GPU activity. The layer assignments and the model buffer size are
the more direct signs of where the weights went, so check them in the first
hardware run.

Recorded per context:

- `kv_cache_offloaded`: true when llama.cpp reported a KV buffer on the device.
  With partial offload, part of the cache is still in host memory.
- `flash_attention_resolved`: what llama.cpp chose for `auto`, or null when it
  did not say.

With `--backend cpu`, the model loads with zero GPU layers and an empty device
list, and the load fails if llama.cpp nevertheless reports an offloaded layer.
