include(FetchContent)

set(LLAMA_BUILD_IS_DEV OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(LLAMA_BUILD_SERVER OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_TOOLS OFF)
set(LLAMA_OPENSSL OFF)
set(GGML_METAL OFF)
set(GGML_BLAS OFF)
set(GGML_CUDA ${QUANTLEAK_ENABLE_CUDA})

set(QUANTLEAK_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures to build for, e.g. native or 75;80;89 (empty: llama.cpp's default)")
if(QUANTLEAK_ENABLE_CUDA)
    # Fail before llama.cpp is downloaded or configured.
    find_package(CUDAToolkit QUIET)
    if(NOT CUDAToolkit_FOUND)
        message(FATAL_ERROR
            "QUANTLEAK_ENABLE_CUDA=ON requires the NVIDIA CUDA Toolkit, which was not found. "
            "Install it and put nvcc on PATH or set CUDAToolkit_ROOT, or configure with "
            "-DQUANTLEAK_ENABLE_CUDA=OFF for a CPU-only build. See docs/cuda.md.")
    endif()
    message(STATUS "CUDA Toolkit ${CUDAToolkit_VERSION}: ${CUDAToolkit_BIN_DIR}")
    if(QUANTLEAK_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "${QUANTLEAK_CUDA_ARCHITECTURES}")
    endif()
    set(GGML_CUDA_NCCL OFF) # single GPU
    set(GGML_CUDA_FA ON)
    # GGML_CUDA_GRAPHS keeps llama.cpp's default.
endif()

set(QUANTLEAK_LLAMA_REVISION 7b923e60af99239b876f33c192b736623ab573cf)
FetchContent_Declare(
    llama_cpp
    URL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${QUANTLEAK_LLAMA_REVISION}"
    URL_HASH SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
)
FetchContent_MakeAvailable(llama_cpp)
