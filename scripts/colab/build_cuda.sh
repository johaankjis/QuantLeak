#!/usr/bin/env bash
# Configure and build QuantLeak natively with CUDA enabled on a Colab/Linux GPU host.
# Uses CMake's FetchContent pin in cmake/llama.cmake (llama.cpp 7b923e60... with URL_HASH).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build_cuda.sh --source-dir DIR --build-dir DIR [OPTIONS]

Configure and build the native C++ quantleak executable with CUDA enabled:
  cmake -G Ninja -S <source> -B <build> -DCMAKE_BUILD_TYPE=Release \
        -DQUANTLEAK_ENABLE_CUDA=ON -DQUANTLEAK_CUDA_ARCHITECTURES=native

Options:
  --source-dir DIR     Path to unpacked QuantLeak source directory (required)
  --build-dir DIR      Path to CMake build directory (required)
  --cuda-arch ARCH     CUDA architectures value for CMake (default: native)
  --build-type TYPE    CMake build type (default: Release)
  --jobs N             Parallel build jobs (default: nproc or 2)
  --llama-src DIR      Optional local pre-fetched llama.cpp source directory
  --dry-run            Print the exact CMake configure/build commands without executing
  -h, --help           Show this help message
EOF
}

SOURCE_DIR=""
BUILD_DIR=""
CUDA_ARCH="native"
BUILD_TYPE="Release"
JOBS=""
LLAMA_SRC=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --source-dir)
            SOURCE_DIR="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --build-type)
            BUILD_TYPE="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            shift 2
            ;;
        --llama-src)
            LLAMA_SRC="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${SOURCE_DIR}" || -z "${BUILD_DIR}" ]]; then
    echo "error: --source-dir and --build-dir are required" >&2
    usage >&2
    exit 2
fi

if [[ ! -f "${SOURCE_DIR}/CMakeLists.txt" ]]; then
    echo "error: CMakeLists.txt not found in --source-dir: ${SOURCE_DIR}" >&2
    exit 1
fi

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS="2"
    fi
fi

CONFIGURE_CMD=(
    cmake -G Ninja
    -S "${SOURCE_DIR}"
    -B "${BUILD_DIR}"
    "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    "-DQUANTLEAK_ENABLE_CUDA=ON"
    "-DQUANTLEAK_CUDA_ARCHITECTURES=${CUDA_ARCH}"
    "-DQUANTLEAK_BUILD_TESTS=OFF"
)
if [[ -n "${LLAMA_SRC}" ]]; then
    CONFIGURE_CMD+=("-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=${LLAMA_SRC}")
fi

BUILD_CMD=(
    cmake --build "${BUILD_DIR}"
    --target quantleak
    --parallel "${JOBS}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY_RUN configure:'
    printf ' %q' "${CONFIGURE_CMD[@]}"
    printf '\n'
    printf 'DRY_RUN build:'
    printf ' %q' "${BUILD_CMD[@]}"
    printf '\n'
    exit 0
fi

for tool in cmake ninja nvcc; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "error: required build tool not found on PATH: ${tool}" >&2
        exit 1
    fi
done

echo "Configuring QuantLeak CUDA build..."
"${CONFIGURE_CMD[@]}"

echo "Building quantleak target with ${JOBS} parallel jobs..."
"${BUILD_CMD[@]}"

BINARY="${BUILD_DIR%/}/quantleak"
if [[ ! -x "${BINARY}" ]]; then
    echo "error: build completed but executable was not found at ${BINARY}" >&2
    exit 1
fi

echo "binary=${BINARY}"
