#!/usr/bin/env bash
# Verify a QuantLeak source archive's SHA-256 and embedded SOURCE_REVISION,
# and optionally unpack it for a clean Colab build.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: verify_source_archive.sh --archive PATH [OPTIONS]

Verify a QuantLeak source archive produced by make_source_archive.sh:
  1. Checks archive SHA-256 against --sha256-file or --expected-sha256.
  2. Rejects unsafe tar member paths and any embedded .gguf files.
  3. Extracts the archive and validates SOURCE_REVISION (commit=<40-hex>, dirty=false).

Options:
  --archive PATH           Path to the .tar.gz archive (required)
  --sha256-file PATH       Path to .sha256 checksum file (default: <archive>.sha256)
  --expected-sha256 HEX    Expected 64-hex SHA-256 digest (alternative to --sha256-file)
  --expected-commit HEX    Optional 40-hex Git commit SHA to enforce
  --extract-dir DIR        Directory to extract the verified source tree into
  -h, --help               Show this help message
EOF
}

ARCHIVE_PATH=""
SHA256_FILE=""
EXPECTED_SHA256=""
EXPECTED_COMMIT=""
EXTRACT_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --archive)
            ARCHIVE_PATH="$2"
            shift 2
            ;;
        --sha256-file)
            SHA256_FILE="$2"
            shift 2
            ;;
        --expected-sha256)
            EXPECTED_SHA256="$2"
            shift 2
            ;;
        --expected-commit)
            EXPECTED_COMMIT="$2"
            shift 2
            ;;
        --extract-dir)
            EXTRACT_DIR="$2"
            shift 2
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

if [[ -z "${ARCHIVE_PATH}" ]]; then
    echo "error: --archive is required" >&2
    usage >&2
    exit 2
fi
if [[ ! -f "${ARCHIVE_PATH}" ]]; then
    echo "error: archive file not found: ${ARCHIVE_PATH}" >&2
    exit 1
fi

if [[ -z "${EXPECTED_SHA256}" ]]; then
    if [[ -z "${SHA256_FILE}" ]]; then
        SHA256_FILE="${ARCHIVE_PATH}.sha256"
    fi
    if [[ ! -f "${SHA256_FILE}" ]]; then
        echo "error: checksum file not found: ${SHA256_FILE} (pass --sha256-file or --expected-sha256)" >&2
        exit 1
    fi
    EXPECTED_SHA256="$(awk 'NR==1 {print $1}' "${SHA256_FILE}")"
fi

EXPECTED_SHA256="$(printf '%s' "${EXPECTED_SHA256}" | tr '[:upper:]' '[:lower:]')"
if [[ ! "${EXPECTED_SHA256}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: invalid expected SHA-256 digest: ${EXPECTED_SHA256}" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA256="$(sha256sum "${ARCHIVE_PATH}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256="$(shasum -a 256 "${ARCHIVE_PATH}" | awk '{print $1}')"
else
    ACTUAL_SHA256="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "${ARCHIVE_PATH}")"
fi

if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
    echo "error: archive SHA-256 mismatch: expected ${EXPECTED_SHA256}, got ${ACTUAL_SHA256}" >&2
    exit 1
fi

# Inspect tar members before extracting.
MEMBERS="$(tar -tzf "${ARCHIVE_PATH}")"
if [[ -z "${MEMBERS}" ]]; then
    echo "error: archive is empty" >&2
    exit 1
fi

TOP_DIR=""
while IFS= read -r member; do
    if [[ "${member}" == /* || "${member}" == *".."* ]]; then
        echo "error: unsafe archive member path: ${member}" >&2
        exit 1
    fi
    if [[ "${member}" == *.gguf || "${member}" == *.gguf.part ]]; then
        echo "error: archive contains disallowed model weight file: ${member}" >&2
        exit 1
    fi
    first="${member%%/*}"
    if [[ -z "${TOP_DIR}" ]]; then
        TOP_DIR="${first}"
    elif [[ "${first}" != "${TOP_DIR}" ]]; then
        echo "error: archive must contain a single top-level directory (found ${TOP_DIR} and ${first})" >&2
        exit 1
    fi
done <<< "${MEMBERS}"

TEMP_EXTRACT=""
cleanup() {
    if [[ -n "${TEMP_EXTRACT}" ]]; then
        rm -rf "${TEMP_EXTRACT}"
    fi
}
trap cleanup EXIT

if [[ -n "${EXTRACT_DIR}" ]]; then
    mkdir -p "${EXTRACT_DIR}"
    TARGET_BASE="${EXTRACT_DIR}"
else
    TEMP_EXTRACT="$(mktemp -d)"
    TARGET_BASE="${TEMP_EXTRACT}"
fi

tar -xzf "${ARCHIVE_PATH}" -C "${TARGET_BASE}"
SOURCE_DIR="${TARGET_BASE%/}/${TOP_DIR}"
REV_FILE="${SOURCE_DIR}/SOURCE_REVISION"

if [[ ! -f "${REV_FILE}" ]]; then
    echo "error: SOURCE_REVISION missing from archive at ${TOP_DIR}/SOURCE_REVISION" >&2
    exit 1
fi

COMMIT_SHA=""
DIRTY_VAL=""
while IFS= read -r line; do
    if [[ "${line}" =~ ^commit=([0-9a-fA-F]{40})$ ]]; then
        COMMIT_SHA="$(printf '%s' "${BASH_REMATCH[1]}" | tr '[:upper:]' '[:lower:]')"
    elif [[ "${line}" =~ ^dirty=(true|false)$ ]]; then
        DIRTY_VAL="${BASH_REMATCH[1]}"
    fi
done < "${REV_FILE}"

if [[ -z "${COMMIT_SHA}" ]]; then
    echo "error: invalid or missing commit=<40-hex> in SOURCE_REVISION" >&2
    exit 1
fi
if [[ "${DIRTY_VAL}" != "false" ]]; then
    echo "error: SOURCE_REVISION does not certify a clean tree (dirty=${DIRTY_VAL:-missing})" >&2
    exit 1
fi

if [[ -n "${EXPECTED_COMMIT}" ]]; then
    EXPECTED_COMMIT_LC="$(printf '%s' "${EXPECTED_COMMIT}" | tr '[:upper:]' '[:lower:]')"
    if [[ "${COMMIT_SHA}" != "${EXPECTED_COMMIT_LC}" ]]; then
        echo "error: embedded commit mismatch: expected ${EXPECTED_COMMIT_LC}, got ${COMMIT_SHA}" >&2
        exit 1
    fi
fi

echo "verified=true"
echo "archive_sha256=${ACTUAL_SHA256}"
echo "commit=${COMMIT_SHA}"
echo "dirty=${DIRTY_VAL}"
if [[ -n "${EXTRACT_DIR}" ]]; then
    echo "source_dir=${SOURCE_DIR}"
fi
