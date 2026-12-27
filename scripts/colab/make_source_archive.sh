#!/usr/bin/env bash
# Package a clean QuantLeak Git revision into a verifiable source archive for Colab.
# Never pushes to any remote, never requires tokens, and refuses dirty working trees.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: make_source_archive.sh [OPTIONS]

Create a verifiable .tar.gz source archive and .sha256 file from a clean Git checkout.
Embeds SOURCE_REVISION (commit=<40-hex> and dirty=false) so cmake/git_revision.cmake
records the exact source commit when built on Colab without a .git directory.

Options:
  --repo DIR         Git repository root (default: repo containing this script)
  --output PATH      Exact output .tar.gz archive path
  --output-dir DIR   Output directory for quantleak-src-<short-sha>.tar.gz (default: .)
  -h, --help         Show this help message
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="$(cd "${SCRIPT_DIR}/../.." && pwd)"

REPO_DIR="${DEFAULT_REPO}"
OUTPUT_PATH=""
OUTPUT_DIR="."

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            REPO_DIR="$2"
            shift 2
            ;;
        --output)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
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

if [[ ! -d "${REPO_DIR}" ]]; then
    echo "error: repository directory does not exist: ${REPO_DIR}" >&2
    exit 1
fi

if ! git -C "${REPO_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "error: not a Git repository: ${REPO_DIR}" >&2
    exit 1
fi

GIT_TOPLEVEL="$(git -C "${REPO_DIR}" rev-parse --show-toplevel)"
REPO_REAL="$(cd "${REPO_DIR}" && pwd -P)"
TOPLEVEL_REAL="$(cd "${GIT_TOPLEVEL}" && pwd -P)"
if [[ "${REPO_REAL}" != "${TOPLEVEL_REAL}" ]]; then
    echo "error: --repo must point to the Git repository root (${TOPLEVEL_REAL}), got ${REPO_REAL}" >&2
    exit 1
fi

STATUS_OUTPUT="$(git -C "${REPO_DIR}" status --porcelain)"
if [[ -n "${STATUS_OUTPUT}" ]]; then
    echo "error: refusing to package a dirty working tree (commit or clean all changes first):" >&2
    printf '%s\n' "${STATUS_OUTPUT}" >&2
    exit 1
fi

COMMIT_SHA="$(git -C "${REPO_DIR}" rev-parse --verify HEAD)"
if [[ ! "${COMMIT_SHA}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "error: unexpected HEAD revision: ${COMMIT_SHA}" >&2
    exit 1
fi
SHORT_SHA="${COMMIT_SHA:0:12}"

if [[ -z "${OUTPUT_PATH}" ]]; then
    mkdir -p "${OUTPUT_DIR}"
    OUTPUT_PATH="${OUTPUT_DIR%/}/quantleak-src-${SHORT_SHA}.tar.gz"
else
    mkdir -p "$(dirname "${OUTPUT_PATH}")"
fi

SHA_PATH="${OUTPUT_PATH}.sha256"
PREFIX="quantleak-${SHORT_SHA}"

WORK_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

git -C "${REPO_DIR}" archive --format=tar --prefix="${PREFIX}/" "${COMMIT_SHA}" | tar -xf - -C "${WORK_DIR}"

if find "${WORK_DIR}/${PREFIX}" -type f -name '*.gguf' | grep -q .; then
    echo "error: refusing to package archive containing .gguf model weights" >&2
    exit 1
fi

cat > "${WORK_DIR}/${PREFIX}/SOURCE_REVISION" <<EOF
commit=${COMMIT_SHA}
dirty=false
EOF

TMP_ARCHIVE="${WORK_DIR}/archive.tar.gz"
tar -czf "${TMP_ARCHIVE}" -C "${WORK_DIR}" "${PREFIX}"

if command -v sha256sum >/dev/null 2>&1; then
    ARCHIVE_SHA="$(sha256sum "${TMP_ARCHIVE}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
    ARCHIVE_SHA="$(shasum -a 256 "${TMP_ARCHIVE}" | awk '{print $1}')"
else
    ARCHIVE_SHA="$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "${TMP_ARCHIVE}")"
fi

ARCHIVE_BASENAME="$(basename "${OUTPUT_PATH}")"
TMP_SHA="${WORK_DIR}/archive.tar.gz.sha256"
printf '%s  %s\n' "${ARCHIVE_SHA}" "${ARCHIVE_BASENAME}" > "${TMP_SHA}"

mv -f "${TMP_ARCHIVE}" "${OUTPUT_PATH}"
mv -f "${TMP_SHA}" "${SHA_PATH}"

echo "archive=${OUTPUT_PATH}"
echo "sha256_file=${SHA_PATH}"
echo "archive_sha256=${ARCHIVE_SHA}"
echo "commit=${COMMIT_SHA}"
echo "dirty=false"
