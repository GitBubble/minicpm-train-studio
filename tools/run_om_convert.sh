#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Auto-fetch (SHA-256 verified) and execute the standalone `minicpm-om-convert` binary
# for converting fine-tuned MiniCPM5-1B QAT / EAGLE bundles into Hi3403/SS928V100 .om binaries.
set -euo pipefail

VERSION="${MINICPM_CONVERTER_VERSION:-v2.3.0}"
GITHUB_REPO="${MINICPM_CONVERTER_GH_REPO:-GitBubble/minicpm-train-studio}"
GITCODE_REPO="${MINICPM_CONVERTER_GC_REPO:-ArthurBetter/minicpm-train-studio}"
CACHE_ROOT="${MINICPM_CONVERTER_CACHE:-${HOME}/.cache/minicpm-om-convert/${VERSION}}"

# Pinned SHA-256 checksums for official release tarballs (v2.3.0)
SHA_DARWIN_ARM64="b1e13f34092f5f49ef7cacbac7fe2eecfeee339a661d5415ee972eb79e3fafdf"
SHA_LINUX_X86_64="f8c00aadd756e421c81f7db3ffd0d78686a2941262ab74f32e3169ce5eae3cbc"
SHA_LINUX_AARCH64="f78d85f4a91f560a3acc568fb3505e350755a24ee4450def3ea4384352910ae5"

if [[ -n "${MINICPM_OM_CONVERT_BIN:-}" ]] && [[ -x "${MINICPM_OM_CONVERT_BIN}" ]]; then
    exec "${MINICPM_OM_CONVERT_BIN}" "$@"
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "${SCRIPT_DIR}/bin/minicpm-om-convert" ]]; then
    exec "${SCRIPT_DIR}/bin/minicpm-om-convert" "$@"
fi

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
case "${ARCH}" in
    arm64|aarch64) ARCH_NORM="$( [[ "${OS}" == "darwin" ]] && echo "arm64" || echo "aarch64" )" ;;
    x86_64|amd64)  ARCH_NORM="x86_64" ;;
    *) echo "ERROR: Unsupported architecture: ${OS}-${ARCH}" >&2; exit 2 ;;
esac

PLATFORM="${OS}-${ARCH_NORM}"
case "${PLATFORM}" in
    darwin-arm64)  EXPECTED_SHA="${SHA_DARWIN_ARM64}" ;;
    linux-x86_64)  EXPECTED_SHA="${SHA_LINUX_X86_64}" ;;
    linux-aarch64) EXPECTED_SHA="${SHA_LINUX_AARCH64}" ;;
    *) echo "ERROR: Prebuilt binary not available for ${PLATFORM}" >&2; exit 2 ;;
esac

BIN_PATH="${CACHE_ROOT}/${PLATFORM}/minicpm-om-convert"
if [[ -x "${BIN_PATH}" ]]; then
    exec "${BIN_PATH}" "$@"
fi

TARBALL="minicpm-om-convert-${VERSION}-${PLATFORM}.tar.gz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

URLS=()
if [[ -n "${MINICPM_CONVERTER_URL:-}" ]]; then
    URLS+=("${MINICPM_CONVERTER_URL}")
fi
URLS+=(
    "https://gitcode.com/${GITCODE_REPO}/releases/download/${VERSION}/${TARBALL}"
    "https://github.com/${GITHUB_REPO}/releases/download/${VERSION}/${TARBALL}"
)

DOWNLOADED=0
for url in "${URLS[@]}"; do
    echo "[minicpm-om-convert] Downloading ${TARBALL} from ${url} ..." >&2
    if curl -fsSL --retry 2 --connect-timeout 10 --speed-time 15 --speed-limit 20480 -o "${TMP_DIR}/${TARBALL}" "${url}"; then
        DOWNLOADED=1
        break
    fi
done

if [[ "${DOWNLOADED}" -ne 1 ]]; then
    echo "ERROR: Failed to download ${TARBALL}. Set MINICPM_OM_CONVERT_BIN=/path/to/minicpm-om-convert." >&2
    exit 1
fi

if [[ "${EXPECTED_SHA}" != __SHA_* ]]; then
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
    else
        ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
    fi
    if [[ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]]; then
        echo "ERROR: SHA-256 mismatch for ${TARBALL} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})" >&2
        exit 1
    fi
fi

mkdir -p "${CACHE_ROOT}/${PLATFORM}"
tar -xzf "${TMP_DIR}/${TARBALL}" -C "${CACHE_ROOT}/${PLATFORM}"
chmod +x "${BIN_PATH}"
exec "${BIN_PATH}" "$@"
