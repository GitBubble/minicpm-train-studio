#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch OrangePi-AIfly-1B On-Board Agent CLI or Smoke Test on Hi3403 / SS928V100.
#
# Automatically detects the board's installed HiSilicon SVP_ACL runtime libraries
# (commercial 4.19 SDK or community 6.6 SDK + 1080p HDMI desktop coexistence) and
# compiles the open-source ARMv8-A C accelerator `runtime/native/libfast_spec.so` if gcc is present.
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$APP_DIR")"
NATIVE_DIR="${REPO_ROOT}/runtime/native"

# 1. Pick Python interpreter (prefer venv with `tokenizers`)
if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="$PYTHON"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "/opt/orangepi-aifly-1b/venv/bin/python3" ]]; then
    PYTHON_BIN="/opt/orangepi-aifly-1b/venv/bin/python3"
else
    PYTHON_BIN="$(command -v python3)"
fi

# 2. Build open-source native C helpers on aarch64 board if gcc is available
if [[ "$(uname -m)" == "aarch64" ]] && command -v gcc >/dev/null 2>&1; then
    if [[ ! -f "${NATIVE_DIR}/libfast_spec.so" ]]; then
        make -C "${NATIVE_DIR}" fast_spec >/dev/null 2>&1 || true
    fi
fi

# 3. Auto-detect installed SVP_ACL runtime library directory on board
detect_svp_lib_dir() {
    if [[ -n "${PICO_RUNTIME_LIB:-}" ]] && [[ -f "${PICO_RUNTIME_LIB}/libsvp_acl.so" ]]; then
        echo "${PICO_RUNTIME_LIB}"
        return 0
    fi
    local cand
    for cand in \
        "/opt/orangepi-aifly-1b/app/lib-community" \
        "/opt/pico-minicpm5/app/lib" \
        "/usr/lib/svp_npu" \
        "/usr/lib/aarch64-linux-gnu" \
        "/usr/lib"; do
        if [[ -f "${cand}/libsvp_acl.so" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

SVP_LIB_DIR="$(detect_svp_lib_dir || true)"
if [[ -z "${SVP_LIB_DIR}" ]]; then
    echo "ERROR: libsvp_acl.so not found on this board." >&2
    echo "       Set PICO_RUNTIME_LIB=/path/to/board/svp_acl/lib and retry." >&2
    exit 1
fi

export PICO_RUNTIME_LIB="${SVP_LIB_DIR}"
export PICO_ALLOW_GRAPHICS="${PICO_ALLOW_GRAPHICS:-1}"
if [[ -f "${NATIVE_DIR}/libfast_spec.so" ]]; then
    export PICO_FAST_SPEC_LIB="${PICO_FAST_SPEC_LIB:-${NATIVE_DIR}/libfast_spec.so}"
fi
export PYTHONPATH="${APP_DIR}:${REPO_ROOT}/runtime${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${SVP_LIB_DIR}:${NATIVE_DIR}:/usr/lib:/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Community 6.6 kernel MMZ any-address preload helper (if present alongside community libsvp_acl.so)
if [[ -f "${SVP_LIB_DIR}/libpico_mmz_anyaddr.so" ]]; then
    export LD_PRELOAD="${SVP_LIB_DIR}/libpico_mmz_anyaddr.so${LD_PRELOAD:+:${LD_PRELOAD}}"
elif [[ -f "${NATIVE_DIR}/libpico_mmz_anyaddr.so" ]] && [[ "$(uname -r)" == 6.* ]]; then
    export LD_PRELOAD="${NATIVE_DIR}/libpico_mmz_anyaddr.so${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

MODELS_DIR="${AIFLY_MODELS_DIR:-}"
if [[ -z "${MODELS_DIR}" ]]; then
    if [[ -d "${REPO_ROOT}/models" ]] && [[ -f "${REPO_ROOT}/models/tokenizer.json" ]]; then
        MODELS_DIR="${REPO_ROOT}/models"
    elif [[ -d "/opt/orangepi-aifly-1b/models" ]]; then
        MODELS_DIR="/opt/orangepi-aifly-1b/models"
    fi
fi

CMD="${1:-agent}"
case "${CMD}" in
    smoke)
        shift
        ARGS=()
        if [[ -n "${MODELS_DIR}" ]]; then ARGS+=(--models-dir "${MODELS_DIR}"); fi
        exec "${PYTHON_BIN}" -u "${APP_DIR}/smoke_board.py" "${ARGS[@]}" "$@"
        ;;
    monitor)
        shift
        exec bash "${APP_DIR}/monitor_panel.sh" "$@"
        ;;
    agent)
        shift || true
        ARGS=()
        if [[ -n "${MODELS_DIR}" ]]; then ARGS+=(--models-dir "${MODELS_DIR}"); fi
        exec "${PYTHON_BIN}" -u "${APP_DIR}/aifly_agent_cli.py" "${ARGS[@]}" "$@"
        ;;
    *)
        ARGS=()
        if [[ -n "${MODELS_DIR}" ]]; then ARGS+=(--models-dir "${MODELS_DIR}"); fi
        exec "${PYTHON_BIN}" -u "${APP_DIR}/aifly_agent_cli.py" "${ARGS[@]}" "$@"
        ;;
esac
