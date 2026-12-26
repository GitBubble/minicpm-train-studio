#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unified Stage-3A (Hardware-Exact V3.1 KL-QAT + Single-OM P-D Packing)
# + Stage-3B (EAGLE-1L V3 Speculative Drafter Training + W4-PLUT OM Packing)
# Supports both NVIDIA CUDA (24 GB+) and Apple Silicon MPS (auto-detected).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/work/stage3}"
MODEL_DIR="${MODEL_DIR:-${WORK_DIR}/checkpoints/orangepi_aifly_1b_v2_sft_bf16}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
TEMPLATES_DIR="${TEMPLATES_DIR:-${WORK_DIR}/templates_v030}"
QAT_OUT="${QAT_OUT:-${WORK_DIR}/stage3a_qat}"
EAGLE_OUT="${EAGLE_OUT:-${WORK_DIR}/stage3b_eagle}"
DEPLOY_DIR="${DEPLOY_DIR:-${WORK_DIR}/deploy_models}"
DEVICE="${DEVICE:-auto}"
RUN_EAGLE="${RUN_EAGLE:-1}"
DISCRETE_ROUNDS="${DISCRETE_ROUNDS:-0}"
GATE_TOP1_MIN="${GATE_TOP1_MIN:-96.5}"
PREFIX="${PREFIX:-aifly}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)          DEVICE="$2"; shift 2 ;;
        --work-dir)        WORK_DIR="$2"; shift 2 ;;
        --model-dir)       MODEL_DIR="$2"; shift 2 ;;
        --data-dir)        DATA_DIR="$2"; shift 2 ;;
        --templates-dir)   TEMPLATES_DIR="$2"; shift 2 ;;
        --deploy-dir)      DEPLOY_DIR="$2"; shift 2 ;;
        --prefix)          PREFIX="$2"; shift 2 ;;
        --with-eagle)      RUN_EAGLE=1; shift ;;
        --no-eagle)        RUN_EAGLE=0; shift ;;
        --discrete-rounds) DISCRETE_ROUNDS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "${WORK_DIR}" "${QAT_OUT}" "${EAGLE_OUT}" "${DEPLOY_DIR}" "${TEMPLATES_DIR}"
export TOKENIZERS_PARALLELISM=false
export AIFLY_MODEL_DIR="${MODEL_DIR}"

if [[ -n "${PY_BIN:-}" ]] && [[ -x "${PY_BIN}" ]]; then
    PYTHON_BIN="${PY_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

CONVERTER="${REPO_ROOT}/tools/run_om_convert.sh"
chmod +x "${CONVERTER}"

echo "=== MiniCPM5-1B Stage-3 QAT + EAGLE + OM Packaging Pipeline ==="
echo "PYTHON=${PYTHON_BIN} | DEVICE=${DEVICE} | MODEL_DIR=${MODEL_DIR} | RUN_EAGLE=${RUN_EAGLE}"

if [[ ! -f "${MODEL_DIR}/model.safetensors" ]] || [[ ! -f "${MODEL_DIR}/tokenizer.json" ]]; then
    echo "ERROR: Merged Stage-2 checkpoint not found at ${MODEL_DIR}" >&2
    exit 1
fi

# 1. Fetch & SHA-256 verify v0.3.0 template OM containers via standalone converter binary
TPL_FLAGS=(--out-dir "${TEMPLATES_DIR}")
if [[ "${RUN_EAGLE}" -eq 1 ]]; then
    TPL_FLAGS+=(--with-eagle)
fi
"${CONVERTER}" fetch-templates "${TPL_FLAGS[@]}"

# 2. Build zero-leakage QAT calibration corpus if not provided
QAT_CORPUS="${QAT_CORPUS:-${QAT_OUT}/qat_corpus.jsonl}"
if [[ ! -f "${QAT_CORPUS}" ]]; then
    "${PYTHON_BIN}" -u "${REPO_ROOT}/qat/build_qat_corpus.py" \
        --model-dir "${MODEL_DIR}" \
        --data-dir "${DATA_DIR}" \
        --eval-dir "${REPO_ROOT}/eval" \
        --out-corpus "${QAT_CORPUS}"
fi

# 3. Stage-3A: Hardware-Exact V3.1 KL-QAT + GPTQ-QEP + LM-Head Polish
if [[ ! -f "${QAT_OUT}/aifly_v3_qat_hwexact_w8.pt" ]] || [[ ! -f "${QAT_OUT}/qat_parity_report.json" ]]; then
    "${PYTHON_BIN}" -u "${REPO_ROOT}/qat/run_stage3a_qat_v2.py" \
        --model-dir "${MODEL_DIR}" \
        --corpus "${QAT_CORPUS}" \
        --out-dir "${QAT_OUT}" \
        --hw-spec "${REPO_ROOT}/qat/decode_hw_spec_full.json" \
        --eval-dir "${REPO_ROOT}/eval" \
        --device "${DEVICE}" \
        --discrete-rounds "${DISCRETE_ROUNDS}" \
        --gate-top1-min "${GATE_TOP1_MIN}"
fi

# 4. Stage-3A: Pack unified P-D S8 V3 OM + B8 LM Head + BOS1 + FP16 Embed via standalone binary
if [[ ! -f "${DEPLOY_DIR}/manifest_stage3a.json" ]]; then
    "${CONVERTER}" pack-main \
        --qat-bundle "${QAT_OUT}/aifly_v3_qat_hwexact_w8.pt" \
        --model-dir "${MODEL_DIR}" \
        --templates-dir "${TEMPLATES_DIR}" \
        --hw-spec "${REPO_ROOT}/qat/decode_hw_spec_full.json" \
        --parity-report "${QAT_OUT}/qat_parity_report.json" \
        --prefix "${PREFIX}" \
        --out-dir "${DEPLOY_DIR}"
fi

# 5. Stage-3B: EAGLE-1L V3 Speculative Drafter Training + W4-PLUT OM Packing
if [[ "${RUN_EAGLE}" -eq 1 ]]; then
    if [[ ! -f "${EAGLE_OUT}/aifly_draft_vocab_ids_30720.npy" ]]; then
        "${PYTHON_BIN}" -u "${REPO_ROOT}/eagle/build_aifly_draft_vocab_30k.py" \
            --model-dir "${MODEL_DIR}" \
            --data-dir "${DATA_DIR}" \
            --qat-corpus "${QAT_CORPUS}" \
            --eval-dir "${REPO_ROOT}/eval" \
            --out-dir "${EAGLE_OUT}" \
            --donors-dir "${TEMPLATES_DIR}"
    fi

    if [[ ! -f "${EAGLE_OUT}/data/aifly_short_dataset.pt" ]] || [[ ! -f "${EAGLE_OUT}/data/aifly_longctx_dataset.pt" ]]; then
        "${PYTHON_BIN}" -u "${REPO_ROOT}/eagle/extract_aifly_eagle_data.py" \
            --model-dir "${MODEL_DIR}" \
            --data-dir "${DATA_DIR}" \
            --eval-dir "${REPO_ROOT}/eval" \
            --out-dir "${EAGLE_OUT}/data" \
            --device "${DEVICE}"
    fi

    if [[ ! -f "${EAGLE_OUT}/aifly_eagle1l_v3_longctx.pt" ]]; then
        "${PYTHON_BIN}" -u "${REPO_ROOT}/eagle/train_aifly_eagle_v3.py" \
            --model-dir "${MODEL_DIR}" \
            --data-dir "${EAGLE_OUT}/data" \
            --out-dir "${EAGLE_OUT}" \
            --vocab "${EAGLE_OUT}/aifly_draft_vocab_ids_30720.npy" \
            --device "${DEVICE}"
    fi

    if [[ ! -f "${EAGLE_OUT}/eagle_eval_report.json" ]]; then
        "${PYTHON_BIN}" -u "${REPO_ROOT}/eagle/eval_aifly_eagle_offline.py" \
            --model-dir "${MODEL_DIR}" \
            --qat-pt "${QAT_OUT}/aifly_v3_qat_hwexact_w8.pt" \
            --data-dir "${EAGLE_OUT}/data" \
            --out-dir "${EAGLE_OUT}" \
            --device "${DEVICE}"
    fi

    if [[ ! -f "${DEPLOY_DIR}/manifest_stage3b.json" ]]; then
        "${CONVERTER}" pack-eagle \
            --eagle-ckpt "${EAGLE_OUT}/aifly_eagle1l_v3_longctx.pt" \
            --vocab-npy "${EAGLE_OUT}/aifly_draft_vocab_ids_30720.npy" \
            --vocab-bin "${EAGLE_OUT}/aifly_draft_vocab_ids_30720.bin" \
            --calib-data "${EAGLE_OUT}/data/aifly_short_dataset.pt" \
            --model-dir "${MODEL_DIR}" \
            --head-b8-om "${DEPLOY_DIR}/${PREFIX}_head_flat_b8.om" \
            --templates-dir "${TEMPLATES_DIR}" \
            --stage3a-manifest "${DEPLOY_DIR}/manifest_stage3a.json" \
            --eval-report "${EAGLE_OUT}/eagle_eval_report.json" \
            --prefix "${PREFIX}" \
            --out-dir "${DEPLOY_DIR}"
    fi
fi

# 6. Final SHA-256 verification of all deployment artifacts
"${CONVERTER}" verify --dir "${DEPLOY_DIR}"
echo "[PASS] Stage-3 deployment bundle ready at ${DEPLOY_DIR}"
