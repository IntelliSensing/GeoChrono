#!/bin/bash
#
# C2F + OTTC DynamicVL evaluation script.
#
# Usage:
#   cd GeoChrono  # repository root
#   bash coarse-to-fine/scripts/eval_c2f_dynamicvl.sh
#

set -e

BASE_DIR=$(cd "$(dirname "$0")/../.." && pwd)
OUTPUT=${OUTPUT:-${BASE_DIR}/output/c2f-ottc}
OTTC_WEIGHTS=${OTTC_WEIGHTS:-${OUTPUT}/ottc_weights.pt}
OTTC_CONFIG=${OTTC_CONFIG:-${OUTPUT}/ottc_config.json}
C2F_WEIGHTS=${C2F_WEIGHTS:-${OUTPUT}/c2f_weights.pt}
C2F_CONFIG=${C2F_CONFIG:-${OUTPUT}/c2f_config.json}
LORA_ADAPTER=${LORA_ADAPTER:-${OUTPUT}}
MODEL=${MODEL:-qwen3vl-4b}
TASKS=${TASKS:-""}
MAX_SAMPLES=${MAX_SAMPLES:-""}

LORA_ARG=""
if [ -n "${LORA_ADAPTER}" ]; then
    LORA_ARG="--lora_adapter ${LORA_ADAPTER}"
fi

C2F_ARG=""
if [ -f "${C2F_WEIGHTS}" ]; then
    C2F_ARG="--c2f_weights ${C2F_WEIGHTS}"
    if [ -f "${C2F_CONFIG}" ]; then
        C2F_ARG="${C2F_ARG} --c2f_config ${C2F_CONFIG}"
    fi
fi

cd "${BASE_DIR}/test"

python "${BASE_DIR}/coarse-to-fine/test/evaluate_ottc_dynamicvl.py" \
    -m ${MODEL} \
    --ottc_weights "${OTTC_WEIGHTS}" \
    --ottc_config "${OTTC_CONFIG}" \
    ${LORA_ARG} \
    ${C2F_ARG} \
    ${TASKS} \
    ${MAX_SAMPLES} \
    -v
