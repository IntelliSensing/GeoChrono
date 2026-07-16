#!/bin/bash
#
# OTTC DynamicVL evaluation script.
#
# Usage:
#   cd GeoChrono  # repository root
#   bash coarse-to-fine/scripts/eval_ottc_dynamicvl.sh
#

set -e

BASE_DIR=$(cd "$(dirname "$0")/../.." && pwd)
OUTPUT=${OUTPUT:-${BASE_DIR}/output/ottc}
OTTC_WEIGHTS=${OTTC_WEIGHTS:-${OUTPUT}/ottc_weights.pt}
OTTC_CONFIG=${OTTC_CONFIG:-${OUTPUT}/ottc_config.json}
LORA_ADAPTER=${LORA_ADAPTER:-${OUTPUT}}
MODEL=${MODEL:-qwen3vl-4b}
TASKS=${TASKS:-""}
MAX_SAMPLES=${MAX_SAMPLES:-""}

LORA_ARG=""
if [ -n "${LORA_ADAPTER}" ]; then
    LORA_ARG="--lora_adapter ${LORA_ADAPTER}"
fi

cd "${BASE_DIR}/test"

python "${BASE_DIR}/coarse-to-fine/test/evaluate_ottc_dynamicvl.py" \
    -m ${MODEL} \
    --ottc_weights "${OTTC_WEIGHTS}" \
    --ottc_config "${OTTC_CONFIG}" \
    ${LORA_ARG} \
    ${TASKS} \
    ${MAX_SAMPLES} \
    -v
