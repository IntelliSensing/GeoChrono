#!/bin/bash
#
# OTTC Evaluation Script
#
# Usage:
#   cd GeoChrono  # repository root
#   bash ottc-novel/scripts/eval_ottc.sh
#

set -e

# Capture the base directory (repository root) before cd.
# All relative paths below are resolved against this directory.
BASE_DIR=$(cd "$(dirname "$0")/../.." && pwd)

# Paths (single-stage output)
OTTC_WEIGHTS=${BASE_DIR}/output/ottc/ottc_weights.pt
OTTC_CONFIG=${BASE_DIR}/output/ottc/ottc_config.json
LORA_ADAPTER=${BASE_DIR}/output/ottc  # LoRA adapter directory

# Model base config name (from test/config.py MODEL_CONFIGS)
MODEL=qwen3vl-4b

# Tasks to evaluate (default: all)
# To test on a single task, uncomment and modify:
# TASKS="--tasks Object_Classification_HBB_Box.json"
TASKS=""

# Quick test with limited samples (uncomment to test):
# MAX_SAMPLES="-n 5"
MAX_SAMPLES=""

# Build optional arguments
LORA_ARG=""
if [ -n "${LORA_ADAPTER}" ]; then
    LORA_ARG="--lora_adapter ${LORA_ADAPTER}"
fi

cd "${BASE_DIR}/test"

python "${BASE_DIR}/ottc-novel/test/evaluate_ottc.py" \
    -m ${MODEL} \
    --ottc_weights "${OTTC_WEIGHTS}" \
    --ottc_config "${OTTC_CONFIG}" \
    ${LORA_ARG} \
    ${TASKS} \
    ${MAX_SAMPLES} \
    -v
