#!/bin/bash
set -e

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
C2F_ROOT=$(cd -- "${SCRIPT_DIR}/.." && pwd)
PROJECT_ROOT=$(cd -- "${C2F_ROOT}/.." && pwd)
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_ROOT}/output/c2f-ottc"}

python "${C2F_ROOT}/scripts/profile_c2f_topk.py" \
    --model qwen3vl-4b \
    --ottc-weights "${OUTPUT_DIR}/ottc_weights.pt" \
    --ottc-config "${OUTPUT_DIR}/ottc_config.json" \
    --c2f-weights "${OUTPUT_DIR}/c2f_weights.pt" \
    --c2f-config "${OUTPUT_DIR}/c2f_config.json" \
    --lora-adapter "${OUTPUT_DIR}" \
    --num-frames 7 \
    --image-size 768 \
    --topk-list 128 64 16 4 \
    --decode-steps 32 \
    --warmup-runs 1 \
    --repeat-runs 3 \
    "$@"
