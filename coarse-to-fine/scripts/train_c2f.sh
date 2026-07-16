#!/bin/bash
#
# C2F + OTTC continued-training script for Qwen3VL-4B.
#
# Warm-start order:
#   base -> merge old LoRA chain -> inject/load old OTTC -> optional fresh/random C2F -> attach fresh LoRA -> train
#
# Usage:
#   cd GeoChrono  # repository root
#   bash coarse-to-fine/scripts/train_c2f.sh
#

set -e

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
C2F_ROOT=$(cd -- "${SCRIPT_DIR}/.." && pwd)
PROJECT_ROOT=$(cd -- "${C2F_ROOT}/.." && pwd)

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}

# Paths
ENTRY_FILE="${C2F_ROOT}/train/train_ottc.py"
DEEPSPEED_CONFIG="${PROJECT_ROOT}/scripts/zero2.json"
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3VL/4B}
DATA_PATH=${DATA_PATH:-/path/to/data/train/qwen3vl_mixed_train_v5.json}
IMAGE_FOLDER=${IMAGE_FOLDER:-/path/to/data/train}
WARMSTART_DIR=${WARMSTART_DIR:-"${PROJECT_ROOT}/output/ottc"}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_ROOT}/output/c2f-ottc"}

# Training hyperparameters
LR=${LR:-1e-4}
OTTC_LR=${OTTC_LR:-5e-5}
C2F_LR=${C2F_LR:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-32}

EXTRA_ARGS=()
if [ -n "${WARMSTART_DIR}" ]; then
    EXTRA_ARGS+=(--warmstart_dir "${WARMSTART_DIR}")
fi

torchrun \
    --nproc_per_node=${NPROC_PER_NODE} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    ${ENTRY_FILE} \
    --deepspeed ${DEEPSPEED_CONFIG} \
    --model_name_or_path "${MODEL_PATH}" \
    --data_path "${DATA_PATH}" \
    --image_folder "${IMAGE_FOLDER}" \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm True \
    --tune_ottc True \
    --tune_c2f True \
    --lora_enable True \
    --lora_r 32 \
    --lora_alpha 64 \
    --lora_dropout 0.0 \
    --ottc_num_heads 16 \
    --ottc_num_layers 1 \
    --ottc_dropout 0.0 \
    --ottc_spatial_kernel_size 3 \
    --ottc_use_gate False \
    --c2f_enable True \
    --c2f_topk 32 \
    --c2f_block_size 2 \
    --c2f_temperature_init 5.0 \
    --c2f_temperature_min 0.5 \
    --c2f_temperature_anneal_steps 1200 \
    --c2f_num_heads 16 \
    --c2f_temporal_fusion False \
    --c2f_temporal_fusion_hidden 16 \
    --c2f_variance_only False \
    --c2f_use_coarse_proj False \
    --c2f_spatial_conv False \
    --c2f_spatial_conv_kernel 3 \
    --bf16 True \
    --output_dir "${OUTPUT_DIR}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size $((BATCH_SIZE * 2)) \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --max_pixels 1048576 \
    --min_pixels 50176 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate ${LR} \
    --ottc_lr ${OTTC_LR} \
    --c2f_lr ${C2F_LR} \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1.0 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 24576 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name "c2f-ottc-continued" \
    --report_to none \
    "${EXTRA_ARGS[@]}" \
    "$@"
