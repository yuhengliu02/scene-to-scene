#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
umask 007

if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi -L | wc -l)
else
    echo "[ERROR] nvidia-smi not found. Is CUDA available?"
    exit 1
fi

export WORLD_SIZE=${WORLD_SIZE:-1}
export RANK=${RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-"localhost"}
export MASTER_PORT=${MASTER_PORT:-29500}
JOB_ID=${JOB_ID:-"S2S3D_student_$(date +%Y%m%d_%H%M%S)"}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo ""
echo "============================================"
echo "S2S3D H3 Student Distillation Configuration"
echo "============================================"
echo "GPUs per node:    ${NUM_GPUS}"
echo "Number of nodes:  ${WORLD_SIZE}"
echo "Node rank:        ${RANK}"
echo "Master address:   ${MASTER_ADDR}"
echo "Master port:      ${MASTER_PORT}"
echo "Job ID:           ${JOB_ID}"
echo "============================================"
echo ""

DATA_ROOT=${DATA_ROOT:-"data/DL3DV-S2S3D"}
H3_ROOT=${H3_ROOT:-"models/MiniMaxAI/MiniMax-H3"}
TEACHER_LORA=${TEACHER_LORA:-"models/S2S3D/s2s3d_h3_lora/s2s3d_h3_lora.safetensors"}
OUTPUT_PATH=${OUTPUT_PATH:-"./output/h3_student"}

echo "[INFO] Starting distillation..."
echo ""

torchrun \
  --nproc_per_node=${NUM_GPUS} \
  --nnodes=${WORLD_SIZE} \
  --node_rank=${RANK} \
  --rdzv-backend=c10d \
  --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \
  --rdzv-id=${JOB_ID} \
  scripts/distillation/distill_h3_student.py \
  --teacher_lora ${TEACHER_LORA} \
  --data_root ${DATA_ROOT} \
  --h3_root ${H3_ROOT} \
  --output_path ${OUTPUT_PATH} \
  --num_frames 124 \
  --max_anchors 9 \
  --gs_depth_prob 0.5 \
  --gt_head_p 0.5 \
  --pdd_num_steps 32 \
  --pdd_block_size 4 \
  --pdd_max_block_size 8 \
  --pdd_num_targets 2 \
  --pdd_solver midpoint \
  --lora_rank 64 \
  --lora_alpha 64 \
  --learning_rate 1e-4 \
  --head_learning_rate 1e-5 \
  --max_steps 500 \
  --save_steps 25 \
  --use_gradient_checkpointing_offload \
  --resume auto \
  "$@"

echo ""
echo "[INFO] Distillation complete!"
