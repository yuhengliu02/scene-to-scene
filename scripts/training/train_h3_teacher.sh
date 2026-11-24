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
JOB_ID=${JOB_ID:-"S2S3D_teacher_$(date +%Y%m%d_%H%M%S)"}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo ""
echo "============================================"
echo "S2S3D H3 Teacher Training Configuration"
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
OUTPUT_PATH=${OUTPUT_PATH:-"./output/h3_teacher"}

WANDB_PROJECT=""
WANDB_ENTITY=""
WANDB_RUN_NAME="h3_teacher_$(date +%Y%m%d_%H%M%S)"
WANDB_API_KEY_FILE="configs/wandb.txt"

echo "[INFO] Starting training..."
echo ""

torchrun \
  --nproc_per_node=${NUM_GPUS} \
  --nnodes=${WORLD_SIZE} \
  --node_rank=${RANK} \
  --rdzv-backend=c10d \
  --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \
  --rdzv-id=${JOB_ID} \
  scripts/training/train_h3_teacher.py \
  --data_root ${DATA_ROOT} \
  --h3_root ${H3_ROOT} \
  --output_path ${OUTPUT_PATH} \
  --num_frames 124 \
  --max_anchors 9 \
  --gs_depth_prob 0.5 \
  --gt_head_p 0.5 \
  --lora_rank 32 \
  --lora_target_modules attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2 \
  --learning_rate 1e-4 \
  --accumulate_grad_batches 2 \
  --max_steps 2000 \
  --save_steps 50 \
  --dataloader_num_workers 2 \
  --resume auto \
  "$@"

echo ""
echo "[INFO] Training complete!"
