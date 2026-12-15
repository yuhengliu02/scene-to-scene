#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python scripts/inference/infer_h3.py \
  --h3_root models/MiniMaxAI/MiniMax-H3 \
  --lora_path models/S2S3D/s2s3d_h3_lora/s2s3d_h3_lora.safetensors \
  --pdd_path models/S2S3D/s2s3d_h3_pdd/s2s3d_h3_pdd.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_inference_steps 8 \
  --seed 0 \
  --output_dir ./vis_h3_student \
  --devices cuda:0
