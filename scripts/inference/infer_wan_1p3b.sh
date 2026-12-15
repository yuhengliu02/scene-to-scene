#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python scripts/inference/infer_wan.py \
  --config configs/wan21_1p3b.yaml \
  --ckpt_path models/S2S3D/s2s3d_wan21_1_3_lora/s2s3d_wan21_1_3_lora.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_frames 81 \
  --num_inference_steps 50 \
  --seed 0 \
  --save_comparison \
  --output_dir ./vis_wan2.1_1.3b \
  --devices cuda:0
