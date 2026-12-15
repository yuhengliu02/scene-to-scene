#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python scripts/inference/infer_wan.py \
  --config configs/wan21_14b.yaml \
  --ckpt_path models/S2S3D/s2s3d_wan21_14_lora/s2s3d_wan21_14_lora.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_frames 81 \
  --num_inference_steps 50 \
  --seed 0 \
  --save_comparison \
  --output_dir ./vis_wan2.1_14b \
  --devices cuda:0
