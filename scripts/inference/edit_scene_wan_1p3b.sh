#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

SCENE_DIR=${SCENE_DIR:?"set SCENE_DIR to a processed scene, e.g. data/DL3DV-S2S3D/<scene_hash>"}
ANCHOR_DIR=${ANCHOR_DIR:?"set ANCHOR_DIR to the folder of edited views"}
PROMPT=${PROMPT:?"set PROMPT to a description of the edited scene"}

python scripts/inference/edit_scene.py \
  --model wan \
  --config configs/wan21_1p3b.yaml \
  --ckpt_path models/S2S3D/s2s3d_wan21_1_3_lora/s2s3d_wan21_1_3_lora.safetensors \
  --scene_dir "${SCENE_DIR}" \
  --anchor_dir "${ANCHOR_DIR}" \
  --prompt "${PROMPT}" \
  --num_inference_steps 50 \
  --output_dir ./edit_wan2.1_1.3b \
  --device cuda:0
