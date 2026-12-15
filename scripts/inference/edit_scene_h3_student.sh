#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

SCENE_DIR=${SCENE_DIR:?"set SCENE_DIR to a processed scene, e.g. data/DL3DV-S2S3D/<scene_hash>"}
ANCHOR_DIR=${ANCHOR_DIR:?"set ANCHOR_DIR to the folder of edited views"}
PROMPT=${PROMPT:?"set PROMPT to a description of the edited scene"}

python scripts/inference/edit_scene.py \
  --model h3 \
  --h3_root models/MiniMaxAI/MiniMax-H3 \
  --lora_path models/S2S3D/s2s3d_h3_lora/s2s3d_h3_lora.safetensors \
  --pdd_path models/S2S3D/s2s3d_h3_pdd/s2s3d_h3_pdd.safetensors \
  --scene_dir "${SCENE_DIR}" \
  --anchor_dir "${ANCHOR_DIR}" \
  --prompt "${PROMPT}" \
  --num_inference_steps 8 \
  --output_dir ./edit_h3_student \
  --device cuda:0
