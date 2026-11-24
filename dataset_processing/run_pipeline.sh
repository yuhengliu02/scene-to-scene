#!/usr/bin/env bash
set -e

DL3DV_ROOT=${DL3DV_ROOT:-"../data/DL3DV-10K"}
DATA_ROOT=${DATA_ROOT:-"../data/DL3DV-S2S3D"}
TOTAL_SPLIT=${TOTAL_SPLIT:-1}
SPLITS=${@:-1}
NUM_GPUS=$(nvidia-smi -L | wc -l)

for SPLIT in ${SPLITS}; do
  (
    export CUDA_VISIBLE_DEVICES=$(( (SPLIT - 1) % NUM_GPUS ))
    COMMON="--data_root ${DATA_ROOT} --split ${SPLIT} --total_split ${TOTAL_SPLIT}"
    python reconstruct_gaussians.py --dl3dv_root ${DL3DV_ROOT} ${COMMON}
    python decolorize_gaussians.py ${COMMON}
    python estimate_depth.py ${COMMON}
    python build_clips.py ${COMMON}
    python caption_clips.py ${COMMON}
    python encode_clips.py ${COMMON}
  ) &
done
wait
