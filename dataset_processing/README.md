# S2S3D - DL3DV Dataset Processing Pipeline

A batch processing tool that turns the original [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) scenes into the training clips used by S2S3D: reconstructed 3D Gaussians, de-colored Gaussians, video depth, partial renderings, anchor images, captions and pre-encoded MiniMax-H3 latents.

## Prerequisites

### System Requirements

- **Linux** (tested on Ubuntu 20.04+)
- **GPU** with CUDA support and ≥24GB VRAM (≥80GB for captioning and text encoding)
- **Python 3.10** with the `s2s3d` environment from the [main README](../README.md)
- **FFmpeg**

### Required Models and Code

1. **Video Depth Anything** (code and the ViT-L checkpoint)
2. **Qwen3-VL-30B-A3B-Instruct** (captioner)
3. **MiniMax-H3 Ref2VA** video VAE, text encoder and processor (only needed for Step 6)

## Installation

### Step 1: Clone Video Depth Anything

```bash
cd dataset_processing
git clone https://github.com/DepthAnything/Video-Depth-Anything.git
```

### Step 2: Download the Depth Model and the Captioner

```bash
python download_tools.py
```

To download only one of them:

```bash
python download_tools.py --tools depth
python download_tools.py --tools captioner
```

### Step 3: Download the MiniMax-H3 Components

Return to the repository root after Step 2 to download the video VAE, text encoder and processor used by the pipeline.

```bash
cd ..
python scripts/download/download_h3.py --components video_vae text_encoder processor
```

### Step 4: Project Structure

Ensure your project directory has this structure:

```
scene-to-scene/
├── data/
│   ├── DL3DV-10K/                     (original dataset, see below)
│   └── DL3DV-S2S3D/                   (will be created automatically)
├── models/
│   ├── Video-Depth-Anything-Large/
│   │   └── video_depth_anything_vitl.pth
│   ├── Qwen/
│   │   └── Qwen3-VL-30B-A3B-Instruct/
│   └── MiniMaxAI/
│       └── MiniMax-H3/
├── scripts/download/
│   └── download_h3.py
└── dataset_processing/
    ├── Video-Depth-Anything/
    ├── reconstruct_gaussians.py
    ├── decolorize_gaussians.py
    ├── estimate_depth.py
    ├── build_clips.py
    ├── caption_clips.py
    ├── encode_clips.py
    └── run_pipeline.sh
```

## Dataset Download

Download the 960P release of DL3DV-10K (images and poses) by following the [official instructions](https://github.com/DL3DV-10K/Dataset) and place it under `data/DL3DV-10K/`.

**Note**: Due to the license of DL3DV-10K, we cannot redistribute the processed training data. You need to process the dataset with the tools in this folder.

Every scene folder must contain the nerfstudio-style `transforms.json` and the `images_4/` frames:

```
data/DL3DV-10K/
├── 1K/
│   ├── <scene_hash>/
│   │   ├── images_4/
│   │   │   ├── frame_00001.png
│   │   │   └── ...
│   │   └── transforms.json
│   └── ...
├── 2K/
└── ...
```

If a scene folder also contains `sparse_pc.ply` or a COLMAP model (`colmap/sparse/0/points3D.bin`), its points are used to initialize the Gaussians. Otherwise the Gaussians start from random points.

## Usage

From the repository root, enter the processing directory before running the commands below.

```bash
cd dataset_processing
```

Every processing script accepts `--split` and `--total_split` for parallel processing and skips work that is already done.

### Run the Whole Pipeline

Process splits 1, 2, 3 and 4 (out of 200 total splits), one process per split:

```bash
TOTAL_SPLIT=200 ./run_pipeline.sh 1 2 3 4
```

### Step 1: Reconstruct 3D Gaussians

Reconstruct every DL3DV scene into 3D Gaussians at 960x544:

```bash
python reconstruct_gaussians.py \
    --dl3dv_root ../data/DL3DV-10K \
    --data_root ../data/DL3DV-S2S3D
```

### Step 2: De-colorize the Gaussians

Keep the geometry of every Gaussian and replace its color with a uniform gray:

```bash
python decolorize_gaussians.py --data_root ../data/DL3DV-S2S3D
```

### Step 3: Estimate Video Depth

Run Video Depth Anything on every scene and fit the per-frame affine alignment to the Gaussian geometry:

```bash
python estimate_depth.py --data_root ../data/DL3DV-S2S3D
```

### Step 4: Build Clips

Sample 124-frame clips, pick 1 to 9 anchor images per clip, color the de-colored Gaussians from the anchors and render the partial rendering and depth videos:

```bash
python build_clips.py --data_root ../data/DL3DV-S2S3D
```

The Wan2.1 models work on 81-frame clips. To build clips for them:

```bash
python build_clips.py --data_root ../data/DL3DV-S2S3D --num_frames 81
```

### Step 5: Caption the Clips

Write one prompt per clip with Qwen3-VL:

```bash
python caption_clips.py --data_root ../data/DL3DV-S2S3D
```

### Step 6: Encode the Clips for MiniMax-H3

Pre-encode the videos and anchor images with the MiniMax-H3 video VAE and the prompts with the MiniMax-H3 text encoder:

```bash
python encode_clips.py --data_root ../data/DL3DV-S2S3D
```

The two stages can also be run separately:

```bash
python encode_clips.py --data_root ../data/DL3DV-S2S3D --stage latents
python encode_clips.py --data_root ../data/DL3DV-S2S3D --stage text
```

### Command Line Options

Shared by all scripts:

```
--data_root PATH              Processed dataset directory (default: data/DL3DV-S2S3D)
--config FILE                 Dataset configuration (default: configs/dataset.yaml)
--scenes ID1 ID2 ...          Scene list (space separated)
--split N1 N2 ...             Split numbers to process
--total_split N               Total number of splits
--device DEVICE               GPU to use (default: cuda:0)
--overwrite                   Redo work that is already on disk
```

Script-specific:

```
reconstruct_gaussians.py
  --dl3dv_root PATH           Original DL3DV-10K directory (default: data/DL3DV-10K)
  --images NAME               Image folder of a scene (default: images_4)
  --iterations N              Optimization iterations (default: 30000)

estimate_depth.py
  --vda_repo PATH             Video-Depth-Anything code (default: dataset_processing/Video-Depth-Anything)
  --vda_checkpoint FILE       Video Depth Anything ViT-L checkpoint

build_clips.py
  --num_frames N              Frames per clip (default: 124)
  --clips_per_scene N         Clips per scene (default: 12)
  --seed N                    Sampling seed (default: 0)
  --save_ply                  Also save the colored Gaussians of every clip

caption_clips.py
  --captioner PATH            Qwen3-VL checkpoint directory
  --caption_frames N          Frames shown to the captioner (default: 16)
  --batch_size N              Clips per generation call (default: 4)

encode_clips.py
  --h3_root PATH              MiniMax-H3 directory (default: models/MiniMaxAI/MiniMax-H3)
  --stage NAME                latents, text or all (default: all)
```

## Output

For each scene, the pipeline produces:

```
data/DL3DV-S2S3D/<scene_hash>/
├── images/
│   ├── frame_00001.jpg        (960x544 frames)
│   └── ...
├── cameras.json               (camera poses and intrinsics)
├── gaussians.ply              (reconstructed 3D Gaussians)
├── decolored.ply              (de-colored Gaussians)
├── depth_vda.npz              (Video Depth Anything inverse depth)
├── depth_affine.json          (per-frame affine alignment to the Gaussians)
├── reconstruction.json        (reconstruction report)
└── clips/
    └── f124_c00_a03/
        ├── gt.mp4             (target video)
        ├── partial.mp4        (partial rendering)
        ├── depth_vda.mp4      (aligned Video Depth Anything depth)
        ├── depth_gs.mp4       (depth rendered from the Gaussians)
        ├── anchors/
        │   ├── 00.png
        │   └── ...
        ├── meta.json          (frames, anchors, cameras, depth statistics)
        ├── caption.txt        (prompt)
        ├── latents.safetensors
        ├── latents.json
        └── text.safetensors
```

### Output Files

1. **Gaussians** (`gaussians.ply`, `decolored.ply`)
   - Standard 3DGS binary PLY with degree-0 spherical harmonics
   - `decolored.ply` shares the geometry of `gaussians.ply`, every color is gray 0.8

2. **Clip Videos** (`gt.mp4`, `partial.mp4`, `depth_vda.mp4`, `depth_gs.mp4`)
   - Resolution: 960x544, 24 fps
   - Length: 124 frames (81 frames for the Wan2.1 clips)
   - Codec: H.264 (libx264) with CRF 14, yuv444p for color and gray for depth

3. **Anchor Images** (`anchors/*.png`)
   - 1 to 9 images per clip, drawn from the clip window dilated by 50% on both sides
   - The number of anchors follows the bins 1 (40%), 2-3 (30%), 4-6 (20%), 7-9 (10%)

4. **Partial Rendering** (`partial.mp4`)
   - The de-colored Gaussians are colored from the anchor images by optimizing only the colors for 1500 rounds
   - Gaussians that no anchor observes stay gray

5. **Depth** (`depth_vda.mp4`, `depth_gs.mp4`)
   - `depth_vda.mp4`: Video Depth Anything aligned to the Gaussians with a per-frame affine fit, then normalized once for the whole clip
   - `depth_gs.mp4`: inverse depth rendered from the de-colored Gaussians, normalized once for the whole clip

6. **MiniMax-H3 Inputs** (`latents.safetensors`, `text.safetensors`)
   - Video VAE latents of the target, the partial rendering, both depth videos and the anchor images
   - Video VAE latents of the ground-truth head: the first 34 target frames with Gaussian noise (std 0.03) added. During training it replaces the head of the partial rendering with probability 0.5
   - Text encoder embedding of the prompt

### meta.json Structure

```json
{
  "scene": "<scene_hash>",
  "clip": "f124_c00_a03",
  "num_frames": 124,
  "width": 960,
  "height": 544,
  "fps": 24,
  "window_frames": [57, 58, "..."],
  "anchor_frames": [41, 96, 172],
  "num_anchors": 3,
  "optimize_rounds": 1500,
  "scene_scale": 7.31,
  "depth": {"vda": {"affine": ["..."], "lo": 0.11, "hi": 1.92}, "gs": {"lo": 0.09, "hi": 1.87}},
  "cameras": {
    "target_pose": ["124 camera-to-world matrices (OpenCV convention)"],
    "target_K": ["124 intrinsic matrices at 960x544"],
    "anchor_pose": ["..."],
    "anchor_K": ["..."]
  }
}
```

## Configuration

Edit `configs/dataset.yaml` for customization:

```yaml
width: 960
height: 544
fps: 24
num_frames: 124
clips_per_scene: 12
reconstruction:
  iterations: 30000
decolorization:
  gray: 0.8
anchors:
  min_anchors: 1
  max_anchors: 9
painting:
  optimize_rounds: 1500
gt_head:
  frames: 34
  noise: 0.03
```

`gt_head.frames` must be a multiple of 17 (one MiniMax-H3 VAE chunk). 34 frames are two chunks, 27% of a 124-frame clip.

## Acknowledgments

- [DL3DV-10K](https://github.com/DL3DV-10K/Dataset)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
- [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything)
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
