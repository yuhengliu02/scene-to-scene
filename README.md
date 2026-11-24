<div align="center" style="margin-top: 0px; margin-bottom: 0px;">
<a href="https://youtu.be/CqyH2YdvOxE"><img src="res/banner.png" alt="S2S3D banner"></a>
<h1>Scene-to-Scene Translation in 3D with Video Generative Priors</h1>


[![Project Page](res/badges/project.svg)](PROJECT_PAGE_URL)
[![arXiv](res/badges/arxiv.svg)](ARXIV_URL)
[![Hugging Face Models](res/badges/models.svg)](https://huggingface.co/Yuheng02/S2S3D)
[![YouTube](res/badges/youtube.svg)](https://youtu.be/CqyH2YdvOxE)

<p align="center">
  <strong>Yuheng&nbsp;Liu</strong><sup>1</sup> &emsp; <strong>Xinke&nbsp;Li</strong><sup>2</sup> &emsp; <strong>Lingxiao&nbsp;Li</strong><sup>3</sup> &emsp; <strong>Ning&nbsp;Yu</strong><sup>3</sup><br>
  <strong>Xiaohui&nbsp;Xie</strong><sup>1</sup> &emsp; <strong>Paul&nbsp;Debevec</strong><sup>3</sup> &emsp; <strong>Roshni&nbsp;Cooper</strong><sup>3</sup> &emsp; <strong>Yiwei&nbsp;Zhao</strong><sup>3</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;<em>UC&nbsp;Irvine</em> &ensp;·&ensp; <sup>2</sup>&nbsp;<em>City&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong</em> &ensp;·&ensp; <sup>3</sup>&nbsp;<em>Netflix</em>
</p>

</div>


## Updates

- **[2026-11]** 🎉 Initial release of code and the Wan2.1-1.3B model


## Introduction

Scene-to-scene translation seeks to alter a 3D scene's appearance consistently across viewpoints, yet collecting paired multi-view editing data at scale remains a bottleneck. We present S2S3D, a unified framework that pairs an image editor for editing sparse anchor views with a shared video generative prior for multi-view propagation. Our key insight is that fitting edited anchors to a decolorized Gaussian scene casts multi-view propagation as geometry-conditioned video completion, enabling us to fine-tune the video prior only on unedited videos. Throughout generation, the Gaussian scene serves as an evolving spatial memory: with geometry fixed, it accumulates generated appearance across clips and renders updated views to condition subsequent clips. Finally, joint geometry and appearance fitting consolidates the generated video into a renderable scene. Without task-specific retraining, S2S3D matches specialized methods across artistic stylization, interior redesign, environmental changes, and lighting modification. 

This repository provides the dataset processing pipeline on DL3DV-10K, inference code for four models (Wan2.1-1.3B, Wan2.1-14B, MiniMax-H3 Teacher and MiniMax-H3 Student), training code for the MiniMax-H3 Teacher, and the distillation of the Teacher into the few-step Student with Parallel Decoding Distillation.

## Environment Setup

### Prerequisites

- **OS**: Linux (tested on Ubuntu 20.04+)
- **GPU**: CUDA-compatible GPU with ≥32GB VRAM for Wan2.1-1.3B, ≥64GB for Wan2.1-14B, 80GB for MiniMax-H3
- **CUDA**: 12.8
- **Python**: 3.10
- **FFmpeg**: For video processing

### Step 1: Create Conda Environment

```bash
# Clone repository
git clone https://github.com/yuhengliu02/scene-to-scene.git
cd scene-to-scene

# Create and activate conda environment
conda create -n s2s3d python=3.10
conda activate s2s3d

# CUDA toolkit (gsplat compiles its CUDA kernels on first use)
conda install -c nvidia/label/cuda-12.8.0 cuda-toolkit=12.8

# Install PyTorch
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# Install S2S3D and DiffSynth-Studio
# DiffSynth-Studio: https://github.com/modelscope/DiffSynth-Studio
pip install -e .
```

### Step 2: Download Base Models

All S2S3D models are LoRA adapters, so the base models are required.

**Wan2.1** ([Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) and [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers)):

```bash
# Wan2.1-T2V-1.3B
python download_wan2.1.py --model 1.3B

# Wan2.1-T2V-14B
python download_wan2.1.py --model 14B
```

**MiniMax-H3** ([MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3)):

```bash
python download_h3.py
```

### Step 3: Download S2S3D Models

| Model | Base Model | Status |
|---|---|---|
| S2S3D Wan2.1-1.3B | Wan2.1-T2V-1.3B | ✅ Released |
| S2S3D Wan2.1-14B | Wan2.1-T2V-14B | To be released on December 25, 2026 |
| S2S3D H3 Teacher | MiniMax-H3 Ref2VA | To be released after the paper is accepted |
| S2S3D H3 Student | MiniMax-H3 Ref2VA | To be released after the paper is accepted |

```bash
# Option 1: Using our download script
python download_s2s3d_models.py

# Option 2: Manual download from Hugging Face
# Visit: https://huggingface.co/Yuheng02/S2S3D
# Download the following files:
# - wan2.1-1.3b.safetensors → models/S2S3D/Wan2.1-1.3B/
# - wan2.1-14b.safetensors  → models/S2S3D/Wan2.1-14B/
# - h3-teacher.safetensors  → models/S2S3D/H3-Teacher/
# - h3-student.safetensors  → models/S2S3D/H3-Student/
```

Final model directory structure:
```
models/
├── Wan-AI/
│   ├── Wan2.1-T2V-1.3B-Diffusers/
│   └── Wan2.1-T2V-14B-Diffusers/
├── MiniMaxAI/
│   └── MiniMax-H3/
│       └── Ref2VA/
└── S2S3D/
    ├── Wan2.1-1.3B/
    │   └── wan2.1-1.3b.safetensors
    ├── Wan2.1-14B/
    │   └── wan2.1-14b.safetensors
    ├── H3-Teacher/
    │   └── h3-teacher.safetensors
    └── H3-Student/
        └── h3-student.safetensors
```

## Dataset

### DL3DV-S2S3D Dataset

Our models are trained on clips built from [DL3DV-10K](https://github.com/DL3DV-10K/Dataset).

**Note**: Due to the license of DL3DV-10K, we cannot release the processed training data. You need to process DL3DV-10K using our open-source processing tools.

### Processing Pipeline

We provide a complete pipeline that turns the original DL3DV-10K scenes into training clips:

1. **Gaussian reconstruction**: every scene is reconstructed into 3D Gaussians
2. **De-colorization**: the Gaussians keep their geometry and get a uniform gray color
3. **Depth estimation**: Video Depth Anything depth, aligned to the Gaussians
4. **Clip building**: 124-frame clips, 1 to 9 anchor images per clip, the de-colored Gaussians are colored from the anchors and rendered into the partial rendering
5. **Captioning**: one prompt per clip, written by Qwen3-VL
6. **Encoding**: videos, anchor images and prompts are pre-encoded for MiniMax-H3

```bash
cd dataset_processing

# Download the tools (see dataset_processing/README.md)
# Then run the whole pipeline
TOTAL_SPLIT=200 ./run_pipeline.sh 1 2 3 4  # Process splits 1-4 out of 200
```

**Output**: Each clip contains:
- 124-frame target video (960x544, 24fps)
- Partial rendering video
- Depth videos (Video Depth Anything and Gaussian depth)
- 1 to 9 anchor images
- Text prompt
- Pre-encoded MiniMax-H3 latents and text embedding

For detailed processing instructions, see [dataset_processing/README.md](dataset_processing/README.md)

### Dataset Structure

After processing, the dataset is organized as follows:

```
data/DL3DV-S2S3D/
├── <scene_hash>/
│   ├── images/
│   ├── cameras.json
│   ├── gaussians.ply
│   ├── decolored.ply
│   ├── depth_vda.npz
│   ├── depth_affine.json
│   └── clips/
│       ├── f124_c00_a03/
│       │   ├── gt.mp4
│       │   ├── partial.mp4
│       │   ├── depth_vda.mp4
│       │   ├── depth_gs.mp4
│       │   ├── anchors/
│       │   ├── meta.json
│       │   ├── caption.txt
│       │   ├── latents.safetensors
│       │   └── text.safetensors
│       └── ...
├── <scene_hash>/
└── ...
```

## Inference

All models take the same inputs, read from a clip folder:

- **Anchor images**: 1 to 9 images (`anchors/*.png`)
- **Text prompt**: `caption.txt`, or `--prompt`
- **Depth video**: Video Depth Anything depth (`--depth vda`) or Gaussian depth (`--depth gs`)
- **Partial rendering video**: `partial.mp4`

`--clip_dir` can be a single clip folder or any folder that contains clips.

### Wan2.1-1.3B

```bash
# Basic usage
python infer_wan.py \
  --config configs/wan21_1p3b.yaml \
  --ckpt_path models/S2S3D/Wan2.1-1.3B/wan2.1-1.3b.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_frames 81 \
  --num_inference_steps 50 \
  --seed 0 \
  --save_comparison \
  --output_dir ./vis_wan2.1_1.3b \
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7

# Or use the provided script
./infer_wan_1p3b.sh
```

### Wan2.1-14B

```bash
python infer_wan.py \
  --config configs/wan21_14b.yaml \
  --ckpt_path models/S2S3D/Wan2.1-14B/wan2.1-14b.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_frames 81 \
  --num_inference_steps 50 \
  --seed 0 \
  --save_comparison \
  --output_dir ./vis_wan2.1_14b \
  --devices cuda:0

# Or use the provided script
./infer_wan_14b.sh
```

**Parameters**:
- `--depth`: Depth condition (`vda`, `gs`)
- `--num_frames`: Frames to generate (default: 81). Longer clips are cut to their first 81 frames
- `--prompt`: Text prompt that replaces `caption.txt`
- `--save_comparison`: Also save the partial rendering, depth, generated and target videos side by side

### H3 Teacher

```bash
python infer_h3.py \
  --h3_root models/MiniMaxAI/MiniMax-H3 \
  --lora_path models/S2S3D/H3-Teacher/h3-teacher.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_inference_steps 50 \
  --seed 0 \
  --output_dir ./vis_h3_teacher \
  --devices cuda:0

# Or use the provided script
./infer_h3_teacher.sh
```

### H3 Student

The Student is distilled from the Teacher and generates a 124-frame clip in 8 or 4 steps:

```bash
python infer_h3.py \
  --h3_root models/MiniMaxAI/MiniMax-H3 \
  --lora_path models/S2S3D/H3-Teacher/h3-teacher.safetensors \
  --pdd_path models/S2S3D/H3-Student/h3-student.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_inference_steps 8 \
  --seed 0 \
  --output_dir ./vis_h3_student \
  --devices cuda:0

# Or use the provided script
./infer_h3_student.sh
```

**Parameters**:
- `--lora_path`: Teacher LoRA (the Student is applied on top of it)
- `--pdd_path`: Student checkpoint
- `--num_inference_steps`: 50 for the Teacher, `8` or `4` for the Student
- `--max_anchors`: Maximum number of anchor images (default: 9)

The H3 models read the pre-encoded `latents.safetensors` and `text.safetensors` of a clip when they exist, and encode the videos, anchor images and prompt on the fly otherwise.

## Training

### Data Preparation

**Process DL3DV-10K** (see [Dataset](#dataset) section above). Training reads the pre-encoded 124-frame clips.

### Training H3 Teacher

```bash
./train_h3_teacher.sh
```

**Configuration**:
- Edit `train_h3_teacher.sh` to customize:
  - Data paths (`DATA_ROOT`)
  - Model paths (`H3_ROOT`)
  - Training hyperparameters (LoRA rank, learning rate, gradient accumulation, etc.)
  - Output directory (`OUTPUT_PATH`)

**Conditions**:
- `--max_anchors`: Maximum number of anchor images per clip (default: 9)
- `--gs_depth_prob`: Probability of using the Gaussian depth instead of the Video Depth Anything depth (default: 0.5)
- `--gt_head_p`: Probability that the partial rendering starts with a ground-truth head (default: 0.5). The head is the first 34 frames of the target video (two VAE chunks, 27% of the clip) with Gaussian noise of std 0.03. Its length and noise are set by `gt_head` in `configs/dataset.yaml` and are encoded in Step 6 of the dataset processing

The MiniMax-H3 transformer is sharded across all GPUs, so the Teacher is trained on at least 8 GPUs with 80GB each. Our Teacher uses 16 GPUs with 2 accumulated batches (effective batch size 32) for 2000 steps.

### Distilling H3 Student

```bash
# Distill the Teacher into a few-step Student
./distill_h3_student.sh
```

**Configuration**:
- Similar to Teacher training, edit `distill_h3_student.sh` for custom settings
- Requires a trained Teacher LoRA (`TEACHER_LORA`)

The Student is trained with Parallel Decoding Distillation on a 32-interval time grid and supports 8-step and 4-step sampling with the same checkpoint. Distillation is data-free: it only reads the conditions of the training clips. Our Student uses 32 GPUs.

### Monitoring Training

Training logs and checkpoints are saved to `OUTPUT_PATH`:

```
OUTPUT_PATH/
├── checkpoints/
│   ├── step-50.safetensors
│   ├── train_state-50.pt
│   └── ...
└── logs/
    └── loss.csv
```

Training resumes from the latest checkpoint in `OUTPUT_PATH` when it is launched again.

## Project Structure

```
scene-to-scene/
├── configs/                    # Configuration files
├── data/                       # Dataset directory
├── dataset_processing/         # DL3DV dataset processing pipeline
├── diffsynth/                  # DiffSynth-Studio (MiniMax-H3 pipeline)
├── models/                     # Model checkpoints
├── output/                     # Training outputs
├── s2s3d/                      # Core S2S3D modules
├── infer_wan.py                # Wan2.1-1.3B / Wan2.1-14B inference script
├── infer_h3.py                 # H3 Teacher / H3 Student inference script
├── train_h3_teacher.py         # H3 Teacher training script
├── distill_h3_student.py       # H3 Student distillation script
├── download_wan2.1.py          # Download Wan2.1 base models
├── download_h3.py              # Download MiniMax-H3 base model
└── download_s2s3d_models.py    # Download S2S3D models
```

## Acknowledgments

We thank the following projects for their inspiring work, our code is partially based on the code from these projects:

- **[Parallel Decoding Distillation](https://arxiv.org/abs/2607.26004)**: Few-step distillation of flow models with parallel output heads
- **[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)**: Diffusion model library and the MiniMax-H3 pipeline

## Citation

If you find S2S3D useful for your research, please cite:

```bibtex
@article{s2s3d2026,
  title={Scene-to-Scene Translation in 3D with Video Generative Priors},
  author={Yuheng Liu and Xinke Li and Lingxiao Li and Ning Yu and Xiaohui Xie and Paul Debevec and Roshni Cooper and Yiwei Zhao},
  journal={JOURNAL},
  year={2026}
}
```

## Contact

For questions or issues:
- Email: yuhengliu02@gmail.com
- GitHub Issues: [Open an issue](https://github.com/yuhengliu02/scene-to-scene/issues)
