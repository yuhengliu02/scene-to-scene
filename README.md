<div align="center" style="margin-top: 0px; margin-bottom: 0px;">
<a href="https://youtu.be/CqyH2YdvOxE"><img src="res/banner.png" alt="S2S3D banner"></a>
<h1>Scene-to-Scene Translation in 3D with Video Generative Priors</h1>


[![Project Page](res/badges/project.svg)](https://yuheng.ink/project-page/scene-to-scene/)
[![arXiv](res/badges/arxiv.svg)](https://arxiv.org/abs/2612.36757)
[![Hugging Face Models](res/badges/models.svg)](https://huggingface.co/Yuheng02/scene-to-scene)
[![YouTube](res/badges/youtube.svg)](https://youtu.be/CqyH2YdvOxE)

<p align="center">
  <strong>Yuheng&nbsp;Liu</strong><sup>1</sup> &emsp; <strong>Xinke&nbsp;Li</strong><sup>2</sup> &emsp; <strong>Lingxiao&nbsp;Li</strong><sup>3</sup> &emsp; <strong>Ning&nbsp;Yu</strong><sup>3</sup><br>
  <strong>Xiaohui&nbsp;Xie</strong><sup>1</sup> &emsp; <strong>Paul&nbsp;Debevec</strong><sup>3</sup> &emsp; <strong>Roshni&nbsp;Cooper</strong><sup>3</sup> &emsp; <strong>Yiwei&nbsp;Zhao</strong><sup>3</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;<em>UC&nbsp;Irvine</em> &ensp;·&ensp; <sup>2</sup>&nbsp;<em>City&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong</em> &ensp;·&ensp; <sup>3</sup>&nbsp;<em>Netflix</em>
</p>

<a href="https://youtu.be/CqyH2YdvOxE"><img src="res/watch-4k-demo.svg" width="100%" alt="Click to watch the 4K demo on YouTube"></a>

</div>

https://github.com/user-attachments/assets/6297a8e4-eac4-4ecd-9a26-85c404d095e0

<a name="updates"></a>

## ![Updates](res/headings/updates.svg)

- **[2026-12]** 🎉 Initial release of code and the Wan2.1-1.3B model


<a name="introduction"></a>

## ![Introduction](res/headings/introduction.svg)

S2S3D turns a few edited views into a consistently edited, renderable 3D scene by guiding video generation with 3D Gaussians, without requiring paired multi-view editing data.

This repository provides the dataset processing pipeline on DL3DV-10K, inference code for four models (Wan2.1-1.3B, Wan2.1-14B, MiniMax-H3 Teacher and MiniMax-H3 Student), scene editing that turns edited views into edited 3D Gaussians, training code for the MiniMax-H3 Teacher, and the distillation of the Teacher into the few-step Student with Parallel Decoding Distillation.

<a name="gallery"></a>

## ![Gallery](res/headings/gallery.svg)

<p align="center">
  <a href="https://youtu.be/175e4ZA5DlU"><img src="res/artistic-stylization-cover.webp" width="31%" alt="Watch Artistic Stylization on YouTube"></a>&nbsp;
  <a href="https://youtu.be/XSr_8KY0WKo"><img src="res/interior-redesign-cover.webp" width="31%" alt="Watch Interior Redesign on YouTube"></a>&nbsp;
  <a href="https://youtu.be/ONJaKi0lwks"><img src="res/environmental-changes-cover.webp" width="31%" alt="Watch Environmental Changes on YouTube"></a><br>
  <a href="https://youtu.be/175e4ZA5DlU"><img src="res/gallery/artistic-stylization.svg" width="31%" alt="Artistic Stylization"></a>&nbsp;
  <a href="https://youtu.be/XSr_8KY0WKo"><img src="res/gallery/interior-redesign.svg" width="31%" alt="Interior Redesign"></a>&nbsp;
  <a href="https://youtu.be/ONJaKi0lwks"><img src="res/gallery/environmental-changes.svg" width="31%" alt="Environmental Changes"></a>
</p>

<p align="center">
  <a href="https://youtu.be/Hl8zqWxVitU"><img src="res/lighting-modification-cover.webp" width="31%" alt="Watch Lighting Modification on YouTube"></a>&nbsp;
  <a href="https://youtu.be/oM3WgxYwUEw"><img src="res/stranger-things-cover.webp" width="31%" alt="Watch Stranger Things on YouTube"></a>&nbsp;
  <a href="https://youtu.be/CqyH2YdvOxE"><img src="res/main-promo-cover.webp" width="31%" alt="Watch Main Demo on YouTube"></a><br>
  <a href="https://youtu.be/Hl8zqWxVitU"><img src="res/gallery/lighting-modification.svg" width="31%" alt="Lighting Modification"></a>&nbsp;
  <a href="https://youtu.be/oM3WgxYwUEw"><img src="res/gallery/stranger-things.svg" width="31%" alt="Stranger Things"></a>&nbsp;
  <a href="https://youtu.be/CqyH2YdvOxE"><img src="res/gallery/main-promo.svg" width="31%" alt="Main Demo"></a>
</p>

<a name="environment-setup"></a>

## ![Environment Setup](res/headings/environment-setup.svg)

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

Run the download, inference, training and distillation commands from the repository root.

All S2S3D models are LoRA adapters, so the base models are required.

**Wan2.1** ([Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) and [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers)):

```bash
# Wan2.1-T2V-1.3B
python scripts/download/download_wan2.1.py --model 1.3B

# Wan2.1-T2V-14B
python scripts/download/download_wan2.1.py --model 14B
```

**MiniMax-H3** ([MiniMax-H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3)):

```bash
python scripts/download/download_h3.py
```

### Step 3: Download S2S3D Models

| Model | Base Model | Status |
|---|---|---|
| S2S3D Wan2.1-1.3B | Wan2.1-T2V-1.3B | ✅ Released |
| S2S3D Wan2.1-14B | Wan2.1-T2V-14B | To be released on January 31, 2027 |
| S2S3D H3 Teacher | MiniMax-H3 Ref2VA | To be released after the paper is accepted |
| S2S3D H3 Student | MiniMax-H3 Ref2VA | To be released after the paper is accepted |

```bash
# Option 1: Using our download script
python scripts/download/download_s2s3d_models.py

# Option 2: Manual download from Hugging Face
# Visit: https://huggingface.co/Yuheng02/scene-to-scene
# Download the following files:
# - s2s3d_wan21_1_3_lora.safetensors → models/S2S3D/s2s3d_wan21_1_3_lora/
# - s2s3d_wan21_14_lora.safetensors  → models/S2S3D/s2s3d_wan21_14_lora/
# - s2s3d_h3_lora.safetensors        → models/S2S3D/s2s3d_h3_lora/
# - s2s3d_h3_pdd.safetensors         → models/S2S3D/s2s3d_h3_pdd/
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
    ├── s2s3d_wan21_1_3_lora/
    │   └── s2s3d_wan21_1_3_lora.safetensors
    ├── s2s3d_wan21_14_lora/
    │   └── s2s3d_wan21_14_lora.safetensors
    ├── s2s3d_h3_lora/
    │   └── s2s3d_h3_lora.safetensors
    └── s2s3d_h3_pdd/
        └── s2s3d_h3_pdd.safetensors
```

<a name="dataset"></a>

## ![Dataset](res/headings/dataset.svg)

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
cd ..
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

<a name="inference"></a>

## ![Inference](res/headings/inference.svg)

All models take the same inputs, read from a clip folder:

- **Anchor images**: 1 to 9 images (`anchors/*.png`)
- **Text prompt**: `caption.txt`, or `--prompt`
- **Depth video**: Video Depth Anything depth (`--depth vda`) or Gaussian depth (`--depth gs`)
- **Partial rendering video**: `partial.mp4`

`--clip_dir` can be a single clip folder or any folder that contains clips.

### Wan2.1-1.3B

```bash
# Basic usage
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
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7

# Or use the provided script
./scripts/inference/infer_wan_1p3b.sh
```

### Wan2.1-14B

```bash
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

# Or use the provided script
./scripts/inference/infer_wan_14b.sh
```

**Parameters**:
- `--depth`: Depth condition (`vda`, `gs`)
- `--num_frames`: Frames to generate (default: 81). Longer clips are cut to their first 81 frames
- `--prompt`: Text prompt that replaces `caption.txt`
- `--save_comparison`: Also save the partial rendering, depth, generated and target videos side by side

### H3 Teacher

```bash
python scripts/inference/infer_h3.py \
  --h3_root models/MiniMaxAI/MiniMax-H3 \
  --lora_path models/S2S3D/s2s3d_h3_lora/s2s3d_h3_lora.safetensors \
  --clip_dir data/DL3DV-S2S3D \
  --depth vda \
  --num_inference_steps 50 \
  --seed 0 \
  --output_dir ./vis_h3_teacher \
  --devices cuda:0

# Or use the provided script
./scripts/inference/infer_h3_teacher.sh
```

### H3 Student

The Student is distilled from the Teacher and generates a 124-frame clip in 8 or 4 steps:

```bash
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

# Or use the provided script
./scripts/inference/infer_h3_student.sh
```

**Parameters**:
- `--lora_path`: Teacher LoRA (the Student is applied on top of it)
- `--pdd_path`: Student checkpoint
- `--num_inference_steps`: 50 for the Teacher, `8` or `4` for the Student
- `--max_anchors`: Maximum number of anchor images (default: 9)

The H3 models read the pre-encoded `latents.safetensors` and `text.safetensors` of a clip when they exist, and encode the videos, anchor images and prompt on the fly otherwise.

### Scene Editing

`scripts/inference/edit_scene.py` edits a whole scene from a few edited views and returns edited 3D Gaussians:

1. **Initialization**: the de-colored Gaussians are colored from the edited views (color only, geometry fixed, 1500 rounds)
2. **Clip-by-clip generation**: the camera trajectory of the scene is split into overlapping clips. Each clip is generated from the partial rendering of the current Gaussians, the depth video and the edited views
3. **Gaussian update**: after every clip, the new frames are written back into the de-colored Gaussians (color only, geometry fixed, 1500 rounds), so the next clip sees them in its partial rendering
4. **Full optimization**: all parameters of the de-colored Gaussians are optimized on the generated video (1500 rounds, with densification and pruning)

**Prepare the scene**: process it with Steps 1 to 3 of the dataset processing (Gaussian reconstruction, de-colorization, depth estimation). Any capture in the DL3DV-10K layout can be used, for example:

```bash
cd dataset_processing
python reconstruct_gaussians.py --dl3dv_root ../data/DL3DV-10K --scenes <scene_hash>
python decolorize_gaussians.py --scenes <scene_hash>
python estimate_depth.py --scenes <scene_hash>
cd ..
```

**Edit the views**: edit 1 to 9 views of the scene with any image editing model and save them in one folder. Each file is named by the frame number of its camera, for example `00041.png` for `images/frame_00041.jpg`.

**Run**:

```bash
# MiniMax-H3 Student
python scripts/inference/edit_scene.py \
  --model h3 \
  --lora_path models/S2S3D/s2s3d_h3_lora/s2s3d_h3_lora.safetensors \
  --pdd_path models/S2S3D/s2s3d_h3_pdd/s2s3d_h3_pdd.safetensors \
  --scene_dir data/DL3DV-S2S3D/<scene_hash> \
  --anchor_dir edits/<scene_hash> \
  --prompt "A description of the edited scene" \
  --output_dir ./edit_h3_student

# Wan2.1-1.3B
python scripts/inference/edit_scene.py \
  --model wan \
  --config configs/wan21_1p3b.yaml \
  --ckpt_path models/S2S3D/s2s3d_wan21_1_3_lora/s2s3d_wan21_1_3_lora.safetensors \
  --scene_dir data/DL3DV-S2S3D/<scene_hash> \
  --anchor_dir edits/<scene_hash> \
  --prompt "A description of the edited scene" \
  --output_dir ./edit_wan2.1_1.3b

# Or use the provided scripts
SCENE_DIR=data/DL3DV-S2S3D/<scene_hash> ANCHOR_DIR=edits/<scene_hash> PROMPT="..." ./scripts/inference/edit_scene_h3_student.sh
SCENE_DIR=data/DL3DV-S2S3D/<scene_hash> ANCHOR_DIR=edits/<scene_hash> PROMPT="..." ./scripts/inference/edit_scene_wan_1p3b.sh
```

**Outputs**:

```
OUTPUT_DIR/
├── anchors/                    # The edited views at the scene resolution
├── clips/
│   ├── clip_00/
│   │   ├── partial.mp4         # Partial rendering of the Gaussians
│   │   ├── depth.mp4           # Depth condition
│   │   └── generated.mp4       # Generated clip
│   └── ...
├── generated.mp4               # Generated video, one frame per camera of the scene
├── rollout.json                # Settings, clip layout and timings
├── fullgs.ply                  # Edited 3D Gaussians after the full optimization
├── fullgs.mp4                  # Rendering of fullgs.ply along the trajectory
└── fullgs.json                 # Gaussian count and PSNR against the generated video
```

**Parameters**:
- `--seed_rounds`, `--writeback_rounds`, `--fullgs_rounds`: Rounds of the initialization, the Gaussian updates and the full optimization (default: 1500 each)
- `--overlap_frames`: Frames shared by consecutive clips (default: 34 for H3, 20 for Wan2.1)
- `--overlap_source`: `generated` starts each clip from the frames generated by the previous clip (default for H3), `render` from the partial rendering (default for Wan2.1)
- `--depth`: Depth condition (`vda`, `gs`)
- `--max_clips`: Stop after the first N clips

When `generated.mp4` and `rollout.json` already exist in `--output_dir`, the generation is skipped and only the full optimization runs again.

<a name="training"></a>

## ![Training](res/headings/training.svg)

### Data Preparation

**Process DL3DV-10K** (see [Dataset](#dataset) section above). Training reads the pre-encoded 124-frame clips.

### Training H3 Teacher

```bash
./scripts/training/train_h3_teacher.sh
```

**Configuration**:
- Edit `scripts/training/train_h3_teacher.sh` to customize:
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
./scripts/distillation/distill_h3_student.sh
```

**Configuration**:
- Similar to Teacher training, edit `scripts/distillation/distill_h3_student.sh` for custom settings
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

<a name="project-structure"></a>

## ![Project Structure](res/headings/project-structure.svg)

```
scene-to-scene/
├── configs/                    # Configuration files
├── data/                       # Dataset directory
├── dataset_processing/         # DL3DV dataset processing pipeline
├── diffsynth/                  # DiffSynth-Studio (MiniMax-H3 pipeline)
├── models/                     # Model checkpoints
├── output/                     # Training outputs
├── s2s3d/                      # Core S2S3D modules
├── scripts/
│   ├── download/               # Base models and S2S3D adapters
│   ├── inference/              # Clip inference and scene editing
│   ├── training/               # H3 Teacher training
│   └── distillation/           # H3 Student distillation
└── pyproject.toml              # Package metadata and dependencies
```

<a name="acknowledgments"></a>

## ![Acknowledgments](res/headings/acknowledgments.svg)

We thank the following projects for their inspiring work, our code is partially based on the code from these projects:

- **[Parallel Decoding Distillation](https://arxiv.org/abs/2607.26004)**: Few-step distillation of flow models with parallel output heads
- **[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)**: Diffusion model library and the MiniMax-H3 pipeline

<a name="citation"></a>

## ![Citation](res/headings/citation.svg)

If you find S2S3D useful for your research, please cite:

```bibtex
@misc{liu2026scenetoscenetranslation3dvideo,
  title={Scene-to-Scene Translation in 3D with Video Generative Priors},
  author={Yuheng Liu and Xinke Li and Lingxiao Li and Ning Yu and Xiaohui Xie and Paul Debevec and Roshni Cooper and Yiwei Zhao},
  year={2026},
  eprint={2612.36757},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.36757}
}
```

<a name="contact"></a>

## ![Contact](res/headings/contact.svg)

For questions or issues:
- Email: yuhengliu02@gmail.com
- GitHub Issues: [Open an issue](https://github.com/yuhengliu02/scene-to-scene/issues)
