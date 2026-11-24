import glob
import json
import os
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")

from diffsynth.pipelines.minimax_h3_audio_video import (
    MiniMaxH3Pipeline, MiniMaxH3Unit_PromptEmbedder, MiniMaxH3Unit_ReferenceEncoder, ModelConfig)

from s2s3d.video_io import read_video

REF_VIDEO_SHORT_EDGE = 544
REF_IMAGE_SHORT_EDGE = 544
REF_VIDEO_MAX_PIXELS = 16777216
VAE_CHUNK_FRAMES, VAE_CHUNK_TOKENS = 17, 5
STREAMS = {"gt": "gt.mp4", "render": "partial.mp4", "depth_vda": "depth_vda.mp4", "depth_gs": "depth_gs.mp4"}
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "models" / "MiniMaxAI" / "MiniMax-H3"


def h3_files(root=None):
    base = Path(root or DEFAULT_ROOT) / "Ref2VA"
    files = {
        "transformer": sorted(glob.glob(str(base / "transformer" / "model-*.safetensors"))),
        "text_encoder": sorted(glob.glob(str(base / "text_encoder" / "model-*.safetensors"))),
        "video_vae": str(base / "video_vae" / "source" / "model.safetensors"),
        "audio_vae": str(base / "audio_vae" / "model.safetensors"),
        "processor": str(base / "processor") + "/",
    }
    return files


def require(files, names):
    for name in names:
        value = files[name]
        paths = value if isinstance(value, list) else [value]
        if not paths or not all(os.path.exists(p) for p in paths):
            raise FileNotFoundError(f"MiniMax-H3 component '{name}' is missing, run python scripts/download/download_h3.py first")


def load_pipeline(root=None, components=("video_vae",), device="cuda", vram_config=None, vram_limit=None):
    files = h3_files(root)
    require(files, list(components) + ["processor"])
    configs = [ModelConfig(path=files[name], **(vram_config or {})) for name in components]
    return MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=configs,
                                             processor_config=ModelConfig(path=files["processor"]),
                                             vram_limit=vram_limit)


class LatentEncoder:
    def __init__(self, root=None, device="cuda"):
        self.pipe = load_pipeline(root, ("video_vae",), device)
        self.encoder = MiniMaxH3Unit_ReferenceEncoder()

    @torch.no_grad()
    def video(self, frames):
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = np.repeat(frames[..., None], 3, axis=-1)
        pil = [Image.fromarray(f) for f in frames]
        rows, lt, lh, lw, prepared = self.encoder._encode_video_ref(self.pipe, pil, len(pil), REF_VIDEO_SHORT_EDGE,
                                                                    REF_VIDEO_MAX_PIXELS)
        if prepared[0].size != pil[0].size:
            raise ValueError(f"reference video was resampled from {pil[0].size} to {prepared[0].size}")
        return rows.to(torch.float16).cpu(), [lt, lh, lw]

    @torch.no_grad()
    def image(self, image):
        rows, lh, lw, _ = self.encoder._encode_image_ref(self.pipe, image, REF_IMAGE_SHORT_EDGE)
        return rows.to(torch.float16).cpu(), [1, lh, lw]

    def gt_head(self, frames, head_frames, noise, seed):
        if head_frames % VAE_CHUNK_FRAMES or head_frames + 5 > len(frames):
            raise ValueError(f"the ground-truth head must be a multiple of {VAE_CHUNK_FRAMES} frames, got {head_frames}")
        rng = np.random.default_rng(seed)
        head = np.asarray(frames[:head_frames + 5], np.float32) / 255.0
        head[:head_frames] += rng.normal(0.0, noise, head[:head_frames].shape).astype(np.float32)
        rows, shape = self.video((head.clip(0, 1) * 255).round().astype(np.uint8))
        tokens = head_frames // VAE_CHUNK_FRAMES * VAE_CHUNK_TOKENS
        per_frame = (shape[1] // 2) * (shape[2] // 2)
        return rows[:tokens * per_frame].clone(), [tokens, shape[1], shape[2]]

    def clip(self, clip_dir, head_frames=34, head_noise=0.03):
        clip_dir = Path(clip_dir)
        latents, shapes = {}, {}
        for name, filename in STREAMS.items():
            frames = read_video(str(clip_dir / filename), gray=name.startswith("depth"))
            latents[name], shapes[name] = self.video(frames)
            if name == "gt" and head_frames > 0:
                seed = zlib.crc32(f"{clip_dir.parent.parent.name}/{clip_dir.name}".encode())
                latents["gt_head"], shapes["gt_head"] = self.gt_head(frames, head_frames, head_noise, seed)
                shapes["gt_head_frames"], shapes["gt_head_noise"] = head_frames, head_noise
        rows = []
        for path in sorted((clip_dir / "anchors").glob("*.png")):
            r, shape = self.image(Image.open(path).convert("RGB"))
            rows.append(r)
        latents["anchors"] = torch.cat(rows, dim=0)
        shapes["anchors"] = [len(rows)] + shape
        return latents, shapes


class TextEncoder:
    def __init__(self, root=None, device="cuda"):
        self.pipe = load_pipeline(root, ("text_encoder",), device)
        for tower in (self.pipe.text_encoder.model.visual, self.pipe.text_encoder.model.language_model):
            tower.config._attn_implementation = "sdpa"
        self.embedder = MiniMaxH3Unit_PromptEmbedder()

    @torch.no_grad()
    def __call__(self, prompt, width=960, height=544):
        out = self.embedder.process(self.pipe, prompt, keyframes=None, ref_blocks=None, height=height, width=width,
                                    text_embedding=None)
        return out["prompt_embeds"].to(torch.bfloat16).cpu()


def read_latents(clip_dir):
    clip_dir = Path(clip_dir)
    shapes = json.loads((clip_dir / "latents.json").read_text())
    return load_file(str(clip_dir / "latents.safetensors")), shapes


def read_text_embedding(clip_dir):
    embedding = load_file(str(Path(clip_dir) / "text.safetensors"))["prompt_embeds"]
    if embedding.dtype != torch.bfloat16 or embedding.shape[1] != 5120:
        raise ValueError(f"{clip_dir}: unexpected text embedding {embedding.dtype} {tuple(embedding.shape)}")
    return embedding


class ClipReferenceEncoder(MiniMaxH3Unit_ReferenceEncoder):
    def _build_block(self, pipe, ref, target_frame_count, ref_image_short_edge, ref_video_short_edge,
                     ref_video_max_pixels):
        if "rows" not in ref:
            return super()._build_block(pipe, ref, target_frame_count, ref_image_short_edge, ref_video_short_edge,
                                        ref_video_max_pixels)
        lt, lh, lw = ref["shape"]
        rows = ref["rows"].to(device=pipe.device, dtype=torch.float32)
        if ref["type"] == "image":
            return {"kind": "image", "visual_clean": rows, "latent_t": 1, "latent_h": lh, "latent_w": lw,
                    "prepared_image": None, "ref_audio_t": 0}
        return {"kind": "video", "visual_clean": rows, "latent_t": lt, "latent_h": lh, "latent_w": lw,
                "prepared_frames": None, "ref_audio_t": 0}


def use_clip_references(pipe):
    for i, unit in enumerate(pipe.units):
        if isinstance(unit, MiniMaxH3Unit_ReferenceEncoder):
            pipe.units[i] = ClipReferenceEncoder()
    return pipe


def cached_references(latents, shapes, max_anchors, rng, gs_depth_prob=0.0, gt_head_p=0.0, depth=None):
    refs, picks = [], {}
    render_shape = tuple(shapes["render"])
    rows = latents["render"]
    head = 0
    if gt_head_p > 0 and rng.random() < gt_head_p:
        if "gt_head" not in latents:
            raise KeyError("the clip has no encoded ground-truth head, run encode_clips.py again")
        head = int(shapes["gt_head"][0])
        per_frame = (render_shape[1] // 2) * (render_shape[2] // 2)
        rows = rows.clone()
        rows[:head * per_frame] = latents["gt_head"]
    picks["gt_head_tokens"] = head
    refs.append({"type": "video", "rows": rows, "shape": render_shape})
    if depth is None:
        depth = "gs" if gs_depth_prob > 0 and rng.random() < gs_depth_prob else "vda"
    picks["depth"] = depth
    refs.append({"type": "video", "rows": latents[f"depth_{depth}"], "shape": tuple(shapes[f"depth_{depth}"])})
    count = int(shapes["anchors"][0])
    per_anchor = latents["anchors"].shape[0] // max(1, count)
    index = list(range(count))
    if count > max_anchors:
        index = sorted(rng.sample(index, max_anchors))
    for i in index:
        refs.append({"type": "image", "rows": latents["anchors"][i * per_anchor:(i + 1) * per_anchor],
                     "shape": (1, shapes["anchors"][2], shapes["anchors"][3])})
    picks["anchors"] = index
    return refs, picks


def image_references(clip_dir, depth="vda", max_anchors=9):
    clip_dir = Path(clip_dir)
    refs = []
    for filename, gray in (("partial.mp4", False), (f"depth_{depth}.mp4", True)):
        frames = read_video(str(clip_dir / filename), gray=gray)
        if gray:
            frames = np.repeat(frames[..., None], 3, axis=-1)
        refs.append({"type": "video", "video": [Image.fromarray(f) for f in frames]})
    paths = sorted((clip_dir / "anchors").glob("*.png"))
    if not 1 <= len(paths) <= max_anchors:
        raise ValueError(f"{clip_dir}: expected 1-{max_anchors} anchor images, found {len(paths)}")
    for path in paths:
        refs.append({"type": "image", "image": Image.open(path).convert("RGB")})
    return refs


def load_teacher_lora(pipe, path, alpha=1.0):
    weights = {k: v.to(device=pipe.device, dtype=torch.bfloat16) for k, v in load_file(str(path)).items()}
    pipe.load_lora(pipe.dit, state_dict=weights, alpha=alpha)
    return len(weights)
