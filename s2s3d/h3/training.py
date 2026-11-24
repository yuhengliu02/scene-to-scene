import json
import random
from pathlib import Path

import torch

from diffsynth.diffusion import DiffusionTrainingModule, FlowMatchSFTMiniMaxH3AudioVideoLoss
from diffsynth.models.minimax_h3_dit import unpatchify_video
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

from s2s3d.clips import read_meta
from s2s3d.h3.common import (REF_IMAGE_SHORT_EDGE, REF_VIDEO_MAX_PIXELS, REF_VIDEO_SHORT_EDGE, cached_references,
                             h3_files, read_latents, read_text_embedding, require, use_clip_references)


class ClipLatentDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, num_frames=124, limit=0):
        clips = sorted(p.parent for p in Path(data_root).rglob("latents.json"))
        self.clips = [c for c in clips if (c / "text.safetensors").is_file() and (c / "latents.safetensors").is_file()
                      and read_meta(c)["num_frames"] == num_frames]
        if limit:
            self.clips = self.clips[:limit]
        if not self.clips:
            raise FileNotFoundError(f"no encoded {num_frames}-frame clips under {data_root}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip = self.clips[i]
        latents, shapes = read_latents(clip)
        return {"clip": f"{clip.parent.parent.name}/{clip.name}", "meta": read_meta(clip), "latents": latents,
                "shapes": shapes, "text_embedding": read_text_embedding(clip)}


class H3TrainingModule(DiffusionTrainingModule):
    def __init__(self, h3_root=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None, lora=True,
                 use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False, max_anchors=9,
                 gs_depth_prob=0.5, gt_head_p=0.5, device="cpu"):
        super().__init__()
        files = h3_files(h3_root)
        require(files, ["transformer", "processor"])
        model_configs = self.parse_model_configs(json.dumps([files["transformer"]]), None, device=device)
        self.pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device=device, model_configs=model_configs,
            processor_config=self.parse_path_or_model_id(files["processor"]))
        self.pipe = self.split_pipeline_units(
            "sft", self.pipe, None, "dit" if lora else None, remove_unnecessary_params=True,
            force_remove_params_shared=("video_latents", "audio_latents"),
            force_remove_params_nega=("prompt_embeds", "text_token_tags", "packed"))
        self.switch_pipe_to_training_mode(self.pipe, None, "dit" if lora else None, lora_target_modules, lora_rank,
                                          lora_checkpoint, None, None, task="sft")
        self.pipe.scheduler_audio.set_timesteps(1000, training=True)
        use_clip_references(self.pipe)
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.max_anchors = max_anchors
        self.gs_depth_prob = gs_depth_prob
        self.gt_head_p = gt_head_p
        self.last_picks = {}
        self.last_tokens = 0

    def get_pipeline_inputs(self, data):
        meta, latents, shapes = data["meta"], data["latents"], data["shapes"]
        rng = random.Random(data["clip"])
        refs, picks = cached_references(latents, shapes, self.max_anchors, rng, gs_depth_prob=self.gs_depth_prob,
                                        gt_head_p=self.gt_head_p)
        picks["clip"] = data["clip"]
        self.last_picks = picks
        self.last_tokens = int(sum(r["rows"].shape[0] for r in refs) + latents["gt"].shape[0]
                               + data["text_embedding"].shape[0])
        inputs_shared = {
            "input_video": None,
            "input_latents": unpatchify_video(latents["gt"].float(), *shapes["gt"]).to(self.pipe.device),
            "height": int(meta["height"]), "width": int(meta["width"]), "num_frames": int(meta["num_frames"]),
            "keyframes": None, "keyframe_indices": None,
            "references": refs,
            "text_embedding": data["text_embedding"],
            "ref_image_short_edge": REF_IMAGE_SHORT_EDGE,
            "ref_video_short_edge": REF_VIDEO_SHORT_EDGE, "ref_video_max_pixels": REF_VIDEO_MAX_PIXELS,
            "imgvid_cond_noise_aug": self.pipe.imgvid_cond_noise_aug,
            "audio_cond_noise_aug": self.pipe.audio_cond_noise_aug,
            "cfg_scale": 1.0, "seed": 42, "rand_device": "cpu",
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        return inputs_shared, {"prompt": None}, {"negative_prompt": None}

    def run_units(self, data):
        inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    def forward(self, data):
        inputs_shared, inputs_posi, inputs_nega = self.run_units(data)
        return FlowMatchSFTMiniMaxH3AudioVideoLoss(self.pipe, training_cfg_scale=1.0, inputs_nega=inputs_nega,
                                                   **inputs_shared, **inputs_posi)
