import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from s2s3d.cameras import load_scene_cameras, scene_scale
from s2s3d.editing import DepthCondition, clip_layout, fit_full, paint_views, read_edited_views, rollout
from s2s3d.video_io import read_video, to_u8_rgb, write_preview, write_video

MODEL_DEFAULTS = {"h3": {"overlap": 34, "source": "generated"}, "wan": {"overlap": 20, "source": "render"}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--anchor_dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output_dir", default="./edit_scene")
    parser.add_argument("--model", choices=("h3", "wan"), default="h3")
    parser.add_argument("--h3_root", default="models/MiniMaxAI/MiniMax-H3")
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--pdd_path", default=None)
    parser.add_argument("--config", default="configs/wan21_1p3b.yaml")
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--ckpt_path", default=None)
    parser.add_argument("--dataset_config", default="configs/dataset.yaml")
    parser.add_argument("--depth", choices=("vda", "gs"), default="vda")
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--overlap_frames", type=int, default=None)
    parser.add_argument("--overlap_source", choices=("generated", "render"), default=None)
    parser.add_argument("--seed_rounds", type=int, default=1500)
    parser.add_argument("--writeback_rounds", type=int, default=1500)
    parser.add_argument("--fullgs_rounds", type=int, default=1500)
    parser.add_argument("--anchor_visits", type=int, default=125)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--vram_headroom", type=float, default=12.0)
    parser.add_argument("--max_clips", type=int, default=0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.model == "h3" and not args.lora_path:
        parser.error("--model h3 needs --lora_path")
    if args.model == "wan" and not args.ckpt_path:
        parser.error("--model wan needs --ckpt_path")
    if args.num_inference_steps is None:
        args.num_inference_steps = 8 if args.model == "h3" and args.pdd_path else 50
    defaults = MODEL_DEFAULTS[args.model]
    if args.overlap_frames is None:
        args.overlap_frames = defaults["overlap"]
    if args.overlap_source is None:
        args.overlap_source = defaults["source"]
    return args


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def h3_generator(args, prompt, views, width, height, device):
    from s2s3d.h3.common import (REF_IMAGE_SHORT_EDGE, REF_VIDEO_MAX_PIXELS, REF_VIDEO_SHORT_EDGE, TextEncoder,
                                 load_pipeline, load_teacher_lora, use_clip_references)
    from s2s3d.pdd.infer import install_pdd, reset_pdd

    encoder = TextEncoder(args.h3_root, device)
    embedding = encoder(prompt, width, height)
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    vram_config = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16, "preparing_device": device,
        "computation_dtype": torch.bfloat16, "computation_device": device,
    }
    vram_limit = torch.cuda.mem_get_info(device)[1] / (1024 ** 3) - args.vram_headroom
    pipe = load_pipeline(args.h3_root, ("transformer", "video_vae", "audio_vae"), device, vram_config, vram_limit)
    count = load_teacher_lora(pipe, args.lora_path)
    log(f"teacher LoRA: {count} tensors from {args.lora_path}")
    if args.pdd_path:
        info = install_pdd(pipe, args.pdd_path, args.num_inference_steps, device=device)
        log(f"student: {info['tensors']} tensors from {args.pdd_path}, {info['nfe']} steps")
    pipe = use_clip_references(pipe)
    anchors = [Image.fromarray(image) for _, image in views]

    def generate(partial, depth, poses, Ks):
        reset_pdd(pipe)
        references = [{"type": "video", "video": [Image.fromarray(f) for f in partial]},
                      {"type": "video", "video": [Image.fromarray(np.repeat(d[..., None], 3, axis=-1)) for d in depth]}]
        references += [{"type": "image", "image": image} for image in anchors]
        video, _ = pipe(
            prompt=None, negative_prompt=None, height=height, width=width, num_frames=len(partial),
            num_inference_steps=args.num_inference_steps, seed=args.seed, cfg_scale=1.0, references=references,
            text_embedding=embedding, ref_image_short_edge=REF_IMAGE_SHORT_EDGE,
            ref_video_short_edge=REF_VIDEO_SHORT_EDGE, ref_video_max_pixels=REF_VIDEO_MAX_PIXELS, tiled=True,
            tile_size=args.tile_size)
        return np.stack([np.asarray(frame) for frame in video])

    return generate


def wan_generator(args, cfg, prompt, views, cams, device):
    from s2s3d.wan.pipeline import WanCompletionPipeline

    pipe = WanCompletionPipeline(args.base_model or cfg["base_model"], lora_rank=cfg["lora_rank"],
                                 lora_alpha=cfg["lora_alpha"], flow_shift=cfg["flow_shift"],
                                 attention_backend=cfg.get("attention_backend"), device=device)
    count = pipe.load_checkpoint(args.ckpt_path)
    log(f"loaded {count} tensors from {args.ckpt_path}")
    index = [cams["index"][frame] for frame, _ in views]
    anchors = torch.from_numpy(np.stack([image for _, image in views])).permute(0, 3, 1, 2)
    scale = scene_scale(cams["poses"])

    def generate(partial, depth, poses, Ks):
        clip = {"width": cams["width"], "height": cams["height"], "caption": prompt,
                "partial": torch.from_numpy(partial).permute(0, 3, 1, 2), "depth": torch.from_numpy(depth)[:, None],
                "anchors": anchors, "target_pose": poses, "target_K": Ks, "anchor_pose": cams["poses"][index],
                "anchor_K": cams["Ks"][index], "scene_scale": scale}
        return np.ascontiguousarray(to_u8_rgb(pipe(clip, num_inference_steps=args.num_inference_steps, seed=args.seed)))

    return generate


def generate_video(args, scene_dir, cams, views, dataset_cfg, out, device):
    started = time.time()
    painter, loss = paint_views(scene_dir, cams, views, args.seed_rounds, dataset_cfg, device)
    log(f"initialization: {len(views)} edited views, {args.seed_rounds} rounds, loss {loss:.4f}")
    if args.model == "h3":
        num_frames = int(dataset_cfg["num_frames"])
        generate = h3_generator(args, args.prompt, views, cams["width"], cams["height"], device)
        checkpoints = [args.lora_path, args.pdd_path]
    else:
        model_cfg = yaml.safe_load(Path(args.config).read_text())
        num_frames = int(model_cfg["num_frames"])
        generate = wan_generator(args, model_cfg, args.prompt, views, cams, device)
        checkpoints = [args.ckpt_path]
    layout = clip_layout(len(cams["frames"]), num_frames, args.overlap_frames)
    if args.max_clips:
        layout = layout[:args.max_clips]
    log(f"{len(cams['frames'])} cameras, {len(layout)} clips of {num_frames} frames, "
        f"overlap {args.overlap_frames} ({args.overlap_source})")
    frames, clips = rollout(painter, cams, views, generate, DepthCondition(scene_dir, cams, dataset_cfg, args.depth),
                            layout, num_frames, out, args.writeback_rounds, args.anchor_visits, args.overlap_source,
                            args.fps, device, log=log)
    write_video(str(out / "generated.mp4"), frames, fps=args.fps)
    record = {
        "scene": scene_dir.name, "prompt": args.prompt, "model": args.model,
        "checkpoints": [os.path.basename(c) for c in checkpoints if c], "depth": args.depth,
        "num_inference_steps": args.num_inference_steps, "seed": args.seed, "num_frames": num_frames,
        "overlap_frames": args.overlap_frames, "overlap_source": args.overlap_source,
        "edited_frames": [frame for frame, _ in views], "seed_rounds": args.seed_rounds,
        "writeback_rounds": args.writeback_rounds, "anchor_visits": args.anchor_visits,
        "initialization_loss": round(float(loss), 5), "layout": [list(clip) for clip in layout], "clips": clips,
        "generated_frames": len(frames), "seconds": round(time.time() - started, 1),
    }
    (out / "rollout.json").write_text(json.dumps(record, indent=1))
    del generate, painter
    gc.collect()
    torch.cuda.empty_cache()
    return frames


def main():
    args = parse_args()
    device = args.device
    torch.cuda.set_device(device)
    dataset_cfg = yaml.safe_load(Path(args.dataset_config).read_text())
    scene_dir = Path(args.scene_dir)
    for name in ("cameras.json", "decolored.ply"):
        if not (scene_dir / name).is_file():
            raise FileNotFoundError(f"{scene_dir / name} is missing, process the scene first")
    out = Path(args.output_dir)
    (out / "anchors").mkdir(parents=True, exist_ok=True)
    cams = load_scene_cameras(scene_dir)
    views = read_edited_views(args.anchor_dir, cams)
    for frame, image in views:
        Image.fromarray(image).save(out / "anchors" / f"{frame:05d}.png")
    if (out / "generated.mp4").is_file() and (out / "rollout.json").is_file():
        frames = read_video(str(out / "generated.mp4"))
        log(f"reusing {out / 'generated.mp4'} ({len(frames)} frames)")
    else:
        frames = generate_video(args, scene_dir, cams, views, dataset_cfg, out, device)
    if args.fullgs_rounds > 0:
        started = time.time()
        fit, renders = fit_full(scene_dir, cams, frames, args.fullgs_rounds, dataset_cfg, device, log=log)
        fit.write_ply(str(out / "fullgs.ply"))
        write_preview(str(out / "fullgs.mp4"), renders, fps=args.fps)
        psnr = [float(-10 * np.log10(np.mean((r.astype(np.float32) - f.astype(np.float32)) ** 2) / 255.0 ** 2 + 1e-10))
                for r, f in zip(renders, frames)]
        (out / "fullgs.json").write_text(json.dumps({
            "rounds": args.fullgs_rounds, "gaussians": fit.count, "frames": len(frames),
            "psnr_vs_generated": round(float(np.mean(psnr)), 2), "seconds": round(time.time() - started, 1)}, indent=1))
        log(f"full optimization done: {fit.count} Gaussians, PSNR vs generated {np.mean(psnr):.2f} dB -> "
            f"{out / 'fullgs.ply'}")


if __name__ == "__main__":
    main()
