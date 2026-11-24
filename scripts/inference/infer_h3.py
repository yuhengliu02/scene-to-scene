import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from s2s3d.clips import find_clips, read_meta
from s2s3d.video_io import write_preview


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h3_root", default="models/MiniMaxAI/MiniMax-H3")
    parser.add_argument("--lora_path", required=True)
    parser.add_argument("--pdd_path", default=None)
    parser.add_argument("--clip_dir", required=True)
    parser.add_argument("--output_dir", default="./vis_h3")
    parser.add_argument("--depth", choices=("vda", "gs"), default="vda")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max_anchors", type=int, default=9)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--vram_headroom", type=float, default=5.0)
    parser.add_argument("--max_clips", type=int, default=0)
    parser.add_argument("--devices", default="cuda:0")
    args = parser.parse_args()
    if args.num_inference_steps is None:
        args.num_inference_steps = 8 if args.pdd_path else 50
    return args


def text_embeddings(clips, args, device):
    from s2s3d.h3.common import TextEncoder, read_text_embedding

    embeddings, missing = {}, []
    for clip in clips:
        if args.prompt is None and (clip / "text.safetensors").is_file():
            embeddings[clip] = read_text_embedding(clip)
        else:
            missing.append(clip)
    if missing:
        encoder = TextEncoder(args.h3_root, device)
        for clip in missing:
            prompt = args.prompt or (clip / "caption.txt").read_text(encoding="utf-8").strip()
            meta = read_meta(clip)
            embeddings[clip] = encoder(prompt, meta["width"], meta["height"])
        del encoder
        torch.cuda.empty_cache()
    return embeddings


def build_pipeline(args, device):
    from s2s3d.h3.common import load_pipeline, load_teacher_lora, use_clip_references
    from s2s3d.pdd.infer import install_pdd

    vram_config = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16, "preparing_device": device,
        "computation_dtype": torch.bfloat16, "computation_device": device,
    }
    vram_limit = torch.cuda.mem_get_info(device)[1] / (1024 ** 3) - args.vram_headroom
    pipe = load_pipeline(args.h3_root, ("transformer", "video_vae", "audio_vae"), device, vram_config, vram_limit)
    count = load_teacher_lora(pipe, args.lora_path)
    print(f"[{device}] teacher LoRA: {count} tensors from {args.lora_path}", flush=True)
    if args.pdd_path:
        info = install_pdd(pipe, args.pdd_path, args.num_inference_steps, device=device)
        print(f"[{device}] student: {info['tensors']} tensors from {args.pdd_path}, {info['nfe']} steps", flush=True)
    return use_clip_references(pipe)


def references(clip, args):
    from s2s3d.h3.common import cached_references, image_references, read_latents

    if (clip / "latents.json").is_file() and (clip / "latents.safetensors").is_file():
        latents, shapes = read_latents(clip)
        refs, _ = cached_references(latents, shapes, args.max_anchors, random.Random(str(clip)), depth=args.depth)
        return refs
    return image_references(clip, args.depth, args.max_anchors)


def run_worker(worker_id, device, clips, args):
    from s2s3d.h3.common import REF_IMAGE_SHORT_EDGE, REF_VIDEO_MAX_PIXELS, REF_VIDEO_SHORT_EDGE
    from s2s3d.pdd.infer import reset_pdd

    torch.cuda.set_device(int(device.split(":")[1]) if ":" in device else 0)
    embeddings = text_embeddings(clips, args, device)
    print(f"[GPU {worker_id}] init model on {device}", flush=True)
    pipe = build_pipeline(args, device)
    for clip in clips:
        meta = read_meta(clip)
        name = f"{meta['scene']}__{meta['clip']}"
        out = Path(args.output_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        start = time.time()
        reset_pdd(pipe)
        video, _ = pipe(
            prompt=None, negative_prompt=None, height=int(meta["height"]), width=int(meta["width"]),
            num_frames=int(meta["num_frames"]), num_inference_steps=args.num_inference_steps, seed=args.seed,
            cfg_scale=1.0, references=references(clip, args), text_embedding=embeddings[clip],
            ref_image_short_edge=REF_IMAGE_SHORT_EDGE, ref_video_short_edge=REF_VIDEO_SHORT_EDGE,
            ref_video_max_pixels=REF_VIDEO_MAX_PIXELS, tiled=True, tile_size=args.tile_size)
        frames = np.stack([np.asarray(frame) for frame in video])
        write_preview(str(out / "generated.mp4"), frames, fps=meta.get("fps", 24))
        (out / "info.json").write_text(json.dumps({
            "clip": str(clip), "teacher": os.path.basename(args.lora_path),
            "student": os.path.basename(args.pdd_path) if args.pdd_path else None, "depth": args.depth,
            "num_inference_steps": args.num_inference_steps, "seed": args.seed,
            "seconds": round(time.time() - start, 1),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}, indent=1))
        print(f"[GPU {worker_id}] {name}: {time.time() - start:.0f}s -> {out / 'generated.mp4'}", flush=True)


def main():
    args = parse_args()
    clips = find_clips(args.clip_dir)
    if args.max_clips:
        clips = clips[:args.max_clips]
    if not clips:
        raise FileNotFoundError(f"no clips under {args.clip_dir}")
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    print(f"{len(clips)} clips on {len(devices)} device(s)", flush=True)
    if len(devices) == 1:
        run_worker(0, devices[0], clips, args)
        return
    mp.set_start_method("spawn", force=True)
    workers = [mp.Process(target=run_worker, args=(i, d, clips[i::len(devices)], args))
               for i, d in enumerate(devices)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()


if __name__ == "__main__":
    main()
