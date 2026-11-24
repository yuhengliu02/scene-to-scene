import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from s2s3d.clips import find_clips, read_clip
from s2s3d.video_io import to_u8_rgb, write_preview


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/wan21_1p3b.yaml")
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--clip_dir", required=True)
    parser.add_argument("--output_dir", default="./vis_wan")
    parser.add_argument("--depth", choices=("vda", "gs"), default="vda")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_clips", type=int, default=0)
    parser.add_argument("--save_comparison", action="store_true")
    parser.add_argument("--devices", default="cuda:0")
    return parser.parse_args()


def comparison(clip, video):
    depth = clip["depth"].repeat(1, 3, 1, 1)
    panels = [clip["partial"], depth, torch.from_numpy(video).permute(0, 3, 1, 2)]
    if "gt" in clip:
        panels.append(clip["gt"])
    top = torch.cat(panels[:2], dim=3)
    bottom = torch.cat(panels[2:] if len(panels) == 4 else [panels[2], torch.zeros_like(panels[2])], dim=3)
    return torch.cat([top, bottom], dim=2).permute(0, 2, 3, 1).numpy()


def run_worker(worker_id, device, clips, args, cfg):
    from s2s3d.wan.pipeline import WanCompletionPipeline

    torch.cuda.set_device(int(device.split(":")[1]) if ":" in device else 0)
    print(f"[GPU {worker_id}] init model on {device}", flush=True)
    pipe = WanCompletionPipeline(args.base_model or cfg["base_model"], lora_rank=cfg["lora_rank"],
                                 lora_alpha=cfg["lora_alpha"], flow_shift=cfg["flow_shift"],
                                 attention_backend=cfg.get("attention_backend"), device=device)
    count = pipe.load_checkpoint(args.ckpt_path)
    print(f"[GPU {worker_id}] loaded {count} tensors from {args.ckpt_path}", flush=True)
    num_frames = args.num_frames or cfg["num_frames"]
    for clip_dir in clips:
        clip = read_clip(clip_dir, depth=args.depth, num_frames=num_frames, prompt=args.prompt)
        name = f"{clip['meta']['scene']}__{clip['meta']['clip']}"
        out = Path(args.output_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        start = time.time()
        video = to_u8_rgb(pipe(clip, num_inference_steps=args.num_inference_steps, seed=args.seed))
        write_preview(str(out / "generated.mp4"), video, fps=clip["fps"])
        if args.save_comparison:
            write_preview(str(out / "comparison.mp4"), comparison(clip, video), fps=clip["fps"])
        (out / "info.json").write_text(json.dumps({
            "clip": str(clip_dir), "checkpoint": os.path.basename(args.ckpt_path), "depth": args.depth,
            "num_frames": num_frames, "num_inference_steps": args.num_inference_steps, "seed": args.seed,
            "anchors": int(clip["anchors"].shape[0]), "prompt": clip["caption"],
            "seconds": round(time.time() - start, 1),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}, indent=1))
        print(f"[GPU {worker_id}] {name}: {time.time() - start:.0f}s -> {out / 'generated.mp4'}", flush=True)


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    clips = find_clips(args.clip_dir)
    if args.max_clips:
        clips = clips[:args.max_clips]
    if not clips:
        raise FileNotFoundError(f"no clips under {args.clip_dir}")
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    print(f"{len(clips)} clips on {len(devices)} device(s)", flush=True)
    if len(devices) == 1:
        run_worker(0, devices[0], clips, args, cfg)
        return
    mp.set_start_method("spawn", force=True)
    workers = [mp.Process(target=run_worker, args=(i, d, clips[i::len(devices)], args, cfg))
               for i, d in enumerate(devices)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()


if __name__ == "__main__":
    main()
