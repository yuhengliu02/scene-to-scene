import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from common import REPO, add_common_args, list_scenes, load_config

from s2s3d.clips import read_meta
from s2s3d.h3.common import LatentEncoder, TextEncoder


def save(tensors, path):
    tmp = str(path) + ".part"
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp)
    os.replace(tmp, path)


def encode_latents(clips, args):
    todo = [c for c in clips if args.overwrite or not (c / "latents.json").is_file()]
    print(f"latents: {len(todo)} clips", flush=True)
    if not todo:
        return
    head = load_config(args.config)["gt_head"]
    encoder = LatentEncoder(args.h3_root, args.device)
    for i, clip in enumerate(todo):
        start = time.time()
        latents, shapes = encoder.clip(clip, head["frames"], head["noise"])
        save(latents, clip / "latents.safetensors")
        (clip / "latents.json").write_text(json.dumps(shapes))
        print(f"[{i + 1}/{len(todo)}] {clip.parent.parent.name}/{clip.name}: target {shapes['gt']}, "
              f"{shapes['anchors'][0]} anchors, {time.time() - start:.0f}s", flush=True)
    del encoder
    torch.cuda.empty_cache()


def encode_text(clips, args):
    todo = [c for c in clips if (c / "caption.txt").is_file() and (args.overwrite or not (c / "text.safetensors").is_file())]
    print(f"text: {len(todo)} clips", flush=True)
    if not todo:
        return
    encoder = TextEncoder(args.h3_root, args.device)
    for i, clip in enumerate(todo):
        caption = (clip / "caption.txt").read_text(encoding="utf-8").strip()
        meta = read_meta(clip)
        embedding = encoder(caption, meta["width"], meta["height"])
        save({"prompt_embeds": embedding}, clip / "text.safetensors")
        print(f"[{i + 1}/{len(todo)}] {clip.parent.parent.name}/{clip.name}: {tuple(embedding.shape)}", flush=True)


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--h3_root", type=Path, default=REPO / "models" / "MiniMaxAI" / "MiniMax-H3")
    parser.add_argument("--stage", choices=("latents", "text", "all"), default="all")
    args = parser.parse_args()
    clips = [clip for scene in list_scenes(args) for clip in sorted((scene / "clips").glob("*/"))
             if (clip / "meta.json").is_file() and (read_meta(clip)["num_frames"] - 5) % 17 == 0]
    if args.stage in ("latents", "all"):
        encode_latents(clips, args)
    if args.stage in ("text", "all"):
        encode_text(clips, args)


if __name__ == "__main__":
    main()
