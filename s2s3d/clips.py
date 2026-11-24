import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from s2s3d.video_io import read_video

DEPTH_FILES = {"vda": "depth_vda.mp4", "gs": "depth_gs.mp4"}


def find_clips(root):
    root = Path(root)
    if (root / "meta.json").is_file():
        return [root]
    return sorted(p.parent for p in root.rglob("meta.json") if (p.parent / "partial.mp4").is_file())


def read_meta(clip_dir):
    return json.loads((Path(clip_dir) / "meta.json").read_text())


def read_caption(clip_dir, prompt=None):
    if prompt:
        return prompt.strip()
    path = Path(clip_dir) / "caption.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: caption the clip first or pass --prompt")
    return path.read_text().strip()


def anchor_paths(clip_dir):
    paths = sorted((Path(clip_dir) / "anchors").glob("*.png"))
    if not 1 <= len(paths) <= 9:
        raise ValueError(f"{clip_dir}: expected 1-9 anchor images, found {len(paths)}")
    return paths


def read_clip(clip_dir, depth="vda", num_frames=None, prompt=None):
    clip_dir = Path(clip_dir)
    meta = read_meta(clip_dir)
    width, height = meta["width"], meta["height"]
    partial = read_video(str(clip_dir / "partial.mp4"))
    disparity = read_video(str(clip_dir / DEPTH_FILES[depth]), gray=True)
    total = partial.shape[0]
    count = total if num_frames is None else int(num_frames)
    if count > total or partial.shape[1:3] != (height, width) or disparity.shape != partial.shape[:3]:
        raise ValueError(f"{clip_dir}: partial {partial.shape}, depth {disparity.shape}, requested {count} frames")
    anchors = [np.asarray(Image.open(p).convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
               for p in anchor_paths(clip_dir)]
    cams = meta["cameras"]
    clip = {
        "dir": clip_dir, "meta": meta, "width": width, "height": height, "num_frames": count,
        "fps": meta.get("fps", 24), "caption": read_caption(clip_dir, prompt),
        "partial": torch.from_numpy(partial[:count]).permute(0, 3, 1, 2),
        "depth": torch.from_numpy(disparity[:count])[:, None],
        "anchors": torch.from_numpy(np.stack(anchors)).permute(0, 3, 1, 2),
        "target_pose": np.asarray(cams["target_pose"], np.float64)[:count],
        "target_K": np.asarray(cams["target_K"], np.float64)[:count],
        "anchor_pose": np.asarray(cams["anchor_pose"], np.float64),
        "anchor_K": np.asarray(cams["anchor_K"], np.float64),
        "scene_scale": float(meta["scene_scale"]),
    }
    if (clip_dir / "gt.mp4").is_file():
        clip["gt"] = torch.from_numpy(read_video(str(clip_dir / "gt.mp4"))[:count]).permute(0, 3, 1, 2)
    return clip
