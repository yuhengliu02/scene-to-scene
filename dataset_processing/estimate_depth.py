import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import REPO, add_common_args, list_scenes

from s2s3d.cameras import load_scene_cameras, to_cams
from s2s3d.depth import fit_affine_quantile
from s2s3d.gaussians import ClipPainter


def load_model(repo, checkpoint, device):
    sys.path.insert(0, str(repo))
    from video_depth_anything.video_depth import VideoDepthAnything
    model = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], metric=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    return model.to(device).eval()


def estimate(model, scene, cams, device):
    frames = np.stack([np.asarray(Image.open(scene / name).convert("RGB")) for name in cams["images"]])
    depth, _ = model.infer_video_depth(frames, 16, input_size=518, device=device, fp32=False)
    depth = depth.astype(np.float16)
    tmp = scene / "depth_vda.tmp.npz"
    np.savez_compressed(tmp, **{f"frame_{k:05d}": depth[i] for i, k in enumerate(cams["frames"])})
    os.replace(tmp, scene / "depth_vda.npz")
    return depth


def align(scene, cams, depth, device):
    width, height = cams["width"], cams["height"]
    painter = ClipPainter(str(scene / "decolored.ply"), device, rounds=0)
    fits = {}
    for i, (w2c, K) in enumerate(to_cams(cams["poses"], cams["Ks"], device)):
        mono = torch.from_numpy(depth[i].astype(np.float32)).to(device)
        samples, inv_z = painter.disparity_samples(w2c, K, width, height, mono)
        a, b, n = fit_affine_quantile(samples, inv_z)
        fits[str(cams["frames"][i])] = [float(a), float(b), int(n)]
    good = [f[0] for f in fits.values() if f[2] >= 256]
    out = {"model": "video_depth_anything_vitl", "resolution": [width, height], "fitted": len(good),
           "scale_median": float(np.median(good)) if good else None, "frames": fits}
    (scene / "depth_affine.json").write_text(json.dumps(out))
    return out


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--vda_repo", type=Path, default=Path(__file__).resolve().parent / "Video-Depth-Anything")
    parser.add_argument("--vda_checkpoint", type=Path,
                        default=REPO / "models" / "Video-Depth-Anything-Large" / "video_depth_anything_vitl.pth")
    args = parser.parse_args()
    scenes = list_scenes(args, required=("decolored.ply",))
    model = load_model(args.vda_repo, args.vda_checkpoint, args.device)
    for scene in scenes:
        if (scene / "depth_affine.json").is_file() and (scene / "depth_vda.npz").is_file() and not args.overwrite:
            continue
        start = time.time()
        cams = load_scene_cameras(scene)
        depth = estimate(model, scene, cams, args.device)
        report = align(scene, cams, depth, args.device)
        print(f"[{scene.name}] {len(cams['frames'])} frames, affine fitted on {report['fitted']}, "
              f"{time.time() - start:.0f}s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
