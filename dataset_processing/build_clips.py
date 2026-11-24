import argparse
import json
import random
import time

import numpy as np
import torch
from PIL import Image

from common import add_common_args, list_scenes, load_config

from s2s3d.cameras import load_scene_cameras, scene_scale, to_cams
from s2s3d.depth import normalize_clip_depth
from s2s3d.gaussians import ClipPainter, SceneGaussians, depth_to_disparity
from s2s3d.sampling import sample_anchors, sample_window
from s2s3d.video_io import to_u8_gray, to_u8_rgb, write_video


def read_frames(scene, cams, positions):
    return np.stack([np.asarray(Image.open(scene / cams["images"][p]).convert("RGB")) for p in positions])


def build_clip(scene, cams, gaussians, vda, affine, window, anchors, out, cfg, device, save_ply):
    width, height, fps = cams["width"], cams["height"], cfg["fps"]
    pc = cfg["painting"]
    window_frames = [cams["frames"][p] for p in window]
    anchor_frames = [cams["frames"][p] for p in anchors]
    gt = read_frames(scene, cams, window)
    anchor_images = read_frames(scene, cams, anchors)
    target_cams = to_cams(cams["poses"][window], cams["Ks"][window], device)
    anchor_cams = to_cams(cams["poses"][anchors], cams["Ks"][anchors], device)

    painter = ClipPainter(gaussians, device, rounds=pc["optimize_rounds"], lr=pc["lr"], ssim_w=pc["ssim_weight"],
                          batch=pc["batch"], opt_wh=(width, height), tol=pc["projection_tol"])
    images = [torch.from_numpy(im).to(device).float() / 255.0 for im in anchor_images]
    loss = painter.paint(anchor_cams, images, width, height)
    partial, depths = painter.render_clip(target_cams, width, height)

    mono = torch.from_numpy(np.stack([vda[f"frame_{f:05d}"] for f in window_frames]).astype(np.float32))
    mono = mono.to(device)[:, None]
    fits = [affine[str(f)] for f in window_frames]
    dc = cfg["depth"]
    depth_vda, vda_stats = normalize_clip_depth(mono, fits=fits, p_lo=dc["vda_percentiles"][0],
                                                p_hi=dc["vda_percentiles"][1])
    disparity = torch.stack([depth_to_disparity(d) for d in depths])[:, None]
    depth_gs, gs_stats = normalize_clip_depth(disparity, p_lo=dc["gs_percentiles"][0], p_hi=dc["gs_percentiles"][1])

    out.mkdir(parents=True, exist_ok=True)
    (out / "anchors").mkdir(exist_ok=True)
    write_video(str(out / "gt.mp4"), gt, fps=fps)
    write_video(str(out / "partial.mp4"), to_u8_rgb(partial), fps=fps)
    write_video(str(out / "depth_vda.mp4"), to_u8_gray(depth_vda[:, 0]), gray=True, fps=fps)
    write_video(str(out / "depth_gs.mp4"), to_u8_gray(depth_gs[:, 0]), gray=True, fps=fps)
    for i, image in enumerate(anchor_images):
        Image.fromarray(image).save(out / "anchors" / f"{i:02d}.png")
    if save_ply:
        painter.write_ply(out / "partial_gaussians.ply")
    meta = {
        "scene": scene.name, "clip": out.name, "num_frames": len(window), "width": width, "height": height,
        "fps": fps, "window_frames": window_frames, "anchor_frames": anchor_frames, "num_anchors": len(anchors),
        "optimize_rounds": pc["optimize_rounds"], "paint_loss": float(loss),
        "scene_scale": scene_scale(cams["poses"]),
        "depth": {"vda": vda_stats, "gs": gs_stats},
        "cameras": {"target_pose": cams["poses"][window].tolist(), "target_K": cams["Ks"][window].tolist(),
                    "anchor_pose": cams["poses"][anchors].tolist(), "anchor_K": cams["Ks"][anchors].tolist()},
    }
    (out / "meta.json").write_text(json.dumps(meta))
    del painter


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--clips_per_scene", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_ply", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    num_frames = args.num_frames or cfg["num_frames"]
    clips_per_scene = args.clips_per_scene or cfg["clips_per_scene"]
    scenes = list_scenes(args, required=("decolored.ply", "depth_vda.npz", "depth_affine.json"))
    for scene in scenes:
        cams = load_scene_cameras(scene)
        total = len(cams["frames"])
        if total < num_frames:
            print(f"[{scene.name}] {total} frames, skipped", flush=True)
            continue
        gaussians = SceneGaussians(str(scene / "decolored.ply"), args.device)
        vda = np.load(scene / "depth_vda.npz")
        affine = json.loads((scene / "depth_affine.json").read_text())["frames"]
        for index in range(clips_per_scene):
            rng = random.Random(f"{args.seed}/{scene.name}/{num_frames}/{index}")
            window = sample_window(total, num_frames, rng, cfg["frame_stride"])
            anchors = sample_anchors(total, window, cfg["anchors"], rng)
            out = scene / "clips" / f"f{num_frames}_c{index:02d}_a{len(anchors):02d}"
            if (out / "meta.json").is_file() and not args.overwrite:
                continue
            start = time.time()
            build_clip(scene, cams, gaussians, vda, affine, window, anchors, out, cfg, args.device, args.save_ply)
            print(f"[{scene.name}] {out.name}: frames {cams['frames'][window[0]]}-{cams['frames'][window[-1]]}, "
                  f"{len(anchors)} anchors, {time.time() - start:.0f}s", flush=True)
        del gaussians
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
