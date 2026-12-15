import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from s2s3d.cameras import frame_number, to_cams
from s2s3d.depth import normalize_clip_depth
from s2s3d.fullgs import FullGaussianFit, fit_scene_scale
from s2s3d.gaussians import ClipPainter, SceneGaussians, depth_to_disparity
from s2s3d.video_io import to_u8_gray, to_u8_rgb, write_preview

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def clip_layout(total, num_frames, overlap):
    if total < num_frames:
        raise ValueError(f"the scene has {total} cameras, a clip needs {num_frames}")
    step = num_frames - int(overlap)
    if not 0 < step <= num_frames:
        raise ValueError(f"the overlap must be between 0 and {num_frames - 1} frames, got {overlap}")
    layout, covered = [], 0
    for start in range(0, total - num_frames + 1, step):
        layout.append((start, max(start, covered)))
        covered = start + num_frames
    if covered < total:
        layout.append((total - num_frames, covered))
    return layout


def anchor_quota(rounds, num_anchors, visits):
    return max(1, round(int(rounds) / max(1, int(visits) * int(num_anchors))))


def read_edited_views(anchor_dir, cams):
    width, height = cams["width"], cams["height"]
    paths = sorted(p for p in Path(anchor_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    views = []
    for path in paths:
        frame = frame_number(path.name)
        if frame not in cams["index"]:
            raise ValueError(f"{path.name}: frame {frame} is not a camera of the scene")
        image = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        views.append((frame, np.asarray(image)))
    if not 1 <= len(views) <= 9:
        raise ValueError(f"{anchor_dir}: expected 1 to 9 edited views, found {len(views)}")
    return sorted(views, key=lambda view: view[0])


def to_image(x, device):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=device) / 255.0


def to_u8_image(x):
    return (x.clamp(0, 1) * 255).round().byte().cpu().numpy()


class DepthCondition:
    def __init__(self, scene_dir, cams, cfg, kind="vda"):
        self.kind = kind
        self.cams = cams
        self.cfg = cfg["depth"]
        if kind == "vda":
            self.vda = np.load(Path(scene_dir) / "depth_vda.npz")
            self.affine = json.loads((Path(scene_dir) / "depth_affine.json").read_text())["frames"]

    def __call__(self, window, depths, device):
        if self.kind == "vda":
            frames = [self.cams["frames"][p] for p in window]
            mono = np.stack([self.vda[f"frame_{f:05d}"] for f in frames]).astype(np.float32)
            depth, _ = normalize_clip_depth(torch.from_numpy(mono).to(device)[:, None],
                                            fits=[self.affine[str(f)] for f in frames],
                                            p_lo=self.cfg["vda_percentiles"][0], p_hi=self.cfg["vda_percentiles"][1])
        else:
            disparity = torch.stack([depth_to_disparity(d) for d in depths])[:, None]
            depth, _ = normalize_clip_depth(disparity, p_lo=self.cfg["gs_percentiles"][0],
                                            p_hi=self.cfg["gs_percentiles"][1])
        return to_u8_gray(depth[:, 0])


def paint_views(scene_dir, cams, views, rounds, cfg, device):
    width, height = cams["width"], cams["height"]
    pc = cfg["painting"]
    painter = ClipPainter(SceneGaussians(str(Path(scene_dir) / "decolored.ply"), device), device, rounds=rounds,
                          lr=pc["lr"], ssim_w=pc["ssim_weight"], batch=pc["batch"], opt_wh=(width, height),
                          tol=pc["projection_tol"])
    index = [cams["index"][frame] for frame, _ in views]
    loss = painter.paint(to_cams(cams["poses"][index], cams["Ks"][index], device),
                         [to_image(image, device) for _, image in views], width, height)
    return painter, loss


def rollout(painter, cams, views, generate, depth_condition, layout, num_frames, out, rounds, anchor_visits,
            overlap_source, fps, device, log=print):
    width, height = cams["width"], cams["height"]
    quota = anchor_quota(rounds, len(views), anchor_visits)
    generated, clips = {}, []
    for index, (start, keep_from) in enumerate(layout):
        began = time.time()
        window = list(range(start, start + num_frames))
        poses, Ks = cams["poses"][window], cams["Ks"][window]
        partial, depths = painter.render_clip(to_cams(poses, Ks, device), width, height)
        partial = np.ascontiguousarray(to_u8_rgb(partial))
        head = [p for p in window if p < keep_from] if overlap_source == "generated" else []
        for i, p in enumerate(head):
            partial[i] = generated[p]
        depth = depth_condition(window, depths, device)
        frames = generate(partial, depth, poses, Ks)
        if frames.shape != partial.shape:
            raise RuntimeError(f"clip {index}: the model returned {frames.shape}, expected {partial.shape}")
        clip_dir = Path(out) / "clips" / f"clip_{index:02d}"
        write_preview(str(clip_dir / "partial.mp4"), partial, fps=fps)
        write_preview(str(clip_dir / "depth.mp4"), np.repeat(depth[..., None], 3, axis=-1), fps=fps)
        write_preview(str(clip_dir / "generated.mp4"), frames, fps=fps)
        new = [p for p in window if p >= keep_from]
        targets = to_cams(cams["poses"][new], cams["Ks"][new], device)
        for p, (w2c, K) in zip(new, targets):
            generated[p] = frames[p - start]
            painter.painter.add(w2c, K, to_image(generated[p], device), (width, height))
        loss = painter.painter.optimize(rounds, anchor_every=quota, n_anchors=len(views))
        clips.append({"clip": index, "frames": [window[0], window[-1]], "new_frames": [new[0], new[-1]],
                      "generated_head": len(head), "update_loss": round(float(loss), 5),
                      "seconds": round(time.time() - began, 1)})
        log(f"clip {index}: frames {window[0]}-{window[-1]}, {len(new)} new, {len(head)} generated head frames, "
            f"update loss {loss:.4f}, {time.time() - began:.0f}s")
    return np.stack([generated[p] for p in range(len(generated))]), clips


def fit_full(scene_dir, cams, frames, rounds, cfg, device, log=print):
    width, height = cams["width"], cams["height"]
    pc = cfg["painting"]
    poses, Ks = cams["poses"][:len(frames)], cams["Ks"][:len(frames)]
    fit = FullGaussianFit(SceneGaussians(str(Path(scene_dir) / "decolored.ply"), device), device, rounds,
                          fit_scene_scale(poses), lr=pc["lr"], ssim_w=pc["ssim_weight"], batch=pc["batch"],
                          opt_wh=(width, height))
    targets = to_cams(poses, Ks, device)
    for (w2c, K), image in zip(targets, frames):
        fit.add(w2c, K, to_image(image, device), (width, height))
    done = 0
    while done < rounds:
        steps = min(100, rounds - done)
        loss = fit.optimize(steps)
        done += steps
        log(f"full optimization {done}/{rounds}: {fit.count} Gaussians, loss {loss:.4f}")
    renders = np.stack([to_u8_image(fit.render_target(w2c, K, width, height)) for w2c, K in targets])
    return fit, renders
