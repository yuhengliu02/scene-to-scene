import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import REPO, add_common_args, load_config, shard

from s2s3d.cameras import load_transforms, save_scene_cameras
from s2s3d.gaussians import C0, gaussian_window, read_ply, ssim, write_ply


def find_scenes(root, images, max_depth=4):
    scenes = []
    stack = [(Path(root), 0)]
    while stack:
        folder, depth = stack.pop()
        if (folder / "transforms.json").is_file():
            if (folder / images).is_dir():
                name = folder.parent.name if folder.name in ("nerfstudio", "gaussian_splat") else folder.name
                scenes.append((name, folder))
            continue
        if depth < max_depth:
            stack.extend((p, depth + 1) for p in folder.iterdir() if p.is_dir() and not p.name.startswith("images"))
    return sorted(scenes)


def read_points3d_bin(path):
    with open(path, "rb") as f:
        count = struct.unpack("<Q", f.read(8))[0]
        xyz = np.empty((count, 3), np.float64)
        rgb = np.empty((count, 3), np.uint8)
        for i in range(count):
            record = struct.unpack("<QdddBBBd", f.read(43))
            xyz[i] = record[1:4]
            rgb[i] = record[4:7]
            track = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * track, 1)
    return xyz, rgb


def initial_points(scene, applied, centers):
    sparse = scene / "sparse_pc.ply"
    if sparse.is_file():
        g = read_ply(sparse)
        xyz = np.stack([g["x"], g["y"], g["z"]], 1).astype(np.float64)
        rgb = np.stack([g["red"], g["green"], g["blue"]], 1).astype(np.float64)
        return xyz, rgb, "sparse_pc.ply"
    for candidate in (scene / "colmap" / "sparse" / "0" / "points3D.bin", scene / "sparse" / "0" / "points3D.bin"):
        if candidate.is_file():
            xyz, rgb = read_points3d_bin(candidate)
            xyz = xyz @ applied[:3, :3].T + applied[:3, 3]
            return xyz, rgb.astype(np.float64), str(candidate.relative_to(scene))
    rng = np.random.default_rng(0)
    center = centers.mean(0)
    extent = 3.0 * np.abs(centers - center).max()
    xyz = center + rng.uniform(-extent, extent, (100_000, 3))
    return xyz, rng.uniform(0, 255, (100_000, 3)), "random"


def knn_mean_dist(x, k=3, chunk=1024):
    out = []
    for i in range(0, len(x), chunk):
        dist = torch.cdist(x[i:i + chunk], x)
        out.append(dist.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


def load_frames(scene, out, cameras, images, width, height):
    kept = {}
    frames = []
    (out / "images").mkdir(parents=True, exist_ok=True)
    for number, (c2w, K, file_path) in cameras.items():
        src = scene / images / Path(file_path).name
        try:
            with Image.open(src) as im:
                frame = im.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        except OSError:
            continue
        name = f"images/frame_{number:05d}.jpg"
        frame.save(out / name, quality=95)
        frames.append(np.asarray(frame))
        kept[number] = (c2w, K, name)
    return kept, torch.from_numpy(np.stack(frames))


def reconstruct(name, scene, out, cfg, images, device):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    width, height = cfg["width"], cfg["height"]
    rc = cfg["reconstruction"]
    iters = int(rc["iterations"])
    torch.manual_seed(0)
    cameras, applied, _ = load_transforms(scene / "transforms.json", width, height)
    cameras, frames = load_frames(scene, out, cameras, images, width, height)
    if len(cameras) < cfg["num_frames"]:
        raise ValueError(f"{name}: {len(cameras)} readable frames, a clip needs {cfg['num_frames']}")
    Ks = torch.tensor(np.stack([K for _, K, _ in cameras.values()]), dtype=torch.float32, device=device)
    c2ws = np.stack([c2w for c2w, _, _ in cameras.values()])
    w2cs = torch.tensor(np.linalg.inv(c2ws), dtype=torch.float32, device=device)
    centers = c2ws[:, :3, 3]
    scene_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())

    xyz, rgb, source = initial_points(scene, applied, centers)
    means = torch.tensor(xyz, dtype=torch.float32, device=device)
    sh0 = torch.tensor((rgb / 255.0 - 0.5) / C0, dtype=torch.float32, device=device)[:, None, :]
    scales = torch.log(knn_mean_dist(means).clamp_min(1e-7))[:, None].repeat(1, 3)
    quats = torch.zeros(len(means), 4, device=device)
    quats[:, 0] = 1.0
    opacities = torch.logit(torch.full((len(means),), 0.1, device=device))
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means), "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats), "opacities": torch.nn.Parameter(opacities),
        "sh0": torch.nn.Parameter(sh0),
    }).to(device)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3}
    optimizers = {k: torch.optim.Adam([params[k]], lr=lrs[k], eps=1e-15) for k in params}
    means_decay = 0.01 ** (1.0 / iters)
    strategy = DefaultStrategy(refine_stop_iter=iters // 2, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    win = gaussian_window(3, device=device)

    start = time.time()
    for step in range(iters):
        i = int(torch.randint(len(frames), ()))
        gt = frames[i].to(device).float().div(255.0)
        render, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            params["sh0"], w2cs[i][None], Ks[i][None], width, height, sh_degree=0, packed=False)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        pred = render[0].clamp(0, 1)
        loss = (1.0 - rc["ssim_weight"]) * (pred - gt).abs().mean() + rc["ssim_weight"] * (
            1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], win))
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        optimizers["means"].param_groups[0]["lr"] *= means_decay
        if step % 2000 == 0 or step == iters - 1:
            print(f"  [{name}] step {step} loss {loss.item():.4f} gaussians {len(params['means'])} "
                  f"{time.time() - start:.0f}s", flush=True)

    with torch.no_grad():
        count = write_ply(out / "gaussians.ply", params["means"].cpu().numpy(), params["sh0"][:, 0, :].cpu().numpy(),
                          params["opacities"].cpu().numpy(), params["scales"].cpu().numpy(),
                          F.normalize(params["quats"], dim=1).cpu().numpy())
        psnr = []
        for i in np.linspace(0, len(frames) - 1, 8).round().astype(int):
            gt = frames[i].to(device).float().div(255.0)
            render, _, _ = rasterization(
                params["means"], F.normalize(params["quats"], dim=1), torch.exp(params["scales"]),
                torch.sigmoid(params["opacities"]), params["sh0"], w2cs[i][None], Ks[i][None], width, height,
                sh_degree=0, packed=False)
            psnr.append(float(-10 * torch.log10(((render[0].clamp(0, 1) - gt) ** 2).mean())))
    save_scene_cameras(out / "cameras.json", width, height, cameras)
    report = {"scene": name, "source": str(scene), "frames": len(frames), "gaussians": count, "iterations": iters,
              "init_points": source, "psnr": round(float(np.mean(psnr)), 2), "seconds": round(time.time() - start, 1)}
    (out / "reconstruction.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--dl3dv_root", type=Path, default=REPO / "data" / "DL3DV-10K")
    parser.add_argument("--images", default="images_4")
    parser.add_argument("--iterations", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.iterations:
        cfg["reconstruction"]["iterations"] = args.iterations
    scenes = find_scenes(args.dl3dv_root, args.images)
    if args.scenes:
        scenes = [s for s in scenes if s[0] in set(args.scenes)]
    scenes = shard(scenes, args.split, args.total_split, name=lambda scene: scene[0])
    print(f"{len(scenes)} scenes under {args.dl3dv_root}", flush=True)
    for name, scene in scenes:
        out = args.data_root / name
        if (out / "gaussians.ply").is_file() and (out / "cameras.json").is_file() and not args.overwrite:
            continue
        try:
            report = reconstruct(name, scene, out, cfg, args.images, args.device)
            print(f"[{name}] {report['frames']} frames, {report['gaussians']} gaussians, "
                  f"PSNR {report['psnr']} dB, {report['seconds']}s", flush=True)
        except Exception as error:
            print(f"[{name}] failed: {type(error).__name__}: {error}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
