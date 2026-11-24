import json
import re
from pathlib import Path

import numpy as np
import torch

OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def frame_number(name):
    m = re.search(r"(\d+)(?=\.[A-Za-z]+$|$)", Path(str(name)).name)
    return int(m.group(1)) if m else None


def load_transforms(path, width, height):
    d = json.loads(Path(path).read_text())
    cameras = {}
    for f in d["frames"]:
        w, h = float(f.get("w", d["w"])), float(f.get("h", d["h"]))
        sx, sy = width / w, height / h
        K = np.array([[float(f.get("fl_x", d["fl_x"])) * sx, 0.0, float(f.get("cx", d["cx"])) * sx],
                      [0.0, float(f.get("fl_y", d["fl_y"])) * sy, float(f.get("cy", d["cy"])) * sy],
                      [0.0, 0.0, 1.0]])
        c2w = np.asarray(f["transform_matrix"], np.float64)
        if c2w.shape == (3, 4):
            c2w = np.concatenate([c2w, [[0.0, 0.0, 0.0, 1.0]]], 0)
        cameras[frame_number(f["file_path"])] = (c2w @ OPENGL_TO_OPENCV, K, f["file_path"])
    applied = np.eye(4)
    if "applied_transform" in d:
        applied[:3] = np.asarray(d["applied_transform"], np.float64)
    return dict(sorted(cameras.items())), applied, d


def save_scene_cameras(path, width, height, cameras):
    frames = [{"frame": int(k), "image": image, "c2w": np.asarray(c2w).tolist(), "K": np.asarray(K).tolist()}
              for k, (c2w, K, image) in cameras.items()]
    Path(path).write_text(json.dumps({"width": width, "height": height, "frames": frames}))


def load_scene_cameras(scene_dir):
    d = json.loads((Path(scene_dir) / "cameras.json").read_text())
    frames = [int(f["frame"]) for f in d["frames"]]
    poses = np.asarray([f["c2w"] for f in d["frames"]], np.float64)
    Ks = np.asarray([f["K"] for f in d["frames"]], np.float64)
    images = [f["image"] for f in d["frames"]]
    return {"width": int(d["width"]), "height": int(d["height"]), "frames": frames, "poses": poses, "Ks": Ks,
            "images": images, "index": {f: i for i, f in enumerate(frames)}}


def scene_scale(poses):
    centers = np.asarray(poses)[:, :3, 3]
    if centers.shape[0] < 2:
        return 1.0
    return max(float(np.linalg.norm(centers.max(0) - centers.min(0))), 1e-6)


def to_cams(poses, Ks, device):
    cams = []
    for pose, K in zip(poses, Ks):
        w2c = torch.tensor(np.linalg.inv(np.asarray(pose, np.float64)), dtype=torch.float32, device=device)
        cams.append((w2c, torch.tensor(np.asarray(K), dtype=torch.float32, device=device)))
    return cams


def invert_se3(T):
    Rt = T[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def mean_rotation(Rs):
    M = Rs.mean(dim=0).double()
    U, _, Vh = torch.linalg.svd(M)
    R = U @ Vh
    if torch.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vh
    return R.to(Rs.dtype)


def latent_frame_groups(num_frames, vt=4):
    if (num_frames - 1) % vt != 0:
        raise ValueError(f"num_frames must be 1 + {vt}n, got {num_frames}")
    return [[0]] + [list(range(i, i + vt)) for i in range(1, num_frames, vt)]


def average_c2ws_to_latent(c2ws, vt=4):
    out = []
    for group in latent_frame_groups(c2ws.shape[0], vt):
        if len(group) == 1:
            out.append(c2ws[group[0]])
            continue
        g = c2ws[group]
        A = torch.eye(4, dtype=c2ws.dtype, device=c2ws.device)
        A[:3, :3] = mean_rotation(g[:, :3, :3])
        A[:3, 3] = g[:, :3, 3].mean(dim=0)
        out.append(A)
    return torch.stack(out)


def average_K_to_latent(Ks, vt=4):
    return torch.stack([Ks[g].mean(dim=0) if len(g) > 1 else Ks[g[0]]
                        for g in latent_frame_groups(Ks.shape[0], vt)])


def normalize_K(K, width, height):
    out = torch.zeros_like(K)
    out[..., 0, 0] = K[..., 0, 0] / width
    out[..., 1, 1] = K[..., 1, 1] / height
    out[..., 0, 2] = K[..., 0, 2] / width - 0.5
    out[..., 1, 2] = K[..., 1, 2] / height - 0.5
    out[..., 2, 2] = 1.0
    return out


def relative_cameras(target_c2ws, target_Ks, anchor_c2ws, anchor_Ks, width, height, scale, vt=4):
    target_c2ws = target_c2ws.double().clone()
    anchor_c2ws = anchor_c2ws.double().clone()
    cam_scale = 1.0 / max(float(scale), 1e-8)
    target_c2ws[:, :3, 3] *= cam_scale
    anchor_c2ws[:, :3, 3] *= cam_scale
    ref_w2c = invert_se3(target_c2ws[0])
    target_ref = ref_w2c @ target_c2ws
    anchor_ref = ref_w2c @ anchor_c2ws
    avg_c2ws = average_c2ws_to_latent(target_ref, vt)
    avg_K = average_K_to_latent(target_Ks.double(), vt)
    return {"w2cs": invert_se3(avg_c2ws).float(), "Ks": normalize_K(avg_K, width, height).float(),
            "anchor_w2cs": invert_se3(anchor_ref).float(),
            "anchor_Ks": normalize_K(anchor_Ks.double(), width, height).float()}
