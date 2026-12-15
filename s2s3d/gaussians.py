import os
import random

import numpy as np
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814
PLY_PROPS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
             "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
             "ushort": "<u2", "short": "<i2", "uint": "<u4", "int": "<i4"}


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            header.append(line)
            if line == "end_header":
                break
        offset = f.tell()
    count = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
    props = [l.split()[1:3] for l in header if l.startswith("property")]
    dtype = np.dtype([(name, PLY_TYPES[kind]) for kind, name in props])
    if any(l.startswith("format ascii") for l in header):
        values = np.loadtxt(path, skiprows=len(header), max_rows=count, ndmin=2)
        return np.rec.fromarrays(values.T, names=[name for _, name in props])
    if os.path.getsize(path) != offset + count * dtype.itemsize:
        raise ValueError(f"{path} is not a binary little-endian vertex-only PLY")
    return np.fromfile(path, dtype=dtype, count=count, offset=offset)


def write_ply(path, means, f_dc, opacity, scales, quats, f_rest=None):
    count = len(means)
    rest = [] if f_rest is None else [np.reshape(f_rest, (count, -1))]
    cols = np.concatenate([means, np.zeros((count, 3), np.float32), f_dc] + rest +
                          [np.reshape(opacity, (count, 1)), scales, quats], 1).astype("<f4")
    names = PLY_PROPS[:9] + tuple(f"f_rest_{i}" for i in range(rest[0].shape[1] if rest else 0)) + PLY_PROPS[9:]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header += [f"property float {p}" for p in names] + ["end_header"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = str(path) + ".part"
    with open(tmp, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(cols.tobytes())
    os.replace(tmp, path)
    return count


def ply_fields(g):
    means = np.stack([g["x"], g["y"], g["z"]], 1).astype(np.float32)
    f_dc = np.stack([g["f_dc_0"], g["f_dc_1"], g["f_dc_2"]], 1).astype(np.float32)
    opacity = np.asarray(g["opacity"], np.float32)
    scales = np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1).astype(np.float32)
    quats = np.stack([g["rot_0"], g["rot_1"], g["rot_2"], g["rot_3"]], 1).astype(np.float32)
    return means, f_dc, opacity, scales, quats


def decolorize(src, dst, gray=0.8):
    means, f_dc, opacity, scales, quats = ply_fields(read_ply(src))
    f_dc = np.full_like(f_dc, (gray - 0.5) / C0)
    return write_ply(dst, means, f_dc, opacity, scales, quats)


class SceneGaussians:
    def __init__(self, ply, device):
        means, f_dc, opacity, scales, quats = ply_fields(read_ply(ply))
        self.N = len(means)
        self.means = torch.tensor(means, device=device)
        self.quats = torch.tensor(quats, device=device)
        self.scales = torch.exp(torch.tensor(scales, device=device))
        self.opac = torch.sigmoid(torch.tensor(opacity, device=device))
        self.gray = torch.tensor(f_dc, device=device)
        self.device = device


def rasterize(scene, w2c, K, colors, W, H, depth=False):
    from gsplat import rasterization
    out, _, _ = rasterization(means=scene.means, quats=scene.quats, scales=scene.scales, opacities=scene.opac,
                              colors=colors[:, None, :], viewmats=w2c[None], Ks=K[None], width=W, height=H,
                              sh_degree=0, render_mode="RGB+ED" if depth else "RGB")
    rgb = out[0, ..., :3].clamp(0, 1)
    return rgb, (out[0, ..., 3] if depth else None)


def depth_to_disparity(depth):
    d = depth.float()
    return torch.where(d > 1e-6, 1.0 / d.clamp_min(1e-6), torch.zeros_like(d))


def gaussian_window(channels, size=11, sigma=1.5, device="cuda"):
    c = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(pred, gt, win):
    ch = pred.shape[1]
    pad = win.shape[-1] // 2

    def flt(x):
        return F.conv2d(x, win, padding=pad, groups=ch)

    mu1, mu2 = flt(pred), flt(gt)
    m1, m2, m12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = flt(pred * pred) - m1
    s2 = flt(gt * gt) - m2
    s12 = flt(pred * gt) - m12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * m12 + c1) * (2 * s12 + c2)) / ((m1 + m2 + c1) * (s1 + s2 + c2))).mean()


class ColorPainter:
    def __init__(self, scene, device, lr=0.01, ssim_w=0.2, batch=4, opt_wh=(960, 544), seed=0):
        self.scene = scene
        self.device = device
        self.f_dc = scene.gray.detach().clone().requires_grad_(True)
        self.win = gaussian_window(3, device=device)
        self.ssim_w = float(ssim_w)
        self.batch = int(batch)
        self.ow, self.oh = int(opt_wh[0]), int(opt_wh[1])
        self.pool = []
        self.rng = random.Random(seed)
        self.step = 0
        self.opt = torch.optim.Adam([{"params": [self.f_dc], "lr": float(lr)}])

    def add(self, w2c, K, image, image_wh):
        Ko = K.clone()
        Ko[0] *= self.ow / image_wh[0]
        Ko[1] *= self.oh / image_wh[1]
        im = image.permute(2, 0, 1)[None]
        if (im.shape[-1], im.shape[-2]) != (self.ow, self.oh):
            im = F.interpolate(im, size=(self.oh, self.ow), mode="bilinear", align_corners=False)
        self.pool.append((w2c, Ko, im[0].permute(1, 2, 0).contiguous()))

    def render(self, f_dc, w2cs, Ks, W, H):
        from gsplat import rasterization
        s = self.scene
        out, _, _ = rasterization(means=s.means, quats=s.quats, scales=s.scales, opacities=s.opac,
                                  colors=f_dc[:, None, :], viewmats=w2cs, Ks=Ks, width=W, height=H,
                                  sh_degree=0, render_mode="RGB")
        return out[..., :3].clamp(0, 1)

    def select(self, n, anchor_every=0, n_anchors=0):
        if n <= self.batch:
            return list(range(n))
        if anchor_every and 0 < n_anchors < n:
            sel = [(self.step // int(anchor_every)) % int(n_anchors)] if self.step % int(anchor_every) == 0 else []
            rest = list(range(int(n_anchors), n))
            count = self.batch - len(sel)
            return sel + (rest if len(rest) <= count else self.rng.sample(rest, count))
        sel = self.rng.sample(range(n), self.batch)
        if (n - 1) not in sel:
            sel[0] = n - 1
        return sel

    def optimize(self, iters, anchor_every=0, n_anchors=0):
        n = len(self.pool)
        if n == 0:
            return 0.0
        value = 0.0
        for _ in range(int(iters)):
            sel = self.select(n, anchor_every, n_anchors)
            w2cs = torch.stack([self.pool[i][0] for i in sel])
            Ks = torch.stack([self.pool[i][1] for i in sel])
            gt = torch.stack([self.pool[i][2].permute(2, 0, 1) for i in sel])
            pred = self.render(self.f_dc, w2cs, Ks, self.ow, self.oh).permute(0, 3, 1, 2)
            loss = (pred - gt).abs().mean() + self.ssim_w * (1.0 - ssim(pred, gt, self.win))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.step += 1
            value = loss.item()
        return value

    @torch.no_grad()
    def render_target(self, w2c, K, W, H):
        return self.render(self.f_dc, w2c[None], K[None], W, H)[0]


def solid_mask(scene, min_opacity=0.5, max_scale_pct=98.0):
    smax = scene.scales.max(dim=1).values
    thr = torch.quantile(smax[:: max(1, smax.numel() // 200000)].float(), max_scale_pct / 100.0)
    return (scene.opac > min_opacity) & (smax < thr)


class ClipPainter:
    def __init__(self, ply, device, rounds=500, lr=0.01, ssim_w=0.2, batch=4, opt_wh=(960, 544), tol=0.30):
        self.scene = ply if isinstance(ply, SceneGaussians) else SceneGaussians(ply, device)
        self.device = device
        self.rounds = int(rounds)
        self.tol = float(tol)
        self.painter = ColorPainter(self.scene, device, lr=lr, ssim_w=ssim_w, batch=batch, opt_wh=opt_wh)
        self.solid = None

    def paint(self, cams, images, W, H):
        for (w2c, K), image in zip(cams, images):
            self.painter.add(w2c, K, image, (W, H))
        return self.painter.optimize(self.rounds)

    @torch.no_grad()
    def render_clip(self, cams, W, H):
        partial, depths = [], []
        for w2c, K in cams:
            _, depth = rasterize(self.scene, w2c, K, self.scene.gray, W, H, depth=True)
            depths.append(depth)
            partial.append(self.painter.render_target(w2c, K, W, H).permute(2, 0, 1))
        return torch.stack(partial), depths

    @torch.no_grad()
    def disparity_samples(self, w2c, K, W, H, mono, depth=None, max_samples=200_000):
        scene = self.scene
        if self.solid is None:
            self.solid = solid_mask(scene)
        if depth is None:
            _, depth = rasterize(scene, w2c, K, scene.gray, W, H, depth=True)
        ones = torch.ones(scene.N, 1, device=self.device)
        Xc = (w2c @ torch.cat([scene.means, ones], 1).T).T[:, :3]
        z = Xc[:, 2]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
        ui = u.round().long().clamp(0, W - 1)
        vi = v.round().long().clamp(0, H - 1)
        inb = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        Dg = depth[vi, ui]
        vis = inb & (Dg > 1e-6) & (z <= Dg * (1 + self.tol)) & self.solid
        idx = vis.nonzero(as_tuple=True)[0]
        if idx.numel() > max_samples:
            idx = idx[torch.linspace(0, idx.numel() - 1, max_samples, device=idx.device).long()]
        if idx.numel() == 0:
            empty = torch.zeros(0, device=self.device)
            return empty, empty
        mono = mono.to(self.device).float()
        if mono.shape[-2:] != (H, W):
            mono = F.interpolate(mono[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return mono[vi[idx], ui[idx]], 1.0 / z[idx]

    @torch.no_grad()
    def write_ply(self, path):
        s = self.scene
        opac = s.opac.detach().cpu().numpy().clip(1e-6, 1 - 1e-6)
        return write_ply(path, s.means.cpu().numpy(), self.painter.f_dc.detach().cpu().numpy(),
                         np.log(opac / (1 - opac)), np.log(s.scales.cpu().numpy().clip(1e-9, None)),
                         s.quats.cpu().numpy())
