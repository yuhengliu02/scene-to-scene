import numpy as np
import torch

from s2s3d.gaussians import ColorPainter, ssim, write_ply


def fit_scene_scale(poses):
    centers = np.asarray(poses)[:, :3, 3]
    return 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())


class FullGaussianFit(ColorPainter):
    def __init__(self, scene, device, rounds, scene_scale, lr=0.01, ssim_w=0.2, batch=4, opt_wh=(960, 544), seed=0):
        from gsplat import DefaultStrategy

        super().__init__(scene, device, lr=lr, ssim_w=ssim_w, batch=batch, opt_wh=opt_wh, seed=seed)
        self.params = {
            "means": torch.nn.Parameter(scene.means.clone()),
            "scales": torch.nn.Parameter(scene.scales.clamp_min(1e-9).log()),
            "quats": torch.nn.Parameter(scene.quats.clone()),
            "opacities": torch.nn.Parameter(torch.logit(scene.opac.clamp(1e-6, 1 - 1e-6))),
            "sh0": torch.nn.Parameter(scene.gray.clone()[:, None, :]),
            "shN": torch.nn.Parameter(torch.zeros(scene.N, 15, 3, device=device)),
        }
        rates = {"means": 1.6e-4, "scales": 1e-3, "quats": 1e-3, "opacities": 0.05, "sh0": float(lr),
                 "shN": float(lr) / 20}
        self.optimizers = {name: torch.optim.Adam([param], lr=rates[name]) for name, param in self.params.items()}
        short = int(rounds) <= 500
        self.strategy = DefaultStrategy(prune_opa=0.005, grow_grad2d=0.0002, grow_scale3d=0.01, prune_scale3d=0.1,
                                        refine_start_iter=50 if short else 100, refine_every=50 if short else 100,
                                        refine_stop_iter=int(int(rounds) * 0.9), reset_every=200 if short else 1000,
                                        absgrad=False, revised_opacity=False, verbose=False)
        self.strategy.check_sanity(self.params, self.optimizers)
        self.state = self.strategy.initialize_state(scene_scale=float(scene_scale))

    @property
    def count(self):
        return len(self.params["means"])

    def rasterize(self, w2cs, Ks, W, H):
        from gsplat import rasterization
        p = self.params
        return rasterization(means=p["means"], quats=p["quats"], scales=torch.exp(p["scales"]),
                             opacities=torch.sigmoid(p["opacities"]), colors=torch.cat([p["sh0"], p["shN"]], 1),
                             viewmats=w2cs, Ks=Ks, width=W, height=H, sh_degree=3, render_mode="RGB", packed=True)

    def optimize(self, iters, anchor_every=0, n_anchors=0):
        n = len(self.pool)
        if n == 0:
            return 0.0
        value = 0.0
        for _ in range(int(iters)):
            sel = self.select(n, anchor_every, n_anchors)
            step = self.step + 1
            w2cs = torch.stack([self.pool[i][0] for i in sel])
            Ks = torch.stack([self.pool[i][1] for i in sel])
            gt = torch.stack([self.pool[i][2].permute(2, 0, 1) for i in sel])
            out, _, info = self.rasterize(w2cs, Ks, self.ow, self.oh)
            self.strategy.step_pre_backward(self.params, self.optimizers, self.state, step, info)
            pred = out[..., :3].clamp(0, 1).permute(0, 3, 1, 2)
            loss = (pred - gt).abs().mean() + self.ssim_w * (1.0 - ssim(pred, gt, self.win))
            for optimizer in self.optimizers.values():
                optimizer.zero_grad()
            loss.backward()
            for optimizer in self.optimizers.values():
                optimizer.step()
            self.strategy.step_post_backward(self.params, self.optimizers, self.state, step, info, packed=True)
            self.step += 1
            value = loss.item()
        return value

    @torch.no_grad()
    def render_target(self, w2c, K, W, H):
        out, _, _ = self.rasterize(w2c[None], K[None], W, H)
        return out[0, ..., :3].clamp(0, 1)

    @torch.no_grad()
    def write_ply(self, path):
        p = self.params
        return write_ply(path, p["means"].cpu().numpy(), p["sh0"][:, 0].cpu().numpy(), p["opacities"].cpu().numpy(),
                         p["scales"].cpu().numpy(), p["quats"].cpu().numpy(),
                         f_rest=p["shN"].transpose(1, 2).reshape(self.count, -1).cpu().numpy())
