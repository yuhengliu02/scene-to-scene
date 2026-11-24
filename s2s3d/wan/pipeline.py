import torch
from safetensors.torch import load_file

from s2s3d.cameras import relative_cameras
from s2s3d.wan import stack
from s2s3d.wan.lora import add_lora
from s2s3d.wan.model import WanCompletionTransformer


class WanCompletionPipeline:
    def __init__(self, model_root, lora_rank=32, lora_alpha=32, flow_shift=3.0, attention_backend=None,
                 device="cuda", dtype=torch.bfloat16):
        self.device, self.dtype = device, dtype
        base = stack.load_transformer(model_root, dtype, attention_backend).to(device)
        self.vae = stack.load_vae(model_root, torch.float32, device)
        self.model = WanCompletionTransformer(base, self.vae.config.scale_factor_spatial,
                                              self.vae.config.scale_factor_temporal).to(device)
        add_lora(self.model, r=lora_rank, alpha=lora_alpha)
        self.model.eval().requires_grad_(False)
        self.text_encoder = stack.TextEncoder(model_root, device, dtype)
        self.schedule = stack.FlowMatchSchedule(shift=flow_shift)
        self.latents_mean, self.latents_std_inv = stack.latent_stats(self.vae, device, self.vae.dtype)

    def expected_keys(self):
        return set(self.model.conditioning_parameter_names()) | {"lora." + n for n, _ in
                                                                  self.model.lora.named_parameters()}

    def load_checkpoint(self, path):
        weights = load_file(str(path))
        expected = self.expected_keys()
        if set(weights) != expected:
            missing, extra = sorted(expected - set(weights)), sorted(set(weights) - expected)
            raise ValueError(f"{path}: {len(missing)} missing and {len(extra)} unexpected tensors "
                             f"(e.g. {(missing + extra)[:3]})")
        self.model.load_state_dict(weights, strict=False)
        return len(weights)

    @torch.no_grad()
    def __call__(self, clip, num_inference_steps=50, seed=0, progress=None):
        device, dtype = self.device, self.dtype
        width, height = clip["width"], clip["height"]
        partial = clip["partial"].to(device).float() / 255.0
        depth = clip["depth"].to(device).float() / 255.0
        anchors = clip["anchors"].to(device).float() / 255.0
        mean, std_inv = self.latents_mean, self.latents_std_inv
        render_latent = stack.encode_video(self.vae, partial[None], mean, std_inv).to(dtype)
        anchor_latents = stack.encode_images(self.vae, anchors[None], mean, std_inv).to(dtype)
        cams = relative_cameras(
            torch.tensor(clip["target_pose"], dtype=torch.float64, device=device),
            torch.tensor(clip["target_K"], dtype=torch.float64, device=device),
            torch.tensor(clip["anchor_pose"], dtype=torch.float64, device=device),
            torch.tensor(clip["anchor_K"], dtype=torch.float64, device=device),
            width, height, clip["scene_scale"], vt=self.model.vt)
        text = self.text_encoder.encode([clip["caption"]]).to(dtype)
        generator = torch.Generator(device=device).manual_seed(int(seed))
        x = torch.randn(render_latent.shape, generator=generator, device=device, dtype=dtype)
        timesteps = self.schedule.set_timesteps(int(num_inference_steps), device)
        for i in range(len(timesteps)):
            velocity = self.model(
                hidden_states=x, timestep=timesteps[i].expand(1).to(dtype), encoder_hidden_states=text,
                anchor_latents=anchor_latents, depth=depth[:, 0][None].to(dtype), render_latent=render_latent,
                w2cs=cams["w2cs"][None], Ks=cams["Ks"][None],
                anchor_w2cs=cams["anchor_w2cs"][None], anchor_Ks=cams["anchor_Ks"][None])
            x = self.schedule.step(velocity, i, x)
            if progress:
                progress(i + 1, len(timesteps))
        return stack.decode_latents(self.vae, x, mean, std_inv)[0].float()
