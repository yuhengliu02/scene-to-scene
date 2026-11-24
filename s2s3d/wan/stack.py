import os

import torch

MAX_TEXT_TOKENS = 512


def load_vae(model_root, dtype=torch.float32, device="cuda"):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(os.path.join(model_root, "vae"), torch_dtype=dtype)
    return vae.to(device).eval().requires_grad_(False)


def load_transformer(model_root, dtype=torch.bfloat16, attention_backend=None):
    from diffusers import WanTransformer3DModel
    transformer = WanTransformer3DModel.from_pretrained(os.path.join(model_root, "transformer"), torch_dtype=dtype)
    if attention_backend:
        transformer.set_attention_backend(attention_backend)
    return transformer


def latent_stats(vae, device, dtype):
    z = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, z, 1, 1, 1).to(device, dtype)
    std = torch.tensor(vae.config.latents_std).view(1, z, 1, 1, 1).to(device, dtype)
    return mean, 1.0 / std


@torch.no_grad()
def encode_video(vae, video, latents_mean, latents_std_inv):
    x = (video.to(vae.dtype) * 2 - 1).permute(0, 2, 1, 3, 4)
    latent = vae.encode(x).latent_dist.mode()
    return (latent - latents_mean) * latents_std_inv


@torch.no_grad()
def encode_images(vae, images, latents_mean, latents_std_inv, chunk=2):
    B, M, C, H, W = images.shape
    x = (images.to(vae.dtype) * 2 - 1).reshape(B * M, 1, C, H, W).permute(0, 2, 1, 3, 4)
    latent = torch.cat([vae.encode(x[i:i + chunk]).latent_dist.mode() for i in range(0, x.shape[0], chunk)])
    latent = (latent - latents_mean) * latents_std_inv
    latent = latent.squeeze(2).view(B, M, latent.shape[1], *latent.shape[-2:])
    return latent.permute(0, 2, 1, 3, 4).contiguous()


@torch.no_grad()
def decode_latents(vae, latents, latents_mean, latents_std_inv):
    latent = (latents.to(vae.dtype) / latents_std_inv) + latents_mean
    video = vae.decode(latent.to(vae.dtype), return_dict=False)[0]
    return ((video.float() + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4)


class TextEncoder:
    def __init__(self, model_root, device, dtype=torch.bfloat16):
        from transformers import AutoTokenizer, UMT5EncoderModel
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_root, "tokenizer"))
        self.encoder = UMT5EncoderModel.from_pretrained(os.path.join(model_root, "text_encoder"),
                                                        torch_dtype=dtype).to(device).eval()
        self.encoder.requires_grad_(False)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def encode(self, prompts):
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        prompts = [prompt_clean(p or "") for p in prompts]
        tokens = self.tokenizer(prompts, padding="max_length", max_length=MAX_TEXT_TOKENS, truncation=True,
                                add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        ids, mask = tokens.input_ids.to(self.device), tokens.attention_mask.to(self.device)
        hidden = self.encoder(ids, mask).last_hidden_state
        length = mask.gt(0).sum(dim=1).long()
        keep = torch.arange(MAX_TEXT_TOKENS, device=self.device)[None] < length[:, None]
        return (hidden * keep[..., None]).to(self.dtype)


class FlowMatchSchedule:
    def __init__(self, shift=3.0, num_train_timesteps=1000, sigma_max=1.0, sigma_min=0.003 / 1.002):
        self.shift = float(shift)
        self.num_train_timesteps = int(num_train_timesteps)
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(sigma_min)

    def set_timesteps(self, num_steps, device):
        sigmas = torch.linspace(self.sigma_max, self.sigma_min, num_steps + 1, device=device)[:-1]
        self.sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        self.timesteps = self.sigmas * self.num_train_timesteps
        return self.timesteps

    def step(self, velocity, index, sample):
        sigma = self.sigmas[index]
        sigma_next = self.sigmas[index + 1] if index + 1 < len(self.sigmas) else torch.zeros_like(sigma)
        return sample + velocity * (sigma_next - sigma)
