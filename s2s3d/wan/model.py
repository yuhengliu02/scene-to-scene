import torch
from einops import rearrange
from torch import nn

from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import (
    WanAttnProcessor,
    _get_added_kv_projections,
    _get_qkv_projections,
)

from s2s3d.wan.prope import PropeDotProductAttention


class AnchorCrossAttnProcessor:
    _attention_backend = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None,
                 anchor_hidden_states=None, prope_src=None, prope_tgt=None):
        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        anchor_out = None
        if anchor_hidden_states is not None:
            k_a, v_a = _get_added_kv_projections(attn, anchor_hidden_states)
            k_a = attn.norm_added_k(k_a).unflatten(2, (attn.heads, -1))
            v_a = v_a.unflatten(2, (attn.heads, -1))
            qdt = query.dtype
            q_a = prope_src._apply_to_q(query.transpose(2, 1).float()).transpose(2, 1).to(qdt)
            k_a = prope_tgt._apply_to_kv(k_a.transpose(2, 1).float()).transpose(2, 1).to(qdt)
            v_a = prope_tgt._apply_to_kv(v_a.transpose(2, 1).float()).transpose(2, 1).to(qdt)
            anchor_out = dispatch_attention_fn(q_a, k_a, v_a, attn_mask=None, dropout_p=0.0, is_causal=False,
                                               backend=self._attention_backend)
            anchor_out = prope_src._apply_to_o(anchor_out.transpose(2, 1).float()).transpose(2, 1).to(qdt)
            anchor_out = anchor_out.flatten(2, 3).type_as(query)

        out = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
                                    backend=self._attention_backend)
        out = out.flatten(2, 3).type_as(query)
        if anchor_out is not None:
            out = out + anchor_out
        return attn.to_out[1](attn.to_out[0](out))


class CompletionBlock(nn.Module):
    def __init__(self, base_block, cond_dims):
        super().__init__()
        inner = base_block.attn1.inner_dim
        w = base_block.attn1.to_q.weight

        self.cond_embeddings = nn.ModuleDict()
        for name, dim in cond_dims.items():
            lin = nn.Linear(dim, inner, bias=True, dtype=w.dtype, device=w.device)
            lin.weight.data.zero_()
            lin.bias.data.zero_()
            self.cond_embeddings[name] = lin

        self.norm1 = base_block.norm1
        self.attn1 = base_block.attn1
        backend = base_block.attn1.processor._attention_backend
        self.attn1.processor = WanAttnProcessor()
        self.attn1.processor._attention_backend = backend

        self.attn2 = base_block.attn2
        self.norm2 = base_block.norm2
        kd, vd = self.attn2.to_k.weight, self.attn2.to_v.weight
        self.attn2.add_k_proj = nn.Linear(self.attn2.inner_dim, self.attn2.inner_dim, bias=True,
                                          dtype=kd.dtype, device=kd.device)
        self.attn2.add_v_proj = nn.Linear(self.attn2.inner_dim, self.attn2.inner_dim, bias=True,
                                          dtype=vd.dtype, device=vd.device)
        self.attn2.add_v_proj.weight.data.zero_()
        self.attn2.add_v_proj.bias.data.zero_()
        self.attn2.norm_added_k = nn.RMSNorm(self.attn2.norm_k.normalized_shape, eps=self.attn2.norm_k.eps,
                                             elementwise_affine=True, dtype=self.attn2.norm_k.weight.dtype,
                                             device=self.attn2.norm_k.weight.device)
        backend = base_block.attn2.processor._attention_backend
        self.attn2.processor = AnchorCrossAttnProcessor()
        self.attn2.processor._attention_backend = backend

        self.ffn = base_block.ffn
        self.norm3 = base_block.norm3
        self.scale_shift_table = base_block.scale_shift_table

    def forward(self, hidden_states, encoder_hidden_states, anchor_hidden_states, temb, rotary_emb, cond_patches,
                prope_src, prope_tgt):
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()).chunk(6, dim=1)

        h = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        for name, lin in self.cond_embeddings.items():
            h = h + lin(cond_patches[name].to(lin.weight.dtype)).type_as(h)
        attn_out = self.attn1(h, None, None, rotary_emb)
        hidden_states = (hidden_states.float() + attn_out * gate_msa).type_as(hidden_states)

        h = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_out = self.attn2(h, encoder_hidden_states, None, None,
                              anchor_hidden_states=anchor_hidden_states.type_as(hidden_states),
                              prope_src=prope_src, prope_tgt=prope_tgt)
        hidden_states = hidden_states + attn_out

        h = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(hidden_states)
        ff = self.ffn(h)
        return (hidden_states.float() + ff.float() * c_gate_msa).type_as(hidden_states)


class WanCompletionTransformer(nn.Module):
    def __init__(self, base_transformer, vae_scale_spatial=8, vae_scale_temporal=4):
        super().__init__()
        self.rope = base_transformer.rope
        self.patch_embedding = base_transformer.patch_embedding
        self.condition_embedder = base_transformer.condition_embedder
        self.patch_size = tuple(base_transformer.config.patch_size)
        self.vs, self.vt = int(vae_scale_spatial), int(vae_scale_temporal)
        self.latent_channels = int(base_transformer.config.in_channels)
        self.px = self.vs * self.patch_size[1]
        self.py = self.vs * self.patch_size[2]
        cond_dims = {
            "depth": self.px * self.py * self.vt,
            "render": self.latent_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2],
        }
        self.blocks = nn.ModuleList([CompletionBlock(b, cond_dims) for b in base_transformer.blocks])
        self.norm_out = base_transformer.norm_out
        self.proj_out = base_transformer.proj_out
        self.scale_shift_table = base_transformer.scale_shift_table
        head_dim = base_transformer.config.attention_head_dim
        self.prope_src = PropeDotProductAttention(head_dim=head_dim)
        self.prope_tgt = PropeDotProductAttention(head_dim=head_dim)

    def depth_patches(self, x):
        x = torch.cat([x[:, :1].repeat_interleave(self.vt - 1, dim=1), x], dim=1)
        x = rearrange(x, "b (t t4) (h h8) (w w8) -> b (h8 w8 t4) t h w", h8=self.px, w8=self.py, t4=self.vt)
        return x.flatten(2).transpose(1, 2)

    def latent_patches(self, x):
        p_t, p_h, p_w = self.patch_size
        x = rearrange(x, "b c (t pt) (h ph) (w pw) -> b (c pt ph pw) t h w", pt=p_t, ph=p_h, pw=p_w)
        return x.flatten(2).transpose(1, 2)

    def forward(self, hidden_states, timestep, encoder_hidden_states, anchor_latents, depth, render_latent,
                w2cs, Ks, anchor_w2cs, anchor_Ks):
        B, C, T_lat, h, w = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = T_lat // p_t, h // p_h, w // p_w

        rotary_emb = self.rope(hidden_states)
        hs = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        cond_patches = {"depth": self.depth_patches(depth), "render": self.latent_patches(render_latent)}

        if self.prope_src.patches_x != ppw or self.prope_src.patches_y != pph:
            self.prope_src.update_coeffs(ppw, pph, hs.device)
            self.prope_tgt.update_coeffs(ppw, pph, hs.device)
        self.prope_src._precompute_and_cache_apply_fns(w2cs.float(), Ks.float())
        self.prope_tgt._precompute_and_cache_apply_fns(anchor_w2cs.float(), anchor_Ks.float())
        anchor_tokens = self.patch_embedding(anchor_latents).flatten(2).transpose(1, 2)

        temb, timestep_proj, encoder_hidden_states, _ = self.condition_embedder(
            timestep, encoder_hidden_states, None, timestep_seq_len=None)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

        for block in self.blocks:
            hs = block(hs, encoder_hidden_states, anchor_tokens, timestep_proj, rotary_emb, cond_patches,
                       self.prope_src, self.prope_tgt)

        shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
        hs = (self.norm_out(hs.float()) * (1 + scale.to(hs.device)) + shift.to(hs.device)).type_as(hs)
        hs = self.proj_out(hs)
        hs = hs.reshape(B, ppf, pph, ppw, p_t, p_h, p_w, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hs.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def conditioning_parameter_names(self):
        names = []
        for i, block in enumerate(self.blocks):
            names += [f"blocks.{i}.cond_embeddings.{n}.{p}" for n in block.cond_embeddings for p in ("weight", "bias")]
            names += [f"blocks.{i}.attn2.{m}.{p}" for m in ("add_k_proj", "add_v_proj") for p in ("weight", "bias")]
            names.append(f"blocks.{i}.attn2.norm_added_k.weight")
        return names
