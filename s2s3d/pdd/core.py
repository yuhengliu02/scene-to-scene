import contextlib
import json
import math
import os
import re
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_CONFIG = {
    "pdd_num_steps": 32,
    "pdd_block_size": 4,
    "pdd_max_block_size": 8,
    "pdd_solver": "midpoint",
    "pdd_num_targets": 2,
    "lora_rank": 64,
    "lora_alpha": 64.0,
    "lora_targets": "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2,adaln_proj.linear",
    "video_shift": 12.0,
    "audio_shift": 3.0,
}


def shifted_sigma(shift: float, sigma: torch.Tensor) -> torch.Tensor:
    return shift * sigma / (1 + (shift - 1) * sigma)


def pdd_time_grid(shift: float, num_steps: int) -> torch.Tensor:
    sigma = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    return 1.0 - shifted_sigma(shift, sigma)


def pdd_training_plan(step_sizes: torch.Tensor, start: int, targets: Sequence[int], advance: int) -> torch.Tensor:
    plan = torch.zeros(2 * len(targets) + 1, step_sizes.shape[0], dtype=step_sizes.dtype)
    for i, k in enumerate(targets):
        plan[2 * i, start:k] = step_sizes[start:k]
        plan[2 * i + 1, k] = 1.0
    plan[-1, start:start + advance] = step_sizes[start:start + advance]
    return plan


def pdd_sampling_plan(step_sizes: torch.Tensor, start: int, block_size: int) -> torch.Tensor:
    plan = torch.zeros(1, step_sizes.shape[0], dtype=step_sizes.dtype)
    span = step_sizes[start:start + block_size].sum()
    plan[0, start:start + block_size] = step_sizes[start:start + block_size] / span
    return plan


class PDDParallelHead(nn.Module):

    def __init__(self, source: nn.Linear, num_steps: int):
        super().__init__()
        w = source.weight.detach()
        b = source.bias.detach() if source.bias is not None else None
        self.num_steps, self.in_features, self.out_features = int(num_steps), w.shape[1], w.shape[0]
        self.register_buffer("teacher_weight", w.clone(), persistent=False)
        self.register_buffer("teacher_bias", b.clone() if b is not None else torch.zeros(0, dtype=w.dtype),
                             persistent=False)
        self.has_bias = b is not None
        self.weight = nn.Parameter(w.float()[None].repeat(num_steps, 1, 1).clone())
        self.bias = nn.Parameter(b.float()[None].repeat(num_steps, 1).clone()) if b is not None else None
        self.plan = torch.zeros(1, num_steps)
        self.plan[0, 0] = 1.0
        self.teacher = False
        self.cast_output = True

    def set_plan(self, plan: torch.Tensor):
        assert plan.ndim == 2 and plan.shape[1] == self.num_steps, (tuple(plan.shape), self.num_steps)
        self.plan = plan

    @property
    def num_directions(self):
        return int(self.plan.shape[0])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.teacher:
            return F.linear(h, self.teacher_weight.to(h.dtype), self.teacher_bias.to(h.dtype) if self.has_bias else None)
        plan = self.plan.to(device=self.weight.device, dtype=self.weight.dtype)
        w = torch.einsum("pn,noi->poi", plan, self.weight).flatten(0, 1)
        b = torch.einsum("pn,no->po", plan, self.bias).flatten() if self.bias is not None else None
        out = F.linear(h.to(w.dtype), w, b)
        return out.to(h.dtype) if self.cast_output else out


class PDDLoRALinear(nn.Module):

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.enabled = True
        self.scaling = float(alpha) / float(rank)
        in_f, out_f = int(base.in_features), int(base.out_features)
        self.lora_down = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
        self.lora_up = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return getattr(self.base, "bias", None)

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        upd = F.linear(F.linear(x, self.lora_down.to(device=x.device, dtype=x.dtype)),
                       self.lora_up.to(device=x.device, dtype=x.dtype))
        return out + self.scaling * upd.to(out.dtype)


def _in_blocks(name: str) -> bool:
    return name.startswith("blocks.") or ".blocks." in name


def add_pdd_lora(dit: nn.Module, targets: Sequence[str], rank: int, alpha: float) -> int:
    hits = [(n, m) for n, m in dit.named_modules()
            if _in_blocks(n) and any(n.endswith(t) for t in targets) and hasattr(m, "in_features")
            and not isinstance(m, PDDLoRALinear)]
    for name, mod in hits:
        parent_name, _, attr = name.rpartition(".")
        parent = dit.get_submodule(parent_name) if parent_name else dit
        setattr(parent, attr, PDDLoRALinear(mod, rank, alpha))
    return len(hits)


def attach_parallel_decoder(dit: nn.Module, num_steps: int) -> None:
    fl = getattr(dit, "final_layer")
    fl = getattr(fl, "module", fl)
    fl.video_out = PDDParallelHead(fl.video_out, num_steps)
    fl.audio_out = PDDParallelHead(fl.audio_out, num_steps)


def pdd_heads(dit):
    return [m for m in dit.modules() if isinstance(m, PDDParallelHead)]


def pdd_adapters(dit):
    return [m for m in dit.modules() if isinstance(m, PDDLoRALinear)]


def set_parallel_plan(dit, video_plan: torch.Tensor, audio_plan: torch.Tensor) -> None:
    fl = getattr(dit, "final_layer", None)
    if fl is None:
        fl = getattr(dit, "module").final_layer
    fl = getattr(fl, "module", fl)
    fl.video_out.set_plan(video_plan)
    fl.audio_out.set_plan(audio_plan)


@contextlib.contextmanager
def pdd_teacher_mode(dit):
    heads, adapters = pdd_heads(dit), pdd_adapters(dit)
    for h in heads:
        h.teacher = True
    for a in adapters:
        a.enabled = False
    try:
        yield dit
    finally:
        for h in heads:
            h.teacher = False
        for a in adapters:
            a.enabled = True


def canonical(name: str) -> str:
    return ".".join(s for s in name.split(".") if s not in ("_fsdp_wrapped_module", "module"))


def pdd_trainable_params(dit):
    out = []
    for n, p in dit.named_parameters():
        n = canonical(n)
        if ".lora_down" in n or ".lora_up" in n or n.endswith("video_out.weight") or n.endswith("video_out.bias") \
                or n.endswith("audio_out.weight") or n.endswith("audio_out.bias"):
            if p.requires_grad:
                out.append((n, p))
    return out


def save_pdd(path: str, dit, config: dict, extra_meta: dict | None = None) -> str:
    sd = {n: p.detach().to("cpu").contiguous() for n, p in pdd_trainable_params(dit)}
    meta = {k: str(v) for k, v in config.items()}
    if extra_meta:
        meta.update({k: str(v) for k, v in extra_meta.items()})
    save_file(sd, path + ".part", metadata=meta)
    os.replace(path + ".part", path)
    json.dump(config, open(os.path.join(os.path.dirname(path), "pdd_config.json"), "w"), indent=1)
    return path


def load_pdd_config(path: str, defaults: dict | None = None) -> dict:
    cfg = dict(defaults or DEFAULT_CONFIG)
    j = os.path.join(os.path.dirname(path), "pdd_config.json")
    if os.path.isfile(j):
        cfg.update(json.load(open(j)))
    else:
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
        for k in cfg:
            if k in meta:
                v = meta[k]
                cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], str) else v
    return cfg


def load_pdd_weights(dit, path: str) -> int:
    sd = load_file(path)
    params = {}
    for n, p in dit.named_parameters():
        n2 = canonical(n)
        if ".lora_down" in n2 or ".lora_up" in n2 or "video_out." in n2 or "audio_out." in n2:
            params[n2] = p
    missing = [k for k in sd if k not in params]
    assert not missing, f"{len(missing)} saved tensors have no destination, e.g. {missing[:3]}"
    with torch.no_grad():
        for k, v in sd.items():
            params[k].copy_(v.to(params[k].device, params[k].dtype))
    return len(sd)


def merge_teacher_lora(dit, lora_path: str, alpha: float = 1.0):
    from diffsynth.utils.lora.minimax_h3 import MiniMaxH3LoRALoader
    loader = MiniMaxH3LoRALoader(device="cpu", torch_dtype=torch.float32)
    lora_sd = loader.convert_state_dict(load_file(lora_path))
    names = loader.get_name_dict(lora_sd)
    n = 0
    for name, module in dit.named_modules():
        if name in names:
            up = lora_sd[names[name][0]].float()
            down = lora_sd[names[name][1]].float()
            with torch.no_grad():
                module.weight.add_((alpha * (up @ down)).to(module.weight.dtype))
            n += 1
    assert n == len(names), f"fused {n} of {len(names)} LoRA targets"
    return n
