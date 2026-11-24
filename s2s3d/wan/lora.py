from torch import nn

DEFAULT_TARGETS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
                   "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
                   "ffn.net.0.proj", "ffn.net.2")
EXCLUDED = ("cond_embeddings", "add_k_proj", "add_v_proj", "norm_added_k")


class LoRAAdapter(nn.Module):
    def __init__(self, in_features, out_features, r, alpha, dtype, device):
        super().__init__()
        self.A = nn.Linear(in_features, r, bias=False, dtype=dtype, device=device)
        self.B = nn.Linear(r, out_features, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = float(alpha) / float(r)

    def forward(self, x):
        return self.B(self.A(x)) * self.scale


def add_lora(model, r=32, alpha=32, targets=DEFAULT_TARGETS):
    lora = nn.ModuleDict()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or any(x in name for x in EXCLUDED):
            continue
        if not any(name.endswith(t) for t in targets):
            continue
        adapter = LoRAAdapter(module.in_features, module.out_features, r, alpha, module.weight.dtype,
                              module.weight.device)
        lora[name.replace(".", "__")] = adapter
        module.register_forward_hook(lambda m, inp, out, _a=adapter: out + _a(inp[0]))
    if not len(lora):
        raise ValueError(f"no linear layer matches the LoRA targets {targets}")
    model.lora = lora
    return lora
