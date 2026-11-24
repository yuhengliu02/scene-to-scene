from s2s3d.pdd.core import (load_pdd_config, add_pdd_lora, attach_parallel_decoder, load_pdd_weights,
                            pdd_adapters, pdd_heads, pdd_time_grid, pdd_sampling_plan, set_parallel_plan)


def install_pdd(pipe, ckpt, nfe, device="cuda"):
    cfg = load_pdd_config(ckpt)
    N = int(cfg["pdd_num_steps"])
    assert N % int(nfe) == 0, f"NFE {nfe} does not divide N={N}"
    L = N // int(nfe)
    assert int(cfg["pdd_block_size"]) <= L <= int(cfg["pdd_max_block_size"]), \
        f"block {L} outside the trained range [{cfg['pdd_block_size']}, {cfg['pdd_max_block_size']}]"
    dit = pipe.dit
    inner = getattr(dit, "module", dit)
    n_ad = add_pdd_lora(inner, str(cfg["lora_targets"]).split(","), int(cfg["lora_rank"]), float(cfg["lora_alpha"]))
    attach_parallel_decoder(inner, N)
    for m in pdd_adapters(inner):
        m.lora_down.data = m.lora_down.data.to(device)
        m.lora_up.data = m.lora_up.data.to(device)
    for h in pdd_heads(inner):
        h.to(device)
        h.cast_output = True
    n = load_pdd_weights(inner, ckpt)
    for m in pdd_adapters(inner):
        m.lora_down.requires_grad_(False)
        m.lora_up.requires_grad_(False)
    for h in pdd_heads(inner):
        h.weight.requires_grad_(False)
        if h.bias is not None:
            h.bias.requires_grad_(False)

    gv = pdd_time_grid(float(cfg.get("video_shift", 12.0)), N)
    ga = pdd_time_grid(float(cfg.get("audio_shift", 3.0)), N)
    h_v, h_a = (gv[1:] - gv[:-1]).float(), (ga[1:] - ga[:-1]).float()
    state = {"i": 0, "nfe": int(nfe), "L": L, "N": N}

    def _arm(module, args, kwargs):
        i = state["i"] % state["nfe"]
        set_parallel_plan(inner, pdd_sampling_plan(h_v, i * L, L), pdd_sampling_plan(h_a, i * L, L))
        state["i"] += 1

    if not getattr(inner, "_pdd_hooked", False):
        inner.register_forward_pre_hook(_arm, with_kwargs=True)
        inner._pdd_hooked = True
    pipe._pdd = state
    return {"adapters": n_ad, "tensors": n, "N": N, "L": L, "nfe": int(nfe), "config": cfg,
            "grid_video": [round(float(t), 4) for t in gv[::L]], "grid_audio": [round(float(t), 4) for t in ga[::L]]}


def reset_pdd(pipe):
    st = getattr(pipe, "_pdd", None)
    if st is not None:
        st["i"] = 0
