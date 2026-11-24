import torch


def pdd_forward_rows(dit, inp, video_rows, audio_rows, t_video, t_audio,
                     use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
    packed, prompt_embeds = inp["packed"], inp["prompt_embeds"]
    dtype, device = prompt_embeds.dtype, prompt_embeds.device
    img_pos, audio_pos, text_pos = packed["img_pos"], packed["audio_pos"], packed["text_pos"]
    cu, seq_len, text_len = packed["cu_seqlens"], packed["seq_len"], text_pos.shape[0]

    cond_anchor = inp.get("ref_visual_anchor")
    if cond_anchor is None:
        cond_anchor = inp.get("keyframe_cond_anchor")
    cond_rows = 0 if cond_anchor is None else cond_anchor.shape[0]
    x = torch.zeros(1, seq_len, 96, dtype=dtype, device=device)
    x[0].index_copy_(0, img_pos[cond_rows:], video_rows.to(dtype))
    if cond_anchor is not None:
        x[0].index_copy_(0, img_pos[:cond_rows], cond_anchor.to(dtype))

    ref_audio_anchor = inp.get("ref_audio_anchor")
    ref_audio_rows = 0 if ref_audio_anchor is None else ref_audio_anchor.shape[0]
    audio_x = torch.zeros(1, seq_len, 32, dtype=dtype, device=device)
    audio_x[0].index_copy_(0, audio_pos[ref_audio_rows:], audio_rows.to(dtype))
    if ref_audio_anchor is not None:
        audio_x[0].index_copy_(0, audio_pos[:ref_audio_rows], ref_audio_anchor.to(dtype))

    timesteps = torch.full((seq_len,), float(t_video), dtype=torch.float32, device=device)
    timesteps[audio_pos] = float(t_audio)
    timesteps[img_pos[:cond_rows]] = max(float(t_video), float(inp.get("imgvid_cond_noise_aug", 0.999)))
    timesteps[audio_pos[:ref_audio_rows]] = max(float(t_audio), float(inp.get("audio_cond_noise_aug", 1.0)))
    unique_timesteps, inverse_indices = torch.unique(timesteps, sorted=True, return_inverse=True)

    refiner_cu = torch.tensor([0, text_len, text_len], dtype=torch.int32, device=device)
    v_video_rows, v_audio_rows = dit(
        x=x,
        audio_x=audio_x,
        img_position_ids=packed["img_position_ids"],
        unique_timesteps=unique_timesteps,
        inverse_indices=inverse_indices,
        token_tags=packed["token_tags"],
        prompt_embeds=prompt_embeds,
        img_pos_info={"position_ids": img_pos},
        audio_pos_info={"position_ids": audio_pos},
        text_pos_info={"position_ids": text_pos},
        img_pos_for_infer_output_info={"position_ids": img_pos},
        packed_seq_params={"cu_seqlens_q": cu, "max_seqlen_q": int(cu[1])},
        refiner_packed_seq_params={"cu_seqlens_q": refiner_cu, "max_seqlen_q": text_len},
        update_mask=None,
        skip_mask_out_condition=True,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    return v_video_rows[cond_rows:], v_audio_rows[ref_audio_rows:]


@torch.no_grad()
def teacher_mean_velocity(dit, inp, video_rows, audio_rows, k, grid_video, grid_audio, solver="midpoint"):
    tv, ta = float(grid_video[k]), float(grid_audio[k])
    v1, a1 = pdd_forward_rows(dit, inp, video_rows, audio_rows, tv, ta)
    v1, a1 = v1.float(), a1.float()
    if solver == "euler":
        return v1, a1
    assert solver == "midpoint", solver
    hv, ha = float(grid_video[k + 1] - grid_video[k]), float(grid_audio[k + 1] - grid_audio[k])
    v2, a2 = pdd_forward_rows(dit, inp, video_rows + 0.5 * hv * v1, audio_rows + 0.5 * ha * a1,
                              tv + 0.5 * hv, ta + 0.5 * ha)
    return v2.float(), a2.float()
