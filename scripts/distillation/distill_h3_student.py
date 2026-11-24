import argparse
import csv
import glob
import json
import os
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from diffsynth.models.minimax_h3_dit import MiniMaxH3DiTBlock, MiniMaxH3TokenRefinerBlock

from s2s3d.h3.training import ClipLatentDataset, H3TrainingModule
from s2s3d.pdd.core import (DEFAULT_CONFIG, add_pdd_lora, attach_parallel_decoder, load_pdd_weights,
                            merge_teacher_lora, pdd_heads, pdd_teacher_mode, pdd_time_grid, pdd_trainable_params,
                            pdd_training_plan, save_pdd, set_parallel_plan)
from s2s3d.pdd.forward import pdd_forward_rows, teacher_mean_velocity


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_lora", required=True)
    parser.add_argument("--data_root", default="data/DL3DV-S2S3D")
    parser.add_argument("--h3_root", default="models/MiniMaxAI/MiniMax-H3")
    parser.add_argument("--output_path", default="output/h3_student")
    parser.add_argument("--num_frames", type=int, default=124)
    parser.add_argument("--max_anchors", type=int, default=9)
    parser.add_argument("--gs_depth_prob", type=float, default=0.5)
    parser.add_argument("--gt_head_p", type=float, default=0.5)
    parser.add_argument("--pdd_num_steps", type=int, default=DEFAULT_CONFIG["pdd_num_steps"])
    parser.add_argument("--pdd_block_size", type=int, default=DEFAULT_CONFIG["pdd_block_size"])
    parser.add_argument("--pdd_max_block_size", type=int, default=DEFAULT_CONFIG["pdd_max_block_size"])
    parser.add_argument("--pdd_num_targets", type=int, default=DEFAULT_CONFIG["pdd_num_targets"])
    parser.add_argument("--pdd_solver", default=DEFAULT_CONFIG["pdd_solver"], choices=["euler", "midpoint"])
    parser.add_argument("--lora_rank", type=int, default=DEFAULT_CONFIG["lora_rank"])
    parser.add_argument("--lora_alpha", type=float, default=DEFAULT_CONFIG["lora_alpha"])
    parser.add_argument("--lora_target_modules", default=DEFAULT_CONFIG["lora_targets"])
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--head_learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_grad_norm", type=float, default=5.0)
    parser.add_argument("--grad_norm_decay_steps", type=int, default=1000)
    parser.add_argument("--video_loss_weight", type=float, default=0.5)
    parser.add_argument("--audio_loss_weight", type=float, default=0.5)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=25)
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.pdd_num_steps % args.pdd_block_size or args.pdd_num_steps % args.pdd_max_block_size:
        raise ValueError("pdd_num_steps must be divisible by both block sizes")
    return args


def state_step(path):
    return int(os.path.basename(path)[len("train_state-"):-3])


def find_resume(folder, resume):
    if not resume:
        return None
    if resume == "auto":
        states = glob.glob(os.path.join(folder, "train_state-*.pt"))
        if not states:
            return None
        state = max(states, key=state_step)
    else:
        state = resume
    step = state_step(state)
    weights = os.path.join(os.path.dirname(state), f"pdd-{step}.safetensors")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"{state} has no matching {weights}")
    return {"state": state, "weights": weights, "step": step}


class Trajectory:
    def __init__(self):
        self.index = None

    def reset(self, module, data, generator, device):
        inputs = module.run_units(data)
        shared = {**inputs[0], **inputs[1]}
        packed = shared["packed"]
        cond = shared.get("ref_visual_anchor")
        video_rows = int(packed["img_pos"].numel()) - (0 if cond is None else int(cond.shape[0]))
        ref_audio = shared.get("ref_audio_anchor")
        audio_rows = int(packed["audio_pos"].numel()) - (0 if ref_audio is None else int(ref_audio.shape[0]))
        self.video = torch.randn((video_rows, 96), generator=generator, device=device, dtype=torch.float32)
        self.audio = torch.randn((audio_rows, 32), generator=generator, device=device, dtype=torch.float32)
        keep = ("packed", "prompt_embeds", "ref_visual_anchor", "keyframe_cond_anchor", "ref_audio_anchor",
                "imgvid_cond_noise_aug", "audio_cond_noise_aug")
        self.inputs = {k: shared.get(k) for k in keep}
        self.index = 0
        self.picks = dict(module.last_picks)


def main():
    args = parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    dist.init_process_group("nccl", device_id=device)
    is_main = rank == 0
    checkpoints = os.path.join(args.output_path, "checkpoints")
    logs = os.path.join(args.output_path, "logs")
    if is_main:
        os.makedirs(checkpoints, exist_ok=True)
        os.makedirs(logs, exist_ok=True)

    def say(*message):
        if is_main:
            print(*message, flush=True)

    N, block, max_block = args.pdd_num_steps, args.pdd_block_size, args.pdd_max_block_size
    dataset = ClipLatentDataset(args.data_root, args.num_frames, args.limit)
    say(f"[distill] {len(dataset)} clips, {world} GPUs, N={N}, block {block} ({N // block} steps) "
        f"to {max_block} ({N // max_block} steps), solver {args.pdd_solver}")
    resume = find_resume(checkpoints, args.resume)

    module = H3TrainingModule(
        h3_root=args.h3_root, lora=False, use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload, max_anchors=args.max_anchors,
        gs_depth_prob=args.gs_depth_prob, gt_head_p=args.gt_head_p, device="cpu")
    dit = module.pipe.dit
    merged = merge_teacher_lora(dit, args.teacher_lora, alpha=1.0)
    for p in dit.parameters():
        p.requires_grad_(False)
    adapters = add_pdd_lora(dit, args.lora_target_modules.split(","), args.lora_rank, args.lora_alpha)
    attach_parallel_decoder(dit, N)
    for head in pdd_heads(dit):
        head.cast_output = False
    if resume:
        load_pdd_weights(dit, resume["weights"])
    named = pdd_trainable_params(dit)
    head_params = [p for n, p in named if ".lora_" not in n]
    lora_params = [p for n, p in named if ".lora_" in n]
    params = head_params + lora_params
    say(f"[distill] teacher LoRA merged into {merged} layers, student has {adapters} adapters and "
        f"{len(head_params)} head tensors")

    module.pipe.dit = FSDP(
        dit, auto_wrap_policy=ModuleWrapPolicy({MiniMaxH3DiTBlock, MiniMaxH3TokenRefinerBlock}), device_id=device,
        use_orig_params=True, ignored_states=params, sync_module_states=False, limit_all_gathers=True,
        forward_prefetch=True, sharding_strategy=ShardingStrategy.FULL_SHARD)
    for p in params:
        if p.device != device:
            p.data = p.data.to(device)
    module.pipe.device = device
    student = module.pipe.dit

    optimizer = torch.optim.AdamW([{"params": head_params, "lr": args.head_learning_rate},
                                   {"params": lora_params, "lr": args.learning_rate}], weight_decay=0.0)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                                              seed=args.seed, drop_last=True)
    step, epoch, consumed = 0, 0, 0
    if resume:
        state = torch.load(resume["state"], map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, consumed = state["step"], state["epoch"], state["consumed"]
        if state["world"] != world or state["seed"] != args.seed:
            consumed = 0
        say(f"[distill] resumed from step {step}")

    grid_video = pdd_time_grid(DEFAULT_CONFIG["video_shift"], N)
    grid_audio = pdd_time_grid(DEFAULT_CONFIG["audio_shift"], N)
    h_video = (grid_video[1:] - grid_video[:-1]).float()
    h_audio = (grid_audio[1:] - grid_audio[:-1]).float()
    target_rng = np.random.default_rng(args.seed * 1000 + rank + 17 * step)
    noise = torch.Generator(device=device)
    noise.manual_seed(args.seed * 100003 + rank * 7919 + step)

    stop_request = {"flag": False}

    def on_signal(signum, frame):
        stop_request["flag"] = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, on_signal)

    csv_path = os.path.join(logs, "loss.csv")
    if is_main and not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "start", "targets", "loss", "loss_video", "loss_audio", "seconds",
                                    "grad_norm", "peak_memory_gib", "anchors", "depth", "clip"])
    config = {"pdd_num_steps": N, "pdd_block_size": block, "pdd_max_block_size": max_block,
              "pdd_solver": args.pdd_solver, "pdd_num_targets": args.pdd_num_targets, "lora_rank": args.lora_rank,
              "lora_alpha": args.lora_alpha, "lora_targets": args.lora_target_modules,
              "video_shift": DEFAULT_CONFIG["video_shift"], "audio_shift": DEFAULT_CONFIG["audio_shift"],
              "teacher_lora": os.path.basename(args.teacher_lora)}

    def save(step, epoch, consumed):
        if not is_main:
            return
        weights = save_pdd(os.path.join(checkpoints, f"pdd-{step}.safetensors"), student, config, {"step": step})
        target = os.path.join(checkpoints, f"train_state-{step}.pt")
        torch.save({"step": step, "epoch": epoch, "consumed": consumed, "optimizer": optimizer.state_dict(),
                    "seed": args.seed, "world": world}, target + ".part")
        os.replace(target + ".part", target)
        print(f"[distill] saved {weights}", flush=True)

    def stream():
        nonlocal epoch, consumed
        while True:
            sampler.set_epoch(epoch)
            order = list(sampler)
            for i in order[consumed:]:
                consumed += 1
                yield dataset[i]
            epoch, consumed = epoch + 1, 0

    clips = stream()
    trajectory = Trajectory()
    stopped = False
    while step < args.max_steps:
        torch.cuda.reset_peak_memory_stats()
        tick = time.time()
        if trajectory.index is None or trajectory.index >= N:
            trajectory.reset(module, next(clips), noise, device)
        n = trajectory.index
        reach = min(n + max_block, N)
        targets = sorted(target_rng.choice(np.arange(n, reach), size=min(args.pdd_num_targets, reach - n),
                                           replace=False).tolist())
        set_parallel_plan(student, pdd_training_plan(h_video, n, targets, block),
                          pdd_training_plan(h_audio, n, targets, block))
        video_out, audio_out = pdd_forward_rows(
            student, trajectory.inputs, trajectory.video, trajectory.audio, float(grid_video[n]), float(grid_audio[n]),
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload)
        directions = 2 * len(targets) + 1
        video_out = video_out.unflatten(-1, (directions, 96))
        audio_out = audio_out.unflatten(-1, (directions, 32))

        loss_video = torch.zeros((), device=device)
        loss_audio = torch.zeros((), device=device)
        with pdd_teacher_mode(student):
            for i, k in enumerate(targets):
                video_state = trajectory.video + video_out[:, 2 * i].detach()
                audio_state = trajectory.audio + audio_out[:, 2 * i].detach()
                video_target, audio_target = teacher_mean_velocity(student, trajectory.inputs, video_state,
                                                                   audio_state, k, grid_video, grid_audio,
                                                                   args.pdd_solver)
                loss_video = loss_video + F.mse_loss(video_out[:, 2 * i + 1], video_target)
                loss_audio = loss_audio + F.mse_loss(audio_out[:, 2 * i + 1], audio_target)
        loss_video = loss_video / len(targets)
        loss_audio = loss_audio / len(targets)
        loss = args.video_loss_weight * loss_video + args.audio_loss_weight * loss_audio
        loss.backward()

        grads = [p.grad for p in params if p.grad is not None]
        if world > 1 and grads:
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            flat.div_(world)
            for grad, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                grad.copy_(synced)
        fraction = min(1.0, step / max(1, args.grad_norm_decay_steps))
        clip = args.warmup_grad_norm + (args.max_grad_norm - args.warmup_grad_norm) * fraction
        grad_norm = torch.nn.utils.clip_grad_norm_(params, clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            trajectory.video = trajectory.video + video_out[:, -1].detach()
            trajectory.audio = trajectory.audio + audio_out[:, -1].detach()
        trajectory.index = n + block
        del video_out, audio_out
        step += 1

        stats = torch.tensor([loss.item(), loss_video.item(), loss_audio.item()], device=device)
        dist.all_reduce(stats)
        stats = (stats / world).tolist()
        peak = torch.tensor([torch.cuda.max_memory_allocated() / 2 ** 30], device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if is_main:
            seconds = time.time() - tick
            picks = trajectory.picks
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([step, epoch, n, "+".join(map(str, targets)), f"{stats[0]:.6f}",
                                        f"{stats[1]:.6f}", f"{stats[2]:.6f}", f"{seconds:.1f}",
                                        f"{float(grad_norm):.4f}", f"{float(peak):.1f}",
                                        len(picks.get("anchors", [])), picks.get("depth", ""), picks.get("clip", "")])
            print(f"[distill] step {step}/{args.max_steps} start {n} targets {targets} loss {stats[0]:.5f} "
                  f"(video {stats[1]:.5f}, audio {stats[2]:.5f}) {seconds:.0f}s peak {float(peak):.1f} GiB", flush=True)
        if args.save_steps and step % args.save_steps == 0:
            save(step, epoch, consumed)
        flag = torch.tensor([int(stop_request["flag"] or (args.deadline and time.time() > args.deadline))],
                            device=device)
        dist.broadcast(flag, src=0)
        if int(flag):
            if not (args.save_steps and step % args.save_steps == 0):
                save(step, epoch, consumed)
            stopped = True
            break
    if not stopped:
        if not (args.save_steps and step % args.save_steps == 0):
            save(step, epoch, consumed)
        if is_main:
            with open(os.path.join(args.output_path, "TRAINING_DONE.json"), "w") as f:
                json.dump({"step": step}, f)
    say(f"[distill] {'stopped' if stopped else 'finished'} at step {step}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
