import argparse
import csv
import glob
import json
import os
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from diffsynth.models.minimax_h3_dit import MiniMaxH3DiTBlock, MiniMaxH3TokenRefinerBlock

from s2s3d.h3.training import ClipLatentDataset, H3TrainingModule


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/DL3DV-S2S3D")
    parser.add_argument("--h3_root", default="models/MiniMaxAI/MiniMax-H3")
    parser.add_argument("--output_path", default="output/h3_teacher")
    parser.add_argument("--num_frames", type=int, default=124)
    parser.add_argument("--max_anchors", type=int, default=9)
    parser.add_argument("--gs_depth_prob", type=float, default=0.5)
    parser.add_argument("--gt_head_p", type=float, default=0.5)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_target_modules", default="attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2")
    parser.add_argument("--lora_checkpoint", default=None)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--accumulate_grad_batches", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="")
    parser.add_argument("--wandb_entity", default="")
    parser.add_argument("--wandb_run_name", default="")
    parser.add_argument("--wandb_api_key_file", default="configs/wandb.txt")
    return parser.parse_args()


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
    weights = os.path.join(os.path.dirname(state), f"step-{step}.safetensors")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"{state} has no matching {weights}")
    return {"state": state, "weights": weights, "step": step}


def init_wandb(args, run_id):
    if not args.use_wandb:
        return None
    import wandb
    if os.path.isfile(args.wandb_api_key_file):
        os.environ.setdefault("WANDB_API_KEY", open(args.wandb_api_key_file).read().strip())
    return wandb.init(project=args.wandb_project or None, entity=args.wandb_entity or None,
                      name=args.wandb_run_name or None, dir=args.output_path, id=run_id, resume="allow",
                      config={k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))})


def main():
    args = parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    dist.init_process_group("nccl", device_id=device)
    is_main = rank == 0
    accum = args.accumulate_grad_batches
    checkpoints = os.path.join(args.output_path, "checkpoints")
    logs = os.path.join(args.output_path, "logs")
    if is_main:
        os.makedirs(checkpoints, exist_ok=True)
        os.makedirs(logs, exist_ok=True)

    def say(*message):
        if is_main:
            print(*message, flush=True)

    dataset = ClipLatentDataset(args.data_root, args.num_frames, args.limit)
    steps_per_epoch = len(dataset) // world // accum
    if steps_per_epoch < 1:
        raise ValueError(f"{len(dataset)} clips are fewer than one batch of {world * accum}")
    say(f"[train] {len(dataset)} clips, {world} GPUs x {accum} accumulated = batch {world * accum}, "
        f"{steps_per_epoch} steps per epoch")

    resume = find_resume(checkpoints, args.resume)
    lora_checkpoint = resume["weights"] if resume else args.lora_checkpoint

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    start = time.time()
    module = H3TrainingModule(
        h3_root=args.h3_root, lora_target_modules=args.lora_target_modules, lora_rank=args.lora_rank,
        lora_checkpoint=lora_checkpoint, use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload, max_anchors=args.max_anchors,
        gs_depth_prob=args.gs_depth_prob, gt_head_p=args.gt_head_p, device="cpu")
    dit = module.pipe.dit
    named = [(n, p) for n, p in dit.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    say(f"[train] model ready in {time.time() - start:.0f}s, {len(params)} trainable tensors, "
        f"{sum(p.numel() for p in params) / 1e6:.1f}M parameters")

    module.pipe.dit = FSDP(
        dit, auto_wrap_policy=ModuleWrapPolicy({MiniMaxH3DiTBlock, MiniMaxH3TokenRefinerBlock}), device_id=device,
        use_orig_params=True, ignored_states=params, sync_module_states=False, limit_all_gathers=True,
        forward_prefetch=True, sharding_strategy=ShardingStrategy.FULL_SHARD)
    for p in params:
        if p.device != device:
            p.data = p.data.to(device)
        dist.broadcast(p.data, src=0)
    module.pipe.device = device

    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                                              seed=args.seed, drop_last=True)
    step, first_epoch, skip, wandb_id, rng_state = 0, 0, 0, None, None
    if resume:
        state = torch.load(resume["state"], map_location="cpu", weights_only=False)
        if state["world"] != world or state["seed"] != args.seed or state["accumulate_grad_batches"] != accum:
            raise ValueError("resuming requires the same number of GPUs, seed and gradient accumulation")
        optimizer.load_state_dict(state["optimizer"])
        step, first_epoch, skip = state["step"], state["epoch"], state["step_in_epoch"]
        wandb_id, rng_state = state.get("wandb_run_id"), state["rng_states"][rank]
        say(f"[train] resumed from step {step}")

    stop_request = {"flag": False}

    def on_signal(signum, frame):
        stop_request["flag"] = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, on_signal)

    csv_path = os.path.join(logs, "loss.csv")
    if is_main and not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "loss", "seconds", "peak_memory_gib", "tokens", "anchors",
                                    "depth", "gt_head_tokens", "clip"])
    run = init_wandb(args, wandb_id) if is_main else None
    if run is not None:
        wandb_id = run.id
    last_saved = resume["step"] if resume else None

    def save(step, epoch, step_in_epoch):
        nonlocal last_saved
        rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state(device)}
        rng_states = [None] * world if is_main else None
        dist.gather_object(rng, rng_states, dst=0)
        last_saved = step
        if not is_main:
            return
        weights = os.path.join(checkpoints, f"step-{step}.safetensors")
        save_file({n: p.detach().to("cpu") for n, p in named}, weights + ".part")
        os.replace(weights + ".part", weights)
        target = os.path.join(checkpoints, f"train_state-{step}.pt")
        torch.save({"step": step, "epoch": epoch, "step_in_epoch": step_in_epoch, "optimizer": optimizer.state_dict(),
                    "seed": args.seed, "world": world, "accumulate_grad_batches": accum, "rng_states": rng_states,
                    "wandb_run_id": wandb_id}, target + ".part")
        os.replace(target + ".part", target)
        print(f"[train] saved {weights}", flush=True)

    if rng_state is not None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        torch.cuda.set_rng_state(rng_state["cuda"], device)
    else:
        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)

    stopped = False
    finished = step >= args.max_steps
    epoch, step_in_epoch = first_epoch, skip
    for epoch in range(first_epoch, args.max_epochs):
        if finished:
            break
        sampler.set_epoch(epoch)
        order = list(sampler)
        order = order[:len(order) // accum * accum]
        epoch_skip = skip if epoch == first_epoch else 0
        if epoch_skip >= len(order):
            continue
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, order[epoch_skip:]), batch_size=1, shuffle=False,
            collate_fn=lambda x: x[0], num_workers=args.dataloader_num_workers,
            generator=torch.Generator().manual_seed(args.seed + rank))
        step_in_epoch = epoch_skip
        micro = 0
        for data in loader:
            if micro == 0:
                torch.cuda.reset_peak_memory_stats()
                tick = time.time()
                loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            loss = module(data)
            (loss / accum).backward()
            loss_sum.add_(loss.detach().float())
            micro += 1
            step_in_epoch += 1
            if micro < accum:
                continue
            grads = [p.grad for p in params if p.grad is not None]
            if grads and world > 1:
                flat = torch._utils._flatten_dense_tensors(grads)
                dist.all_reduce(flat)
                flat.div_(world)
                for grad, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
                    grad.copy_(synced)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            micro = 0
            mean_loss = loss_sum / accum
            dist.all_reduce(mean_loss)
            mean_loss = float(mean_loss) / world
            peak = torch.tensor([torch.cuda.max_memory_allocated() / 2 ** 30], device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if is_main:
                picks = module.last_picks
                seconds = time.time() - tick
                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([step, epoch, f"{mean_loss:.6f}", f"{seconds:.1f}", f"{float(peak):.1f}",
                                            module.last_tokens, len(picks.get("anchors", [])), picks.get("depth", ""),
                                            picks.get("gt_head_tokens", 0), picks.get("clip", "")])
                if step % max(1, args.log_every) == 0 or step <= 5:
                    print(f"[train] step {step}/{args.max_steps} loss {mean_loss:.5f} {seconds:.1f}s "
                          f"peak {float(peak):.1f} GiB", flush=True)
                if run is not None:
                    run.log({"train/loss": mean_loss, "train/step_seconds": seconds}, step=step)
            if args.save_steps and step % args.save_steps == 0:
                save(step, epoch, step_in_epoch)
            if step >= args.max_steps:
                finished = True
                break
            flag = torch.tensor([int(stop_request["flag"] or (args.deadline and time.time() > args.deadline))],
                                device=device)
            dist.broadcast(flag, src=0)
            if int(flag):
                if last_saved != step:
                    save(step, epoch, step_in_epoch)
                stopped = True
                break
        if stopped or finished:
            break
    if not stopped:
        if last_saved != step:
            save(step, epoch, step_in_epoch)
        if is_main and finished:
            with open(os.path.join(args.output_path, "TRAINING_DONE.json"), "w") as f:
                json.dump({"step": step}, f)
    say(f"[train] {'stopped' if stopped else 'finished'} at step {step}")
    if run is not None:
        run.finish()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
