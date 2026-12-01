"""Synchronous full-parameter SFT and disposable ten-step H200 calibration."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import torch
import torch.distributed as dist
from transformers import get_scheduler

from .models import load_self_trained_arm
from .smoke import OUT, P, ROOT, Packs, gpu_batch, validation, write_json


class FullSFT:
    """BF16 compute replica with FP32 master parameters, summed gradients and optimizer moments."""

    def __init__(self, arm, data, world, rank):
        self.data, self.world, self.rank = data, world, rank
        self.model = load_self_trained_arm(ROOT/"models/Qwen3-1.7B-Base", arm).cuda().train()
        self.model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.weights = list(self.model.parameters())
        self.master = [torch.nn.Parameter(w.detach().float()) for w in self.weights]
        t = P["training"]
        groups = [{"params":[p for p in self.master if p.ndim >= 2], "weight_decay":t["weight_decay"]["matrices"]},
                  {"params":[p for p in self.master if p.ndim < 2], "weight_decay":0.0}]
        self.opt = torch.optim.AdamW(groups, lr=t["lr"]["peak"], betas=tuple(t["betas"]), eps=t["eps"])
        self.sched = get_scheduler(t["lr"]["decay"], self.opt, num_warmup_steps=t["lr"]["warmup_steps"],
                                   num_training_steps=t["steps"], scheduler_specific_kwargs={
                                       "min_lr_rate":t["lr"]["min_lr_rate"]})

    def step(self, index, micro):
        t = P["training"]
        batch = t["global_sequences_per_step"]
        if batch % (micro*self.world):
            raise ValueError("Microbatch and world size must divide the frozen global batch")
        start = index*batch
        documents = self.data.pack_docs[self.data.pack_offsets[start]:self.data.pack_offsets[start+batch]]
        lengths = self.data.offsets[documents+1] - self.data.offsets[documents]
        labelled = int((lengths-self.data.prompt_lengths[documents]).sum())
        rank_packs = range(start+self.rank, start+batch, self.world)
        summed_loss = torch.zeros((), device="cuda", dtype=torch.float64)
        self.model.train()
        for offset in range(0, len(rank_packs), micro):
            packs = [self.data.pack(i) for i in rank_packs[offset:offset+micro]]
            inputs = gpu_batch(packs, t["sequence_length"])
            loss = self.model(**inputs, loss_reduction="sum").loss
            (loss/labelled).backward()
            summed_loss += loss.detach()
            # Accumulate and communicate in FP32, including between microbatches.
            for w, master in zip(self.weights, self.master):
                if w.grad is None:
                    raise RuntimeError("An expected self-trained parameter has no gradient")
                if master.grad is None:
                    master.grad = w.grad.float()
                else:
                    master.grad.add_(w.grad)
                w.grad = None
        if self.world > 1:
            dist.all_reduce(summed_loss)
            handles = [dist.all_reduce(p.grad, async_op=True) for p in self.master]
            for handle in handles:
                handle.wait()
        norm = torch.nn.utils.clip_grad_norm_(self.master,t["max_grad_norm"],error_if_nonfinite=True)
        lr = self.opt.param_groups[0]["lr"]
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_copy_(self.weights, self.master)
        return {"assistant_nll":summed_loss.item()/labelled, "gnorm":norm.item(), "lr":lr,
                "assistant_tokens":labelled, "nonpadding_tokens":int(lengths.sum())}

    def save(self, path, step):
        if self.rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".partial")
            torch.save(dict(step=step, arm=self.model.arm, master=[x.detach() for x in self.master],
                            names=[k for k,_ in self.model.named_parameters()],
                            optimizer=self.opt.state_dict(), scheduler=self.sched.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),temp)
            temp.replace(path)
        if self.world > 1:
            dist.barrier()

    def reload(self, path):
        state = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
        if state["arm"] != self.model.arm or len(state["master"]) != len(self.master):
            raise ValueError("Checkpoint architecture mismatch")
        with torch.no_grad():
            for dest, value in zip(self.master,state["master"],strict=True):
                dest.copy_(value)
            torch._foreach_copy_(self.weights,self.master)
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        return state["step"]

    @torch.no_grad()
    def bridge_metrics(self):
        metrics = {}
        for name, bridge in self.model.bridges.items():
            w = bridge.proj.weight.detach().float()
            sv = torch.linalg.svdvals(w)
            mass = sv.sum()
            positive = sv[sv>0]
            if positive.numel():
                probability = positive / mass
                rank = (-torch.sum(probability * probability.log())).exp().item()
            else:
                rank = 0.0
            row = dict(frobenius=w.norm().item(), sigma_max=sv[0].item(), effective_rank=rank,
                       rmsnorm_weight_rms=bridge.norm.weight.float().square().mean().sqrt().item())
            if bridge.concat:
                pre, loop = w.split(w.shape[0], dim=1)
                row.update(pre_diag_mean=pre.diagonal().mean().item(), pre_diag_std=pre.diagonal().std().item(),
                           loop_block_frobenius=loop.norm().item())
            metrics[name] = row
        return metrics


def run(args):
    cfg = P["training"]
    world, rank = int(os.environ.get("WORLD_SIZE",1)), int(os.environ.get("RANK",0))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        data = Packs()
        runner = FullSFT(args.arm,data,world,rank)
        calibration = args.action == "calibrate"
        base = (OUT/"calibration"/args.arm/f"mb{args.micro}" if calibration else OUT/"runs"/args.arm)
        base.mkdir(parents=True, exist_ok=True)
        steps = 10 if calibration else cfg["steps"]
        start = runner.reload(args.resume) if args.resume else 0
        if not calibration and not args.resume and (base/"metrics.jsonl").exists():
            raise FileExistsError("Existing training metrics require an explicit checkpoint resume")
        if rank == 0:
            print(args.arm, args.action, "world",world, "micro",args.micro, "steps",steps,flush=True)
        checkout = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip()
        if not calibration and rank==0 and runner.model.bridges and start==0:
            write_json(base/"bridge_0.json", runner.bridge_metrics())
        history = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(start,steps):
            torch.cuda.synchronize()
            begin = time.monotonic()
            row = runner.step(i,args.micro)
            torch.cuda.synchronize()
            row.update(step=i+1, seconds=time.monotonic()-begin)
            if not math.isfinite(row["assistant_nll"]):
                raise FloatingPointError("Non-finite supervised loss")
            if rank == 0:
                with (base/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row,allow_nan=False)+"\n")
                print(json.dumps(row),flush=True)
            history.append(row["seconds"])
            if not calibration and (i+1) % cfg["validation"]["every_steps"] == 0:
                if rank == 0:
                    write_json(base/f"val_{i+1}.json", validation(runner.model.eval(),data))
                if world > 1:
                    dist.barrier()
            if not calibration and i+1 in cfg["full_checkpoints"]:
                runner.save(base/f"step_{i+1}.pt",i+1)
                if rank==0 and runner.model.bridges:
                    write_json(base/f"bridge_{i+1}.json",runner.bridge_metrics())
        peak = torch.tensor(torch.cuda.max_memory_allocated()/2**20,device="cuda")
        if world > 1:
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if calibration:
            scratch = tempfile.TemporaryDirectory(dir=base) if rank==0 else None
            path = [str(Path(scratch.name)/"model.pt") if rank==0 else None]
            if world > 1:
                dist.broadcast_object_list(path,src=0)
            path = Path(path[0])
            model_input = torch.tensor([[1,2,3]],device="cuda")
            with torch.no_grad():
                gold = runner.model.eval()(model_input,logits_to_keep=1).logits.cpu()
            save_begin = time.monotonic()
            runner.save(path,steps)
            save_s = time.monotonic()-save_begin
            del runner
            gc.collect()
            torch.cuda.empty_cache()
            reload_begin = time.monotonic()
            fresh = FullSFT(args.arm,data,world,rank)
            if fresh.reload(path) != steps:
                raise ValueError("Wrong checkpoint step after reload")
            with torch.no_grad():
                recovered = fresh.model.eval()(model_input,logits_to_keep=1).logits.cpu()
            torch.testing.assert_close(recovered,gold,atol=0,rtol=0)
            if world>1:
                dist.barrier()
            if rank==0:
                scratch.cleanup()
                write_json(base/"TRAIN_PROFILE.json", dict(status="COMPLETE",arm=args.arm,
                           checkout=checkout,gpu=torch.cuda.get_device_name(),world=world,microbatch=args.micro,
                           grad_accum=cfg["global_sequences_per_step"]//(world*args.micro),steps=steps,
                           step_seconds=history,save_seconds=save_s,reload_seconds=time.monotonic()-reload_begin,
                           peak_training_allocated_mib=peak.item(),exact_reload_logits=True))
        elif rank==0:
            from safetensors.torch import save_file
            from .profile import serving_layout
            destination = base/f"serving_{steps}"
            if not (destination/"EXPORT.json").exists():
                with tempfile.TemporaryDirectory(dir=base) as temp:
                    stage = Path(temp)/"checkpoint"
                    stage.mkdir()
                    serving_layout(args.arm, stage, initial=False)
                    state = {name.removeprefix("backbone."):p.detach().cpu().contiguous()
                             for name,p in runner.model.named_parameters()}
                    save_file(state, stage/"model.safetensors")
                    write_json(stage/"EXPORT.json",dict(arm=args.arm,step=steps,checkout=checkout,
                               trainable_parameters=sum(p.numel() for p in runner.weights)))
                    stage.rename(destination)
            write_json(base/"TRAIN_COMPLETE.json",dict(status="COMPLETE",step=steps,arm=args.arm,
                       checkout=checkout,serving=destination.name))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["calibrate","train"])
    parser.add_argument("--arm",choices=["G0","G1","G3a","G3b"],required=True)
    parser.add_argument("--micro",type=int,choices=[1,2],required=True)
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    if args.action == "train":
        gate = OUT/"TRAINING_RELEASE.json"
        approval = json.loads(gate.read_text()) if gate.exists() else {}
        if approval.get("status") != "APPROVED":
            parser.error("Formal training requires recorded user authorization")
        from .main import training_dependencies
        try:
            training_dependencies(ROOT, approval, allow_queue=False)
        except ValueError as exc:
            parser.error(str(exc))
    run(args)
