"""Isolated H100 full SFT of the upstream LoopRes architecture on Vesta's frozen packs."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(os.environ["LOOP_TRANSFORMER_ROOT"]).resolve()
OUT = ROOT / "artifacts/qwen17b_loop_shrink_16k"
RUN = OUT / "runs/G2_repro"
PRECHECK = OUT / "smoke/H100_G2_REPRO_SMOKE.json"
LOCAL = Path(os.environ["TMPDIR"])
BASE = ROOT / "models/Qwen3-1.7B-Base"
UP = ROOT / "tmp/loopres-tools/upstream"
RELEASE = RUN / "TRAINING_RELEASE.json"
CACHE_PATHS = {name: LOCAL / child for name, child in (
    ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("CUDA_CACHE_PATH", "nv"),
)}

sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(UP))

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

import loopres.model as official
from runs.qwen17b_loop_shrink_16k import train as vesta
from runs.qwen17b_loop_shrink_16k.g2_validation import frozen_packs, mask_api
from runs.qwen17b_loop_shrink_16k.smoke import P, Packs, gpu_batch, isolation, write_json

T = P["training"]
E = P["evaluation"]
TOKENIZER = ROOT / P["data"]["tokenizer"]
ARM = "G2_repro"
LOOP = dict(steps=3, loop_layers=[7, 21], attn_res_blocks=2, previous_step=1)
FA2_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def read(path):
    return json.loads(path.read_bytes())


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data_identity():
    pack = OUT / "data/packed"
    ref_dir = ROOT / "tmp/qwen17b_loop_shrink_16k"
    ref = read(ref_dir / "VESTA_G2_REPRO_DATA_REFERENCE.json")
    vesta_tokens = read(ref_dir / "VESTA_G2_REPRO_TOKEN_SHA256.json")
    if "error" in ref or "error" in vesta_tokens:
        raise ValueError("Vesta's read-only identity checks failed")
    mount = subprocess.check_output(["findmnt", "-T", str(pack), "-nr", "-o", "FSTYPE,SOURCE,TARGET"],
                                    text=True).strip()
    protocol_sha = sha(ROOT / "runs/qwen17b_loop_shrink_16k/protocol.json")
    if (mount, protocol_sha) != (ref["mount"], ref["protocol_sha256"]):
        raise ValueError("H100 and Vesta mount or protocol mismatch")
    files = {}
    for p in pack.iterdir():
        if not p.is_file():
            continue
        s = p.stat()
        entry = dict(inode=s.st_ino, size=s.st_size, mtime_ns=s.st_mtime_ns)
        baseline = ref["files"][p.name]
        if entry != {k: baseline[k] for k in entry}:
            raise ValueError(f"Shared pack file identity changed: {p.name}")
        entry["sha256"] = sha(p)
        expected = vesta_tokens["sha256"] if p.name == "tokens.i32" else baseline["sha256"]
        if entry["sha256"] != expected:
            raise ValueError(f"Packed file content differs from Vesta: {p.name}")
        files[p.name] = entry
    if files.keys() != ref["files"].keys():
        raise ValueError("Incomplete pack inventory")
    data = Packs()
    lengths = np.diff(data.offsets)
    eligible = np.load(pack / "train.npy", mmap_mode="r")
    used = np.unique(data.pack_docs)
    if np.intersect1d(used, data.validation).size or np.setdiff1d(used, eligible).size:
        raise ValueError("A packed document is outside the Vesta training split")
    visits = data.pack_docs
    budget = dict(packs=len(data.pack_offsets) - 1, unique_training_conversations=len(used),
                  eligible_training_conversations=len(eligible), allocated_positions=T["total_packed_positions"],
                  nonpadding_tokens=int(lengths[visits].sum()),
                  supervised_tokens=int((lengths[visits] - data.prompt_lengths[visits]).sum()))
    expected = dict(packs=192000, unique_training_conversations=454035,
                    eligible_training_conversations=570942, allocated_positions=3145728000)
    if any(budget[k] != ref["budget"][k] for k in budget) or any(budget[k] != v for k, v in expected.items()):
        raise ValueError(f"Frozen training budget differs: {budget}")
    val = {}
    for label, is_math in (("Math", True), ("Code", False)):
        rows = data.validation[data.math[data.validation] == is_math]
        val[label] = dict(rows=len(rows), assistant_tokens=int((lengths[rows] - data.prompt_lengths[rows]).sum()))
        if any(v != ref["validation"][label][k] for k, v in val[label].items()):
            raise ValueError(f"Frozen validation {label} differs")
    if (val["Math"]["rows"], val["Code"]["rows"], sum(d["assistant_tokens"] for d in val.values())) != (
        899, 601, 7760448
    ):
        raise ValueError(f"Unexpected validation denominators: {val}")
    write_json(LOCAL / "DATA_IDENTITY.json",
               dict(status="COMPLETE", files=files, mount=mount, protocol_sha256=protocol_sha,
                    budget=budget, validation=val, vesta_reference_utc=ref["date_utc"]))


class OfficialPacked(nn.Module):
    def __init__(self, source):
        super().__init__()
        cfg = official.LoopResConfig.from_pretrained(source, local_files_only=True, **LOOP)
        self.backbone, self.load_info = official.LoopResForCausalLM.from_pretrained(
            source, config=cfg, dtype=torch.bfloat16, attn_implementation="flash_attention_2",
            local_files_only=True, output_loading_info=True)
        self.arm = ARM
        self.attention_kwargs = {}
        self.attention_calls = 0
        for layer in self.backbone.model.layers:
            layer.self_attn.register_forward_pre_hook(self.add_varlen, with_kwargs=True)

    def add_varlen(self, module, args, kwargs):
        self.attention_calls += 1
        return args, kwargs | self.attention_kwargs

    def hidden(self, input_ids, *, position_ids, **varlen):
        self.attention_kwargs = {k: varlen[k] for k in FA2_KWARGS}
        # One stream with explicit boundaries keeps the upstream wrapper on the same
        # varlen kernel for either number of complete packs per microbatch.
        result = self.backbone.model(input_ids.reshape(1, -1), position_ids=position_ids.reshape(1, -1),
                                     use_cache=False)
        result.last_hidden_state = result.last_hidden_state.view(*input_ids.shape, -1)
        return result

    def forward(self, input_ids, *, labels, loss_reduction, **varlen):
        hidden = self.hidden(input_ids, **varlen).last_hidden_state
        targets = labels[:, 1:]
        keep = targets != -100
        states, targets = hidden[:, :-1][keep], targets[keep]

        def summed_ce(h, labels):
            return F.cross_entropy(self.backbone.lm_head(h).float(), labels, reduction="sum")

        def ce(parts):
            h, y = parts
            if not torch.is_grad_enabled():
                return summed_ce(h, y)
            return checkpoint(summed_ce, h, y, use_reentrant=False)

        if loss_reduction != "sum" or not targets.numel():
            raise ValueError("Expected assistant-token loss sum")
        return CausalLMOutputWithPast(loss=torch.stack(tuple(ce(p) for p in
                                     zip(states.split(512), targets.split(512), strict=True))).sum())


def trainer(data, world, rank):
    # Reuse Vesta's exact AdamW, FP32 master parameters, synchronized token reduction, and scheduler.
    before = vesta.load_self_trained_arm
    vesta.load_self_trained_arm = lambda path, arm: OfficialPacked(path)
    try:
        return vesta.FullSFT(ARM, data, world, rank)
    finally:
        vesta.load_self_trained_arm = before


def architecture(runner):
    model, cfg = runner.model.backbone, runner.model.backbone.config
    if {k: getattr(cfg, k) for k in LOOP} != LOOP or cfg.num_hidden_layers != 28 or cfg.hidden_size != 2048:
        raise ValueError("Unexpected LoopRes stack")
    if (cfg.rms_norm_eps, cfg.rope_parameters["rope_theta"], cfg._attn_implementation) != (
        1e-6, 1e6, "flash_attention_2"
    ) or not all(hasattr(layer.self_attn, "q_norm") and hasattr(layer.self_attn, "k_norm")
                 for layer in model.model.layers):
        raise ValueError("Qwen3 QK-Norm, RoPE, RMSNorm or FA2 mismatch")
    named = dict(model.named_parameters())
    q = {n: p for n, p in named.items() if "_loop_key" in n or "_content_key" in n}
    keys = {n: p for n, p in named.items() if n.endswith("prelude_key") or ".block_keys." in n or ".update_keys." in n}
    norms = {n: p for n, p in named.items() if "_content_norm." in n}
    new = q | keys | norms
    if len(q) != 170 or len(keys) != 13 or len(norms) != 29:
        raise ValueError("Wrong number of LoopRes queries, keys, or norms")
    if not all(p.ndim == 1 and p.requires_grad for p in new.values()):
        raise ValueError("Wrong dimensions or trainability for LoopRes additions")
    if any(torch.count_nonzero(p).item() for p in q.values()):
        raise ValueError("A LoopRes query was not zero initialized")
    if any(not torch.isfinite(p).all() or not 0.8 < p.float().std().item() < 1.2 for p in keys.values()):
        raise ValueError("A LoopRes static key does not have its upstream normal initialization")
    if any(not torch.all(p == 1) for p in norms.values()):
        raise ValueError("LoopRes content RMSNorm weights did not start at one")
    if len({p.data_ptr() for p in q.values()}) != len(q):
        raise ValueError("Distinct loop queries share storage")
    info = runner.model.load_info
    if (set(info["missing_keys"]) != set(new)
            or any(info.get(k) for k in ("unexpected_keys", "mismatched_keys", "error_msgs"))):
        raise ValueError(f"Unexpected base weight loading keys: {info}")
    groups = []
    for group in runner.opt.param_groups:
        group_params = group["params"]
        groups.append(dict(weight_decay=group["weight_decay"], tensors=len(group_params),
                           parameters=sum(p.numel() for p in group_params)))
        if any(p.dtype != torch.float32 or (p.ndim >= 2) != bool(group["weight_decay"]) for p in group_params):
            raise ValueError("Vesta optimizer parameter grouping did not match tensor rank")
    return dict(loop=LOOP, physical_layers=28, layer_calls=56, new_queries=len(q), static_keys=len(keys),
                content_norms=len(norms), all_parameters=sum(p.numel() for p in named.values()),
                trainable_parameters=sum(p.numel() for p in named.values() if p.requires_grad),
                parameter_groups=groups, qk_norm=True, rms_norm_eps=cfg.rms_norm_eps, rope_theta=1e6)


@torch.inference_mode()
def validate(model, data, rank, world):
    reference = read(LOCAL / "DATA_IDENTITY.json")["validation"]
    totals = defaultdict(lambda: [0, 0, 0.0])
    packs = list(frozen_packs(data))
    model.eval()
    start = time.monotonic()
    for ix, (domain, ids, length) in enumerate(packs[rank::world], 1):
        batch = gpu_batch([[data.document(i) for i in ids]], length)
        n = int((batch["labels"][:, 1:] != -100).sum())
        value = float(model(**batch, loss_reduction="sum").loss)
        if n <= 0 or not math.isfinite(value):
            raise ValueError("Invalid validation loss or denominator")
        totals[domain][0] += len(ids)
        totals[domain][1] += n
        totals[domain][2] += value
        if rank == 0 and ix % 16 == 0:
            print(f"Val progress: rank 0 {ix}/{len(packs[rank::world])} packs", flush=True)
    domains = ("Math", "Code")
    tensor = torch.tensor([totals[k] for k in domains], dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor)
    output = {}
    for k, (rows, tokens, value) in zip(domains, tensor.tolist(), strict=True):
        if (rows, tokens) != (reference[k]["rows"], reference[k]["assistant_tokens"]):
            raise ValueError(f"NLL denominator differs from Vesta for {k}")
        output[k] = dict(rows=int(rows), assistant_tokens=int(tokens), nll_sum=value, nll=value / tokens)
    total = {key: sum(r[key] for r in output.values()) for key in ("rows", "assistant_tokens", "nll_sum")}
    output["all"] = total | dict(nll=total["nll_sum"] / total["assistant_tokens"])
    output["seconds"] = time.monotonic() - start
    return output


def export(model, path, step):
    target = path.with_name(path.name + ".partial")
    target.mkdir(parents=True)
    model.backbone.config.max_position_embeddings = E["checkpoint_context_limit"]
    official_generation = read(TOKENIZER / "generation_config.json")
    for key in ("eos_token_id", "pad_token_id", "bos_token_id"):
        if key in official_generation:
            setattr(model.backbone.generation_config, key, official_generation[key])
    model.backbone.save_pretrained(target, safe_serialization=True)
    AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True).save_pretrained(target)
    cfg, ref = read(target / "config.json"), read(TOKENIZER / "config.json")
    keys = tuple(LOOP) + ("model_type", "architectures", "num_hidden_layers", "hidden_size", "num_attention_heads",
                           "num_key_value_heads", "rms_norm_eps", "max_position_embeddings")
    if any(cfg[k] != ref[k] for k in keys):
        raise ValueError("Exported LoopRes config does not match the released loader interface")
    write_json(target / "EXPORT.json", dict(status="COMPLETE", arm=ARM, step=step,
                                          source_upstream=git_head(UP), fields={k: cfg[k] for k in keys}))
    target.rename(path)


def distributed(action, micro):
    from flash_attn import flash_attn_varlen_func

    if git_head(UP) != E["upstream_revision"] or Path(official.__file__).resolve() != UP / "loopres/model.py":
        raise ValueError("Expected the frozen upstream LoopRes source")
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    if world != 8 or not dist.is_nccl_available():
        raise ValueError("Eight NCCL ranks are required")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    if "H100" not in gpu.name or not 78 <= gpu.total_memory / 2**30 <= 82:
        raise ValueError(f"Unexpected compute device: {gpu.name}, {gpu.total_memory}")
    for var, path in CACHE_PATHS.items():
        if Path(os.environ[var]).resolve() != path or not path.is_dir():
            raise ValueError(f"Wrong local cache path for {var}")
    if LOCAL.resolve() != Path("/tmp/h100_g2_repro"):
        raise ValueError("The H100 session requires its dedicated local scratch directory")
    smoke = action != "train"
    if not smoke:
        approved = read(RELEASE)
        receipt = read(PRECHECK)
        if (approved["status"], receipt["status"], receipt["selected_microbatch"]) != ("APPROVED", "COMPLETE", micro):
            raise ValueError("Training still requires explicit approval and the measured microbatch")
        if (RUN / "metrics.jsonl").exists():
            raise FileExistsError("Existing training progress requires an explicit resume flow")
    dist.init_process_group("nccl")
    try:
        check = torch.tensor(rank + 1, device="cuda")
        dist.all_reduce(check)
        if check.item() != 36:
            raise ValueError("NCCL smoke all-reduce failed")
        torch.manual_seed(T["seed"])
        torch.cuda.manual_seed_all(T["seed"])
        data = Packs()
        start = time.monotonic()
        with mask_api(official) as mask_adapted:
            r = trainer(data, world, rank)
            layout = architecture(r)
            model = r.model
            checks = None
            if rank == 0 and smoke:
                checks = isolation(model.eval(), data)
                print(f"FA2 isolation: {checks}", flush=True)
            initial = validate(model, data, rank, world) if micro == 1 or not smoke else None
            if rank == 0 and initial:
                write_json((LOCAL if smoke else RUN) / "val_0.json", initial)
                print(f"Val@0: {initial}", flush=True)

            rows = []
            torch.cuda.reset_peak_memory_stats()
            steps = 10 if smoke else T["steps"]
            for step in range(1, steps + 1):
                torch.cuda.synchronize()
                tick = time.monotonic()
                metrics = r.step(step - 1, micro)
                torch.cuda.synchronize()
                metrics.update(step=step, seconds=time.monotonic() - tick)
                if not all(math.isfinite(metrics[k]) for k in ("assistant_nll", "gnorm")):
                    raise ValueError("Nonfinite training loss or gradient norm")
                if rank == 0:
                    print(json.dumps(metrics, allow_nan=False), flush=True)
                    if smoke:
                        rows.append(metrics)
                    else:
                        with (RUN / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(metrics, allow_nan=False) + "\n")
                if not smoke and step % T["validation"]["every_steps"] == 0:
                    result = validate(model, data, rank, world)
                    if rank == 0:
                        write_json(RUN / f"val_{step}.json", result)
                if not smoke and step in T["full_checkpoints"]:
                    r.save(RUN / f"step_{step}.pt", step)
                    if rank == 0:
                        export(model, RUN / f"serving_{step}", step)
                    dist.barrier()
            peak = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                                device="cuda", dtype=torch.float64)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if smoke and rank == 0:
                if micro == 1:
                    export(model, LOCAL / "smoke_checkpoint", steps)
                avg = mean(x["seconds"] for x in rows[2:])
                write_json(LOCAL / f"TRAIN_MB{micro}.json", dict(status="COMPLETE", microbatch=micro,
                           accumulation=T["global_sequences_per_step"] // (world * micro), model=layout,
                           gpu=gpu.name, nccl=torch.cuda.nccl.version(), fa2=flash_attn_varlen_func.__module__,
                           isolated=checks, hf_mask_keyword_adapted=mask_adapted, step_metrics=rows,
                           peak_allocated_bytes=int(peak[0].item()), peak_reserved_bytes=int(peak[1].item()),
                           steady_seconds_per_step=avg, packed_positions_per_second=T["global_packed_positions_per_step"]/avg,
                           supervised_tokens_per_second=mean(x["assistant_tokens"] for x in rows[2:])/avg,
                           seconds=time.monotonic()-start))
            if not smoke and rank == 0:
                write_json(RUN / "TRAIN_COMPLETE.json", dict(status="COMPLETE", arm=ARM, step=steps))
    finally:
        dist.destroy_process_group()


def serving_smoke():
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    path = LOCAL / "smoke_checkpoint"
    if sorted(read(path / "generation_config.json")["eos_token_id"]) != sorted(E["eos_token_ids"]):
        raise ValueError("MiniSGL smoke export EOS differs from the frozen protocol")
    with torch.inference_mode():
        engine = LLM(str(path), max_running_req=2, cuda_graph_bs=[1, 2], num_page_override=8192)
        try:
            if engine.engine.kv_cache.num_layers != 56 or set(engine.stop_ids) != set(E["eos_token_ids"]):
                raise ValueError("miniSGL did not load native LoopRes with 56 independent KV slots")
            prompts = [[151644, 872, 198, 16, 10, 16, 30, 151645, 198, 151644, 77091, 198]]
            rows = engine.generate(prompts, SamplingParams(max_tokens=16, temperature=0, top_k=1))
            tokens = rows[0]["token_ids"]
            if len(tokens) < 2:
                raise ValueError("The exported MiniSGL checkpoint did not exercise cached decode")
            write_json(LOCAL / "SERVING.json", dict(status="COMPLETE", kv_slots=56,
                       context=engine.engine.max_seq_len, stop_ids=sorted(engine.stop_ids),
                       decoded_tokens=len(tokens), architecture=read(path / "config.json")["architectures"]))
        finally:
            engine.shutdown()


def final_receipt():
    a = read(LOCAL / "TRAIN_MB1.json")
    path = LOCAL / "TRAIN_MB2.json"
    candidates = [a, read(path)] if path.is_file() else [a]
    chosen = min(candidates, key=lambda r: r["steady_seconds_per_step"])
    val = read(LOCAL / "val_0.json")
    serve = read(LOCAL / "SERVING.json")
    if any(r["status"] != "COMPLETE" for r in [*candidates, serve]):
        raise ValueError("H100 preflight is incomplete")
    wall = chosen["steady_seconds_per_step"] * T["steps"] + 12 * val["seconds"]
    inference = RUN / "H100_INFERENCE_PROFILE.json"
    write_json(PRECHECK, dict(status="COMPLETE", arm=ARM, world_size=8, selected_microbatch=chosen["microbatch"],
        selected_grad_accum=chosen["accumulation"], val_0=val, data=read(LOCAL / "DATA_IDENTITY.json"),
        upstream=git_head(UP), common_checkout=git_head(ROOT), script_sha256=sha(Path(__file__)),
        local_caches={k: str(p) for k, p in CACHE_PATHS.items()}, profiles=candidates, serving=serve,
        inference_32k=read(inference) if inference.is_file() else None,
        training_elapsed_estimate_seconds=wall, estimate_excludes=["checkpoint writes", "Tier 1 evaluation", "queue"],
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("identity", "smoke", "train", "serving-smoke", "finalize"))
    parser.add_argument("--micro", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.action == "identity":
        data_identity()
    elif args.action == "serving-smoke":
        serving_smoke()
    elif args.action == "finalize":
        final_receipt()
    else:
        distributed(args.action, args.micro)
