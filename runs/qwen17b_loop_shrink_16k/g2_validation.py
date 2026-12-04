
"""Measure the released LoopRes checkpoint on the frozen Vesta validation packs."""

import argparse
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .eval import MODEL, UP
from .smoke import OUT, P, ROOT, Packs, gpu_batch, validation_packs, write_json


DEST = OUT / "eval/G2_official"
DOMAINS = ("Math", "Code")
SELF_TRAINED = ("G0", "G1", "G3a", "G3b")


@contextmanager
def mask_api(loopres_model):
    """Keep the released mask call compatible with the installed HF keyword."""
    create_mask = loopres_model.create_causal_mask
    parameters = inspect.signature(create_mask).parameters
    if "input_embeds" in parameters:
        yield False
        return
    if "inputs_embeds" not in parameters:
        raise RuntimeError("Unsupported Transformers causal-mask interface")

    def create_compatible_mask(*args, input_embeds=None, **kwargs):
        if input_embeds is not None:
            kwargs["inputs_embeds"] = input_embeds
        return create_mask(*args, **kwargs)

    loopres_model.create_causal_mask = create_compatible_mask
    try:
        yield True
    finally:
        loopres_model.create_causal_mask = create_mask


def read(path):
    return json.loads(path.read_text())


def reference_counts():
    counts = {}
    for arm in SELF_TRAINED:
        val = read(OUT / "runs" / arm / "val_12000.json")
        arm_counts = {d: (val[d]["rows"], val[d]["assistant_tokens"]) for d in DOMAINS}
        if counts and arm_counts != counts:
            raise ValueError("Existing Val@12000 receipts disagree on validation coverage")
        counts = arm_counts
    if sum(rows for rows, _ in counts.values()) != P["data"]["validation"]["count"]:
        raise ValueError("Existing receipts do not report the frozen validation split")
    return counts


def frozen_packs(data):
    for domain, is_math in (("Math", True), ("Code", False)):
        indices = data.validation[data.math[data.validation] == is_math]
        for ids, length in validation_packs(data, indices, P["training"]["sequence_length"]):
            yield domain, ids, length


def hidden(model, batch, input_ids=None):
    if input_ids is None:
        input_ids = batch["input_ids"]
    return model.model(input_ids, position_ids=batch["position_ids"], use_cache=False).last_hidden_state


def score(model, batch):
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    y = labels[mask]
    states = hidden(model, batch)[:, :-1][mask]
    pieces = [F.cross_entropy(model.lm_head(h).float(), z, reduction="sum")
              for h, z in zip(states.split(512), y.split(512))]
    return torch.stack(pieces).sum().item(), y.numel()


def make_batch(data, ids, length):
    return gpu_batch([[data.document(i) for i in ids]], length)


def smoke(model, data, packs, adapted):
    _, ids, length = max(packs, key=lambda p: p[2])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    value, count = score(model, make_batch(data, ids, length))
    seconds = time.monotonic() - start
    if not (0 < value < float("inf") and count):
        raise ValueError("Invalid long-pack teacher-forced loss")

    _, ids, length = next(p for p in packs if len(p[1]) >= 2)
    batch = make_batch(data, ids, length)
    first, second = (int(x) for x in batch["cu_seq_lens_q"][1:3])
    original = batch["input_ids"]
    altered = original.clone()
    altered[0, first - 1] = (altered[0, first - 1] + 1) % model.config.vocab_size
    a = hidden(model, batch)
    b = hidden(model, batch, altered)
    error = (a[:, first:second] - b[:, first:second]).abs().max().item()
    if error != 0 or torch.equal(a[:, first - 1], b[:, first - 1]):
        raise ValueError(f"LoopRes packed attention leaked across documents: {error}")
    return dict(status="COMPLETE", attention=model.config._attn_implementation,
                api_keyword_adapted=adapted, max_isolated_hidden_error=error,
                longest_pack_tokens=max(p[2] for p in packs), assistant_tokens=count,
                longest_pack_seconds=seconds,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                packs=len(packs))


def score_all(model, data, packs, counts, rank, world, checkout, adapted):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    totals = {d: [0, 0, 0.0] for d in DOMAINS}
    assigned = packs[rank::world]
    for index, (domain, ids, length) in enumerate(assigned, 1):
        loss, tokens = score(model, make_batch(data, ids, length))
        totals[domain][0] += len(ids)
        totals[domain][1] += tokens
        totals[domain][2] += loss
        if index % 25 == 0 or index == len(assigned):
            print(f"rank {rank}: {index}/{len(assigned)} packs", flush=True)
    wall = time.monotonic() - start
    values = torch.tensor([totals[d] for d in DOMAINS], dtype=torch.float64, device="cuda")
    resources = torch.tensor([wall, torch.cuda.max_memory_allocated() / 2**20],
                             dtype=torch.float64, device="cuda")
    if world > 1:
        dist.all_reduce(values)
        dist.all_reduce(resources, op=dist.ReduceOp.MAX)
    if rank == 0:
        metrics = {}
        for d, (rows, tokens, loss) in zip(DOMAINS, values.tolist()):
            if (rows, tokens) != counts[d] or not 0 < loss < float("inf"):
                raise ValueError(f"Unexpected validation denominator or NLL in {d}: {rows}, {tokens}, {loss}")
            metrics[d] = dict(rows=int(rows), assistant_tokens=int(tokens), nll_sum=loss, nll=loss/tokens)
        all_metrics = {k: sum(m[k] for m in metrics.values())
                       for k in ("rows", "assistant_tokens", "nll_sum")}
        all_metrics["nll"] = all_metrics["nll_sum"] / all_metrics["assistant_tokens"]
        metrics["all"] = all_metrics
        results = dict(status="COMPLETE", arm="G2_official", revision=P["arms"]["G2_official"]["revision"],
                       checkout=checkout, alignment="assistant-only CE, original per-domain 16K packs",
                       attention=model.config._attn_implementation, api_keyword_adapted=adapted,
                       world_size=world, packs=len(packs), score_seconds=resources[0].item(),
                       peak_allocated_mib=resources[1].item(), metrics=metrics)
        write_json(DEST / "VAL_NLL.json", results)
        print(json.dumps(results, indent=2), flush=True)


@torch.no_grad()
def run(action):
    import loopres.model as official

    upstream = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    model_source = Path(inspect.getfile(official.LoopResModel)).resolve()
    if upstream != P["evaluation"]["upstream_revision"] or not model_source.is_relative_to(UP.resolve()):
        raise ValueError("Unexpected upstream LoopRes checkout")
    reconciliation = read(DEST / "G2_RECONCILIATION.json")
    if (reconciliation["status"], reconciliation["checkpoint"]) != ("COMPLETE", P["arms"]["G2_official"]["revision"]):
        raise ValueError("Published G2 checkpoint identity was not verified")
    if action == "measure" and read(DEST / "VAL_SMOKE.json").get("status") != "COMPLETE":
        raise ValueError("G2 validation requires a successful packed smoke test")

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                     attn_implementation="flash_attention_2").cuda().eval()
        if not isinstance(model, official.LoopResForCausalLM) or (
            model.config.steps, model.config.loop_layers, model.config.attn_res_blocks, model.config.previous_step
        ) != (3, [7, 21], 2, 1):
            raise ValueError("Unexpected released model architecture")
        if model.config._attn_implementation != "flash_attention_2":
            raise ValueError("Validation requires FlashAttention-2")
        checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        data = Packs()
        packs = list(frozen_packs(data))
        counts = reference_counts()
        with mask_api(official) as adapted:
            if action == "smoke":
                result = smoke(model, data, packs, adapted)
                result["checkout"] = checkout
                write_json(DEST / "VAL_SMOKE.json", result)
                print(json.dumps(result, indent=2), flush=True)
            else:
                score_all(model, data, packs, counts, rank, world, checkout, adapted)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "measure"))
    args = parser.parse_args()
    run(args.action)
