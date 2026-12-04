"""Run the Vesta Tier 1 evaluator for the H100-only LoopRes export."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from unittest.mock import patch

from train_g2_repro import ARM, E, LOCAL, OUT, PRECHECK, ROOT, RUN, T, Packs, read, write_json

import torch
from runs.qwen17b_loop_shrink_16k import checkpoints, prompt_manifest
from runs.qwen17b_loop_shrink_16k import eval as evaluation
from runs.qwen17b_loop_shrink_16k.main import evaluation_batches

PRIVATE = LOCAL / "evaluation"
PROFILE = RUN / "H100_INFERENCE_PROFILE.json"


@torch.inference_mode()
def profile(checkpoint):
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    limit = E["checkpoint_context_limit"]
    decode = 256
    data = Packs()
    stream = []
    for i in data.validation:
        left, right = data.offsets[i:i + 2]
        stream.extend(data.tokens[left:right].tolist())
        if len(stream) >= limit + 8:
            break
    engine = LLM(str(checkpoint), max_running_req=8, cuda_graph_bs=[1, 2, 4, 8])
    trials = []
    try:
        if engine.engine.max_seq_len != limit or engine.engine.kv_cache.num_layers != 56:
            raise ValueError("H100 native LoopRes cannot prefill with the frozen 32K budget")
        if set(engine.stop_ids) != set(E["eos_token_ids"]):
            raise ValueError("Runtime EOS mismatch")
        capacity = engine.cache_manager.num_pages * engine.cache_manager.page_size
        for size in (1, 4, 8):
            if size * (limit + 2) > capacity:
                continue
            prompts = [stream[i:i + limit - decode] for i in range(size)]
            params = [SamplingParams(temperature=E["temperature"], top_p=E["top_p"], top_k=E["top_k"],
                                     max_tokens=decode, ignore_eos=True, seed=i) for i in range(size)]
            prior = engine.preemptions
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            outputs = engine.generate(prompts, params)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            lengths = [len(row["token_ids"]) for row in outputs]
            if len(lengths) != size or any(n not in (decode - 1, decode) for n in lengths):
                raise ValueError(f"Incomplete 32K calibration for {size} slots")
            row = dict(slots=size, context=limit, preemptions=engine.preemptions - prior, decode_steps=decode,
                       generated_tokens_per_wall_second=sum(lengths) / elapsed, seconds=elapsed,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            trials.append(row)
            print(row, flush=True)
        eligible = [t for t in trials if not t["preemptions"]]
        if not eligible:
            raise ValueError("No successful 32K trial was measured on the H100")
        selected = max(eligible, key=lambda t: t["generated_tokens_per_wall_second"])
        write_json(PROFILE, dict(status="COMPLETE", source=str(checkpoint), gpu=torch.cuda.get_device_name(),
                                kv_slots=56, page_token_capacity=capacity, trials=trials,
                                selected_slots={str(limit): selected["slots"]}))
    finally:
        engine.shutdown()


def layout():
    for src, dst in ((RUN, PRIVATE / "runs" / ARM), (OUT / "eval" / ARM, PRIVATE / "eval" / ARM)):
        src.mkdir(parents=True, exist_ok=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.symlink_to(src, target_is_directory=True)
        except FileExistsError:
            if not dst.is_symlink():
                raise
        if dst.resolve() != src:
            raise ValueError("An evaluation link points outside the H100's G2_repro outputs")
    profile = read(PROFILE)
    if profile["status"] != "COMPLETE" or "H100" not in profile["gpu"]:
        raise ValueError("Missing H100 32K profile")
    write_json(PRIVATE / "calibration/PROFILE.json", {"inference": {ARM: profile}})
    return evaluation_batches(profile, E["checkpoint_context_limit"])


def generate(benchmark, step, slots):
    frozen = Path(PRECHECK)
    if read(frozen)["status"] != "COMPLETE":
        raise ValueError("The H100 preflight is incomplete")
    options = layout()
    batch = slots if slots is not None else max(options, key=lambda r: r["samples_per_second"])["batch_size"]
    dataset = math500_from_receipt() if benchmark == "math500" else nullcontext()
    with (patch.object(checkpoints, "ARMS", (*checkpoints.ARMS, ARM)),
          patch.object(prompt_manifest, "DIRECTORY", OUT / "prompt_manifest"),
          patch.object(evaluation, "OUT", PRIVATE), dataset):
        evaluation.generate(benchmark, arm=ARM, slots=batch, step=step)


def math500_from_receipt():
    import datasets

    source = OUT / "eval/G2_official/math500"
    receipt = read(source / "GENERATION_COMPLETE.json")
    if (receipt["status"], receipt["official_revision"]) != ("COMPLETE", E["upstream_revision"]):
        raise ValueError("Incomplete official MATH-500 benchmark receipt")
    with (source / "math500.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["filter"] == "none"]
    rows.sort(key=lambda r: r["doc_id"])
    if [r["doc_id"] for r in rows] != list(range(500)) or any(r["doc"].get("answer") is None for r in rows):
        raise ValueError("Official MATH-500 question order or targets are missing")
    test = datasets.Dataset.from_list([r["doc"] for r in rows])
    original = datasets.load_dataset

    def frozen(path, *args, **kwargs):
        if path != "HuggingFaceH4/MATH-500":
            return original(path, *args, **kwargs)
        if kwargs.get("split") not in (None, "test"):
            raise ValueError("The Vesta MATH-500 receipt covers only the full test split")
        return datasets.DatasetDict(test=test) if kwargs.get("split") is None else test

    return patch.object(datasets, "load_dataset", frozen)


def collect(step):
    import scripts

    scripts.__path__.append(str(ROOT / "scripts"))
    from runs.qwen17b_loop_shrink_16k import generation_quality, report, tiers

    layers = read(PRECHECK)["profiles"][0]["model"]["layer_calls"]
    with (patch.object(checkpoints, "ARMS", (*checkpoints.ARMS, ARM)),
          patch.dict(generation_quality.PROTOCOL["arms"], {ARM: {"layer_calls": layers}})):
        report.export_codes(ARM, step)
        generation_quality.report(ARM, step, checkpoints.TIER1)
        dest = OUT / checkpoints.eval_path(ARM, step)
        if (dest / "CODE_SCORES.json").is_file():
            write_json(dest / "TIER1.json", tiers.results(ARM, step, 1))
        else:
            print(f"Awaiting official isolated EvalPlus scoring of {dest / 'CODE_EXPORT.zip'}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    parser = cli.add_subparsers(dest="action", required=True)
    calibration = parser.add_parser("profile")
    calibration.add_argument("--checkpoint", type=Path, default=LOCAL / "smoke_checkpoint")
    gen = parser.add_parser("generate")
    gen.add_argument("--benchmark", choices=checkpoints.TIER1, required=True)
    gen.add_argument("--step", type=int, choices=T["full_checkpoints"], default=T["main_eval_step"])
    gen.add_argument("--slots", type=int)
    reporting = parser.add_parser("collect")
    reporting.add_argument("--step", type=int, choices=T["full_checkpoints"], default=T["main_eval_step"])
    args = cli.parse_args()
    if args.action == "profile":
        profile(args.checkpoint)
    elif args.action == "generate":
        generate(args.benchmark, args.step, args.slots)
    else:
        collect(args.step)
