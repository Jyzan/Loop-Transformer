
"""Audit saved stop behavior and contrast HF with cached miniSGL on the final exports."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .checkpoints import FINAL, TIER1
from .eval import E, MODEL, OUT, ROOT, UP, save
from .prompt_manifest import json_rows, load_benchmark

ARMS = ("G0", "G3a", "G3b")
OFFICIAL = "G2_official"
RUN = OUT / "decoder_audit"
STOP_TEXT = ("<|im_end|>", "<|endoftext|>")
STEPS = 256


def checkpoint(arm):
    return MODEL if arm == OFFICIAL else OUT / "runs" / arm / f"serving_{FINAL}"


def read(path):
    return json.loads(path.read_text())


def as_ids(values):
    if values is None:
        return set()
    return {values} if isinstance(values, int) else set(values)


def stop_config(arm):
    from transformers import AutoTokenizer
    from minisgl.scheduler.scheduler import STOP_TOKENS
    from minisgl.server.api_server import GenerateIdsRequest

    d = checkpoint(arm)
    model_cfg = read(d / "config.json")
    gen_cfg = read(d / "generation_config.json")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    vocabulary = tok.get_vocab()
    markers = {s: vocabulary[s] for s in STOP_TEXT}
    scheduler = {tok.eos_token_id} | {vocabulary[s] for s in STOP_TOKENS if s in vocabulary}
    request = GenerateIdsRequest(input_ids=[tok.eos_token_id], seed=E["seed"])
    return dict(model_eos=model_cfg.get("eos_token_id"), generation_eos=gen_cfg.get("eos_token_id"),
                tokenizer_eos=tok.eos_token_id, marker_ids=markers, runtime_stop_ids=sorted(scheduler),
                protocol_stop_ids=E["eos_token_ids"],
                request_keys=sorted(request.model_dump(exclude_none=True)),
                generation_matches=as_ids(gen_cfg.get("eos_token_id")) == scheduler,
                protocol_matches=set(E["eos_token_ids"]) == scheduler)


def scan_outputs(arm, bench, config):
    parent = OUT / "eval" / arm / bench
    completed = read(parent / "GENERATION_COMPLETE.json")
    if completed["status"] != "COMPLETE":
        raise ValueError(f"Generation is incomplete for {arm}/{bench}")
    lengths = {(r["prompt"], r["seed"]): r for r in json_rows(parent / "lengths.jsonl")}
    counts = Counter()
    classification = {}
    eos_ids = set(config["runtime_stop_ids"])
    markers = config["marker_ids"]
    for r in json_rows(parent / "replies.jsonl"):
        key = (r["prompt"], r["seed"])
        if key in classification or key not in lengths:
            raise ValueError(f"Duplicate or missing response metadata at {arm}/{bench}")
        row = lengths[key]
        classification[key] = "truncated" if row["truncated"] else "normal"
        counts["requests"] += 1
        if row["hit_eos"] == row["truncated"]:
            counts["conflicting_stop_flags"] += 1
        if len(r["tokens"]) != row["gen_tokens"] - int(row["hit_eos"]):
            counts["client_raw_length_mismatch"] += 1
        if not row["truncated"]:
            continue
        counts["truncated"] += 1
        counts["closed_thinking_without_eos"] += int(row["has_close_think"])
        counts["stop_id_in_saved_truncation"] += int(any(t in eos_ids for t in r["tokens"]))
        for s, token in markers.items():
            counts[f"{s}_id"] += int(token in r["tokens"])
            counts[f"{s}_literal"] += int(s in r["text"])
    if classification.keys() != lengths.keys():
        raise ValueError(f"Response metadata coverage differs for {arm}/{bench}")
    metrics = {k: counts[k] for k in (
        "requests", "truncated", "closed_thinking_without_eos", "stop_id_in_saved_truncation",
        "client_raw_length_mismatch", "conflicting_stop_flags",
        *(f"{s}_{kind}" for s in STOP_TEXT for kind in ("id", "literal")),
    )}
    return metrics, classification


def choose_prompts(classes):
    chosen = []
    seen = set()
    rows = [(bench, row) for bench in TIER1 for row in load_benchmark(bench)]
    for outcome in ("truncated", "normal"):
        for preferred in ("math500", "humaneval_plus"):
            candidates = sorted(rows, key=lambda pair: pair[0] != preferred)
            found = False
            for bench, row in candidates:
                digest = row["prompt_hash"]
                if digest in seen:
                    continue
                for seed in row["sample_seeds"]:
                    key = (digest, seed)
                    if all(classes[a, bench].get(key) == outcome for a in ARMS):
                        chosen.append(dict(benchmark=bench, problem_id=row["problem_id"], prompt_hash=digest,
                                           seed=seed, original_finish=outcome, ids=row["prompt_token_ids"]))
                        seen.add(digest)
                        found = True
                        break
                if found:
                    break
            if not found:
                raise ValueError(f"No shared {outcome} prompt remains")
    return chosen


def stops():
    sys.path.insert(0, str(UP))
    configs, results, classes = {}, {}, {}
    for a in (*ARMS, OFFICIAL):
        configs[a] = stop_config(a)
        results[a] = {}
        for b in TIER1:
            results[a][b], classes[a, b] = scan_outputs(a, b, configs[a])
    samples = choose_prompts(classes)
    save(RUN / "STOP_AUDIT.json", dict(status="COMPLETE", configs=configs, benchmarks=results, samples=samples))
    print(json.dumps({"stops": configs, "counts": results,
                      "samples": [{k:v for k,v in x.items() if k != "ids"} for x in samples]}), flush=True)


def load_reference(arm, path):
    import torch
    from safetensors import safe_open
    from .models import load_self_trained_arm

    model = load_self_trained_arm(ROOT / "models/Qwen3-1.7B-Base", arm).eval()
    params = {name.removeprefix("backbone."): p for name,p in model.named_parameters()}
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != set(params):
            raise ValueError(f"HF parameters do not match the serving export for {arm}")
        for name, parameter in params.items():
            source = tensors.get_tensor(name)
            if source.shape != parameter.shape or source.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected export tensor metadata for {name}")
            parameter.copy_(source)
    return model.cuda()


def trace_minisgl(engine, prompts, caps, forced=None, *, observe=None, capture_forced_logits=False):
    """Capture the sampled logits and deliveries from the real cached scheduler."""
    import torch
    from minisgl.core import SamplingParams
    from minisgl.scheduler.prefill import ChunkedReq

    batches = None
    rows = defaultdict(list)
    phases = defaultdict(list)
    emitted = defaultdict(list)
    finishes = defaultdict(list)
    original_forward = engine.engine.forward_batch
    original_sample = engine.engine.sampler.sample
    original_send = engine.send_result

    def forward(batch, args):
        nonlocal batches
        batches = batch
        if observe is None:
            return original_forward(batch, args)
        return observe(batch, lambda: original_forward(batch, args))

    def sample(logits, args):
        if forced is not None:
            logits = logits.clone()
        for i, req in enumerate(batches.reqs):
            if isinstance(req, ChunkedReq):
                continue
            step = len(rows[req.uid])
            if forced is None or capture_forced_logits:
                original = logits[i].detach().to(device="cpu", dtype=torch.float32, copy=True)
            else:
                original = None
            if forced is not None:
                if step < len(forced[req.uid]):
                    logits[i].fill_(torch.finfo(logits.dtype).min)
                    logits[i, forced[req.uid][step]] = 0
            rows[req.uid].append(original)
            phases[req.uid].append(batches.phase)
        return original_sample(logits, args)

    def send(messages):
        for msg in messages:
            emitted[msg.uid].append(msg.next_token)
            finishes[msg.uid].append(msg.finished)
        original_send(messages)

    previous_preemptions = engine.preemptions
    engine.engine.forward_batch = forward
    engine.engine.sampler.sample = sample
    engine.send_result = send
    try:
        engine.generate(prompts, [SamplingParams(max_tokens=n, temperature=0, top_k=1, top_p=1,
                                                  ignore_eos=False) for n in caps])
    finally:
        engine.engine.forward_batch = original_forward
        engine.engine.sampler.sample = original_sample
        engine.send_result = original_send
    if engine.preemptions != previous_preemptions:
        raise ValueError("The diagnostic run had a preemption")
    results = []
    for i in range(len(prompts)):
        ids = emitted[i]
        if not ids or len(rows[i]) < len(ids) or finishes[i] != [False]*(len(ids)-1)+[True]:
            raise ValueError("Raw miniSGL outputs did not have one terminal scheduler event")
        results.append(SimpleNamespace(tokens=ids, logits=rows[i][:len(ids)], phases=phases[i][:len(ids)]))
    return results


def hf_step(model, ids, cache=None, use_cache=True):
    import torch
    result = model(torch.tensor([ids], device="cuda"), use_cache=use_cache,
                   past_key_values=cache, logits_to_keep=1)
    return result.logits[0, -1].float().cpu(), result.past_key_values


def hf_generate(model, prompt, cap, eos, forced=None):
    import torch
    from transformers import EosTokenCriteria

    stop = EosTokenCriteria(sorted(eos))
    cache, feed, tokens = None, prompt, []
    for i in range(cap):
        logits, cache = hf_step(model, feed, cache)
        token = forced[i] if forced is not None and i < len(forced) else int(logits.argmax())
        tokens.append(token)
        if bool(stop(torch.tensor([tokens]), None).item()):
            break
        feed = [token]
    return tokens


def logit_error(ref, observed):
    diff = (ref - observed).abs()
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}


def first_difference(hf_ids, sgl_ids):
    for i, (left, right) in enumerate(zip(hf_ids, sgl_ids), 1):
        if left != right:
            return i
    return None if len(hf_ids) == len(sgl_ids) else min(len(hf_ids), len(sgl_ids)) + 1


def compare_prompt(model, engine, sample, observed, eos):
    prompt = sample["ids"]
    traces = []
    forced_hf = []
    cache, feed = None, prompt
    first = None
    for i, (token, actual, phase) in enumerate(zip(observed.tokens, observed.logits, observed.phases, strict=True), 1):
        ref, cache = hf_step(model, feed, cache)
        chosen = int(ref.argmax())
        if int(actual.argmax()) != token:
            raise ValueError(f"Greedy miniSGL logit and emitted token differ at step {i}")
        if phase != ("prefill" if i == 1 else "decode"):
            raise ValueError(f"Unexpected miniSGL phase at step {i}: {phase}")
        row = dict(step=i, phase=phase, hf_token=chosen, minisgl_token=token, **logit_error(ref, actual))
        if first is None and chosen != token:
            first = row | {
                "hf_margin_between_candidates": float(ref[chosen]-ref[token]),
                "minisgl_margin_between_candidates": float(actual[token]-actual[chosen]),
                "hf_values": [float(ref[chosen]), float(ref[token])],
                "minisgl_values": [float(actual[chosen]), float(actual[token])],
            }
        traces.append(row)
        forced_hf.append(chosen)
        feed = [token]
    short_without_eos = len(observed.tokens) < STEPS and observed.tokens[-1] not in eos
    hf_free = hf_generate(model, prompt, STEPS, eos) if first or short_without_eos else forced_hf
    prefix = first_difference(hf_free, observed.tokens)
    sites = sorted({i for i in (2, 128, len(traces), first["step"] if first else 1) if 1 < i <= len(traces)})
    controls = []
    local_prefixes = [prompt + observed.tokens[:i-1] for i in sites]
    fresh = trace_minisgl(engine, local_prefixes, [1]*len(sites)) if sites else []
    for i, ids, single in zip(sites, local_prefixes, fresh, strict=True):
        direct_hf, _ = hf_step(model, ids, use_cache=False)
        fresh_sgl = single.logits[0]
        controls.append(dict(step=i, hf_full_vs_minisgl_full=logit_error(direct_hf, fresh_sgl),
                             minisgl_cached_vs_own_prefill=logit_error(observed.logits[i-1], fresh_sgl),
                             hf_full_top1=int(direct_hf.argmax()), minisgl_full_top1=int(fresh_sgl.argmax()),
                             hf_cached_top1=traces[i-1]["hf_token"], minisgl_cached_top1=observed.tokens[i-1]))
    return dict(sample={k:v for k,v in sample.items() if k != "ids"}, input_tokens=len(prompt),
                prefill=traces[0], first_divergence=first, first_free_mismatch=prefix,
                same_prefix_matches=sum(r["hf_token"] == r["minisgl_token"] for r in traces),
                same_prefix_steps=len(traces), hf_generated=len(hf_free), minisgl_generated=len(observed.tokens),
                free_matches=sum(a == b for a,b in zip(hf_free, observed.tokens)),
                free_pairs=min(len(hf_free), len(observed.tokens)),
                mini_non_eos_cap_gap=STEPS-len(observed.tokens) if observed.tokens[-1] not in eos else None,
                hf_terminal_eos=hf_free[-1] if hf_free[-1] in eos else None,
                mini_terminal_eos=observed.tokens[-1] if observed.tokens[-1] in eos else None,
                fresh_prefix_controls=controls, steps=traces)


def compare(arm):
    import torch
    from . import serving  # Register the project's production architectures.
    from minisgl.llm import LLM
    from transformers import GenerationConfig

    upstream = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    if upstream != E["upstream_revision"]:
        raise ValueError("Unexpected miniSGL revision")
    path = checkpoint(arm)
    export = read(path / "EXPORT.json")
    if (export["arm"], export["step"]) != (arm, FINAL):
        raise ValueError("Wrong serving checkpoint")
    audit = read(RUN / "STOP_AUDIT.json")
    samples = audit["samples"]
    config = audit["configs"][arm]
    eos = as_ids(GenerationConfig.from_pretrained(path, local_files_only=True).eos_token_id)
    prompts = [s["ids"] for s in samples]
    if any(len(x) + STEPS > E["checkpoint_context_limit"] for x in prompts):
        raise ValueError("The prompts cannot fit the full decode check")
    with torch.inference_mode():
        max_pages = 4 * (max(map(len, prompts)) + STEPS)
        engine = LLM(str(path), max_running_req=4, cuda_graph_bs=[1,2,4],
                     max_seq_len_override=E["checkpoint_context_limit"], num_page_override=max_pages)
        try:
            model = load_reference(arm, path)
            if set(engine.stop_ids) != set(config["runtime_stop_ids"]):
                raise ValueError("Runtime miniSGL stop IDs drifted from the configuration audit")
            recorded = trace_minisgl(engine, prompts, [STEPS]*len(prompts))
            rows = []
            for s,r in zip(samples, recorded, strict=True):
                item = compare_prompt(model, engine, s, r, eos)
                rows.append(item)
                print(f"{arm} {s['benchmark']}/{s['problem_id']}: "
                      f"{item['same_prefix_matches']}/{item['same_prefix_steps']} shared-prefix tokens", flush=True)
            non_eos = next(i for i in engine.tokenizer.encode("hello", add_special_tokens=False)
                           if i not in set(engine.stop_ids) | eos)
            paths = [[non_eos, config["marker_ids"][s]] for s in STOP_TEXT]
            forced = trace_minisgl(engine, [prompts[0]]*len(paths), [4]*len(paths), paths)
            stops_report = [
                dict(marker=s, intended=ids,
                     hf=hf_generate(model, prompts[0], 4, eos, ids), minisgl=r.tokens)
                for s,ids,r in zip(STOP_TEXT,paths,forced,strict=True)
            ]
        finally:
            engine.shutdown()
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    result = dict(status="COMPLETE", arm=arm, checkpoint=FINAL, source_export=export, checkout=checkout,
                  logits_revision=upstream, max_generated_steps=STEPS, hf_eos=sorted(eos),
                  minisgl_eos=config["runtime_stop_ids"], stop_control=stops_report, samples=rows)
    save(RUN / f"{arm}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stops", *ARMS))
    action = parser.parse_args().action
    stops() if action == "stops" else compare(action)
