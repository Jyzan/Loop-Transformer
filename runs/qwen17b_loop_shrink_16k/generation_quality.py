"""CPU postprocessing of completed minisgl requests and their measured length receipts."""

import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from scripts.common import read, write
from .checkpoints import ARMS, FINAL, PROTOCOL, TIER1, TIER2, check_benchmark, eval_path
from .prompt_manifest import PROBLEMS, json_rows, load_benchmark


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / Path(__file__).resolve().parent.name
DIGITS = str.maketrans("0123456789", "0000000000")
WINDOW = 512
GRAM = 16


def periodic_suffix(text):
    """Linear-time equivalent of the published minisgl ends_in_repeat on the full reply."""
    masked = text.translate(DIGITS)
    if len(masked) <= 3000 or masked.find(masked[-200:], 0, len(masked) - 1) < 0:
        return False
    reverse = masked[::-1]
    prefix = array("I", [0]) * len(reverse)
    matched = 0
    for i in range(1, len(reverse)):
        while matched and reverse[i] != reverse[matched]:
            matched = prefix[matched - 1]
        if reverse[i] == reverse[matched]:
            matched += 1
        prefix[i] = matched
        length = i + 1
        period = length - matched
        if length >= 4 * period and matched >= 3000:
            return True
    return False


def repeated_token_tail(ids):
    """The final two complete, end-aligned 512-token windows of the historical G2 audit."""
    n = len(ids)
    if n < 2 * WINDOW:
        return False
    data = array("I", ids)
    raw = data.tobytes()
    unit = data.itemsize
    size = GRAM * unit
    first = n - 2 * WINDOW
    seen = set()
    for i in range(max(0, first - GRAM)):
        offset = i * unit
        seen.add(raw[offset:offset + size])
    hits = [0, 0]
    for i in range(first, n - GRAM + 1):
        if i >= GRAM:
            previous = (i - GRAM) * unit
            seen.add(raw[previous:previous + size])
        window, j = divmod(i - first, WINDOW)
        if j <= WINDOW - GRAM:
            offset = i * unit
            hits[window] += raw[offset:offset + size] in seen
    return all(4 * count >= 3 * (WINDOW - GRAM + 1) for count in hits)


def legacy_repetitions(parent, bench):
    path = parent / "truncation_analysis"
    if not (path / "responses.jsonl").is_file():
        return None
    meta = read(path / "TRUNCATION.json")
    if (meta["status"], meta["checkpoint"], meta["window"], meta["gram"]) != (
            "COMPLETE", PROTOCOL["arms"]["G2_official"]["revision"], WINDOW, GRAM
    ) or 0.75 not in meta["thresholds"]:
        raise ValueError("Legacy repetition audit differs from the checkpoint or method")
    result = {}
    for row in json_rows(path / "responses.jsonl"):
        if row["bench"] != bench:
            continue
        key = (row["prompt"], row["seed"])
        if key in result:
            raise ValueError(f"Duplicate repetition record for {bench}: {key}")
        result[key] = row
    return result


def summarize(parent, arm, step, bench):
    folder = parent / bench
    stage = read(folder / "GENERATION_COMPLETE.json")
    sampling = PROTOCOL["evaluation"]
    recorded_arm = stage.get("arm")
    if recorded_arm is None and arm == "G2_official":
        archive = read(parent / "G2_RECONCILIATION.json")
        if (archive["status"], archive["arm"], archive["checkpoint"], archive["scorer_revision"]) != (
                "COMPLETE", arm, PROTOCOL["arms"][arm]["revision"], sampling["upstream_revision"]):
            raise ValueError("Legacy generation receipt lacks the matching official checkpoint reconciliation")
        recorded_arm = arm
    if (stage["status"], recorded_arm, stage.get("step"), stage["benchmark"], stage["official_revision"]) != (
            "COMPLETE", arm, step, bench, sampling["upstream_revision"]):
        raise ValueError(f"Generation receipt mismatch in {folder}")
    problems = PROBLEMS[bench]
    if stage.get("problems", stage.get("scores", {}).get("documents")) != problems:
        raise ValueError(f"Wrong problem count in {folder}")
    expected = problems * sampling["samples"][bench]
    lengths = {}
    for row in json_rows(folder / "lengths.jsonl"):
        key = (row["prompt"], row["seed"])
        if key in lengths and row != lengths[key]:
            raise ValueError(f"Conflicting metadata for {bench}: {key}")
        lengths[key] = row
    if len(lengths) != expected:
        raise ValueError(f"Expected {expected} unique length records for {bench}, found {len(lengths)}")
    manifest = {(r["prompt_hash"], seed):r for r in load_benchmark(bench) for seed in r["sample_seeds"]}
    if lengths.keys() != manifest.keys():
        raise ValueError(f"Generation request keys differ from the prompt manifest for {bench}")

    metrics = Counter()
    legacy = legacy_repetitions(parent, bench) if arm == "G2_official" else None
    if legacy is not None and legacy.keys() != lengths.keys():
        raise ValueError(f"Repetition audit and length records differ for {bench}")
    # The completed G2 audit already joined each full reply to the matching length record.
    source = legacy.values() if legacy is not None else json_rows(folder / "replies.jsonl")
    seen = set()
    for result in source:
        key = (result["prompt"], result["seed"])
        if key in seen or key not in lengths:
            raise ValueError(f"Unknown or repeated response for {bench}: {key}")
        seen.add(key)
        row = lengths[key]
        n = row["gen_tokens"]
        eos = row["hit_eos"]
        closed = row["has_close_think"]
        cap = row["effective_max_new_tokens"]
        if (row["prompt_tokens"] != manifest[key]["prompt_length"] or
                row["requested_max_new_tokens"] != manifest[key]["requested_max_new_tokens"] or
                cap != manifest[key]["effective_max_new_tokens"] or
                not 0 < n <= cap or row["truncated"] == eos):
            raise ValueError(f"Inconsistent completion budget for {bench}: {key}")
        if legacy is not None:
            if (result["n"] + int(eos), result["closed"], result["trunc"]) != (n, closed, row["truncated"]):
                raise ValueError(f"Historical reply metadata mismatch for {bench}: {key}")
            periodic = result["official_onset"] is not None
            windows = result["onset75"] is not None
        else:
            ids = result["tokens"]
            if len(ids) + int(eos) != n or (151668 in ids) != closed:
                raise ValueError(f"Raw reply and metadata disagree for {bench}: {key}")
            periodic = periodic_suffix(result["text"])
            windows = repeated_token_tail(ids)
        repeated = periodic or windows
        metrics.update(dict(eos=int(eos), truncated=int(row["truncated"]), closed_thinking=int(closed),
                            periodic_suffix=int(periodic), repeated_token_tail=int(windows),
                            sustained_repetition=int(repeated), eos_and_closed=int(eos and closed),
                            eos_closed_no_sustained_repetition=int(eos and closed and not repeated)))
    if seen != lengths.keys():
        raise ValueError(f"Missing replies for {bench}")
    prompts = [r["prompt_tokens"] for r in lengths.values()]
    caps = [r["effective_max_new_tokens"] for r in lengths.values()]
    tokens = sum(r["gen_tokens"] for r in lengths.values())
    calls = PROTOCOL["arms"][arm]["layer_calls"]
    # Prefill provides the first sampled token for each request.
    prefill, decode = calls * sum(prompts), calls * (tokens - expected)
    return dict(benchmark=bench, problems=problems, samples=sampling["samples"][bench], requests=expected,
                counts=dict(metrics), rates={k:v/expected for k,v in metrics.items()},
                prompt_tokens=sum(prompts), output_tokens=tokens, average_output_tokens=tokens/expected,
                requested_max_new_tokens=sampling["requested_max_new_tokens"],
                context_limit=sampling["checkpoint_context_limit"],
                effective_new_token_range=[min(caps), max(caps)], prompt_token_range=[min(prompts), max(prompts)],
                layer_calls_per_model_token=calls, estimated_prefill_layer_token_visits=prefill,
                estimated_decode_layer_token_visits=decode, estimated_total_layer_token_visits=prefill + decode,
                measured_generation_stage_seconds=stage["seconds"], generation_checkout=stage["checkout"],
                repetition_source="audited_G2_replies" if legacy is not None else "full_replies")


def report(arm, step, benchmarks):
    """Write independent generation-quality receipts for the selected completed benchmarks."""
    names = tuple(benchmarks)
    if not names or len(set(names)) != len(names) or not set(names) <= PROBLEMS.keys():
        raise ValueError("Expected a nonempty set of distinct Table 8 benchmarks")
    if arm != "G2_official" and step is None:
        step = FINAL
    for bench in names:
        check_benchmark(arm, step, bench)
    parent = OUT / ("eval/G2_official" if arm == "G2_official" else eval_path(arm,step))
    rows = {}
    for bench in names:
        row = summarize(parent, arm, step, bench)
        rows[bench] = row
        write(parent / bench / "GENERATION_QUALITY.json",
              dict(status="COMPLETE", arm=arm, step=step, **row))
    total = sum(r["requests"] for r in rows.values())
    macro = {k:mean(r["rates"][k] for r in rows.values()) for k in next(iter(rows.values()))["rates"]}
    pooled = {k:sum(r["counts"][k] for r in rows.values())/total for k in macro}
    summary = dict(status="COMPLETE", arm=arm, step=step, benchmarks=rows, requests=total,
                   request_weighted_rates=pooled, equal_benchmark_macro_rates=macro,
                   average_output_tokens=sum(r["output_tokens"] for r in rows.values())/total,
                   estimated_total_layer_token_visits=sum(r["estimated_total_layer_token_visits"] for r in rows.values()),
                   sustained_repetition="Full digit-masked minisgl periodic suffix OR two end-aligned 512-token "
                                        "windows each with >=75% previously seen, non-overlapping 16-grams.",
                   compute_method="Logical layer-token visits = configured layers per token times "
                                  "(prompt tokens + returned tokens - 1) per request. Excludes KV reuse, "
                                  "retry/preemption, pipelining, attention lengths and bridge overhead. "
                                  "Generation-stage elapsed time is observed separately.")
    label = "SEVEN" if set(names) == PROBLEMS.keys() else "TIER1" if set(names) == set(TIER1) else None
    if label:
        heading = f"# {arm} · {'official' if step is None else 'step '+str(step)} · generation quality\n\n"
        lines = ["| 基准 | 请求 | EOS % | 长度终止 % | 思考闭合 % | 持续复读 % | EOS 且闭合 % | EOS 且闭合并无持续复读 % | 平均输出 token | 估算层×token | 阶段实测秒 |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        order = ("eos", "truncated", "closed_thinking", "sustained_repetition", "eos_and_closed",
                 "eos_closed_no_sustained_repetition")
        for name, row in rows.items():
            rates = [f"{100*row['rates'][k]:.2f}" for k in order]
            lines.append("| " + " | ".join([name, str(row["requests"]), *rates,
                         f"{row['average_output_tokens']:.1f}", str(row["estimated_total_layer_token_visits"]),
                         f"{row['measured_generation_stage_seconds']:.1f}"]) + " |")
        for name, rates in (("请求加权",pooled), ("基准等权",macro)):
            lines.append("| " + " | ".join([name, str(total), *(f"{100*rates[k]:.2f}" for k in order),
                                             "—", "—", "—"]) + " |")
        content = heading + "\n".join(lines) + "\n\n阶段实测秒采用对应生成任务的完成回执。估算层×token 按每题的输入与返回 token 计算。\n"
        with NamedTemporaryFile("w", encoding="utf8", dir=parent, delete=False) as output:
            output.write(content)
        Path(output.name).replace(parent / f"QUALITY_{label}.md")
        write(parent / f"QUALITY_{label}.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=(*ARMS,"G2_official"), required=True)
    cli.add_argument("--step", type=int)
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument("--benchmark", choices=PROBLEMS)
    select.add_argument("--tier", choices=("tier1","seven"))
    args = cli.parse_args()
    names = [args.benchmark] if args.benchmark else TIER1 if args.tier == "tier1" else TIER1 + TIER2
    completed = report(args.arm, args.step, names)
    print(json.dumps({k:completed[k] for k in ("status","arm","step","requests","request_weighted_rates")}))

