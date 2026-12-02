"""Freeze the actual requests made by the pinned LoopRes evaluation client."""

import argparse
from collections import Counter, defaultdict
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from .eval import E, MODEL, OUT, P, ROOT, UP


DIRECTORY = OUT / "prompt_manifest"
PROBLEMS = dict(aime25=30, aime26=30, amc23=40, olympiadbench=675, math500=500,
                humaneval_plus=164, mbpp_plus=378)


def prompt_hash(token_ids):
    return hashlib.sha1(json.dumps(token_ids).encode()).hexdigest()


def request_seed(digest, repeat_index, seed=0):
    raw = hashlib.sha1(f"{seed}:{digest}:{repeat_index}".encode()).digest()
    return int.from_bytes(raw[:8], "big") >> 1


def json_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def write_json(path, obj):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


class RequestsCaptured(Exception):
    """Return after the official tokenizer has produced the generation batch."""


class ComparedTokenizer:
    def __init__(self, canonical, base):
        self.canonical = canonical
        self.base = base
        self.name_or_path = canonical.name_or_path
        self.base_texts = {}
        self.last_texts = None

    def apply_chat_template(self, messages, **kwargs):
        if (kwargs.get("enable_thinking"), kwargs.get("add_generation_prompt"), kwargs.get("tokenize")) != (True, True, False):
            raise ValueError(f"Unexpected template flags: {kwargs}")
        text = self.canonical.apply_chat_template(messages, **kwargs)
        other = self.base.apply_chat_template(messages, **kwargs)
        if self.base_texts.setdefault(text, other) != other:
            raise ValueError("Ambiguous Base prompt for a canonical text")
        return text

    def __call__(self, texts, **kwargs):
        if kwargs.get("add_special_tokens") is not False or not isinstance(texts, list):
            raise ValueError("Unexpected official tokenizer arguments")
        self.last_texts = texts
        return self.canonical(texts, **kwargs)


def capture_benchmark(official, config, name, canonical, base):
    """Run the official request stage only, retaining the harness document IDs."""
    entry = config["benchmarks"][name]
    tokenizer = ComparedTokenizer(canonical, base)
    problem_ids = []
    rows = {}
    occurrences = Counter()

    def capture(prompts):
        texts = tokenizer.last_texts
        if not texts or not problem_ids or len(texts) != len(prompts) or len(prompts) != len(problem_ids):
            raise ValueError(f"Missing request identities for {name}")
        for problem_id, text, ids in zip(problem_ids, texts, prompts, strict=True):
            row = rows.get(problem_id)
            if row is None:
                other = tokenizer.base_texts[text]
                other_ids = base(other, add_special_tokens=False).input_ids
                width = len(ids)
                cap = min(E["requested_max_new_tokens"], E["checkpoint_context_limit"] - width)
                row = dict(benchmark=name, problem_id=problem_id, prompt_text=text, prompt_token_ids=ids,
                           prompt_length=width, prompt_hash=prompt_hash(ids), sample_seeds=[],
                           requested_max_new_tokens=E["requested_max_new_tokens"], effective_max_new_tokens=cap,
                           base_prompt_text_equal=other == text, base_prompt_token_ids_equal=other_ids == ids)
                rows[problem_id] = row
            elif row["prompt_text"] != text or row["prompt_token_ids"] != ids:
                raise ValueError(f"Prompt changed across repeats of {name}/{problem_id}")
            digest = row["prompt_hash"]
            row["sample_seeds"].append(request_seed(digest, occurrences[digest], E["seed"]))
            occurrences[digest] += 1
        raise RequestsCaptured

    if "task" in entry:
        from types import SimpleNamespace
        factory = official.harness_lm

        def tagged_harness(servers, requesting=False):
            lm = factory(servers, requesting)
            original = lm.generate_until

            def generate_until(requests, **kwargs):
                problem_ids.extend(int(request.doc_id) for request in requests)
                return original(requests, **kwargs)

            lm.generate_until = generate_until
            return lm

        servers = SimpleNamespace(tokenizer=tokenizer, generate=capture)
        with tempfile.TemporaryDirectory() as scratch, patch.object(official, "harness_lm", tagged_harness):
            try:
                official.run(servers, config, [name], Path(scratch), E["seed"])
            except RequestsCaptured:
                pass
    else:
        problems = list(json_rows(Path(entry["problems"])))
        selected = official.spaced(len(problems), entry.get("limit"))
        repeated = [problems[i] for i in selected for _ in range(entry["samples"])]
        problem_ids.extend(p["task_id"] for p in repeated)
        try:
            official.evalplus_replies(capture, tokenizer, entry["evalplus"], repeated)
        except RequestsCaptured:
            pass

    result = list(rows.values())
    validate_rows(name, result)
    return result


def validate_rows(name, rows):
    if len(rows) != PROBLEMS[name] or len({r["problem_id"] for r in rows}) != len(rows):
        raise ValueError(f"Incorrect number of unique {name} problems: {len(rows)}")
    seen = defaultdict(set)
    for row in rows:
        ids = row["prompt_token_ids"]
        digest = row["prompt_hash"]
        seeds = row["sample_seeds"]
        cap = min(E["requested_max_new_tokens"], E["checkpoint_context_limit"] - len(ids))
        if (row["benchmark"] != name or not row["prompt_text"] or not ids or row["prompt_length"] != len(ids)
                or digest != prompt_hash(ids) or len(seeds) != E["samples"][name]
                or row["requested_max_new_tokens"] != E["requested_max_new_tokens"]
                or cap <= 0 or row["effective_max_new_tokens"] != cap):
            raise ValueError(f"Invalid manifest row for {name}/{row['problem_id']}")
        if len(set(seeds)) != len(seeds) or seen[digest].intersection(seeds):
            raise ValueError(f"Duplicate request key for {name}/{row['problem_id']}")
        seen[digest].update(seeds)
    for digest, seeds in seen.items():
        if seeds != {request_seed(digest, i, E["seed"]) for i in range(len(seeds))}:
            raise ValueError(f"Unexpected official seed for {name}/{digest}")


def load_benchmark(benchmark):
    receipt = json.loads((DIRECTORY / "COMPLETE.json").read_text(encoding="utf-8"))
    if (receipt["status"] != "COMPLETE" or receipt["upstream_revision"] != E["upstream_revision"]
            or receipt["tokenizer_revision"] != P["data"]["tokenizer_revision"]):
        raise ValueError("Prompt manifest provenance differs from the frozen protocol")
    rows = [r for r in json_rows(DIRECTORY / "manifest.jsonl") if r["benchmark"] == benchmark]
    validate_rows(benchmark, rows)
    return rows


def has_prompt(arguments, text):
    if isinstance(arguments, str):
        return arguments == text
    if isinstance(arguments, dict):
        arguments = arguments.values()
    elif not isinstance(arguments, (list, tuple)):
        return False
    return any(has_prompt(arg, text) for arg in arguments)


def build():
    import yaml
    sys.path.insert(0, str(UP))
    from loopres.data import load_tokenizer
    from scripts import eval as official
    if subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip() != E["upstream_revision"]:
        raise ValueError("LoopRes checkout differs from the protocol")
    config = yaml.safe_load((UP / "configs/eval.yaml").read_text())
    samples = {name: entry["samples"] for name, entry in config["benchmarks"].items()}
    if (samples != E["samples"] or set(samples) != set(PROBLEMS)
            or config["sampling"] != {k: E[k] for k in ("temperature", "top_p", "top_k")}
            or config["max_new_tokens"] != E["requested_max_new_tokens"]):
        raise ValueError("Official benchmark or sampling configuration differs from the protocol")

    canonical = load_tokenizer(str(MODEL))
    base = load_tokenizer(str(ROOT / "models/Qwen3-1.7B-Base"))
    DIRECTORY.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    with tempfile.TemporaryDirectory(dir=DIRECTORY.parent) as scratch, chdir(UP):
        staging = Path(scratch) / "prompt_manifest"
        staging.mkdir()
        with (staging / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as dest:
            for name in samples:
                rows = capture_benchmark(official, config, name, canonical, base)
                for row in rows:
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats[name] = dict(problems=len(rows), requests=sum(len(r["sample_seeds"]) for r in rows),
                                   base_text_mismatches=sum(not r["base_prompt_text_equal"] for r in rows),
                                   base_id_mismatches=sum(not r["base_prompt_token_ids_equal"] for r in rows))
                print(name, stats[name], flush=True)
        write_json(staging / "COMPLETE.json", dict(status="COMPLETE", upstream_revision=E["upstream_revision"],
                   tokenizer=P["arms"]["G2_official"]["id"], tokenizer_revision=P["data"]["tokenizer_revision"],
                   base_tokenizer_revision=P["base"]["revision"], seed=E["seed"], enable_thinking=True,
                   add_generation_prompt=True, sampling=config["sampling"], eos_token_ids=E["eos_token_ids"],
                   requested_max_new_tokens=E["requested_max_new_tokens"], context_limit=E["checkpoint_context_limit"],
                   problems=sum(PROBLEMS.values()), requests=sum(v["requests"] for v in stats.values()), benchmarks=stats))
        try:
            staging.rename(DIRECTORY)
        except OSError:
            if not (DIRECTORY / "COMPLETE.json").is_file():
                raise
            if (staging / "manifest.jsonl").read_bytes() != (DIRECTORY / "manifest.jsonl").read_bytes():
                raise ValueError("Concurrent manifest builds disagree")


def reconcile_g2():
    """Match every frozen request against the successful G2 client cache and length logs."""
    g2 = OUT / "eval/G2_official"
    reconciliation = g2 / "G2_RECONCILIATION.json"
    official_run = None
    if reconciliation.exists():
        official_run = json.loads(reconciliation.read_text(encoding="utf-8"))
        if (official_run["status"], official_run["arm"], official_run["checkpoint"],
                official_run["scorer_revision"], official_run["seed"]) != (
                "COMPLETE", "G2_official", P["arms"]["G2_official"]["revision"],
                E["upstream_revision"], E["seed"]):
            raise ValueError("Historical G2 reconciliation has a different checkpoint, evaluator or seed")
    stats = {}
    for name in PROBLEMS:
        rows = load_benchmark(name)
        expected = {(r["prompt_hash"], seed): r for r in rows for seed in r["sample_seeds"]}
        folder = g2 / name
        complete = json.loads((folder / "GENERATION_COMPLETE.json").read_text(encoding="utf-8"))
        if "arm" not in complete and official_run is None:
            raise ValueError(f"Legacy {name} receipt needs the completed official G2 reconciliation")
        if (complete["status"], complete.get("arm", "G2_official"), complete["benchmark"], complete["official_revision"]) != (
                "COMPLETE", "G2_official", name, E["upstream_revision"]):
            raise ValueError(f"Unexpected G2 completion receipt for {name}")
        if official_run is not None:
            scored = official_run["benchmarks"][name]
            if (scored["problems"], scored["samples"], scored["requests"]) != (len(rows), E["samples"][name], len(expected)):
                raise ValueError(f"Incomplete scored G2 benchmark {name}")
        by_problem = {r["problem_id"]: r for r in rows}
        historical = Counter()
        for record in json_rows(folder / (name + ".jsonl")):
            if name in ("humaneval_plus", "mbpp_plus"):
                problem = record["task_id"]
            else:
                if record["filter"] != "none":
                    continue
                problem = record["doc_id"]
                if not has_prompt(record["arguments"], by_problem[problem]["prompt_text"]):
                    raise ValueError(f"G2 harness arguments disagree with the manifest for {name}/{problem}")
            historical[problem] += 1
        expected_repeats = E["samples"][name] if name in ("humaneval_plus", "mbpp_plus") else 1
        if historical != Counter({problem: expected_repeats for problem in by_problem}):
            raise ValueError(f"Historical scored problem IDs or repeats for {name} differ from the manifest")

        sizes = {}
        for r in json_rows(folder / "replies.jsonl"):
            key = (r["prompt"], r["seed"])
            if key not in expected or key in sizes:
                raise ValueError(f"Unexpected or duplicate {name} G2 reply {key}")
            sizes[key] = len(r["tokens"])
        if sizes.keys() != expected.keys():
            raise ValueError(f"Missing {name} G2 replies")

        lengths = {}
        duplicates = 0
        for r in json_rows(folder / "lengths.jsonl"):
            key = (r["prompt"], r["seed"])
            if key in lengths:
                if lengths[key] != r:
                    raise ValueError(f"Conflicting {name} G2 length retry {key}")
                duplicates += 1
                continue
            expected_row = expected[key]
            if ((r["prompt_tokens"], r["requested_max_new_tokens"], r["effective_max_new_tokens"]) !=
                    (expected_row["prompt_length"], expected_row["requested_max_new_tokens"],
                     expected_row["effective_max_new_tokens"])
                    or r["gen_tokens"] != sizes[key] + int(r["hit_eos"])):
                raise ValueError(f"Incorrect G2 input/output lengths for {name}/{key}")
            lengths[key] = r
        if lengths.keys() != expected.keys():
            raise ValueError(f"Missing {name} G2 length records")
        stats[name] = dict(problems=len(rows), matched_requests=len(expected), duplicate_identical_length_rows=duplicates)
    result = dict(status="COMPLETE", upstream_revision=E["upstream_revision"], seed=E["seed"],
                  matched_requests=sum(s["matched_requests"] for s in stats.values()), benchmarks=stats)
    write_json(DIRECTORY / "G2_RECONCILIATION.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reconcile-g2", action="store_true", help="Require the complete historical G2 receipts")
    args = cli.parse_args()
    if not (DIRECTORY / "COMPLETE.json").is_file():
        build()
    if args.reconcile_g2 or all((OUT / "eval/G2_official" / b / "GENERATION_COMPLETE.json").is_file() for b in PROBLEMS):
        print(json.dumps(reconcile_g2(), indent=2))
    else:
        print((DIRECTORY / "COMPLETE.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

