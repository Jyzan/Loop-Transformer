"""Score frozen Vesta solutions on a CPU host with the official network-isolated EvalPlus image."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
FILES = {"humaneval_plus": ("humaneval", "HumanEvalPlus-v0.1.10.jsonl"),
         "mbpp_plus": ("mbpp", "MbppPlus-v0.2.0.jsonl")}


def read_rows(path):
    with path.open(encoding="utf8") as source:
        return [json.loads(line) for line in source]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--records", type=Path, help="Directory with the two extracted solution JSONL files")
    group.add_argument("--archive", type=Path, help="Frozen code-export ZIP from the generation host")
    args = parser.parse_args()
    repo = args.upstream.resolve()
    git = ["git", "-c", f"safe.directory={repo}", "-C", str(repo)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != PROTOCOL["evaluation"]["upstream_revision"]:
        raise ValueError("Wrong official scorer revision")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "scripts/eval.py"], check=True)
    sys.path.insert(0, str(repo))
    from scripts.eval import score_evalplus

    export = None
    if args.archive:
        with ZipFile(args.archive) as archive:
            export = json.loads(archive.read("CODE_EXPORT.json"))
            if export["status"] != "COMPLETE" or export["official_revision"] != revision:
                raise ValueError("Invalid code export for this scorer")
    results, items = {}, {}
    for name, (dataset, filename) in FILES.items():
        problems = read_rows(args.problems / filename)
        solutions = defaultdict(list)
        if args.smoke:
            good, bad = problems[:2]
            solutions[good["task_id"]].append(good["prompt"] + good["canonical_solution"])
            solutions[bad["task_id"]].append("def " + bad["entry_point"] + "(*args, **kw):\n    raise AssertionError")
        else:
            if export:
                with ZipFile(args.archive) as archive:
                    records = [json.loads(line) for line in archive.read(name+".jsonl").splitlines()]
                if len(records) != export["benchmarks"][name]["requests"]:
                    raise ValueError(f"Archive has an incomplete {name} export")
            else:
                records = read_rows(args.records / (name + ".jsonl"))
            for row in records:
                if not isinstance(row["solution"], str):
                    raise ValueError(f"Invalid solution for {row['task_id']}")
                solutions[row["task_id"]].append(row["solution"])
            observed = Counter({task: len(items) for task, items in solutions.items()})
            expected = {p["task_id"]: PROTOCOL["evaluation"]["samples"][name] for p in problems}
            if observed != expected:
                raise ValueError(f"Incomplete or misaligned {name} requests")
        output = args.out / name
        scores = score_evalplus(dataset, str(args.image.resolve()), problems, solutions,
                                args.problems.resolve(), output)
        diagnostics = json.loads((output/"samples_eval_results.json").read_text())["eval"]
        if args.smoke:
            for level in ("base_status", "plus_status"):
                if (diagnostics[good["task_id"]][0][level] != "pass" or
                        diagnostics[bad["task_id"]][0][level] == "pass"):
                    raise ValueError(f"{name} canonical/negative control failed at {level}")
        elif any(len(diagnostics[task]) != len(replies) for task, replies in solutions.items()):
            raise ValueError(f"Incomplete {name} scoring output")
        if not args.smoke:
            items[name] = {task: {level:sum(check[level+"_status"]=="pass" for check in diagnostics[task])/len(replies)
                                  for level in ("base","plus")} for task,replies in solutions.items()}
        results[name] = dict(scores, submitted_requests=sum(map(len, solutions.values())),
                             scored_problems=len(solutions))
    receipt = dict(status="COMPLETE", mode="fixture" if args.smoke else "benchmark",
                   official_revision=revision, results=results)
    if export:
        receipt["arm"] = export["arm"]
        if "step" in export:
            receipt["step"] = export["step"]
    target = args.out / ("SCORER_SMOKE.json" if args.smoke else "CODE_SCORES.json")
    if not args.smoke:
        by_problem = args.out/"CODE_ITEMS.json"
        temporary = by_problem.with_suffix(".tmp")
        temporary.write_text(json.dumps(items,indent=2)+"\n")
        temporary.replace(by_problem)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(target)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
