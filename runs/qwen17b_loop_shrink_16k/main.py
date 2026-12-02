"""Vesta launcher for the frozen Qwen3-1.7B comparison."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path("artifacts") / HERE.name
PYTHON = ROOT / ".venv-loopres/bin/python"


def submit(name, argv, receipt, gpus=(), gpu_count=0, after=(), batch_profiles=()):
    path = ROOT / OUT / "queue" / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {"name": HERE.name + "." + name, "argv": [str(PYTHON), "-u", *map(str, argv)],
            "complete": str(OUT / receipt), "gpu_count": gpu_count, "gpu_indices": list(gpus) or None,
            "after": [job for job in after if job], "max_retries": 0, "cwd": "."}
    if batch_profiles:
        spec.update(batch_profiles=batch_profiles, max_retries=len(batch_profiles)-1)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    identity = subprocess.check_output([sys.executable, str(ROOT / "scripts/queue.py"), "submit", str(path)],
                                       cwd=ROOT,text=True).strip()
    print(identity,flush=True)
    return None if identity.startswith("Already complete:") else identity


def code_export(arm, jobs):
    return submit("export-code."+arm,["-m","runs."+HERE.name+".report","export-code","--arm",arm],
                  f"eval/{arm}/CODE_EXPORT.json",after=jobs)


def evaluation_batches(profile, context):
    selected = profile["selected_slots"][str(context)]
    trials = [t for t in profile["trials"] if t["context"] == context and t["preemptions"] == 0
              and t["slots"] <= selected]
    if selected not in {t["slots"] for t in trials}:
        raise ValueError("Selected serving concurrency has no successful long-context trial")
    return [{"batch_size": t["slots"], "peak_mib": math.ceil(t["peak_reserved_mib"]),
             "samples_per_second": t["generated_tokens_per_wall_second"] / t["decode_steps"]} for t in trials]


def training_dependencies(root, approval, *, allow_queue):
    relative = OUT/"eval/G2_official/G2_RECONCILIATION.json"
    receipt = root/relative
    dependencies = []
    if allow_queue and approval.get("start_after_g2_completion") is True:
        queue = json.loads(subprocess.check_output([sys.executable, str(root/"scripts/queue.py"), "list"], cwd=root))
        job = next((j for j in queue["jobs"] if j["id"] == approval.get("reconciliation_job")), None)
        if (not job or job["spec"]["name"] != HERE.name+".reconcile.G2_official"
                or job["spec"]["complete"] != relative.as_posix()
                or job["state"] not in ("queued", "running", "tracked", "complete")):
            raise ValueError("The approved G2 reconciliation job is missing, mismatched or failed")
        dependencies = [job["id"]]
        if job["state"] != "complete" and not receipt.is_file():
            return dependencies
    if not receipt.is_file():
        raise ValueError("Missing completed G2 reconciliation or its authorized queue dependency")
    result = json.loads(receipt.read_text())
    protocol = json.loads((HERE/"protocol.json").read_text())
    if (result.get("status") != "COMPLETE" or result.get("arm") != "G2_official"
            or result.get("checkpoint") != protocol["arms"]["G2_official"]["revision"]
            or result.get("scorer_revision") != protocol["evaluation"]["upstream_revision"]
            or set(result.get("benchmarks", {})) != set(protocol["evaluation"]["samples"])):
        raise ValueError("Incomplete or mismatched official seven-benchmark reconciliation")
    return dependencies


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--workers", type=int, required=True)
    smoke = commands.add_parser("submit-smoke")
    smoke.add_argument("--gpus", type=int, nargs="+", required=True)
    for name in ("submit-calibration", "submit-inference-calibration", "submit-serving-parity", "submit-g2-smoke", "submit-g2-boundary-smoke", "submit-g2",
                 "submit-workers", "submit"):
        commands.add_parser(name).add_argument("--gpus", type=int, nargs="+", required=True)
    commands.add_parser("submit-preflight-report")
    commands.add_parser("prompt-manifest")
    commands.add_parser("schedule-eval").add_argument("--gpus",type=int,nargs="+",required=True)
    commands.add_parser("confirm-tier1")
    exports = commands.add_parser("submit-code-export")
    exports.add_argument("--arm",choices=("G0","G1","G2_official","G3a","G3b"),required=True)
    commands.add_parser("progress")
    args = parser.parse_args()
    if args.command == "prompt-manifest":
        subprocess.run([str(PYTHON), "-m", "runs."+HERE.name+".prompt_manifest"], cwd=ROOT, check=True)
    elif args.command == "prepare":
        if args.workers < 1:
            parser.error("--workers must be positive")
        submit("prepare", [HERE / "prepare.py", "--workers", args.workers], "data/packed/COMPLETE.json")
    elif args.command == "submit-smoke":
        if not (ROOT/OUT/"data/packed/COMPLETE.json").is_file():
            parser.error("The frozen packs must be ready for the 16K H200 preflight")
        subprocess.run([str(PYTHON), "-c", "from flash_attn import flash_attn_varlen_func"], check=True)
        for arm in ("G0", "G3a", "G3b", "G1"):
            submit("val0." + arm, ["-m", "runs." + HERE.name + ".smoke", "--arm", arm],
                   f"smoke/{arm}/VAL0.json", args.gpus, 1)
    elif args.command == "submit-g2-smoke":
        submit("official.eos", ["-m", "runs." + HERE.name + ".eval", "official-smoke"],
               "smoke/G2_official/EOS.json", args.gpus, 1)
    elif args.command == "submit-g2-boundary-smoke":
        submit("official.length-stop", ["-m","runs."+HERE.name+".eval","official-boundary-smoke"],
               "smoke/G2_official/LENGTH_STOP.json",args.gpus,1)
    elif args.command == "submit-calibration":
        if len(set(args.gpus)) < 2:
            parser.error("Training calibration needs two distinct GPUs")
        root = ROOT / OUT / "smoke"
        def read_pass(path):
            if not path.is_file() or (result := json.loads(path.read_text()))["status"] != "COMPLETE":
                parser.error(f"Missing successful preflight: {path}")
            return result
        read_pass(root / "G2_official/EOS.json")
        vals = {arm: read_pass(root / arm / "VAL0.json") for arm in ("G0", "G3a", "G3b", "G1")}
        for arm, row in vals.items():
            if row["isolation"]["max_second_document_logit_error"] != 0:
                parser.error(f"Cross-document leakage in {arm}")
            if arm in ("G3a", "G3b"):
                for domain, reference in vals["G0"]["validation"].items():
                    actual = row["validation"][domain]
                    ulp = math.ldexp(1.0, math.frexp(reference["nll"])[1] - 8)
                    if (actual["assistant_tokens"] != reference["assistant_tokens"]
                        or actual["rows"] != reference["rows"]
                        or not abs(actual["nll"] - reference["nll"]) <= ulp):
                        parser.error(f"Initial {domain} validation deviates from G0 in {arm}")
        for micro in (1, 2):
            for arm in vals:
                submit(f"calibrate.{arm}.mb{micro}", ["-m", "torch.distributed.run", "--standalone",
                       "--nproc-per-node=2", "--module", "runs." + HERE.name + ".train",
                       "calibrate", "--arm", arm, "--micro", micro],
                       f"calibration/{arm}/mb{micro}/TRAIN_PROFILE.json", args.gpus, 2)
    elif args.command == "submit-inference-calibration":
        for arm in ("G3a", "G3b", "G1", "G0", "G2_official"):
            submit("inference-profile." + arm, ["-m", "runs." + HERE.name + ".profile", "--arm", arm],
                   f"calibration/{arm}/INFERENCE_PROFILE.json", args.gpus, 1)
    elif args.command == "submit-serving-parity":
        for arm in ("G3a","G3b","G1"):
            submit("serving-parity."+arm,["-m","runs."+HERE.name+".parity","compare","--arm",arm],
                   f"smoke/{arm}/SERVING_PARITY.json",args.gpus,1)
    elif args.command == "submit-preflight-report":
        submit("preflight-report",["-m","runs."+HERE.name+".report","await-preflight"],"smoke/SMOKE.json")
    elif args.command == "submit-code-export":
        queue = json.loads(subprocess.check_output([sys.executable,str(ROOT/"scripts/queue.py"),"list"],cwd=ROOT))
        after = []
        for bench in ("humaneval_plus","mbpp_plus"):
            rel = OUT/f"eval/{args.arm}/{bench}/GENERATION_COMPLETE.json"
            if (ROOT/rel).exists() and json.loads((ROOT/rel).read_text()).get("status") == "COMPLETE":
                continue
            candidates = [j for j in queue["jobs"] if j["state"] in ("queued","running","tracked")
                          and j["spec"].get("complete")==str(rel)]
            if len(candidates)!=1:
                parser.error(f"Expected one active {args.arm}/{bench} generation job")
            after.append(candidates[0]["id"])
        code_export(args.arm,after)
    elif args.command == "submit-g2":
        for receipt, status in (("smoke/OFFICIAL_AUDIT.json", "APPROVED"),
                                ("smoke/G2_official/EOS.json", "COMPLETE")):
            path = ROOT/OUT/receipt
            if not path.is_file() or json.loads(path.read_text())["status"] != status:
                parser.error("Missing passing preflight receipt: " + receipt)
        protocol = json.loads((HERE/"protocol.json").read_text())
        prompt_job = submit("prompt-manifest", ["-m","runs."+HERE.name+".prompt_manifest"],
                            "prompt_manifest/COMPLETE.json")
        jobs = {}
        for benchmark in protocol["evaluation"]["samples"]:
            jobs[benchmark] = submit("official." + benchmark, ["-m", "runs." + HERE.name + ".eval", "generate",
                   "--benchmark", benchmark], f"eval/G2_official/{benchmark}/GENERATION_COMPLETE.json",
                   args.gpus, 1, after=[prompt_job])
        code_export("G2_official",[jobs["humaneval_plus"],jobs["mbpp_plus"]])
        submit("quality.seven.G2_official",["-m","runs."+HERE.name+".generation_quality",
               "--arm","G2_official","--tier","seven"],"eval/G2_official/QUALITY_SEVEN.json",
               after=jobs.values())
    elif args.command in ("schedule-eval","confirm-tier1"):
        sys.path.insert(0,str(ROOT))
        from runs.qwen17b_loop_shrink_16k import tiers
        if args.command == "schedule-eval":
            tiers.install(args.gpus)
        else:
            tiers.confirm()
    elif args.command in ("submit-workers","submit"):
        release = ROOT/OUT/"TRAINING_RELEASE.json"
        approval = json.loads(release.read_text()) if release.exists() else {}
        if approval.get("status") != "APPROVED":
            parser.error("Formal training requires recorded user authorization")
        try:
            after_g2 = training_dependencies(ROOT, approval, allow_queue=True)
        except ValueError as exc:
            parser.error(str(exc))
        receipts = {}
        for rel in ("smoke/SMOKE.json","calibration/PROFILE.json"):
            receipts[rel] = json.loads((ROOT/OUT/rel).read_text())
            if receipts[rel]["status"] != "COMPLETE":
                parser.error("Incomplete preflight or reconciliation: " + rel)
        if len(set(args.gpus)) < 2:
            parser.error("The measured training configuration uses two GPUs per group")
        for arm in ("G3a","G3b","G0","G1"):
            micro = receipts["calibration/PROFILE.json"]["training"][arm]["selected_microbatch"]
            submit("train."+arm,["-m","torch.distributed.run","--standalone",
                  "--nproc-per-node=2","--module","runs."+HERE.name+".train","train","--arm",arm,"--micro", micro],
                  f"runs/{arm}/TRAIN_COMPLETE.json",args.gpus,2,after=after_g2)
        if args.command == "submit":
            sys.path.insert(0,str(ROOT))
            from runs.qwen17b_loop_shrink_16k.tiers import install
            install(args.gpus)
    else:
        for receipt in sorted((ROOT/OUT/"eval").glob("**/TIER1.json")):
            row = json.loads(receipt.read_text())
            if row.get("status") == "COMPLETE":
                print(f"Tier 1 {row['arm']} step {row['step']}: {row['percent']}",flush=True)
        result = subprocess.check_output([sys.executable, str(ROOT / "scripts/queue.py"), "list"], cwd=ROOT)
        for job in json.loads(result)["jobs"]:
            if job["spec"]["name"].startswith(HERE.name + "."):
                print(job["id"], job["state"], job["spec"]["name"], job.get("held", []))
                if job.get("attempts"):
                    print(job["attempts"][-1]["log"])


if __name__ == "__main__":
    main()
