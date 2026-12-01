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


def submit(name, argv, receipt, gpus=(), gpu_count=0, after=()):
    path = ROOT / OUT / "queue" / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = {"name": HERE.name + "." + name, "argv": [str(PYTHON), "-u", *map(str, argv)],
            "complete": str(OUT / receipt), "gpu_count": gpu_count, "gpu_indices": list(gpus) or None,
            "after": list(after), "max_retries": 0, "cwd": "."}
    path.write_text(json.dumps(spec, indent=2) + "\n")
    subprocess.run([sys.executable, str(ROOT / "scripts/queue.py"), "submit", str(path)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--workers", type=int, required=True)
    smoke = commands.add_parser("submit-smoke")
    smoke.add_argument("--gpus", type=int, nargs="+", required=True)
    for name in ("submit-calibration", "submit-inference-calibration", "submit-g2-smoke", "submit-g2"):
        commands.add_parser(name).add_argument("--gpus", type=int, nargs="+", required=True)
    commands.add_parser("progress")
    args = parser.parse_args()
    if args.command == "prepare":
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
    elif args.command == "submit-g2":
        for receipt, status in (("smoke/OFFICIAL_AUDIT.json", "APPROVED"),
                                ("smoke/G2_official/EOS.json", "COMPLETE")):
            path = ROOT/OUT/receipt
            if not path.is_file() or json.loads(path.read_text())["status"] != status:
                parser.error("Missing passing preflight receipt: " + receipt)
        protocol = json.loads((HERE/"protocol.json").read_text())
        for benchmark in protocol["evaluation"]["samples"]:
            submit("official." + benchmark, ["-m", "runs." + HERE.name + ".eval", "generate",
                   "--benchmark", benchmark], f"eval/G2_official/{benchmark}/GENERATION_COMPLETE.json",
                   args.gpus, 1)
    else:
        result = subprocess.check_output([sys.executable, str(ROOT / "scripts/queue.py"), "list"], cwd=ROOT)
        for job in json.loads(result)["jobs"]:
            if job["spec"]["name"].startswith(HERE.name + "."):
                print(job["id"], job["state"], job["spec"]["name"], job.get("held", []))
                if job.get("attempts"):
                    print(job["attempts"][-1]["log"])


if __name__ == "__main__":
    main()
