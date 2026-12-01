"""Vesta launcher for the frozen Qwen3-1.7B comparison."""

import argparse
import json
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
    for name in ("submit-g2-smoke", "submit-g2"):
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
    elif args.command == "submit-g2":
        for receipt in ("smoke/SMOKE.json", "calibration/PROFILE.json"):
            path = ROOT/OUT/receipt
            if not path.is_file() or json.loads(path.read_text())["status"] != "COMPLETE":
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
