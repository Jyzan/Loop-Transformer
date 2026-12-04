"""Transfer the H100-only Tier 1 exports to the existing isolated EvalPlus scorer."""

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(os.environ.get("LOOP_TRANSFORMER_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from runs.qwen17b_loop_shrink_16k import checkpoints, score_exchange, tiers
from scripts.common import read, utc, write

ARM = "G2_repro"
EXCHANGE = Path("/tmp/h100_g2_repro/H100_TIER1_EVALPLUS.json")


def relay():
    import fcntl

    EXCHANGE.parent.mkdir(parents=True, exist_ok=True)
    with EXCHANGE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not EXCHANGE.exists():
            write(EXCHANGE, {"action": "PING", "probe": utc()})
            score_exchange.open_editor(EXCHANGE)
        for step in (checkpoints.FINAL, *(s for s in checkpoints.STEPS if s != checkpoints.FINAL)):
            parent = tiers.BASE / checkpoints.eval_path(ARM, step)
            last_open = 0
            while not (parent / "QUALITY_TIER1.json").is_file():
                time.sleep(45)
            while not (parent / "CODE_SCORES.json").is_file():
                try:
                    exchange = read(EXCHANGE)
                except (FileNotFoundError, json.JSONDecodeError):
                    exchange = {}
                matches = (exchange.get("arm"), exchange.get("step")) == (ARM, step)
                if matches and exchange.get("action") == "SCORED":
                    score_exchange.save_scores(parent, ARM, step, exchange)
                    break
                if not (matches and exchange.get("action") == "SCORE"):
                    archive = (parent / "CODE_EXPORT.zip").read_bytes()
                    write(EXCHANGE, {"action": "SCORE", "arm": ARM, "step": step,
                                     "archive": base64.b64encode(archive).decode("ascii")})
                if time.monotonic() - last_open > 300:
                    score_exchange.open_editor(EXCHANGE)
                    last_open = time.monotonic()
                time.sleep(12)
            result = tiers.results(ARM, step, 1)
            write(parent / "TIER1.json", result)
            print(step, result["percent"], flush=True)
        write(EXCHANGE, {"action": "COMPLETE", "arm": ARM, "steps": checkpoints.STEPS})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("relay")
    worker = sub.add_parser("score")
    worker.add_argument("request", type=Path)
    worker.add_argument("response", type=Path)
    worker.add_argument("--runtime", type=Path, required=True)
    args = cli.parse_args()
    with patch.object(checkpoints, "ARMS", (ARM,)):
        if args.action == "relay":
            relay()
        else:
            req = read(args.request)
            if req.get("action") != "SCORE" or req.get("arm") != ARM or req.get("step") not in checkpoints.STEPS:
                raise ValueError("Expected a G2_repro Tier 1 export")
            score_exchange.score(args.request, args.response, args.runtime)
