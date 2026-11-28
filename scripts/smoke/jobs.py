"""Submit one-device preflight jobs through the project queue."""

import argparse
from pathlib import Path
import sys

from scripts.queue import submit


def submit_probe(name, main_path, action, out, receipt, argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpus', nargs='+', type=int)
    cli.add_argument('--priority', type=int, default=100)
    args, forwarded = cli.parse_known_args(argv)
    command = [sys.executable, '-u', str(main_path), action, *forwarded]
    submit(dict(name=name, priority=args.priority, gpu_indices=args.gpus,
                argv=command, complete=str(Path(out)/receipt), max_retries=0))
