"""Entry point for the frozen reduced Warmup / Key Replay panels."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from runs.warmup_key_replay.main import main


if __name__ == '__main__':
    main(experiment='warmup_key_replay_deadline')
