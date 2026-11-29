"""Run the same LoopBehind comparison with Qwen3-1.7B."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runs.qwen06b_loopbehind.main import PROTOCOL, main
from runs.qwen17b_loopbehind.panel import expanded_panel
from scripts.common import read


if __name__ == '__main__':
    overrides = read(Path(__file__).with_name('PROTOCOL.json'))
    main(Path('runs/qwen17b_loopbehind/main.py'), PROTOCOL | overrides, expanded_panel)
