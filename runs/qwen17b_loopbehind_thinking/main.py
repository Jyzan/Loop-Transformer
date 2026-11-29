"""Run the Qwen3-1.7B full-context Thinking comparison."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runs.qwen06b_loopbehind.main import PROTOCOL, main
from runs.qwen17b_loopbehind.panel import expanded_panel
from scripts.common import ROOT, read


if __name__ == '__main__':
    model_and_panel = read(ROOT/'runs/qwen17b_loopbehind/PROTOCOL.json')
    overrides = read(Path(__file__).with_name('PROTOCOL.json'))
    protocol = PROTOCOL | model_and_panel | overrides
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        from runs.qwen17b_loopbehind_thinking.smoke import smoke
        from scripts.workflow import check_checkout

        check_checkout()
        smoke(protocol, sys.argv[2], int(sys.argv[3]))
    else:
        main(Path('runs/qwen17b_loopbehind_thinking/main.py'), protocol, expanded_panel)
