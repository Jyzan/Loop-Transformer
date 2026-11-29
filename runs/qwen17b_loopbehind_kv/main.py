"""Measure recurrent Key drift and read second-loop queries against KV1."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from runs.qwen06b_loopbehind.main import PROTOCOL, main
from runs.qwen17b_loopbehind.panel import expanded_panel
from scripts.common import ROOT, read


if __name__ == '__main__':
    cfg = PROTOCOL | read(ROOT/'runs/qwen17b_loopbehind/PROTOCOL.json')
    cfg = cfg | {'arms': ['k2_kv1']}
    if len(sys.argv) > 1 and sys.argv[1] == 'probe':
        from runs.qwen17b_loopbehind_kv.probe import audit
        from scripts.workflow import check_checkout

        check_checkout()
        audit(cfg)
    else:
        main(Path('runs/qwen17b_loopbehind_kv/main.py'), cfg, expanded_panel)
