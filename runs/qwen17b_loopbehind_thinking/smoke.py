"""Exercise the Thinking sampler, marker parsing and KV growth on real prompts."""

from pathlib import Path
import statistics
import time

import torch

from runs.qwen06b_loopbehind.evaluate import load
from runs.qwen17b_loopbehind_thinking.generation import generate
from scripts.common import revision, rows, utc, write


def smoke(protocol, arm, batch):
    out = Path('artifacts/qwen17b_loopbehind_thinking')
    panel = rows(out/'PANEL.jsonl')
    model, tok, packed = load(protocol, panel)
    ordered = sorted(packed, key=lambda r: len(r['prompt_ids']))
    examples = [ordered[(len(ordered)-1)*i//max(1,batch-1)] for i in range(batch)]
    if batch == 1:
        examples = ordered[-1:]
    opening = tok.convert_tokens_to_ids('<think>')
    closing = tok.convert_tokens_to_ids('</think>')
    if opening not in examples[0]['prompt_ids'][-10:] or closing in examples[0]['prompt_ids'][-10:]:
        raise ValueError('Prompt does not end in an open thinking segment')
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    cap = 1024
    result = generate(model, tok, examples, protocol, arm, smoke_cap=cap)
    duration = time.perf_counter()-start
    stats = dict(status='COMPLETE', utc=utc(), code=revision(), arm=arm, rows=len(result), batch_size=batch,
                 probe_cap=cap, elapsed_seconds=duration, median_tokens=statistics.median(r['generated_tokens'] for r in result),
                 unfinished=sum(not r['thinking_complete'] for r in result), truncated=sum(r['truncated'] for r in result),
                 peak_mib=torch.cuda.max_memory_reserved()/2**20, predictions=result)
    write(out/f'SMOKE-{arm}.json', stats)
    print({k:v for k,v in stats.items() if k != 'predictions'}, flush=True)
