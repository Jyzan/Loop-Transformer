"""Compare same-position, same-head post-RoPE Key vectors on a fixed token path."""

from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from runs.qwen06b_loopbehind.evaluate import load, padded, session, tv
from scripts.common import revision, rows, utc, write


@torch.inference_mode()
def audit(protocol):
    out = Path('artifacts/qwen17b_loopbehind_kv')
    panel = [row for row in rows(out/'PANEL.jsonl') if row.get('matched_06b')]
    if len(panel) != 128:
        raise ValueError('Expected the frozen cross-model panel')
    model, tok, items = load(protocol, panel)
    lo, hi = protocol['layers']['block']
    by_stage = {stage: {layer: [] for layer in range(lo, hi)} for stage in ('prompt_tail', 'teacher_forced_answer')}
    maximum_tail_tv = 0.0
    for offset in range(0, len(items), 4):
        group = items[offset:offset+4]
        ids, valid = padded(group, tok, model.device)
        run = session(model, protocol, 'k2_per', ids)
        run.prefill(ids, valid)
        tail = run.decode(ids[:, -1], valid[:, -1])
        if offset == 0:
            cross = session(model, protocol, 'k2_kv1', ids)
            cross.prefill(ids, valid)
            maximum_tail_tv = tv(tail, cross.decode(ids[:, -1], valid[:, -1]))
            for layer in range(lo, hi):
                for x, y in zip(cross.tensors['shared', layer], run.tensors['shared', layer]):
                    if not torch.equal(x[..., :run.length, :], y[..., :run.length, :]):
                        raise RuntimeError('KV1 was not preserved at the shared prompt boundary')
            if maximum_tail_tv > .02:
                raise RuntimeError(f'Unexpected last prompt token mismatch: {maximum_tail_tv}')
            del cross

        def collect(stage, alive):
            position = run.length - 1
            for layer in range(lo, hi):
                k1 = run.tensors['shared', layer][0][alive, :, position, :].float()
                k2 = run.tensors['second', layer][0][alive, :, position, :].float()
                by_stage[stage][layer].append(cosine_similarity(k1, k2, dim=-1).flatten().cpu())

        collect('prompt_tail', valid[:, -1])
        answers = tok([' ' + row['answer'] for row in group], add_special_tokens=False)['input_ids']
        for index in range(min(max(map(len, answers)), protocol['decoding']['max_new_tokens'])):
            mask = torch.tensor([index < len(a) for a in answers], device=model.device)
            tokens = torch.tensor([a[index] if index < len(a) else tok.eos_token_id for a in answers],
                                  device=model.device)
            run.decode(tokens, mask)
            collect('teacher_forced_answer', mask)
        print(f'Key pairs {min(offset+len(group), len(items))}/{len(items)} prompts', flush=True)
        del run
    summary = {stage: {layer: dict(n=v.numel(), mean=float(v.mean()), median=float(v.median()),
                                    p10=float(v.quantile(.1)), p90=float(v.quantile(.9)))
                       for layer, parts in values.items() for v in [torch.cat(parts)]}
               for stage, values in by_stage.items()}
    write(out/'KEY_COSINE.json', dict(status='COMPLETE', utc=utc(), code=revision(), rows=len(items),
                                    batch_size=4, checks={'preserved_kv1': True, 'tail_tv': maximum_tail_tv},
                                    layers=summary))
