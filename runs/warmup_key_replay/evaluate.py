"""Score a development-selected adapter with greedy, visit-cached decoding."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import string
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .model import WarmupLoop
from .run import batch, chunks, load_rows, pack, publish


def normalized(text):
    words = text.lower().translate(str.maketrans('', '', string.punctuation))
    return re.sub(r'\b(a|an|the)\b', ' ', words).split()


def score(response, answers):
    predicted = normalized(response)
    truths = [normalized(answer) for answer in answers]
    overlap = [sum((Counter(predicted) & Counter(truth)).values()) for truth in truths]
    f1 = max(2*n / max(1, len(predicted) + len(truth)) for n, truth in zip(overlap, truths))
    return dict(em=any(predicted == truth for truth in truths), f1=f1)


def generate(model, rows, tok, depth, stop_ids, cap):
    ids, valid, evidence, template, _ = batch(rows, tok, 'prompt')
    bank = {}
    logits = model.logits(ids, valid, evidence, template, depth, bank=bank)
    finished = torch.zeros(len(rows), dtype=torch.bool, device=ids.device)
    blank = torch.zeros((len(rows), 1), dtype=torch.bool, device=ids.device)
    tokens = []
    pad_id = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    for step in range(cap):
        next_token = logits.argmax(-1, keepdim=True)
        next_token = torch.where(finished[:, None], pad_id, next_token)
        tokens.append(next_token)
        valid = torch.cat((valid, ~finished[:, None]), dim=1)
        finished |= torch.isin(next_token[:, 0], stop_ids)
        if step + 1 == cap or bool(finished.all()):
            break
        logits = model.logits(next_token, valid, blank, ~blank, depth, bank=bank)
    generated = torch.cat(tokens, dim=1).tolist()
    stop = set(stop_ids.tolist())
    for row in generated:
        count = next((i+1 for i, token in enumerate(row) if token in stop), None)
        retained = row[:count]
        raw = tok.decode(retained, skip_special_tokens=False)
        yield dict(output=tok.decode(retained, skip_special_tokens=True).strip(),
                   output_ids=retained, generated_tokens=len(retained), truncated=count is None,
                   thinking_started='<think>' in raw, thinking_closed='</think>' in raw,
                   stop_id=retained[-1] if count else None)


def nll(model, rows, tok, depth, purpose):
    ids, valid, evidence, template, labels = batch(rows, tok, purpose)
    h = model.states(ids, valid, evidence, (depth,), template=template)[depth]
    mask = labels.ne(-100)
    logits, targets = model.model.lm_head(h[mask]).float(), labels[mask]
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
    lengths = mask.sum(1).tolist()
    correct = logits.argmax(-1).eq(targets).split(lengths)
    return [dict(answer_nll=float(x.mean()), answer_nats=float(x.sum()), answer_tokens=len(x),
                 first_correct=bool(top[0])) for x, top in zip(losses.split(lengths), correct, strict=True)]


def summarize(rows):
    totals = dict(rows=len(rows), em=sum(r['em'] for r in rows)/len(rows),
                  f1=sum(r['f1'] for r in rows)/len(rows), truncated=sum(r['truncated'] for r in rows),
                  first_token_accuracy=sum(r['first_correct'] for r in rows)/len(rows),
                  thinking_started=sum(r['thinking_started'] for r in rows),
                  thinking_unclosed=sum(r['thinking_started'] and not r['thinking_closed'] for r in rows),
                  answer_nll=sum(r['answer_nats'] for r in rows)/sum(r['answer_tokens'] for r in rows),
                  output_lengths=dict(sorted(Counter(r['generated_tokens'] for r in rows).items())))
    families = defaultdict(list)
    for row in rows:
        if row.get('family'):
            families[row['family']].append(row)
    if families:
        strict = {family: all(r['em'] for r in group) for family, group in families.items()}
        strict_first = sum(all(r['first_correct'] for r in group) for group in families.values())
        totals.update(families=len(strict), strict_em=sum(strict.values())/len(strict),
                      strict_first_token_accuracy=strict_first/len(strict))
    if margins := [r['gold_foil_logodds'] for r in rows if 'gold_foil_logodds' in r]:
        totals['gold_foil_logodds'] = sum(margins)/len(margins)
    return totals


@torch.inference_mode()
def evaluate(model, rows, tok, size, paths, stop_ids, cap, purpose):
    by_depth = {}
    for depth, path in paths.items():
        results, seen = [], set()
        if path.exists():
            results.extend(load_rows(path))
            seen.update(r['id'] for r in results)
            assert seen <= {r['id'] for r in rows}
        pending = sorted((r for r in rows if r['id'] not in seen), key=lambda r: len(r['prompt_ids']))
        for sample in chunks(pending, size):
            generations = list(generate(model, sample, tok, depth, stop_ids, cap))
            stats = nll(model, sample, tok, depth, purpose)
            foil_indices = [i for i, row in enumerate(sample) if row.get('foil')]
            if foil_indices:
                foils = [dict(sample[i], answer_ids=tok(sample[i]['foil'], add_special_tokens=False)['input_ids'])
                         for i in foil_indices]
                alt = nll(model, foils, tok, depth, purpose)
                for i, alternative in zip(foil_indices, alt, strict=True):
                    stats[i]['gold_foil_logodds'] = alternative['answer_nats'] - stats[i]['answer_nats']
            with path.open('a', encoding='utf-8') as stream:
                for row, output, stat in zip(sample, generations, stats, strict=True):
                    ans = [row['answer'], *row.get('aliases', [])]
                    result = dict(id=row['id'], source=row['source'], hop=row.get('hop'),
                                  family=row.get('family'), world=row.get('world'), answer=ans,
                                  prompt_tokens=len(row['prompt_ids']), **output, **stat,
                                  **score(output['output'], ans))
                    stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                    results.append(result)
            print(json.dumps(dict(depth=depth, rows=len(results), total=len(rows),
                                  recent=summarize(results[-len(sample):]))), flush=True)
        by_group = defaultdict(list)
        for row in results:
            by_group[row['source'], row['hop']].append(row)
        by_depth[depth] = dict(overall=summarize(results), groups={f'{s}/{h}': summarize(r)
                                                                 for (s, h), r in by_group.items()})
    return by_depth


@torch.inference_mode()
def latency(model, rows, tok, depths, sizes, repeats):
    results = []
    bank_rows = sorted(rows, key=lambda r: len(r['prompt_ids']))
    for depth in depths:
        for size in sizes:
            if len(bank_rows) < size:
                continue
            center = (len(bank_rows)-size)//2
            ids, valid, evidence, template, _ = batch(bank_rows[center:center+size], tok, 'prompt')
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            report = dict(depth=depth, size=size, width=ids.size(1))
            try:
                times = []
                for index in range(repeats+1):
                    bank = {}
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    model.logits(ids, valid, evidence, template, depth, bank=bank)
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - start
                    if index:
                        times.append(wall)
                    kv_bytes = sum(t.numel() * t.element_size() for pair in bank.values() for t in pair)
                    del bank
                report.update(status='ok', prefill_seconds=times, kv_bytes=kv_bytes,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved())
            except torch.cuda.OutOfMemoryError:
                report.update(status='oom')
            results.append(report)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--test', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--batch', type=int, required=True)
    cli.add_argument('--max-new-tokens', type=int, default=96)
    cli.add_argument('--timing-repeats', type=int, default=5)
    args = cli.parse_args()
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    cfg = ckpt['config']
    depths = (2,) if cfg['arm'] == 'G1' else (2, 3)
    model = WarmupLoop(cfg['model'], cfg['arm'], cfg['epsilon'], checkpoint_layers=False)
    if set(model.trainable_state()) != set(ckpt['adapters']):
        raise ValueError('Adapter keys do not match the trained arm')
    model.load_state_dict(ckpt['adapters'], strict=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
    qwen = model.model.config.model_type == 'qwen3'
    rows = [pack(r, tok, qwen, cfg['sequence_limit']) for r in load_rows(args.test)]
    eos = model.model.generation_config.eos_token_id or tok.eos_token_id
    stop_ids = torch.tensor([eos] if isinstance(eos, int) else eos, device='cuda')
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = dict(test=str(args.test), rows=len(rows), batch=args.batch, config=cfg,
                   checkpoint=str(args.checkpoint), selected_step=ckpt['step'], dev=ckpt['dev'],
                   decoding=dict(method='greedy', max_new_tokens=args.max_new_tokens,
                                 stop_ids=stop_ids.tolist(), thinking=False if qwen else None))
    eval_config = args.out / 'EVAL_CONFIG.json'
    receipt = json.loads(json.dumps(receipt))
    if eval_config.exists() and json.loads(eval_config.read_text(encoding='utf-8')) != receipt:
        raise ValueError(f'Mismatched evaluation configuration: {eval_config}')
    publish(eval_config, receipt)
    start = time.perf_counter()
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        dests = {k: args.out / f'predictions-k{k}.jsonl' for k in depths}
        scores = evaluate(model, rows, tok, args.batch, dests, stop_ids,
                          args.max_new_tokens, cfg['checkpoint_metric'])
        timings = latency(model, rows, tok, depths, (1, 16, 32), args.timing_repeats)
    publish(args.out / 'RESULTS.json', dict(**receipt, scores=scores, latency=timings,
                                           seconds=time.perf_counter()-start))
    publish(args.out / 'COMPLETE.json', dict(status='COMPLETE', utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
