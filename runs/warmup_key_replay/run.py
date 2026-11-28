"""Train shared adapters and select an exit checkpoint on development data."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .model import ARMS, WarmupLoop


ROOT = Path(__file__).resolve().parents[2]
EFFECTIVE_BATCH = 32


def publish(path, data):
    pending = path.with_suffix(path.suffix + '.partial')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def load_rows(path):
    with path.open(encoding='utf-8') as source:
        rows = [json.loads(line) for line in source if line.strip()]
    assert len(rows) == len({r['id'] for r in rows}), path
    return rows


def pack(row, tok, qwen, limit):
    evidence = '\n\n'.join(f'[{i}] {title}\n{text}' for i, (title, text) in enumerate(row['documents'], 1))
    instruction = 'Use only the supplied passages. Give a short answer.\n\n'
    question = '\n\nQuestion: ' + row['question'].strip()
    content = instruction + evidence + question
    chat = [{'role': 'user', 'content': content}]
    settings = {'enable_thinking': False} if qwen else {}
    plain = tok.apply_chat_template(chat, tokenize=False, **settings)
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **settings)
    assert prompt.startswith(plain) and evidence and prompt.count(content) == 1, row['id']
    begin = prompt.index(content) + len(instruction)
    end = begin + len(evidence)
    body_end = end + len(question)
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    prefix = encoded['input_ids']
    answer = tok(row['answer'], add_special_tokens=False)['input_ids']
    if not answer or len(prefix) + max(len(answer), 96) > limit:
        raise ValueError(f"{row['id']}: prompt {len(prefix)}, answer {len(answer)}, context limit {limit}")
    spans = encoded['offset_mapping']
    return dict(row, prompt_ids=prefix, answer_ids=answer,
                evidence=[begin < b and a < end for a, b in spans],
                template=[not (begin < b and a < body_end) for a, b in spans])


def batch(rows, tok, purpose):
    train = purpose == 'train'
    score = purpose in ('train', 'answer', 'first')
    packed = []
    for row in rows:
        answer = row['answer_ids'] if score else []
        if purpose == 'first':
            answer = answer[:1]
        prefix = row['prompt_ids']
        # Include a final input token only when an EOS target follows it.
        tail = answer if train else answer[:-1]
        target = answer + [tok.eos_token_id] if train else answer
        labels = [-100] * (len(prefix) - 1) + target if score else [-100] * len(prefix)
        packed.append((prefix + tail, row['evidence'] + [False] * len(tail),
                       row['template'] + [True] * len(tail), labels))
    width = max(len(item[0]) for item in packed)
    pad_id = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    ids, valid, evidence, template, labels = [], [], [], [], []
    for seq, ev, suffix, target in packed:
        pad = width - len(seq)
        ids.append(seq + [pad_id] * pad)
        valid.append([True] * len(seq) + [False] * pad)
        evidence.append(ev + [False] * pad)
        template.append(suffix + [True] * pad)
        labels.append(target + [-100] * pad)
    return tuple(torch.tensor(x, device='cuda') for x in (ids, valid, evidence, template, labels))


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start+size]


def microbatches(rows, size, max_tokens=None):
    def width(row):
        return len(row['prompt_ids']) + len(row['answer_ids'])

    group = []
    for row in sorted(rows, key=width):
        if max_tokens and width(row) > max_tokens:
            raise ValueError(f"{row['id']}: single sequence exceeds the measured microbatch budget")
        if group and (len(group) == size or max_tokens and (len(group)+1)*width(row) > max_tokens):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def objectives(errors):
    return .3 * errors[2] + .7 * errors[3] if 3 in errors else errors[2]


def optimizer_for(model):
    adapters = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('alpha')]
    gates = [p for n, p in model.named_parameters() if n.startswith('alpha')]
    return torch.optim.AdamW([dict(params=adapters, lr=1e-4), dict(params=gates, lr=2e-2)],
                             betas=(.9, .95), weight_decay=0.)


def update(model, rows, tok, optimizer, size, max_tokens=None):
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(r['answer_ids']) + 1 for r in rows)
    summed = {2: 0., 3: 0.} if model.arm != 'G1' else {2: 0.}
    shapes = []
    for part in microbatches(rows, size, max_tokens):
        errors = model.loss(*batch(part, tok, 'train'))
        (objectives(errors) / tokens).backward()
        shapes.append([len(part), len(part[-1]['prompt_ids']) + len(part[-1]['answer_ids'])])
        for k, value in errors.items():
            summed[k] += float(value.detach())
    grad = {n: float(p.grad) for n, p in model.named_parameters() if n.startswith('alpha')}
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.,
                                   error_if_nonfinite=True)
    optimizer.step()
    return dict(loss={k: v/tokens for k, v in summed.items()}, gate_grad=grad, batches=shapes,
                gates={n: float(p.detach()) for n, p in model.named_parameters() if n.startswith('alpha')})


@torch.inference_mode()
def development(model, rows, tok, size, purpose):
    model.eval()
    losses = {2: 0., 3: 0.} if model.arm != 'G1' else {2: 0.}
    tokens = 0
    for part in chunks(sorted(rows, key=lambda r: len(r['prompt_ids'])), size):
        inputs = batch(part, tok, purpose)
        tokens += int(inputs[-1].ne(-100).sum())
        for k, value in model.loss(*inputs).items():
            losses[k] += float(value)
    avg = {k: v/tokens for k, v in losses.items()}
    if not all(math.isfinite(x) for x in avg.values()):
        raise ValueError(f'Nonfinite dev losses: {avg}')
    return dict(tokens=tokens, nll=avg, objective=objectives(avg))


def profile(model, rows, tok, args):
    model.train()
    # Compare microbatches at the longest lengths in the proposed training split.
    longest = sorted(rows, key=lambda r: len(r['prompt_ids']) + len(r['answer_ids']), reverse=True)
    initial = model.trainable_state()
    records = []
    for size in args.microbatch:
        sample = longest[:size]
        model.load_state_dict(initial, strict=False)
        opt = optimizer_for(model)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = dict(size=size, width=max(len(r['prompt_ids']) + len(r['answer_ids']) for r in sample))
        try:
            result.update(update(model, sample, tok, opt, size))
            torch.cuda.synchronize()
            result.update(status='ok', elapsed_s=time.perf_counter()-start,
                          peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved())
        except torch.cuda.OutOfMemoryError:
            result.update(status='oom', peak_reserved=torch.cuda.max_memory_reserved())
        records.append(result)
        print(json.dumps(result), flush=True)
        del opt
        model.zero_grad(set_to_none=True)
    publish(args.out / 'PROFILE.json', dict(status='COMPLETE', model=str(args.model), arm=args.arm,
                                           data=str(args.train), candidates=records))


def train(model, rows, dev, tok, args, commit):
    if (len(args.microbatch) != 1 or EFFECTIVE_BATCH % args.microbatch[0]
            or len(rows)*args.epochs % EFFECTIVE_BATCH):
        raise ValueError('Microbatch and training rows must preserve complete effective batches of 32.')
    size = args.microbatch[0]
    opt = optimizer_for(model)
    total = len(rows) * args.epochs // EFFECTIVE_BATCH
    candidates = {len(rows) * e // EFFECTIVE_BATCH for e in range(1, args.epochs + 1)}
    order = []
    for epoch in range(args.epochs):
        indices = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(indices)
        order.extend(indices)
    warm = math.ceil(total * .05)

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return .1 + .9 * (.5 + .5 * math.cos(math.pi * (step - warm) / max(1, total - warm - 1)))

    config = dict(model=str(args.model), arm=args.arm, seed=args.seed, epochs=args.epochs,
                  effective_batch=EFFECTIVE_BATCH, microbatch=size, sequence_limit=args.context_limit,
                  gradient_accumulation=('variable' if args.train_token_budget else EFFECTIVE_BATCH//size),
                  train_token_budget=args.train_token_budget,
                  train_data=str(args.train), dev_data=str(args.dev), train_rows=len(rows), dev_rows=len(dev),
                  checkpoint_metric=args.dev_target, code=commit, epsilon=args.epsilon,
                  train_steps=total, sample_order='seed+epoch, length-sort inside each effective batch',
                  warmup_steps=warm, final_lr_ratio=.1, kernel='efficient SDPA', precision='BF16',
                  lora_lr=1e-4, alpha_lr=2e-2, betas=[.9, .95], weight_decay=0., grad_clip=1.,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  gpu=torch.cuda.get_device_name())
    resume = args.out / 'resume.pt'
    step, best, history = 0, None, []
    elapsed_before_resume = 0.
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        runtime_keys = {'microbatch', 'gradient_accumulation', 'train_token_budget'}
        frozen = lambda value: {key: item for key, item in value.items() if key not in runtime_keys}
        if frozen(state['config']) != frozen(config):
            raise ValueError(f'Configuration mismatch for {resume}')
        step, best, history = state['step'], state['best'], state['history']
        elapsed_before_resume = state['partial_train_seconds']
        model.load_state_dict(state['adapters'], strict=False)
        opt.load_state_dict(state['optimizer'])
        del state
    publish(args.out / 'CONFIG.json', config)
    step_log = args.out / 'steps.jsonl'
    step_seconds = [elapsed_before_resume]

    def save_resume(adapters):
        torch.save(dict(config=config, step=step, best=best, history=history, adapters=adapters,
                        optimizer=opt.state_dict(), partial_train_seconds=sum(step_seconds)),
                   args.out / 'resume.partial')
        (args.out / 'resume.partial').replace(resume)

    if step_log.exists():
        accepted = [line for line in step_log.read_text(encoding='utf-8').splitlines()
                    if json.loads(line)['step'] <= step]
        pending = step_log.with_suffix('.partial')
        pending.write_text(''.join(line + '\n' for line in accepted), encoding='utf-8')
        pending.replace(step_log)
    for indices in chunks(order[step*EFFECTIVE_BATCH:], EFFECTIVE_BATCH):
        model.train()
        start = time.perf_counter()
        for group, lr in zip(opt.param_groups, (1e-4, 2e-2), strict=True):
            group['lr'] = lr * factor(step)
        record = update(model, [rows[i] for i in indices], tok, opt, size, args.train_token_budget)
        step += 1
        step_seconds.append(time.perf_counter()-start)
        record.update(step=step, seconds=step_seconds[-1], lr=[g['lr'] for g in opt.param_groups])
        record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        with step_log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if step not in candidates:
            if step % warm == 0:
                save_resume(model.trainable_state())
            continue
        start = time.perf_counter()
        dev_record = development(model, dev, tok, size, args.dev_target)
        history.append(dict(step=step, train_seconds=sum(step_seconds), seconds=time.perf_counter()-start,
                            **dev_record))
        step_seconds = []
        adapters = model.trainable_state()
        if best is None or dev_record['objective'] < best['objective']:
            best = history[-1]
            torch.save(dict(config=config, step=step, dev=best, adapters=adapters),
                       args.out / 'best.partial')
            (args.out / 'best.partial').replace(args.out / 'best.pt')
        save_resume(adapters)
        publish(args.out / 'DEV.json', dict(best=best, candidates=history))
    publish(args.out / 'TRAIN_COMPLETE.json', dict(config=config, best=best, candidates=history,
                                                  utc=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('profile', 'train'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--dev', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--context-limit', type=int, required=True)
    parser.add_argument('--microbatch', type=int, nargs='+', required=True)
    parser.add_argument('--train-token-budget', type=int)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--dev-target', choices=('answer', 'first'), default='answer')
    parser.add_argument('--epsilon', type=float, default=1e-8)
    args = parser.parse_args()
    if args.operation == 'train' and args.dev is None:
        parser.error('--dev is required for training')
    if not all(size > 0 for size in args.microbatch) or args.epochs < 1:
        parser.error('Microbatches and epochs must be positive')
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    code = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(Path(__file__).parent)],
                                   cwd=ROOT, text=True).strip()
    model = WarmupLoop(args.model, args.arm, args.epsilon)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    qwen = model.model.config.model_type == 'qwen3'
    rows = [pack(row, tok, qwen, args.context_limit) for row in load_rows(args.train)]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        if args.operation == 'profile':
            profile(model, rows, tok, args)
        else:
            dev = [pack(row, tok, qwen, args.context_limit) for row in load_rows(args.dev)]
            train(model, rows, dev, tok, args, code)


if __name__ == '__main__':
    main()
