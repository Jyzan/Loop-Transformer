"""Sample a full-context Qwen completion and score its final answer."""

import random

import torch

from runs.qwen06b_loopbehind.evaluate import padded, session
from runs.warmup_key_replay.evaluate import score


def sample(logits, uniform, decoding):
    values, indices = logits.topk(decoding['top_k'], dim=-1)
    p = (values / decoding['temperature']).softmax(-1)
    mask = p.cumsum(-1) - p > decoding['top_p']
    p.masked_fill_(mask, 0)
    cutoff = p.sum(-1, keepdim=True) * uniform[:, None]
    pick = (p.cumsum(-1) < cutoff).sum(-1).clamp_max(indices.shape[-1] - 1)
    return indices.gather(1, pick[:, None]).squeeze(1)


@torch.inference_mode()
def generate(model, tok, items, protocol, arm, *, smoke_cap=None):
    cfg = protocol['decoding']
    ids, valid = padded(items, tok, model.device)
    limits = [cfg['context_limit'] - len(row['prompt_ids']) for row in items]
    if smoke_cap is not None:
        limits = [min(limit, smoke_cap) for limit in limits]
    horizon = max(limits)
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else stops or [tok.eos_token_id]
    end = torch.tensor(stops, device=model.device)
    closing = tok.convert_tokens_to_ids('</think>')
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    run = session(model, protocol, arm, ids)
    streams = [random.Random(f"{cfg['seed']}:{row['id']}") for row in items]
    uniforms = torch.tensor([[rng.random() for _ in range(horizon)] for rng in streams], device=model.device)
    limit_tensor = torch.tensor(limits, device=model.device)
    run.prefill(ids, valid)
    active = valid[:, -1].clone()
    logits = run.decode(ids[:, -1], active)
    outputs = []
    for step in range(horizon):
        token = torch.where(active, sample(logits, uniforms[:, step], cfg), pad)
        outputs.append(token)
        active &= ~torch.isin(token, end) & (step + 1 < limit_tensor)
        if not active.any():
            break
        if run.length == run.capacity:
            run.reserve(min(run.capacity + max(512, (run.capacity - ids.size(1)) // 2), ids.size(1) + horizon))
        logits = run.decode(token, active)
    completed = []
    for row, tokens, limit in zip(items, torch.stack(outputs, 1).tolist(), limits, strict=True):
        tokens = tokens[:limit]
        eos = next((i for i, token in enumerate(tokens) if token in stops), None)
        body = tokens if eos is None else tokens[:eos]
        split = body.index(closing) if closing in body else None
        answer = tok.decode(body[split+1:], skip_special_tokens=True).strip() if split is not None else ''
        completed.append(dict(id=row['id'], hop=row['hop'], output=answer,
                              generated_tokens=len(tokens) if eos is None else eos+1,
                              reasoning_tokens=len(body) if split is None else split,
                              thinking_complete=split is not None, truncated=eos is None,
                              **score(answer, [row['answer'], *row.get('aliases', [])])))
    return completed


def generate_with_fallback(model, tok, items, protocol, arm):
    try:
        return generate(model, tok, items, protocol, arm)
    except torch.cuda.OutOfMemoryError:
        if len(items) == 1:
            raise
    torch.cuda.empty_cache()
    split = len(items) // 2
    print(f'{arm} context growth OOM at batch {len(items)}; retrying as two smaller batches', flush=True)
    return (generate_with_fallback(model, tok, items[:split], protocol, arm)
            + generate_with_fallback(model, tok, items[split:], protocol, arm))
