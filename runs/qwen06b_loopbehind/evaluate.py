"""Compare generated answers and matched-path latency on Qwen3-0.6B."""

from functools import partial
import gc
from pathlib import Path
from statistics import median
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.common import jsonl, rows, revision, utc, write
from runs.warmup_key_replay.evaluate import score

from .engine import Session


def pack(row, tokenizer, decoding):
    passages = '\n\n'.join(f'[{i}] {title}\n{text}' for i, (title, text) in enumerate(row['documents'], 1))
    text = ('Answer the question using the passages below. Output only the short answer.\n\n'
            f'{passages}\n\nQuestion: {row["question"].strip()}')
    if row.get('source') == 'gsm8k':
        text = ('Solve the following math word problem. Give only the final number, with no units or explanation.\n\n'
                f'Question: {row["question"].strip()}')
    prompt = tokenizer.apply_chat_template([dict(role='user', content=text)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=decoding['thinking'])
    ids = tokenizer(prompt + decoding.get('assistant_prefix', ''), add_special_tokens=False)['input_ids']
    if len(ids) + (decoding['max_new_tokens'] or 1) > decoding['context_limit']:
        raise ValueError(f"{row['id']}: prompt plus answer budget exceeds context")
    return dict(row, hop=row.get('hop'), prompt_ids=ids)


def load(protocol, panel):
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This protocol uses BF16 on a CUDA device')
    path = Path(protocol['model']['path'])
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16,
                                               attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    if model.config.model_type != 'qwen3' or len(model.model.layers) != protocol['layers']['coda'][1]:
        raise ValueError(f"Model shape does not match the Qwen3 protocol for {protocol['model']['repo']}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prepared = [pack(row, tok, protocol['decoding']) for row in panel]
    return model, tok, prepared


def padded(items, tok, device):
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    width = max(len(row['prompt_ids']) for row in items)
    ids, valid = [], []
    for row in items:
        seq = row['prompt_ids']
        left = width - len(seq)
        ids.append([pad]*left + seq)
        valid.append([False]*left + [True]*len(seq))
    return torch.tensor(ids, device=device), torch.tensor(valid, dtype=torch.bool, device=device)


def session(model, protocol, arm, ids):
    decoding = protocol['decoding']
    reserve = decoding['max_new_tokens']
    if reserve is None:
        reserve = min(decoding['context_limit'] - ids.size(1), 512)
    second_start = protocol.get('second_starts', {}).get(arm)
    return Session(model, 'k2_kv1' if second_start is not None else arm, protocol['layers'],
                   protocol['step_size'], len(ids), ids.size(1) + reserve, second_start=second_start)


def tv(a, b):
    return float(.5 * (a.softmax(-1) - b.softmax(-1)).abs().sum(-1).max())


@torch.inference_mode()
def smoke(model, tok, panel, protocol):
    ids, valid = padded([panel[0], panel[-1]], tok, model.device)
    k1 = session(model, protocol, 'k1', ids)
    k1.prefill(ids, valid)
    logits = k1.decode(ids[:, -1], valid[:, -1])
    positions = (valid.long().cumsum(1) - 1).clamp_min(0)
    stock = model(input_ids=ids[:, :-1], attention_mask=valid[:, :-1].long(),
                  position_ids=positions[:, :-1], use_cache=True, logits_to_keep=1).past_key_values
    gold = model(input_ids=ids[:, -1:], attention_mask=valid.long(), position_ids=positions[:, -1:],
                 past_key_values=stock, use_cache=True, logits_to_keep=1).logits[:, -1].float()
    k1_tv = tv(logits, gold)
    del k1, stock

    sync = session(model, protocol, 'k2_last', ids)
    sync.prefill(ids, valid)
    sync_first = sync.decode(ids[:, -1], valid[:, -1])
    del sync
    parallel, serial = (session(model, protocol, 'lb_refresh', ids) for _ in range(2))
    for run in (parallel, serial):
        run.prefill(ids, valid)
    previous_logits = parallel.decode(ids[:, -1], valid[:, -1])
    prompt_tail_tv = tv(previous_logits, sync_first)
    if parallel.pending is not None:
        raise RuntimeError('The last prompt token must finish both rounds synchronously')
    serial.decode(ids[:, -1], valid[:, -1], serial_reference=True)
    token = previous_logits.argmax(-1)
    previous_logits = parallel.decode(token, valid[:, -1])
    serial.decode(token, valid[:, -1], serial_reference=True)
    old_slot = ('shared', protocol['layers']['coda'][0])
    old = parallel.tensors[old_slot][0][..., ids.size(1), :].clone()
    difference = []
    for _ in range(3):
        token = previous_logits.argmax(-1)
        previous_logits = parallel.decode(token, valid[:, -1])
        reference = serial.decode(token, valid[:, -1], serial_reference=True)
        difference.append(tv(previous_logits, reference))
    refreshed = not torch.equal(old, parallel.tensors[old_slot][0][..., ids.size(1), :])
    if not max(k1_tv, prompt_tail_tv, *difference) <= .02 or not refreshed:
        raise RuntimeError(f'Qwen parity failure: K1 TV {k1_tv}, prompt-tail TV {prompt_tail_tv}, '
                           f'pack TV {difference}, Coda refreshed={refreshed}')
    return dict(k1_stock_cached_tv=k1_tv, prompt_tail_k2_tv=prompt_tail_tv,
                packed_serial_tv=difference, coda_refreshed=refreshed)


@torch.inference_mode()
def timing(model, tok, items, protocol, arm):
    ids, valid = padded(items, tok, model.device)
    steps = protocol['timing']['fixed_decode_steps']
    passage = tok(' We use the supplied evidence to determine the answer.', add_special_tokens=False)['input_ids']
    fixed = torch.tensor((passage*steps)[:steps], device=model.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    run = session(model, protocol, arm, ids)
    run.prefill(ids, valid)
    torch.cuda.synchronize()
    prefill_done = time.perf_counter()
    run.decode(ids[:, -1], valid[:, -1])
    torch.cuda.synchronize()
    first = time.perf_counter()
    for token in fixed:
        run.decode(token.expand(len(ids)), valid[:, -1])
    torch.cuda.synchronize()
    decode = time.perf_counter() - first
    return dict(batch_size=len(ids), prompt_width=ids.size(1), prefill_s=prefill_done-start,
                ttft_s=first-start, decode_s=decode, tpot_ms=1e3*decode/steps,
                tokens_per_second=len(ids)*steps/decode,
                peak_mib=torch.cuda.max_memory_reserved()/2**20, **run.kv_bytes())


def calibrate(protocol, panel, out):
    model, tok, prepared = load(protocol, panel)
    checks = smoke(model, tok, [min(prepared, key=lambda r: len(r['prompt_ids'])),
                               max(prepared, key=lambda r: len(r['prompt_ids']))], protocol)
    ordered = sorted(prepared, key=lambda r: -len(r['prompt_ids']))
    candidates = {}
    for arm in protocol['arms']:
        candidates[arm] = []
        timing(model, tok, ordered[:1], protocol, arm)
        for size in protocol['timing']['batches']:
            samples = []
            try:
                for _ in range(protocol['timing']['repeats']):
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    samples.append(timing(model, tok, ordered[:size], protocol, arm))
                profile = dict(samples[0], status='ok',
                               peak_mib=max(s['peak_mib'] for s in samples),
                               **{k: median(s[k] for s in samples) for k in (
                                   'prefill_s', 'ttft_s', 'decode_s', 'tpot_ms', 'tokens_per_second')})
            except torch.cuda.OutOfMemoryError:
                profile = dict(status='oom', batch_size=size)
            candidates[arm].append(profile)
            print(arm, profile, flush=True)
        if not any(p['status'] == 'ok' and p['batch_size'] == 1 for p in candidates[arm]):
            raise RuntimeError(f'No comparable batch-1 profile for {arm}')
    write(out, dict(status='COMPLETE', utc=utc(), code=revision(), checks=checks, profiles=candidates,
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, attention='SDPA'))


@torch.inference_mode()
def generate(model, tok, items, protocol, arm, *, scorer=None):
    ids, valid = padded(items, tok, model.device)
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else stops or [tok.eos_token_id]
    end = torch.tensor(stops, device=model.device)
    run = session(model, protocol, arm, ids)
    run.prefill(ids, valid)
    active = valid[:, -1].clone()
    logits = run.decode(ids[:, -1], active)
    outputs = []
    cap = protocol['decoding']['max_new_tokens']
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for step in range(cap):
        token = torch.where(active, logits.argmax(-1), pad)
        outputs.append(token)
        active &= ~torch.isin(token, end)
        if step + 1 == cap or not active.any():
            break
        logits = run.decode(token, active)
    result = []
    for row, tokens in zip(items, torch.stack(outputs, 1).tolist(), strict=True):
        stop = next((i for i, token in enumerate(tokens) if token in stops), len(tokens))
        answer = tok.decode(tokens[:stop], skip_special_tokens=True).strip()
        metrics = (scorer(answer, row) if scorer is not None else score(answer, [row['answer'], *row.get('aliases', [])]))
        result.append(dict(id=row['id'], hop=row['hop'], output=answer, generated_tokens=min(len(tokens), stop+1),
                           truncated=stop == len(tokens), **metrics))
    return result


def shard(protocol, panel, out, arm, rank, batch_size, *, scorer=None):
    subset = panel[rank::protocol['shards']]
    model, tok, packed = load(protocol, subset)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{rank}.jsonl'
    done = list(rows(path)) if path.exists() else []
    seen = {row['id'] for row in done}
    if len(seen) != len(done) or not seen <= {row['id'] for row in subset}:
        raise ValueError(f'Mismatched saved predictions in {path}')
    left = sorted((row for row in packed if row['id'] not in seen), key=lambda row: len(row['prompt_ids']))
    generate_batch = partial(generate, scorer=scorer)
    if protocol['decoding']['thinking']:
        from runs.qwen17b_kv1_transfer_thinking.generation import generate_with_fallback

        generate_batch = partial(generate_with_fallback, scorer=scorer)
    start = time.perf_counter()
    for offset in range(0, len(left), batch_size):
        done.extend(generate_batch(model, tok, left[offset:offset+batch_size], protocol, arm))
        tmp = path.with_suffix('.partial')
        jsonl(tmp, done)
        tmp.replace(path)
        print(f'[{rank}] {arm} {len(done)}/{len(subset)} elapsed={time.perf_counter()-start:.2f}s', flush=True)
    write(out/f'{rank}.COMPLETE.json', dict(status='COMPLETE', code=revision(), utc=utc(),
                                          arm=arm, rows=len(done), batch_size=batch_size,
                                          elapsed_seconds=time.perf_counter()-start, new_rows=len(left)))
