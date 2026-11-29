"""Dory Loop-Behind accuracy and matched decode timing on fixed benchmarks."""

import argparse
from collections import Counter
import gc
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.common import ROOT, jsonl, read, revision, rows, utc, write
from scripts.eval.shards import load_shards
from math_verify import verify

from .grading import expression, last_box

from .batched_dory import POLICIES, generate_batch
from .tokenizer import MODEL_DIR, format_chat, load_dory_tokenizer
from .dory_engine import DoryEngine, SeparateKVCache
from .paged_dory import BLOCK_SIZE, CompiledDoryWeights, PagedDoryRunner


CONFIG = read(Path(__file__).with_name('config.json'))
CONTEXT = CONFIG['context_limit']
REASONING = CONFIG['reasoning_limit']
SEED = CONFIG['base_seed']
BENCHMARKS = CONFIG['benchmarks']
assert tuple(CONFIG['policies']) == POLICIES
OMNI_JUDGE = ROOT / 'models/Omni-Judge'


def load_benchmarks(names):
    result = {}
    if 'bbeh' in names:
        bbeh = read(ROOT / 'datasets/bbeh/bbeh_data.json')
        result['bbeh'] = [
            dict(id=str(i), question=row['input'], gold=row['target'], category=row['task'])
            for i, row in enumerate(bbeh) if row['mini'] == 1
        ]
        if set(Counter(row['category'] for row in result['bbeh']).values()) != {20}:
            raise ValueError('BBEH-Mini must contain 20 examples per task')
    if 'omni_math' in names:
        result['omni_math'] = [
            dict(id=str(i), question=row['problem'], gold=row['answer'], category=row['domain'])
            for i, row in enumerate(rows(ROOT / 'datasets/omni_math/test.jsonl'))
            if float(row['difficulty']) >= 7 and str(row['answer'] or '').strip()
        ]
    if 'imo_answerbench' in names:
        result['imo_answerbench'] = [
            dict(id=row['Problem ID'], question=row['Problem'], gold=row['Short Answer'], category=row['Category'])
            for row in pq.read_table(ROOT / 'datasets/imo_answerbench/data/train-00000-of-00001.parquet').to_pylist()
        ]
    if {name: len(items) for name, items in result.items()} != {name: BENCHMARKS[name] for name in names}:
        raise ValueError({name: len(items) for name, items in result.items()})
    return result


def bbeh_grader():
    path = ROOT / 'datasets/bbeh/evaluate.py'
    spec = importlib.util.spec_from_file_location('bbeh_evaluate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_correctness


def grade_math(gold, final):
    answer = last_box(final)
    if answer is None:
        return False, 'no_box'
    if answer.strip().strip('$') == str(gold).strip().strip('$'):
        return True, 'exact'
    true = expression(str(gold).strip().strip('$'))
    predicted = expression(answer)
    if not true or not predicted:
        return False, 'unparsed'
    if verify(true, predicted, strict=True, timeout_seconds=2):
        return True, 'symbolic'
    return False, 'symbolic_mismatch'


def prepare(tok, name, items, base_seed=SEED):
    instruction = (
        '\n\nPut the final answer on a separate last line in the format: The answer is: <answer>.'
        if name == 'bbeh' else '\n\nPut your final answer in \\boxed{}.'
    )
    prepared = [dict(row, prompt=format_chat(tok, row['question'] + instruction),
                     seed=base_seed + i) for i, row in enumerate(items)]
    if max(len(row['prompt']) for row in prepared) > CONTEXT - REASONING - 8192:
        raise ValueError(f'{name} has prompts that exhaust the final answer reserve')
    return prepared


def grade_generation(tok, name, row, generated, score_bbeh):
    ids = generated['ids']
    reason_end = tok.convert_tokens_to_ids('</think>')
    closed = reason_end in ids
    first_end = ids.index(reason_end) if closed else len(ids)
    final = tok.decode(ids[first_end + 1:], skip_special_tokens=True).strip()
    if name == 'bbeh':
        ok, method = score_bbeh(final, row['gold']), 'bbeh_official'
    else:
        ok, method = grade_math(row['gold'], final)
    return dict(id=row['id'], seed=row['seed'], category=row['category'], gold=row['gold'], correct=ok,
                grade=method, prompt_tokens=len(row['prompt']), completion_tokens=len(ids),
                thinking_tokens=first_end, think_closed=closed, eos=generated['eos'],
                forced_thinking_stop=generated['forced_thinking_stop'],
                final_output=final, output=tok.decode(ids, skip_special_tokens=False), generated_ids=ids)


def omni_tokenizers():
    import tokenizers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(OMNI_JUDGE, trust_remote_code=True, local_files_only=True)
    raw_tok = tokenizers.Tokenizer.from_file(str(OMNI_JUDGE / 'tokenizer.json'))
    config = json.loads(raw_tok.to_str())
    for kind in ('pre_tokenizer', 'decoder'):
        if '"ByteLevel"' not in json.dumps(config[kind]):
            raise ValueError(f'Omni-Judge tokenizer is missing ByteLevel {kind}')
    probe = '## Student Final Answer\n4\n\n## Equivalence Judgement\nTRUE\n\n## Justification\nCorrect.'
    decoded = raw_tok.decode(raw_tok.encode(probe, add_special_tokens=False).ids)
    if decoded != probe or tok.parse_response(decoded)['judgement'] != 'TRUE':
        raise ValueError('Omni-Judge ByteLevel round-trip or report parser failed')
    return tok, raw_tok


@torch.inference_mode()
def judge_omni(items, policy_records, out_dir):
    pending = [(policy, rec) for policy, records in policy_records.items() for rec in records
               if rec['grade'] in ('no_box', 'unparsed') and rec['final_output']]
    if not pending:
        return []
    from transformers import AutoModelForCausalLM

    by_id = {item['id']: item for item in items}
    tok, raw_tok = omni_tokenizers()
    eos_id = raw_tok.token_to_id('<|end_of_text|>')
    eot_id = raw_tok.token_to_id('<|eot_id|>')
    pad_id = raw_tok.token_to_id('<|finetune_right_pad_id|>') or eos_id
    model = AutoModelForCausalLM.from_pretrained(
        OMNI_JUDGE, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, local_files_only=True,
    ).eval()
    eos = [eos_id, eot_id]
    scored = []
    for start in range(0, len(pending), 4):
        batch = pending[start:start + 4]
        prompts = [
            tok.get_context(by_id[rec['id']]['question'], str(rec['gold']), rec['final_output'])
            for _, rec in batch
        ]
        encoded = [raw_tok.encode(p, add_special_tokens=False).ids for p in prompts]
        width = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long, device=model.device)
        attention_mask = torch.zeros((len(encoded), width), dtype=torch.long, device=model.device)
        for bi, seq in enumerate(encoded):
            input_ids[bi, width - len(seq):] = torch.tensor(seq, dtype=torch.long, device=model.device)
            attention_mask[bi, width - len(seq):] = 1
        ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=300,
                             do_sample=False, eos_token_id=eos, pad_token_id=pad_id)
        responses = []
        for row in ids[:, width:].tolist():
            cut = min((row.index(t) for t in eos if t in row), default=len(row))
            responses.append(raw_tok.decode(row[:cut], skip_special_tokens=True))
        for (policy, rec), response in zip(batch, responses):
            judgement = tok.parse_response('## Student Final Answer\n' + response)['judgement']
            if judgement not in ('TRUE', 'FALSE'):
                judgement = None
            rec.update(correct=judgement == 'TRUE', grade=f'omni_judge_{judgement or "unresolved"}')
            scored.append(dict(policy=policy, id=rec['id'], judgement=judgement, output=response))
    jsonl(out_dir / 'omni_judge_scores.jsonl', scored)
    if not any(row['judgement'] for row in scored):
        raise RuntimeError('Omni-Judge returned unresolved for every candidate')
    return scored


def probability_distance(a, b):
    tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1) / 2
    if not torch.isfinite(tv).all():
        raise RuntimeError(f'Non-finite Dory replay TV={tv}')
    return dict(max_tv=float(tv.max()), mean_tv=float(tv.mean()))


@torch.inference_mode()
def serial_trace(engine, prompt, continuation, policy):
    device = engine.device
    width = len(prompt)
    cache = SeparateKVCache(1, width + len(continuation), engine.cfg.num_key_value_heads,
                            engine.cfg.head_dim, engine.dtype, device)
    positions = torch.arange(cache.capacity, device=device)
    input_h = engine.run_input_block_cached(torch.tensor([prompt], device=device), positions[:width], cache, width)
    state = input_h
    for loop in range(4):
        slot = loop if policy == 'native_per' else 0
        state = engine.run_recurrent_step_cached(state, input_h, positions[:width], cache, width, slot, slot, slot)
    output = engine.run_output_block_cached(state, positions[:width], cache, width)
    logits = [engine.compute_logits(output[:, -1])[0]]
    pending = []
    for col, token in enumerate(continuation[:-1], start=width):
        pos = positions[col:col + 1]
        current = engine.run_input_block_cached(torch.tensor([[token]], device=device), pos, cache, col + 1)
        state = current
        if policy in ('native_last', 'native_per'):
            for loop in range(4):
                slot = loop if policy == 'native_per' else 0
                state = engine.run_recurrent_step_cached(state, current, pos, cache, col + 1, slot, slot, slot)
        else:
            updated = []
            for old_col, old_input, old_state, depth in pending:
                old_pos = positions[old_col:old_col + 1]
                old_state = engine.run_recurrent_step_cached(
                    old_state, old_input, old_pos, cache, old_col + 1, 0, 0, 0,
                )
                if policy == 'lb_progress' or (policy == 'lb_o4' and depth == 3):
                    engine.run_output_block_cached(old_state, old_pos, cache, old_col + 1)
                if depth < 3:
                    updated.append((old_col, old_input, old_state, depth + 1))
            state = engine.run_recurrent_step_cached(state, current, pos, cache, col + 1, 0, 0, 0)
            pending = updated + [(col, current, state, 1)]
        output = engine.run_output_block_cached(state, pos, cache, col + 1)
        logits.append(engine.compute_logits(output[:, 0])[0])
    return torch.stack(logits)


@torch.inference_mode()
def validate(engine, tok, *, strict):
    prompts = [format_chat(tok, 'What is 17 times 23?'),
               format_chat(tok, 'Add the whole numbers 1 and 2 and explain the reasoning.')]
    continuation = tok.encode(' The answer to the question is computed by arithmetic.', add_special_tokens=False)[:8]
    device = engine.device
    replay = torch.tensor(continuation, device=device)
    checks = {}
    for policy in POLICIES:
        trace = []
        generate_batch(engine, prompts, policy, max_context=4096, max_new_tokens=len(replay),
                       fixed_tokens=replay.expand(len(prompts), -1), trace=trace, prefill_chunk=16)
        logits = torch.stack(trace)
        stats = [probability_distance(logits[:, idx], serial_trace(engine, prompt, continuation, policy))
                 for idx, prompt in enumerate(prompts)]
        checks[policy] = stats
        if strict and max(arm['max_tv'] for arm in stats) > .002:
            raise RuntimeError(f'FP32 replay mismatch for {policy}: {stats}')
        print(f'[replay {engine.dtype}] {policy} {stats}', flush=True)
        if policy == 'native_per':
            full = torch.tensor([prompts[0] + continuation[:-1]], device=device)
            dense = engine.forward_dense(full, num_loops=4)[0, -len(replay):]
            checks['native_per_vs_dense'] = probability_distance(logits[:, 0], dense)
            if strict and checks['native_per_vs_dense']['max_tv'] > .002:
                raise RuntimeError(f'FP32 replay disagrees with native dense: {checks}')
    return checks


def _paged_parity_prompts(tok):
    base_unit = 'Consider place values and intermediate steps carefully when multiplying or adding integers. '
    long_p = format_chat(tok, (base_unit * 170) + 'Add 17 and 23.')
    mid_p = format_chat(tok, (base_unit * 145) + 'Add 17 and 23.')
    short_p = format_chat(tok, 'What is 2 + 2?')
    continuation = tok.encode(' Okay, let us carefully compute the sum step by step right now.', add_special_tokens=False)[:10]
    return short_p, mid_p, long_p, continuation


@torch.inference_mode()
def validate_paged(weights: CompiledDoryWeights, tok, fp32_refs, short_p, mid_p, long_p, continuation):
    """Verify FA2 PagedDoryRunner across SWA ring wraparound (>1792 tokens) and continuous admission."""
    checks = {}
    for policy in POLICIES:
        runner = PagedDoryRunner(weights, policy, max_active=4)
        traces = {}
        runner.generate_all([long_p], max_context=4096, max_new_tokens=len(continuation),
                            fixed_tokens=[continuation], trace_out=traces)
        got = torch.stack(traces[0])
        stat = probability_distance(got, fp32_refs[policy])
        if stat['max_tv'] > 0.15 or stat['mean_tv'] > 0.04:
            raise RuntimeError(f'PagedDory BF16 parity mismatch across SWA boundary for {policy}: {stat}')
        del runner
        gc.collect()
        torch.cuda.empty_cache()

        # Test dynamic continuous slot admission: short prompt finishes at step 3, freeing slot for mid_p!
        if policy in ('native_last', 'lb_progress', 'lb_o4'):
            runner_cb = PagedDoryRunner(weights, policy, max_active=2)
            tr_cb = {}
            runner_cb.generate_all([short_p, long_p, mid_p], max_context=4096, max_new_tokens=len(continuation),
                                   fixed_tokens=[continuation[:3], continuation, continuation], trace_out=tr_cb)
            alone = {}
            runner_cb.generate_all([mid_p], max_context=4096, max_new_tokens=len(continuation),
                                   fixed_tokens=[continuation], trace_out=alone)
            cb_stat = probability_distance(torch.stack(tr_cb[2]), torch.stack(alone[0]))
            if cb_stat['max_tv'] > 0.18 or cb_stat['mean_tv'] > 0.06:
                raise RuntimeError(f'Continuous batching mismatch for {policy}: {cb_stat}')
            stat['continuous_refill_max_tv'] = cb_stat['max_tv']
            del runner_cb
            gc.collect()
            torch.cuda.empty_cache()
        checks[policy] = stat
        print(f'[paged bf16 parity] {policy:12s} {stat}', flush=True)
    return checks


def measure(weights: CompiledDoryWeights, tok, prompts, batches, lengths, steps):
    measurements = []
    continuation = tok.encode(' Here is the reasoning and solution.' * (steps + 1), add_special_tokens=False)[:steps + 1]
    warm_cont = continuation[:6]
    for context in lengths:
        for batch in batches:
            context_prompts = [
                (p * ((context + len(p) - 1) // len(p)))[:context]
                for p in prompts[:batch]
            ]
            if len(context_prompts) != batch:
                raise ValueError(f'Need {batch} prompts to measure TPOT')
            timings = {}
            for policy in ('native_last', 'lb_o1', 'lb_o4', 'lb_progress'):
                runner = PagedDoryRunner(weights, policy, max_active=batch)
                # Warm up torch.compile + FA2 before timing steady-state 32-step decode.
                runner.generate_all(context_prompts, max_context=context + steps + 2, max_new_tokens=len(warm_cont),
                                    fixed_tokens=[warm_cont] * batch)
                torch.cuda.reset_peak_memory_stats(weights.device)
                _, timing = runner.generate_all(context_prompts, max_context=context + steps + 2,
                                                max_new_tokens=len(continuation), fixed_tokens=[continuation] * batch)
                if timing['steps'] != steps:
                    raise RuntimeError(f'Expected {steps} timed steps, got {timing["steps"]}')
                timings[policy] = timing
                del runner
                gc.collect()
                torch.cuda.empty_cache()
            for stat in timings.values():
                stat['speedup_vs_native_last'] = timings['native_last']['tpot_ms'] / stat['tpot_ms']
            measurements.append(dict(context=context, batch_size=batch, policies=timings))
            print(f'[TPOT PagedDory] {context=} {batch=} {timings}', flush=True)
    return measurements


def recover_predictions(path):
    records = {}
    if not path.exists():
        return records
    with path.open('rb+') as stream:
        offset = 0
        for line in stream:
            if not line.endswith(b'\n'):
                stream.seek(offset)
                stream.truncate()
                break
            row = json.loads(line)
            if row['id'] in records:
                raise ValueError(f'Duplicate prediction in {path}: {row["id"]}')
            records[row['id']] = row
            offset += len(line)
    return records


def eval_items(weights: CompiledDoryWeights, tok, output, name, data, policy, batch_size, max_new_tokens, shard,
               reserve_gib, loop_depth=4, refresh='all'):
    score_bbeh = bbeh_grader() if name == 'bbeh' else None
    path = output / f'{name}.{policy}.{shard}.jsonl'
    records = recover_predictions(path)
    if not records.keys() <= {r['id'] for r in data}:
        raise ValueError(f'Output shard contains IDs outside the requested split: {path}')
    if any(r['id'] in records and records[r['id']]['seed'] != r['seed'] for r in data):
        raise ValueError(f'Output shard contains mismatched seeds: {path}')
    outstanding = [r for r in data if r['id'] not in records]
    if not outstanding:
        return list(records.values()), None
    reason_end = tok.convert_tokens_to_ids('</think>')
    if tok.encode('</think>', add_special_tokens=False) != [reason_end]:
        raise ValueError('Dory tokenizer does not encode the reasoning delimiter as one token')
    reasoning_cap = REASONING if max_new_tokens >= REASONING + 8192 else None
    runner = PagedDoryRunner(weights, policy, max_active=batch_size, reserve_gib=reserve_gib,
                            loop_depth=loop_depth, refresh=refresh)
    t_eval = time.monotonic()

    def on_finish(orig_idx, generation):
        row = outstanding[orig_idx]
        records[row['id']] = grade_generation(tok, name, row, generation, score_bbeh)
        done_n = len(records)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(records[row['id']], ensure_ascii=False) + '\n')
        if done_n % 5 == 0 or done_n == len(data):
            elapsed = time.monotonic() - t_eval
            acc_now = 100.0 * sum(r['correct'] for r in records.values()) / done_n
            med_tok = float(np.median([r['completion_tokens'] for r in records.values()]))
            eos_n = sum(r['eos'] for r in records.values())
            print(f'[{shard}] {name} {policy} {done_n}/{len(data)} acc={acc_now:.1f}% eos={eos_n} '
                  f'med_tok={med_tok:.0f} elapsed={elapsed:.1f}s max_active={batch_size}', flush=True)

    torch.cuda.reset_peak_memory_stats(weights.device)
    _, stats = runner.generate_all(
        [r['prompt'] for r in outstanding], max_context=CONTEXT, max_new_tokens=max_new_tokens,
        reasoning_cap=reasoning_cap, reason_end=reason_end, seeds=[r['seed'] for r in outstanding],
        on_finish=on_finish,
    )
    print(f'[{shard}] DONE {name} {policy}: {len(records)}/{len(data)} '
          f'tok/s={stats["tokens_per_second"]:.1f} peak={stats["peak_mib"]:.0f}MiB time={stats["elapsed_seconds"]:.1f}s', flush=True)
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    return list(records.values()), stats


def summary(records):
    return dict(total=len(records), correct=sum(r['correct'] for r in records),
                acc_pp=100 * np.mean([r['correct'] for r in records]),
                eos=sum(r['eos'] for r in records), forced_thinking_stop=sum(r['forced_thinking_stop'] for r in records),
                mean_new_tokens=float(np.mean([r['completion_tokens'] for r in records])),
                median_new_tokens=float(np.median([r['completion_tokens'] for r in records])),
                grading=dict(Counter(r['grade'] for r in records)))


def calibrate(weights, tok, items, args, loop_depth=4, refresh='all'):
    """Measure decode on the same long KV shapes for every candidate."""
    candidates = []
    prompts = [row['prompt'] for row in items]
    continuation = tok.encode(' Consider the solution carefully.' * args.steps, add_special_tokens=False)[:args.steps + 1]
    for policy in args.policies.split(','):
        for size in sorted(set(args.batches)):
            entry = dict(policy=policy, batch_size=size, trials=[])
            runner = None
            try:
                free, total = torch.cuda.mem_get_info(weights.device)
                runner = PagedDoryRunner(weights, policy, max_active=size, reserve_gib=args.reserve_gib,
                                        loop_depth=loop_depth, refresh=refresh)
                for context in args.contexts:
                    pages = (context + len(continuation) + BLOCK_SIZE - 1) // BLOCK_SIZE
                    if runner.pool.max_full_blocks < size * pages:
                        raise torch.cuda.OutOfMemoryError(f'KV pages cannot hold {size} requests of {context} tokens')
                    probe = [(p * ((context + len(p) - 1)//len(p)))[:context] for p in prompts[:size]]
                    if len(probe) != size:
                        raise ValueError(f'Need {size} calibration prompts')
                    runner.generate_all(probe, max_context=context + 8, max_new_tokens=4,
                                        fixed_tokens=[continuation[:4]] * size)
                    torch.cuda.reset_peak_memory_stats(weights.device)
                    _, stats = runner.generate_all(probe, max_context=context + len(continuation) + 1,
                                                  max_new_tokens=len(continuation), fixed_tokens=[continuation] * size)
                    entry['trials'].append(dict(context=context, **stats))
                entry.update(status='ok', device_total_mib=total // 2**20, free_mib=free // 2**20,
                             peak_mib=max(t['peak_reserved_mib'] for t in entry['trials']),
                             tokens_per_second=min(t['tokens_per_second'] for t in entry['trials']))
            except torch.cuda.OutOfMemoryError as exc:
                entry.update(status='oom', message=str(exc).splitlines()[0])
            finally:
                del runner
                gc.collect()
                torch.cuda.empty_cache()
            candidates.append(entry)
            print(json.dumps(entry), flush=True)
    report = dict(status='COMPLETE', utc=utc(), code=revision(), model=str(args.model),
                  gpu=torch.cuda.get_device_name(weights.device), reserve_gib=args.reserve_gib,
                  loop_depth=loop_depth, refresh=refresh, candidates=candidates)
    write(args.out / 'PROFILE.json', report)
    return report


def select_items(items, plan):
    if 'item_ids' not in plan:
        return items
    ids = set(plan['item_ids'])
    selected = [row for row in items if row['id'] in ids]
    if len(selected) != len(ids):
        raise ValueError('Plan contains unknown question IDs')
    return selected


def collect(args, plan):
    name, policies, shard_count = plan['benchmark'], plan['policies'], plan['shards']
    datasets = load_benchmarks([name])
    items = select_items(datasets[name], plan)
    ids = {r['id'] for r in items}
    if len(ids) != plan['rows']:
        raise ValueError('Plan row count disagrees with benchmark')
    by_policy, shards = {}, []
    for policy in policies:
        stems = [args.out/f'{name}.{policy}.{rank}' for rank in range(shard_count)]
        records, receipts = load_shards(stems,plan,ids)
        shards.extend(receipts)
        by_policy[policy] = records
    if name == 'omni_math':
        judge_omni(items, by_policy, args.out)
    out = dict(status='COMPLETE', schema='dory_loopbehind_v1', utc=utc(), model=plan['model'],
               code=plan['code'], context_limit=CONTEXT, reasoning_limit=REASONING,
               max_new_tokens=plan['cap'], temperature=1.0, top_p=0.95, top_k=0, new_trainings=0,
               base_seed=plan.get('seed', SEED), loop_depth=plan.get('loop_depth', 4),
               refresh=plan.get('refresh', 'all'), num_shards=shard_count, shards=shards,
               results={name: {p: summary(r) for p,r in by_policy.items()}},
               tpot=read(args.timing_file)['results'] if args.timing_file else [])
    write(args.out / 'RESULTS.json', out)
    write(args.out / 'COMPLETE.json', dict(status='COMPLETE', utc=out['utc']))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('data-check','smoke','calibrate','timing','shard','collect'))
    cli.add_argument('--out', type=Path, default=ROOT/'artifacts/dory_loopbehind')
    cli.add_argument('--model', type=Path, default=MODEL_DIR)
    cli.add_argument('--benchmarks', default='bbeh')
    cli.add_argument('--policies', default=','.join(POLICIES))
    cli.add_argument('--batch-size', type=int, default=4)
    cli.add_argument('--batches', type=int, nargs='+', default=[8, 16, 24, 32])
    cli.add_argument('--contexts', type=int, nargs='+', default=[8192, 16384])
    cli.add_argument('--steps', type=int, default=16)
    cli.add_argument('--reserve-gib', type=float, default=8.0)
    cli.add_argument('--cap', type=int, default=CONTEXT)
    cli.add_argument('--smoke-n', type=int, default=2)
    cli.add_argument('--shard', type=int, default=0)
    cli.add_argument('--plan', type=Path)
    cli.add_argument('--timing-file', type=Path)
    args = cli.parse_args(argv)
    names, policies = args.benchmarks.split(','), args.policies.split(',')
    if min(args.batch_size,args.smoke_n,args.steps,*args.batches,*args.contexts) < 1 or not 0 < args.cap <= CONTEXT:
        cli.error('Positive batches, lengths and steps are required within the context limit')
    if not 0 < args.reserve_gib or max(args.contexts) + args.steps + 2 > CONTEXT:
        cli.error('Invalid workspace reserve or profiling context')
    if not set(names) <= BENCHMARKS.keys() or not set(policies) <= set(POLICIES):
        cli.error('Invalid benchmark or policy')
    plan = read(args.plan) if args.plan else None
    if args.stage in ('shard', 'collect') and plan is None:
        cli.error('--plan is required for a shard or collection')
    if plan is not None and revision() != plan['code']:
        cli.error('The checkout changed since this plan was submitted')
    if args.stage == 'collect':
        collect(args, plan)
        return
    if args.stage == 'shard':
        if not 0 <= args.shard < plan['shards'] or len(policies)!=1 or policies[0] not in plan['policies']:
            cli.error('Select one policy and a rank present in the plan')
        names = [plan['benchmark']]
        args.model, args.cap, args.reserve_gib = Path(plan['model']), plan['cap'], plan['reserve_gib']
    datasets = load_benchmarks(names)
    if args.stage == 'data-check':
        if 'bbeh' in names:
            assert bbeh_grader()('The answer is: 7.', '7')
        print({name: len(items) for name,items in datasets.items()})
        return
    args.out.mkdir(parents=True, exist_ok=True)
    tok = load_dory_tokenizer(args.model)
    checks, fp32_refs = {}, None
    if args.stage == 'smoke':
        torch.set_float32_matmul_precision('highest')
        reference = DoryEngine(args.model, max_rope_pos=4096, dtype=torch.float32)
        checks['fp32'] = validate(reference, tok, strict=True)
        short_p, mid_p, long_p, cont_p = _paged_parity_prompts(tok)
        fp32_refs = {p: serial_trace(reference, long_p, cont_p, p) for p in POLICIES}
        del reference
        torch.cuda.empty_cache()
    engine = DoryEngine(args.model, max_rope_pos=CONTEXT)
    prepared = {name: prepare(tok, name, datasets[name], plan.get('seed', SEED) if plan else SEED)
                for name in names}
    if args.stage == 'smoke':
        checks['bf16_dense'] = validate(engine, tok, strict=False)
        weights_check = CompiledDoryWeights(engine, compile_ops=True, free_unpacked=False)
        checks['bf16_paged'] = validate_paged(weights_check,tok,fp32_refs,short_p,mid_p,long_p,cont_p)
        del weights_check, fp32_refs
        gc.collect()
        torch.cuda.empty_cache()
    weights = CompiledDoryWeights(engine, compile_ops=True, free_unpacked=True)
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    if args.stage == 'calibrate':
        calibrate(weights,tok,prepared[names[0]],args)
        return
    if args.stage == 'timing':
        prompts = [r['prompt'] for name in names for r in prepared[name]]
        data = measure(weights, tok, prompts, sorted(set(args.batches)), args.contexts, args.steps)
        write(args.out/'TPOT.json', dict(utc=utc(),code=revision(),results=data))
        return
    results = {}
    for name in names:
        items = prepared[name]
        if args.stage == 'smoke':
            pool = sorted(items,key=lambda row: len(row['prompt']))
            picks = np.linspace(0,len(pool)-1,min(len(pool),args.smoke_n),dtype=int)
            subset = [pool[i] for i in picks]
        else:
            subset = select_items(items, plan)[args.shard::plan['shards']]
        results[name] = {}
        for policy in policies:
            rank = 'smoke' if args.stage == 'smoke' else str(args.shard)
            records, stats = eval_items(weights,tok,args.out,name,subset,policy,args.batch_size,args.cap,
                                        rank,args.reserve_gib,
                                        plan.get('loop_depth', 4) if plan else 4,
                                        plan.get('refresh', 'all') if plan else 'all')
            results[name][policy] = summary(records)
            if args.stage == 'shard':
                write(args.out/f'{name}.{policy}.{rank}.COMPLETE.json',
                      dict(status='COMPLETE',utc=utc(),config=plan,rows=len(records),actual_batch=args.batch_size,
                           benchmark=name,policy=policy,rank=args.shard,gpu=torch.cuda.get_device_name(),stats=stats))
    if args.stage == 'smoke':
        write(args.out/'SMOKE.json',dict(status='COMPLETE',utc=utc(),code=revision(),
                                          model=str(args.model),gpu=torch.cuda.get_device_name(),
                                          cap=args.cap,parity=checks,results=results))


if __name__ == '__main__':
    main()
