"""Stage 2: Compare K1, Shrink K2, Staircase K3 (1/3), and official TFLT K2/K3 on 512-item multi-hop QA panels."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import re
import string
import subprocess
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from scripts.common import ROOT, jsonl, read, revision, rows, utc, write
from scripts.report.append_results import BEIJING, publish, table
from scripts.workflow import check_checkout, submit_stage


NAME = 'qa_tflt_shrink'
ENTRY = Path('runs') / NAME / 'main.py'
OUT = Path('artifacts') / NAME
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))
BASE = read(ROOT / PROTOCOL['base_protocol'])
DATA_DIR = ROOT / PROTOCOL['data_dir']
FILES = dict(hotpotqa='hotpotqa.jsonl.gz', **{'2wiki': '2wiki.jsonl.gz', 'musique': 'musique.jsonl.gz'})


POLAR = {'yes', 'no', 'noanswer'}


def _normalized(text: str) -> list[str]:
    words = text.lower().translate(str.maketrans('', '', string.punctuation))
    return re.sub(r'\b(a|an|the)\b', ' ', words).split()


def qa_score(response: str, row: dict) -> dict:
    """Polar-guarded Strict EM and token F1 matching the frozen multi-hop QA evaluation protocol."""
    golds = [row['answer'], *row.get('aliases', [])]
    pred = _normalized(response)
    truths = [_normalized(g) for g in golds]
    a = ' '.join(pred)
    gold_norms = [' '.join(t) for t in truths]
    if a not in gold_norms and (a in POLAR or any(g in POLAR for g in gold_norms)):
        return dict(em=False, f1=0.0)
    overlap = [sum((Counter(pred) & Counter(t)).values()) for t in truths]
    f1 = max(2 * n / max(1, len(pred) + len(t)) for n, t in zip(overlap, truths, strict=True))
    return dict(em=any(pred == t for t in truths), f1=f1)


def is_polar_row(row: dict) -> bool:
    return ' '.join(_normalized(row['answer'])) in POLAR


def read_qa_panel(benchmark: str) -> list[dict]:
    path = DATA_DIR / FILES[benchmark]
    with gzip.open(path, 'rt', encoding='utf-8') as src:
        items = [json.loads(line) for line in src if line.strip()]
    for row in items:
        row.setdefault('source', benchmark)
        row.setdefault('aliases', [])
    return items


def model_cfg(model_key: str, benchmark: str) -> dict:
    base_m = BASE['models'][model_key]
    ov = PROTOCOL['model_overrides'][model_key]
    dec = dict(base_m['decoding'])
    return dict(
        model=base_m['model'],
        layers=base_m['layers'],
        decoding=dec,
        second_starts=base_m['second_starts'],
        fixed_template_date=base_m.get('fixed_template_date'),
        step_size=0.5,
        staircase3_route=ov['staircase3_route'],
        staircase3_steps=ov['staircase3_steps'],
        tflt_window=ov['tflt_window'],
        tflt_beta=PROTOCOL['tflt_beta'],
        max_slots=ov['max_slots'][benchmark],
    )


def load_qa_model(cfg: dict, items: list[dict], *, existing=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from runs.qwen06b_loopbehind import evaluate

    if existing is None:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 CUDA device is required')
        path = ROOT / cfg['model']['path']
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        ).to('cuda').eval().requires_grad_(False)
        if len(model.model.layers) != cfg['layers']['coda'][1]:
            raise ValueError(f"Layer count mismatch for {cfg['model']['repo']}")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    else:
        model, tok = existing
    packed = [evaluate.pack(row, tok, cfg['decoding']) for row in items]
    return model, tok, packed


def ensure_watcher():
    from scripts import queue

    identity = queue.STATE / 'watcher.json'
    if identity.is_file() and queue.alive(read(identity)):
        return
    queue.STATE.mkdir(parents=True, exist_ok=True)
    with (queue.STATE / 'watcher.log').open('ab') as log:
        subprocess.Popen(
            [sys.executable, '-u', '-m', 'scripts.queue', 'watch'],
            cwd=ROOT, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )


def schedule(stage: str, suffix: str, args=(), **spec):
    return submit_stage(ENTRY, f'{NAME}.{suffix}', stage, args, **spec)


def run_smoke(model_key: str, arms_csv: str, benchmarks_csv: str):
    import torch
    from runs.math_tflt_shrink.engine import verify_model_smoke

    t0 = time.monotonic()
    arms = tuple(a for a in arms_csv.split(',') if a)
    benchmarks = [b for b in benchmarks_csv.split(',') if b]
    loaded = None
    reports = {}
    for b in benchmarks:
        cfg = model_cfg(model_key, b)
        items = read_qa_panel(b)
        probe_items = [items[0], items[len(items) // 2], items[-1]]
        model, tok, packed = load_qa_model(cfg, probe_items, existing=loaded)
        loaded = (model, tok)
        reports[b] = verify_model_smoke(model, tok, packed, cfg, arms)
        print(f'[smoke {model_key} {b}] PASS: {reports[b]}', flush=True)
    out = ROOT / OUT / model_key / 'SMOKE.json'
    write(out, dict(
        status='COMPLETE', parity_status='PASS', utc=utc(), code=revision(),
        model=model_key, gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__, arms=list(arms), benchmarks=reports,
        peak_mib=round(torch.cuda.max_memory_reserved() / 2**20),
        elapsed_seconds=time.monotonic() - t0,
    ))
    print(f'[smoke DONE] {out}', flush=True)


def run_shard(model_key: str, benchmark: str, arm: str, rank: int, total_shards: int):
    import torch
    from runs.math_tflt_shrink.engine import generate_continuous_with_fallback

    t0 = time.monotonic()
    cfg = model_cfg(model_key, benchmark)
    all_items = read_qa_panel(benchmark)
    shard_items = all_items[rank::total_shards]
    pred_dir = ROOT / OUT / 'predictions' / model_key / benchmark / arm
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = pred_dir / f'{rank}.jsonl'
    out_complete = pred_dir / f'{rank}.COMPLETE.json'

    existing = {}
    if out_jsonl.is_file():
        for r in rows(out_jsonl):
            existing[r['id']] = r
    todo = [r for r in shard_items if r['id'] not in existing]

    if todo:
        model, tok, packed = load_qa_model(cfg, todo)
        torch.cuda.reset_peak_memory_stats()
        max_slots = int(cfg['max_slots'])
        new_recs = generate_continuous_with_fallback(
            model, tok, packed, cfg, arm, max_slots=max_slots, scorer=qa_score,
        )
        for r in new_recs:
            existing[r['id']] = r
        peak_mib = round(torch.cuda.max_memory_reserved() / 2**20)
        gpu_name = torch.cuda.get_device_name(0)
    else:
        peak_mib = 0
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cached'

    ordered = [existing[r['id']] for r in shard_items]
    jsonl(out_jsonl, ordered)
    elapsed = time.monotonic() - t0
    em = 100.0 * sum(bool(r['em']) for r in ordered) / len(ordered)
    f1 = 100.0 * float(np.mean([float(r.get('f1') or 0.0) for r in ordered]))
    write(out_complete, dict(
        status='COMPLETE', utc=utc(), code=revision(),
        model=model_key, benchmark=benchmark, arm=arm, rank=rank, shards=total_shards,
        rows=len(ordered), correct=sum(bool(r['em']) for r in ordered), em=em, f1=f1,
        max_slots=int(cfg['max_slots']), peak_mib=peak_mib, gpu=gpu_name,
        elapsed_seconds=elapsed,
    ))
    print(f'[shard DONE] {model_key}.{benchmark}.{arm}.{rank}: EM={em:.2f}% F1={f1:.2f}% '
          f'time={elapsed:.1f}s peak={peak_mib}MiB', flush=True)


def collect_and_report(models_csv: str, benchmarks_csv: str):
    models = [m for m in models_csv.split(',') if m]
    benchmarks = [b for b in benchmarks_csv.split(',') if b]
    all_arms = list(PROTOCOL['arms'])
    shards = int(PROTOCOL['shards'])
    out_root = ROOT / OUT

    summary = {}
    total_gpu_s = 0.0
    for m in models:
        summary[m] = {}
        for b in benchmarks:
            items = read_qa_panel(b)
            expected_ids = [r['id'] for r in items]
            polar_mask = np.array([is_polar_row(r) for r in items], dtype=bool)
            arms_out = {}
            em_vecs = {}
            for arm in all_arms:
                pred_dir = out_root / 'predictions' / m / b / arm
                by_id = {}
                for r_i in range(shards):
                    c = read(pred_dir / f'{r_i}.COMPLETE.json')
                    assert c.get('status') == 'COMPLETE', f'Incomplete {pred_dir}/{r_i}'
                    total_gpu_s += float(c.get('elapsed_seconds', 0.0))
                    for rec in rows(pred_dir / f'{r_i}.jsonl'):
                        by_id[rec['id']] = rec
                assert set(by_id.keys()) == set(expected_ids), f'ID mismatch for {m}.{b}.{arm}'
                recs = [by_id[i] for i in expected_ids]

                n = len(recs)
                em_arr = np.array([int(bool(r['em'])) for r in recs], dtype=np.int8)
                f1_arr = np.array([float(r.get('f1') or 0.0) for r in recs], dtype=np.float64)
                yn_em = float(em_arr[polar_mask].mean() * 100.0) if polar_mask.any() else None
                non_yn_em = float(em_arr[~polar_mask].mean() * 100.0) if (~polar_mask).any() else None
                arms_out[arm] = dict(
                    rows=n,
                    correct=int(em_arr.sum()),
                    em=float(em_arr.mean() * 100.0),
                    f1=float(f1_arr.mean() * 100.0),
                    yes_no_count=int(polar_mask.sum()),
                    yes_no_em=yn_em,
                    non_yes_no_em=non_yn_em,
                    truncated=sum(bool(r.get('truncated')) for r in recs),
                    repetitions=sum(bool(r.get('repetition_stop')) for r in recs),
                    thinking_unfinished=sum(bool(r.get('thinking_unfinished')) for r in recs),
                    mean_generated_tokens=float(np.mean([r['generated_tokens'] for r in recs])),
                )
                em_vecs[arm] = em_arr

            rng = np.random.default_rng(int(PROTOCOL['bootstrap_seed']))
            draws = rng.integers(len(items), size=(int(PROTOCOL['bootstrap_draws']), len(items)))
            paired = {}
            for left, right in [
                ('staircase3', 'k1'), ('staircase3', 'shrunk'),
                ('staircase3', 'tflt2'), ('staircase3', 'tflt3'),
                ('shrunk', 'k1'), ('tflt2', 'k1'), ('tflt3', 'k1'),
            ]:
                d = em_vecs[left] - em_vecs[right]
                paired[f'{left}_minus_{right}'] = dict(
                    delta_pp=float(d.mean() * 100.0),
                    ci95_pp=np.quantile(d[draws].mean(axis=1) * 100.0, [0.025, 0.975]).tolist(),
                    improved=int((d > 0).sum()),
                    worsened=int((d < 0).sum()),
                )
            summary[m][b] = dict(arms=arms_out, paired=paired)

    now_utc = utc()
    res = dict(
        status='COMPLETE', schema='qa_tflt_shrink_v1', utc=now_utc, code=revision(),
        models=models, benchmarks=benchmarks, arms=all_arms,
        gpu_seconds=total_gpu_s, protocol=PROTOCOL, results=summary,
    )
    write(out_root / 'RESULTS.json', res)
    write(out_root / 'COMPLETE.json', dict(status='COMPLETE', utc=now_utc, code=res['code'], results_file='RESULTS.json'))

    when = datetime.fromisoformat(now_utc).astimezone(BEIJING)
    parts = [
        f"Training-Free 最强阶梯缩减 `Staircase K3 (1/3)` 与官方作者实现 `TFLT (block_anchored, β=0.5)` 多跳 QA 512 题主表对照（commit `{res['code'][:7]}`）。"
        f"新增训练 0 步，总评测耗时 {total_gpu_s/3600:.2f} GPU·h。"
        f"Qwen3 Thinking（context_limit=32768, temp=0.6, top_p=0.95, top_k=20, seed=20260928），最长优先动态槽位补题，Strict EM + 5,000 次配对 bootstrap。"
    ]
    for b in benchmarks:
        n_b = len(read_qa_panel(b))
        m_rows = []
        for m in models:
            name = BASE['models'][m]['model']['repo'].split('/')[-1]
            g = summary[m][b]['arms']
            p = summary[m][b]['paired']
            m_rows.append(
                [name]
                + [f"{g[a]['em']:.2f} ({g[a]['repetitions']}r)" for a in all_arms]
                + [f"{p['staircase3_minus_k1']['delta_pp']:+.2f}", f"{p['staircase3_minus_tflt3']['delta_pp']:+.2f}"]
            )
        parts.append(f"**{b}**（{n_b} 题，Strict EM %，括号为复读停止次数）：\n\n" +
                     table(['模型', 'K1', 'Shrink K2', 'Staircase K3', 'TFLT K2', 'TFLT K3', 'S3−K1', 'S3−TFLT3'], m_rows))

    c_rows = []
    for m in models:
        name = BASE['models'][m]['model']['repo'].split('/')[-1]
        for b in benchmarks:
            for key in ('staircase3_minus_k1', 'staircase3_minus_shrunk', 'staircase3_minus_tflt2',
                        'staircase3_minus_tflt3', 'tflt3_minus_k1'):
                v = summary[m][b]['paired'][key]
                c_rows.append([name, b, key, f"{v['delta_pp']:+.2f}",
                               f"[{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]",
                               f"{v['improved']}/{v['worsened']}"])
    parts.append('关键配对对比（95% CI pp）：\n\n' + table(['模型', '基准', '对比', '差值 pp', '95% CI pp', '改对/改错'], c_rows))

    snippet = f"## {when:%m-%d %H:%M:%S} {NAME}\n\n" + '\n\n'.join(parts) + f"\n\n原始结果位于 `{OUT.as_posix()}`。\n"
    (out_root / 'REPORT.md').write_text(snippet, encoding='utf-8')
    publish(out_root, NAME, when, snippet)
    print(f'[report DONE] {out_root / "REPORT.md"}', flush=True)


def submit(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    cli.add_argument('--models', nargs='*', default=list(PROTOCOL['default_models']))
    cli.add_argument('--benchmarks', nargs='*', default=list(PROTOCOL['benchmarks']))
    cli.add_argument('--after', nargs='*', default=[])
    args = cli.parse_args(argv)

    gpus = args.gpus
    if min(gpus) < 0 or len(gpus) != len(set(gpus)):
        cli.error('GPU indices must be distinct and nonnegative')
    code = revision()
    ensure_watcher()

    shards = int(PROTOCOL['shards'])
    all_arms = list(PROTOCOL['arms'])
    shard_ids = []
    smoke_ids = {}

    for m in args.models:
        smoke_id = schedule(
            'smoke', f'{m}.smoke', [m, ','.join(all_arms), ','.join(args.benchmarks)],
            code=code, priority=85, gpu_count=1, gpu_indices=gpus, max_retries=0,
            after=list(args.after), complete=OUT / m / 'SMOKE.json',
        )
        smoke_ids[m] = smoke_id

        model_prio = dict(qwen8b=72, qwen4b=70, qwen17b=68).get(m, 65)
        for b in args.benchmarks:
            bench_bonus = dict(musique=3, hotpotqa=2).get(b, 0)
            for arm in all_arms:
                for r_i in range(shards):
                    wid = schedule(
                        'shard', f'{m}.{b}.{arm}.{r_i}', [m, b, arm, r_i, shards],
                        code=code, priority=model_prio + bench_bonus, gpu_count=1, gpu_indices=gpus,
                        max_retries=2, after=[smoke_id],
                        complete=OUT / 'predictions' / m / b / arm / f'{r_i}.COMPLETE.json',
                    )
                    shard_ids.append(wid)

    rep_id = schedule(
        'report', 'report', [','.join(args.models), ','.join(args.benchmarks)],
        code=code, priority=35, after=shard_ids or list(args.after), complete=OUT / 'COMPLETE.json',
    )
    write(OUT / 'PLAN.json', dict(
        experiment=NAME, code=code, utc=utc(), gpus=gpus,
        models=args.models, benchmarks=args.benchmarks,
        smoke_ids=smoke_ids, shard_count=len(shard_ids), report_id=rep_id,
    ))
    print(json.dumps(dict(
        experiment=NAME, gpus=gpus, models=args.models, benchmarks=args.benchmarks,
        smokes=smoke_ids, queued_shards=len(shard_ids), report=rep_id,
    ), ensure_ascii=False, indent=2), flush=True)


def progress():
    from scripts.queue import state

    with state() as jobs:
        group = [j for j in jobs if j['spec']['name'].startswith(NAME + '.')]
    print(dict(Counter(j['state'] for j in group)))
    for j in group:
        if j['state'] in ('running', 'failed', 'skipped'):
            a = j['attempts'][-1] if j['attempts'] else {}
            print(j['id'], j['state'], j['spec']['name'], a.get('gpus', []), a.get('log', ''))


def main():
    os.chdir(ROOT)
    mode, *args = (sys.argv[1:] or ['submit'])
    if mode.startswith('-'):
        return submit([mode, *args])
    check_checkout()
    if mode == 'submit':
        return submit(args)
    if mode == 'progress':
        return progress()
    if mode == 'smoke':
        return run_smoke(args[0], args[1], args[2])
    if mode == 'shard':
        return run_shard(args[0], args[1], args[2], int(args[3]), int(args[4]))
    if mode == 'report':
        return collect_and_report(args[0], args[1])
    raise SystemExit(f'Unknown mode: {mode}')


if __name__ == '__main__':
    main()
