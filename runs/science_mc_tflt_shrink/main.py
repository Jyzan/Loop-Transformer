"""Stage 3: Evaluate K1, Shrink K2, Staircase K3 (1/3), native_full, and official TFLT K2/K3 on 4 science MC benchmarks."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from scripts.common import ROOT, jsonl, read, revision, rows, utc, write
from scripts.report.append_results import BEIJING, publish, table
from scripts.workflow import check_checkout, submit_stage


NAME = 'science_mc_tflt_shrink'
ENTRY = Path('runs') / NAME / 'main.py'
OUT = Path('artifacts') / NAME
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))
BASE = read(ROOT / PROTOCOL['base_protocol'])
DATA_DIR = ROOT / PROTOCOL['data_dir']


def read_mc_panel(benchmark: str) -> list[dict]:
    info = PROTOCOL['benchmarks'][benchmark]
    path = DATA_DIR / info['file']
    with gzip.open(path, 'rt', encoding='utf-8') as src:
        items = [json.loads(line) for line in src if line.strip()]
    assert len(items) == info['rows'], f'{benchmark}: expected {info["rows"]}, got {len(items)}'
    return items


def model_cfg(model_key: str) -> dict:
    base_m = BASE['models'][model_key]
    ov = PROTOCOL['model_overrides'][model_key]
    return dict(
        model=base_m['model'],
        layers=base_m['layers'],
        second_starts=base_m['second_starts'],
        step_size=0.5,
        staircase3_route=ov['staircase3_route'],
        staircase3_steps=ov['staircase3_steps'],
        tflt_window=ov['tflt_window'],
        tflt_beta=PROTOCOL['tflt_beta'],
        context_limit=ov['context_limit'],
        batch_size=ov['batch_size'],
    )


def load_mc_model(cfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA device is required')
    path = ROOT / cfg['model']['path']
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    if len(model.model.layers) != cfg['layers']['coda'][1]:
        raise ValueError(f"Layer count mismatch for {cfg['model']['repo']}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model, tok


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


def grade_task(raw_rows: list[dict], scores_map: dict, primary_metric: str) -> tuple[list[dict], dict]:
    from runs.science_mc_tflt_shrink.scorer import choice_char_len

    records = []
    acc_hits, norm_hits = 0, 0
    for row in raw_rows:
        doc_id = row['id']
        gold = int(row['gold'])
        lls = [scores_map[(doc_id, k)][0] for k in range(len(row['pairs']))]
        lens = [choice_char_len(cont_str) for _, cont_str in row['pairs']]
        pred = int(np.argmax(lls))
        pred_norm = int(np.argmax([ll / ln for ll, ln in zip(lls, lens, strict=True)]))
        hit_acc = (pred == gold)
        hit_norm = (pred_norm == gold)
        acc_hits += int(hit_acc)
        norm_hits += int(hit_norm)
        records.append(dict(
            id=doc_id, gold=gold, pred=pred, pred_norm=pred_norm,
            acc=hit_acc, acc_norm=hit_norm,
            primary=hit_norm if primary_metric == 'acc_norm' else hit_acc,
            lls=lls,
        ))
    n = len(records)
    metrics = dict(
        rows=n,
        acc=100.0 * acc_hits / n,
        acc_norm=100.0 * norm_hits / n,
        primary_metric=primary_metric,
        primary=100.0 * (norm_hits if primary_metric == 'acc_norm' else acc_hits) / n,
    )
    return records, metrics


def run_smoke(model_key: str, arms_csv: str, benchmarks_csv: str):
    import torch
    from runs.science_mc_tflt_shrink.scorer import group_units, verify_mc_smoke

    t0 = time.monotonic()
    cfg = model_cfg(model_key)
    arms = tuple(a for a in arms_csv.split(',') if a)
    benchmarks = [b for b in benchmarks_csv.split(',') if b]
    model, tok = load_mc_model(cfg)
    reports = {}
    for b in benchmarks:
        raw = read_mc_panel(b)
        probe_raw = [raw[0], raw[-1]]
        units = group_units(probe_raw, tok, context_limit=int(cfg['context_limit']))
        reports[b] = verify_mc_smoke(model, tok, cfg, units, arms)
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


def run_eval(model_key: str, arm: str, benchmarks_csv: str):
    import torch
    from runs.science_mc_tflt_shrink.scorer import group_units, score_panel

    t0 = time.monotonic()
    cfg = model_cfg(model_key)
    benchmarks = [b for b in benchmarks_csv.split(',') if b]
    is_full = arm in PROTOCOL['full_forward_arms']
    max_batch = int(cfg['batch_size']['full' if is_full else 'cached'])

    model, tok = load_mc_model(cfg)
    torch.cuda.reset_peak_memory_stats()
    task_metrics = {}
    pred_root = ROOT / OUT / 'predictions' / model_key / arm
    pred_root.mkdir(parents=True, exist_ok=True)

    for b in benchmarks:
        tb = time.monotonic()
        info = PROTOCOL['benchmarks'][b]
        raw = read_mc_panel(b)
        units = group_units(raw, tok, context_limit=int(cfg['context_limit']))
        scores_map = score_panel(model, tok, cfg, arm, units, max_batch=max_batch, is_full=is_full)
        recs, metrics = grade_task(raw, scores_map, info['primary'])
        jsonl(pred_root / f'{b}.jsonl', recs)
        metrics['elapsed_seconds'] = time.monotonic() - tb
        task_metrics[b] = metrics
        print(f'[{model_key}.{arm}.{b}] {info["primary"]}={metrics["primary"]:.2f}% '
              f'(acc={metrics["acc"]:.2f}%, acc_norm={metrics["acc_norm"]:.2f}%) '
              f'time={metrics["elapsed_seconds"]:.1f}s', flush=True)

    elapsed = time.monotonic() - t0
    peak_mib = round(torch.cuda.max_memory_reserved() / 2**20)
    write(pred_root / 'COMPLETE.json', dict(
        status='COMPLETE', utc=utc(), code=revision(),
        model=model_key, arm=arm, mode='full_forward' if is_full else 'cached',
        benchmarks=task_metrics, peak_mib=peak_mib,
        gpu=torch.cuda.get_device_name(0), elapsed_seconds=elapsed,
    ))
    print(f'[eval DONE] {model_key}.{arm} total={elapsed:.1f}s peak={peak_mib}MiB', flush=True)


def collect_and_report(models_csv: str, benchmarks_csv: str):
    models = [m for m in models_csv.split(',') if m]
    benchmarks = [b for b in benchmarks_csv.split(',') if b]
    all_arms = list(PROTOCOL['arms'])
    out_root = ROOT / OUT

    summary = {}
    total_gpu_s = 0.0
    for m in models:
        summary[m] = {}
        arm_comp = {}
        for arm in all_arms:
            c = read(out_root / 'predictions' / m / arm / 'COMPLETE.json')
            assert c.get('status') == 'COMPLETE', f'Incomplete {m}.{arm}'
            total_gpu_s += float(c.get('elapsed_seconds', 0.0))
            arm_comp[arm] = c

        for b in benchmarks:
            info = PROTOCOL['benchmarks'][b]
            n_b = info['rows']
            arms_out = {}
            hit_vecs = {}
            for arm in all_arms:
                recs = list(rows(out_root / 'predictions' / m / arm / f'{b}.jsonl'))
                assert len(recs) == n_b, f'Row count mismatch for {m}.{arm}.{b}'
                recs.sort(key=lambda r: r['id'])
                hit_arr = np.array([int(bool(r['primary'])) for r in recs], dtype=np.int8)
                arms_out[arm] = arm_comp[arm]['benchmarks'][b]
                hit_vecs[arm] = hit_arr

            rng = np.random.default_rng(int(PROTOCOL['bootstrap_seed']))
            draws = rng.integers(n_b, size=(int(PROTOCOL['bootstrap_draws']), n_b))
            paired = {}
            for left, right in [
                ('staircase3', 'k1'), ('shrunk', 'k1'), ('staircase3', 'shrunk'),
                ('tflt2', 'native_full'), ('tflt3', 'native_full'),
                ('staircase3', 'tflt2'), ('staircase3', 'tflt3'), ('shrunk', 'tflt2'),
                ('native_full', 'k1'),
            ]:
                d = hit_vecs[left] - hit_vecs[right]
                paired[f'{left}_minus_{right}'] = dict(
                    delta_pp=float(d.mean() * 100.0),
                    ci95_pp=np.quantile(d[draws].mean(axis=1) * 100.0, [0.025, 0.975]).tolist(),
                    improved=int((d > 0).sum()),
                    worsened=int((d < 0).sum()),
                )
            summary[m][b] = dict(primary_metric=info['primary'], rows=n_b, arms=arms_out, paired=paired)

    now_utc = utc()
    res = dict(
        status='COMPLETE', schema='science_mc_tflt_shrink_v1', utc=now_utc, code=revision(),
        models=models, benchmarks=benchmarks, arms=all_arms,
        gpu_seconds=total_gpu_s, protocol=PROTOCOL, results=summary,
    )
    write(out_root / 'RESULTS.json', res)
    write(out_root / 'COMPLETE.json', dict(status='COMPLETE', utc=now_utc, code=res['code'], results_file='RESULTS.json'))

    when = datetime.fromisoformat(now_utc).astimezone(BEIJING)
    parts = [
        f"Training-Free 最强阶梯缩减 `Staircase K3 (1/3)` 与官方作者实现 `TFLT (block_anchored, β=0.5)` 4 项科学选择题主表对照（commit `{res['code'][:7]}`）。"
        f"新增训练 0 步，总评测耗时 {total_gpu_s/3600:.2f} GPU·h。"
        f"基于清华同版本 `lm-eval 0.4.11` 冻结请求（GPQA-Main 0-shot `acc`、OpenBookQA 0-shot `acc_norm`、SciQ 0-shot `acc`、ARC-Challenge 25-shot `acc_norm`），"
        f"`K1 / Shrink K2 / Staircase K3` 走缓存似然，`native_full / TFLT K2 / TFLT K3` 走全序列前向（`use_cache=False`），5,000 次配对 bootstrap。"
    ]
    for b in benchmarks:
        info = PROTOCOL['benchmarks'][b]
        m_rows = []
        for m in models:
            name = BASE['models'][m]['model']['repo'].split('/')[-1]
            g = summary[m][b]['arms']
            p = summary[m][b]['paired']
            m_rows.append(
                [name]
                + [f"{g[a]['primary']:.2f}" for a in all_arms]
                + [f"{p['staircase3_minus_k1']['delta_pp']:+.2f}", f"{p['staircase3_minus_tflt3']['delta_pp']:+.2f}"]
            )
        parts.append(f"**{b}**（{info['rows']} 题，{info['shots']}-shot，`{info['primary']}` %）：\n\n" +
                     table(['模型', 'K1', 'Shrink K2', 'Staircase K3', 'Native Full', 'TFLT K2', 'TFLT K3', 'S3−K1', 'S3−TFLT3'], m_rows))

    # Macro-average table across the 4 science MC benchmarks
    avg_rows = []
    for m in models:
        name = BASE['models'][m]['model']['repo'].split('/')[-1]
        avgs = [float(np.mean([summary[m][b]['arms'][a]['primary'] for b in benchmarks])) for a in all_arms]
        avg_rows.append([name] + [f'{v:.2f}' for v in avgs] + [f'{avgs[2]-avgs[0]:+.2f}', f'{avgs[2]-avgs[5]:+.2f}'])
    parts.append('**4 项科学选择题宏平均（%）**：\n\n' +
                 table(['模型', 'K1', 'Shrink K2', 'Staircase K3', 'Native Full', 'TFLT K2', 'TFLT K3', 'S3−K1', 'S3−TFLT3'], avg_rows))

    c_rows = []
    for m in models:
        name = BASE['models'][m]['model']['repo'].split('/')[-1]
        for b in benchmarks:
            for key in ('staircase3_minus_k1', 'staircase3_minus_tflt3', 'tflt3_minus_native_full'):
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
    cli.add_argument('--benchmarks', nargs='*', default=list(PROTOCOL['benchmarks'].keys()))
    cli.add_argument('--after', nargs='*', default=[])
    args = cli.parse_args(argv)

    gpus = args.gpus
    if min(gpus) < 0 or len(gpus) != len(set(gpus)):
        cli.error('GPU indices must be distinct and nonnegative')
    code = revision()
    ensure_watcher()

    all_arms = list(PROTOCOL['arms'])
    eval_ids = []
    smoke_ids = {}
    b_csv = ','.join(args.benchmarks)

    for m in args.models:
        smoke_id = schedule(
            'smoke', f'{m}.smoke', [m, ','.join(all_arms), b_csv],
            code=code, priority=75, gpu_count=1, gpu_indices=gpus, max_retries=0,
            after=list(args.after), complete=OUT / m / 'SMOKE.json',
        )
        smoke_ids[m] = smoke_id

        model_prio = dict(qwen8b=62, qwen4b=60, llama3b=58, qwen17b=56).get(m, 55)
        for arm in all_arms:
            wid = schedule(
                'eval', f'{m}.{arm}', [m, arm, b_csv],
                code=code, priority=model_prio, gpu_count=1, gpu_indices=gpus,
                max_retries=2, after=[smoke_id],
                complete=OUT / 'predictions' / m / arm / 'COMPLETE.json',
            )
            eval_ids.append(wid)

    rep_id = schedule(
        'report', 'report', [','.join(args.models), b_csv],
        code=code, priority=30, after=eval_ids or list(args.after), complete=OUT / 'COMPLETE.json',
    )
    write(OUT / 'PLAN.json', dict(
        experiment=NAME, code=code, utc=utc(), gpus=gpus,
        models=args.models, benchmarks=args.benchmarks,
        smoke_ids=smoke_ids, eval_count=len(eval_ids), report_id=rep_id,
    ))
    print(json.dumps(dict(
        experiment=NAME, gpus=gpus, models=args.models, benchmarks=args.benchmarks,
        smokes=smoke_ids, queued_evals=len(eval_ids), report=rep_id,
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
    if mode == 'eval':
        return run_eval(args[0], args[1], args[2])
    if mode == 'report':
        return collect_and_report(args[0], args[1])
    raise SystemExit(f'Unknown mode: {mode}')


if __name__ == '__main__':
    main()
