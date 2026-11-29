"""Submit, run, evaluate, and report Ouro Loop-Boundary Depth AttnRes through one entry point."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from scripts.common import ROOT, read, revision, rows, utc, write
from scripts.report.append_results import publish, table
from scripts.workflow import check_checkout, submit_stage


NAME = 'ouro_boundary_attnres'
ENTRY = Path('runs') / NAME / 'main.py'
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))
BEIJING = timezone(timedelta(hours=8))


def out_dir(exp_name: str) -> Path:
    return Path('artifacts') / exp_name


def schedule(exp_name: str, stage: str, suffix: str, args=(), **spec):
    return submit_stage(ENTRY, f'{exp_name}.{suffix}', stage, args, **spec)


def prepare(exp_name: str, model_path: str, model_repo: str):
    from huggingface_hub import snapshot_download
    from runs.ouro_boundary_attnres.ouro_engine import DATA_DIR

    required = [
        'gsm8k_train.jsonl', 'gsm8k_test.parquet', 'svamp_test.json',
        'math_train.parquet', 'math_dev.jsonl', 'math500_test.jsonl',
    ]
    missing = [f for f in required if not (DATA_DIR / f).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing frozen dataset files in {DATA_DIR}: {missing}')

    mdir = ROOT / model_path
    if not ((mdir / 'config.json').is_file() and any(mdir.glob('*.safetensors'))):
        print(f'[prepare] downloading {model_repo} -> {mdir}', flush=True)
        snapshot_download(model_repo, local_dir=str(mdir))
    assert (mdir / 'config.json').is_file() and any(mdir.glob('*.safetensors')), f'Incomplete model in {mdir}'
    write(out_dir(exp_name) / 'DATA_READY.json', dict(
        status='COMPLETE', utc=utc(), code=revision(),
        model=model_path, model_repo=model_repo, datasets=required,
    ))
    print(f'[prepare] READY: {mdir}', flush=True)


def run_worker(exp_name: str, regime: str, model_path: str, arm: str, seed: int):
    from runs.ouro_boundary_attnres.ouro_engine import OuroBatchEngine, build_train_dev_splits, load_eval_datasets
    from runs.ouro_boundary_attnres.trainer import eval_arm_seed, train_one

    out = ROOT / out_dir(exp_name)
    device = torch.device('cuda:0')
    engine = OuroBatchEngine(ROOT / model_path, device)
    train_items, dev_items = build_train_dev_splits(
        engine.tok, train_per_source=PROTOCOL['train_per_source'],
        dev_per_source=PROTOCOL['dev_per_source'], max_tokens=PROTOCOL['max_train_tokens'],
        seed=PROTOCOL['split_seed'],
    )
    datasets = load_eval_datasets()
    t0 = time.monotonic()
    train_meta = train_one(engine, arm, seed, train_items, dev_items, out, PROTOCOL)
    eval_meta = eval_arm_seed(engine, arm, seed, datasets, out, PROTOCOL)
    rdir = out / 'runs' / f'{arm}_seed{seed}'
    write(rdir / 'COMPLETE.json', dict(
        status='COMPLETE', utc=utc(), code=revision(),
        regime=regime, arm=arm, seed=seed, model=model_path,
        gpu=eval_meta['gpu'], wall_seconds=time.monotonic() - t0,
        selected_step=train_meta['selected_step'], params=train_meta['params'],
    ))
    print(f'[worker DONE] {arm} seed={seed} in {time.monotonic() - t0:.1f}s', flush=True)


def collect_and_report(exp_name: str, regime: str, model_path: str, append_results: bool = True):
    from runs.ouro_boundary_attnres.trainer import paired_bootstrap

    out = ROOT / out_dir(exp_name)
    arms = list(PROTOCOL['regimes'][regime])
    seeds = [int(s) for s in PROTOCOL['seeds']]
    benchmarks = list(PROTOCOL['benchmarks'])
    depths = [int(k) for k in PROTOCOL['eval_depths']]

    per_run = {}
    agg = {}
    total_train_s = 0.0
    total_eval_s = 0.0
    gpus_used = set()
    for arm in arms:
        arm_seeds = [seeds[0]] if arm == 'stock' else seeds
        agg[arm] = {}
        for s in arm_seeds:
            rdir = out / 'runs' / f'{arm}_seed{s}'
            tr = read(rdir / 'TRAIN_META.json')
            ev = read(rdir / 'EVAL.json')
            per_run[f'{arm}/seed{s}'] = dict(train=tr, eval=ev)
            total_train_s += float(tr.get('train_seconds', 0.0)) + float(tr.get('dev_seconds', 0.0))
            total_eval_s += float(ev.get('eval_seconds', 0.0))
            if ev.get('gpu'):
                gpus_used.add(ev['gpu'])
        for bench in benchmarks:
            agg[arm][bench] = {}
            for k in depths:
                vals = [per_run[f'{arm}/seed{s}']['eval']['results'][bench][f'K{k}'] for s in arm_seeds]
                agg[arm][bench][f'K{k}'] = dict(
                    total=vals[0]['total'],
                    mean_acc_pp=float(np.mean([v['acc_pp'] for v in vals])),
                    by_seed_acc_pp=[v['acc_pp'] for v in vals],
                    mean_capped=float(np.mean([v['capped'] for v in vals])),
                    mean_tokens=float(np.mean([v['mean_tokens'] for v in vals])),
                )

    target_arm = 'attnres' if regime == 'frozen' else 'lora_r8_attnres'
    base_arms = [a for a in arms if a != target_arm]
    best_ctrl = 'stock' if regime == 'frozen' else 'lora_r8'
    contrasts = {}
    for bench in benchmarks:
        contrasts[bench] = {}
        for k in depths:
            for ctrl in base_arms:
                ctrl_seeds = [seeds[0]] * len(seeds) if ctrl == 'stock' else seeds
                l_vec, r_vec = [], []
                for s_t, s_c in zip(seeds, ctrl_seeds):
                    lt = rows(out / 'runs' / f'{target_arm}_seed{s_t}' / f'{bench}.k{k}.jsonl')
                    rt = rows(out / 'runs' / f'{ctrl}_seed{s_c}' / f'{bench}.k{k}.jsonl')
                    assert [x['id'] for x in lt] == [x['id'] for x in rt]
                    l_vec.extend(int(x['correct']) for x in lt)
                    r_vec.extend(int(x['correct']) for x in rt)
                contrasts[bench][f'{target_arm}_K{k}_vs_{ctrl}_K{k}'] = paired_bootstrap(
                    l_vec, r_vec, draws=PROTOCOL['bootstrap_draws'], seed=PROTOCOL['bootstrap_seed'],
                )
        for k_hi in (6, 8):
            if k_hi in depths and 4 in depths:
                ctrl_seeds = [seeds[0]] * len(seeds) if best_ctrl == 'stock' else seeds
                l_vec, r_vec = [], []
                for s_t, s_c in zip(seeds, ctrl_seeds):
                    lt = rows(out / 'runs' / f'{target_arm}_seed{s_t}' / f'{bench}.k{k_hi}.jsonl')
                    rt = rows(out / 'runs' / f'{best_ctrl}_seed{s_c}' / f'{bench}.k4.jsonl')
                    assert [x['id'] for x in lt] == [x['id'] for x in rt]
                    l_vec.extend(int(x['correct']) for x in lt)
                    r_vec.extend(int(x['correct']) for x in rt)
                contrasts[bench][f'{target_arm}_K{k_hi}_vs_{best_ctrl}_K4'] = paired_bootstrap(
                    l_vec, r_vec, draws=PROTOCOL['bootstrap_draws'], seed=PROTOCOL['bootstrap_seed'],
                )

    now_utc = utc()
    res = dict(
        status='COMPLETE',
        schema='ouro_boundary_attnres_v1',
        utc=now_utc,
        code=revision(),
        experiment=exp_name,
        regime=regime,
        model=model_path,
        gpus=sorted(gpus_used),
        arms=arms,
        seeds=seeds,
        train_depths=PROTOCOL['train_depths'],
        dev_depths=PROTOCOL['dev_depths'],
        eval_depths=depths,
        steps=PROTOCOL['steps'],
        effective_batch=PROTOCOL['effective_batch'],
        lr=PROTOCOL['lr'],
        new_trainings=sum(0 if a == 'stock' else len(seeds) for a in arms),
        train_gpu_seconds=total_train_s,
        eval_gpu_seconds=total_eval_s,
        aggregate=agg,
        contrasts=contrasts,
        runs=per_run,
    )
    write(out / 'RESULTS.json', res)
    write(out / 'COMPLETE.json', dict(status='COMPLETE', utc=now_utc, code=res['code'], results_file='RESULTS.json'))

    # Render concise markdown report and publish to root RESULTS.md
    when = datetime.fromisoformat(now_utc).astimezone(BEIJING)
    parts = [
        f"模型 `{model_path}`（regime=`{regime}`，commit `{res['code'][:7]}`，GPU `{', '.join(res['gpus'])}`）。"
        f"训练集 3,072 条（GSM8K 1,536 + MATH 1,536），独立 Dev 192 条（按 K={PROTOCOL['dev_depths']} 均值选点），"
        f"训练深度 K={PROTOCOL['train_depths']}，128 步，有效 batch {PROTOCOL['effective_batch']}，"
        f"学习率 lora={PROTOCOL['lr']['lora']} / new={PROTOCOL['lr']['new']} / gate={PROTOCOL['lr']['gate']}，"
        f"seeds={seeds}。训练 GPU 耗时 {total_train_s/60:.1f} min，评测 GPU 耗时 {total_eval_s/3600:.2f} h。",
    ]
    p_rows = []
    for a in arms:
        arm_seeds = [seeds[0]] if a == 'stock' else seeds
        steps_sel = [per_run[f'{a}/seed{s}']['train']['selected_step'] for s in arm_seeds]
        params = per_run[f'{a}/seed{arm_seeds[0]}']['train']['params']
        p_rows.append([a, f'{params:,}', ', '.join(map(str, steps_sel))])
    parts.append(table(['方法', '可训练参数', 'Dev 选点 step'], p_rows))

    for bench in benchmarks:
        n_tot = agg[arms[0]][bench][f'K{depths[0]}']['total']
        b_rows = []
        for a in arms:
            g = agg[a][bench]
            d_k8_k4 = g['K8']['mean_acc_pp'] - g['K4']['mean_acc_pp']
            b_rows.append([a] + [f"{g[f'K{k}']['mean_acc_pp']:.2f}" for k in depths] + [f'{d_k8_k4:+.2f}'])
        parts.append(f"**{bench}**（{n_tot} 题，2-seed 均值 %）：\n\n" +
                     table(['方法'] + [f'K={k}' for k in depths] + ['K8−K4 pp'], b_rows))

    c_rows = []
    for bench in benchmarks:
        for cname, cv in contrasts[bench].items():
            if '_K4_vs_' in cname or '_K6_vs_' in cname or '_K8_vs_' in cname:
                c_rows.append([bench, cname, f"{cv['delta_pp']:+.2f}",
                               f"[{cv['ci95_pp'][0]:+.2f}, {cv['ci95_pp'][1]:+.2f}]",
                               f"{cv['improved']}/{cv['regressed']}"])
    parts.append('配对 bootstrap 对比（5,000 次，seed×题配对）：\n\n' +
                 table(['Benchmark', '对比', '差值 pp', '95% CI pp', '改对/改错'], c_rows))

    snippet = (f"## {when:%m-%d %H:%M:%S} {exp_name}\n\n" + '\n\n'.join(parts) +
               f"\n\n原始结果位于 `{out_dir(exp_name).as_posix()}`。\n")
    (out / 'REPORT.md').write_text(snippet, encoding='utf-8')
    if append_results:
        publish(out, exp_name, when, snippet)
    print(f'[report DONE] {out / "REPORT.md"}', flush=True)


def submit(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--regime', choices=('frozen', 'lora'), default=PROTOCOL['default_regime'])
    cli.add_argument('--gpus', type=int, nargs='+', default=PROTOCOL['vesta_gpus'])
    cli.add_argument('--model', default=PROTOCOL['model'])
    cli.add_argument('--model-repo', default=PROTOCOL['model_repo'])
    cli.add_argument('--name', default='')
    cli.add_argument('--after', nargs='*', default=[])
    args = cli.parse_args(argv)

    gpus = args.gpus
    if min(gpus) < 0 or len(gpus) != len(set(gpus)):
        cli.error('GPU indices must be distinct and nonnegative')

    exp_name = args.name or f'{NAME}_{args.regime}'
    pool_file = ROOT / 'artifacts/.queue/gpu_indices.json'
    if pool_file.is_file():
        pool = read(pool_file)
        if not set(gpus) <= set(pool):
            print(f'[WARNING] artifacts/.queue/gpu_indices.json={pool} does not include all requested GPUs {gpus}. '
                  f'Update or remove gpu_indices.json so the queue watcher can dispatch to {gpus}.', flush=True)

    code = revision()
    out = out_dir(exp_name)
    write(out / 'PLAN.json', dict(
        experiment=exp_name, code=code, utc=utc(), regime=args.regime,
        model=args.model, model_repo=args.model_repo, gpus=gpus, protocol=PROTOCOL,
    ))

    prep = schedule(
        exp_name, 'prepare', 'prepare', [exp_name, args.model, args.model_repo],
        code=code, priority=90, after=list(args.after), complete=out / 'DATA_READY.json',
    )
    smoke_id = schedule(
        exp_name, 'smoke', 'smoke', [exp_name, args.regime, args.model],
        code=code, priority=85, gpu_count=1, gpu_indices=gpus, max_retries=0,
        after=[prep], complete=out / 'smoke/SMOKE.json',
    )

    arms = list(PROTOCOL['regimes'][args.regime])
    seeds = [int(s) for s in PROTOCOL['seeds']]
    worker_ids = []
    for arm in arms:
        arm_seeds = [seeds[0]] if arm == 'stock' else seeds
        for seed in arm_seeds:
            wid = schedule(
                exp_name, 'worker', f'{arm}.s{seed}', [exp_name, args.regime, args.model, arm, seed],
                code=code, priority=60, gpu_count=1, gpu_indices=gpus, max_retries=1,
                after=[smoke_id], complete=out / 'runs' / f'{arm}_seed{seed}' / 'COMPLETE.json',
            )
            worker_ids.append(wid)

    rep_id = schedule(
        exp_name, 'report', 'report', [exp_name, args.regime, args.model],
        code=code, priority=50, after=worker_ids, complete=out / 'REPORT_COMPLETE.json',
    )
    print(json.dumps(dict(
        experiment=exp_name, gpus=gpus, prepare=prep, smoke=smoke_id,
        workers=worker_ids, report=rep_id,
    ), ensure_ascii=False, indent=2), flush=True)


def main():
    os.chdir(ROOT)
    mode, *args = (sys.argv[1:] or ['submit'])
    if mode.startswith('-'):
        return submit([mode, *args])
    check_checkout()
    if mode == 'submit':
        return submit(args)
    if mode == 'progress':
        from scripts.report.progress import main as progress
        match = args[0] if args else NAME
        return progress(['--match', match])
    if mode == 'prepare':
        return prepare(args[0], args[1], args[2])
    if mode == 'smoke':
        from runs.ouro_boundary_attnres.trainer import run_smoke
        return run_smoke(ROOT / args[2], ROOT / out_dir(args[0]) / 'smoke', PROTOCOL, args[1])
    if mode == 'worker':
        return run_worker(args[0], args[1], args[2], args[3], int(args[4]))
    if mode == 'report':
        return collect_and_report(args[0], args[1], args[2], append_results=True)
    raise SystemExit(f'Unknown mode: {mode}')


if __name__ == '__main__':
    main()
