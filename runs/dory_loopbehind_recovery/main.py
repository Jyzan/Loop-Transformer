"""Submit the Dory LoopBehind recovery study through one entry point."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.common import ROOT, read, revision, utc, write
from scripts.workflow import check_checkout, submit_stage


NAME = 'dory_loopbehind_recovery'
ENTRY = Path('runs')/NAME/'main.py'
OUT = Path('artifacts')/NAME
FROZEN = Path('artifacts/dory_loopbehind/bbeh')
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))
BASE = read(ROOT/'runs/dory_loopbehind/config.json')


def freeze(path, document):
    if path.exists() and read(path) != document:
        raise ValueError(f'{path} is already frozen for different inputs')
    if not path.exists():
        write(path, document)


def profiles_key(case):
    return f"k{case['loop_depth']}-{case['refresh']}"


def schedule(stage, suffix, args=(), **spec):
    return submit_stage(ENTRY, f'{NAME}.{suffix}', stage, args, **spec)


def study(args, code):
    cases = {}

    def add(key, benchmark, depth=4, refresh='all', seed=PROTOCOL['seed'], policies=None, ids=None):
        cases[key] = dict(code=code, benchmark=benchmark, loop_depth=depth, refresh=refresh, seed=seed,
                          rows=BASE['benchmarks'][benchmark] if ids is None else len(ids),
                          policies=BASE['policies'] if policies is None else policies,
                          shards=BASE['default_shards'], cap=BASE['context_limit'], model=PROTOCOL['model'],
                          reserve_gib=PROTOCOL['profile']['reserve_gib'])
        if ids is not None:
            cases[key]['item_ids'] = ids

    for bench in args.benchmarks:
        add(f'{bench}/seed{PROTOCOL["seed"]}', bench)
        for seed in args.extra_seeds:
            add(f'{bench}/seed{seed}', bench, seed=seed, policies=PROTOCOL['core_policies'])
    if not args.no_ablations:
        from runs.dory_loopbehind_recovery.analysis import bbeh_ids

        rng = random.Random(PROTOCOL['seed'])
        ids = sorted(item for group in bbeh_ids().values() for item in rng.sample(group, args.items_per_task))
        for depth in args.depths:
            add(f'ablation/k{depth}-all', 'bbeh', depth=depth, ids=ids, policies=PROTOCOL['core_policies'])
        for refresh in PROTOCOL['refresh']:
            add(f'ablation/k4-{refresh}', 'bbeh', refresh=refresh, ids=ids, policies=['lb_progress'])
    return cases


def submit(argv):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--site', choices=('vesta', 'tsinghua'), default='vesta')
    cli.add_argument('--gpus', type=int, nargs='+')
    cli.add_argument('--benchmarks', choices=PROTOCOL['benchmarks'], nargs='*', default=PROTOCOL['benchmarks'])
    cli.add_argument('--stats-only', action='store_true')
    cli.add_argument('--skip-bbeh-stats', action='store_true')
    cli.add_argument('--no-ablations', action='store_true')
    cli.add_argument('--depths', type=int, choices=(2, 4, 6, 8), nargs='+', default=PROTOCOL['depths'])
    cli.add_argument('--items-per-task', type=int, choices=range(1, 21), default=PROTOCOL['bbeh_items_per_task'])
    cli.add_argument('--extra-seeds', type=int, nargs='+', default=[])
    args = cli.parse_args(argv)
    if args.stats_only and args.skip_bbeh_stats:
        cli.error('--stats-only requires the frozen BBEH results')
    seeds = sorted([PROTOCOL['seed'], *args.extra_seeds])
    if seeds[0] < 0 or any(b-a < max(BASE['benchmarks'].values()) for a, b in zip(seeds, seeds[1:])):
        cli.error('Seed ranges must be disjoint across the largest benchmark')
    if not args.no_ablations and 4 not in args.depths:
        cli.error('Retain K4 as the matched refresh and depth control')
    gpus = args.gpus if args.gpus is not None else (PROTOCOL['vesta_gpus'] if args.site == 'vesta' else [0, 1])
    if min(gpus) < 0 or len(gpus) != len(set(gpus)):
        cli.error('GPU indices must be distinct and nonnegative')
    code = revision()
    prereqs = []
    if not args.skip_bbeh_stats:
        if not all((FROZEN/f'{kind}.json').is_file() for kind in ('PLAN', 'RESULTS', 'COMPLETE')):
            cli.error(f'Complete {FROZEN} before submitting paired BBEH analysis, or use --skip-bbeh-stats')
        prereqs.append(schedule('stats', 'bbeh-paired', code=code, priority=100,
                                complete=OUT/'bbeh_paired/COMPLETE.json'))
    if args.stats_only:
        return
    if not (Path(PROTOCOL['model'])/'config.json').is_file():
        cli.error(f'Download Dory to {PROTOCOL["model"]} first')
    cases = study(args, code)
    if not cases:
        return
    freeze(OUT/'STUDY.json', dict(code=code, cases=cases))
    if args.site == 'vesta':
        write(Path('artifacts/.queue/shared_gpu_client.json'), PROTOCOL['shared_client'])

    omni = None
    if any(case['benchmark'] == 'omni_math' for case in cases.values()):
        download = schedule('prepare-judge', 'omni.prepare', code=code, priority=90,
                            complete=OUT/'omni_judge/DATA_READY.json', after=prereqs)
        omni = schedule('smoke-judge', 'omni.smoke', code=code, priority=90, gpu_count=1, gpu_indices=gpus,
                        complete=OUT/'omni_judge/COMPLETE.json', after=[*prereqs, download])
    groups = defaultdict(list)
    for key, case in cases.items():
        groups[profiles_key(case)].append(key)
    workers = []
    for group, keys in groups.items():
        priority = 70 if group == 'k4-all' else 35
        probe = schedule('profile', group+'.profile', [group], code=code, priority=priority,
                         gpu_count=1, gpu_indices=gpus, after=prereqs,
                         complete=OUT/'profiles'/group/'COMPLETE.json', max_retries=0)
        for key in keys:
            case = cases[key]
            rank = 60 if case['benchmark'] != 'bbeh' else 30
            wait_for = [*prereqs, probe, omni] if case['benchmark'] == 'omni_math' else [*prereqs, probe]
            workers.append(schedule('register', key+'.register', [key, rank, *gpus], code=code, priority=rank,
                                    after=wait_for))
    schedule('submit-summary', 'submit-summary', code=code, priority=20, after=workers)


def calibrate(group):
    from runs.dory_loopbehind import evaluate as ev
    from runs.dory_loopbehind.dory_engine import DoryEngine
    from runs.dory_loopbehind.paged_dory import CompiledDoryWeights
    from runs.dory_loopbehind.tokenizer import load_dory_tokenizer

    cases = [case for case in read(OUT/'STUDY.json')['cases'].values() if profiles_key(case) == group]
    first = cases[0]
    model = Path(first['model'])
    out = OUT/'profiles'/group
    policies = sorted({policy for case in cases for policy in case['policies']})
    if group == 'k4-all':
        ev.main(['smoke', '--model', str(model), '--out', str(out/'smoke'), '--benchmarks', 'bbeh', '--cap', '1024'])
    tok = load_dory_tokenizer(model)
    engine = DoryEngine(model, max_rope_pos=BASE['context_limit'])
    weights = CompiledDoryWeights(engine, compile_ops=True, free_unpacked=True)
    del engine
    items = ev.prepare(tok, 'bbeh', ev.load_benchmarks(['bbeh'])['bbeh'])
    opts = argparse.Namespace(**PROTOCOL['profile'], model=model, out=out, policies=','.join(policies))
    result = ev.calibrate(weights, tok, items, opts, first['loop_depth'], first['refresh'])
    missing = set(policies) - {p['policy'] for p in result['candidates'] if p['status'] == 'ok'}
    if missing:
        raise RuntimeError(f'No usable profile for {sorted(missing)}')
    write(out/'COMPLETE.json', dict(status='COMPLETE', utc=utc(), code=revision()))


def prepare_judge():
    from huggingface_hub import snapshot_download
    from runs.dory_loopbehind.evaluate import omni_tokenizers

    model = PROTOCOL['omni_judge']
    folder = Path(model['path'])
    if not ((folder/'tokenizer.json').is_file() and (folder/'config.json').is_file()
            and any(folder.glob('*.safetensors'))):
        snapshot_download(model['repo'], revision=model['revision'], local_dir=folder)
    omni_tokenizers()
    write(OUT/'omni_judge/DATA_READY.json', dict(status='COMPLETE', utc=utc(), source=model))


def smoke_judge():
    from runs.dory_loopbehind.evaluate import judge_omni

    out = OUT/'omni_judge'
    items = [dict(id=str(i), question='What is two plus two?') for i in range(2)]
    records = [dict(id=str(i), grade='unparsed', final_output=f'\\boxed{{{answer}}}', gold='4')
               for i, answer in enumerate((4, 5))]
    scored = judge_omni(items, {'smoke': records}, out)
    if [row['judgement'] for row in scored] != ['TRUE', 'FALSE']:
        raise RuntimeError(f'Omni-Judge smoke expected TRUE and FALSE; got {scored}')
    write(out/'COMPLETE.json', dict(status='COMPLETE', utc=utc(), code=revision()))


def register(key, priority, *gpus):
    import math

    case = read(OUT/'STUDY.json')['cases'][key]
    profile_file = OUT/'profiles'/profiles_key(case)/'PROFILE.json'
    profile = read(profile_file)
    if (profile['status'] != 'COMPLETE' or
            any(profile[k] != case[k] for k in ('code', 'model', 'loop_depth', 'refresh', 'reserve_gib'))):
        raise ValueError('Dory measured profile disagrees with the frozen case')
    out = OUT/key
    plan = dict(case, profile=str(profile_file), calibration_gpu=profile['gpu'])
    freeze(out/'PLAN.json', plan)
    code, bench = plan['code'], plan['benchmark']
    shared = dict(code=code, priority=int(priority))
    args = ['--out', out, '--plan', out/'PLAN.json']
    dory = Path('runs/dory_loopbehind/main.py')
    after = []
    for policy in plan['policies']:
        candidates = [dict(batch_size=p['batch_size'], peak_mib=math.ceil(p['peak_mib']),
                           samples_per_second=p['tokens_per_second'])
                      for p in profile['candidates'] if p['policy'] == policy and p['status'] == 'ok']
        for rank in range(plan['shards']):
            task = submit_stage(dory, f'{NAME}.{key}.{policy}.{rank}', 'shard',
                                [*args, '--policies', policy, '--shard', rank, '--batch-size', '{batch_size}'],
                                gpu_count=1, gpu_indices=list(map(int, gpus)), batch_profiles=candidates,
                                complete=out/f'{bench}.{policy}.{rank}.COMPLETE.json', **shared)
            after.append(task)
    collect = submit_stage(dory, f'{NAME}.{key}.collect', 'collect', args,
                           gpu_count=int(bench == 'omni_math'), gpu_indices=list(map(int, gpus)),
                           after=after, complete=out/'COMPLETE.json', **shared)
    schedule('report-case', key+'.report', [key], after=[collect], complete=out/'REPORT_COMPLETE.json', **shared)


def submit_summary():
    from scripts.queue import state

    plan = read(OUT/'STUDY.json')
    names = {f'{NAME}.{key}.report' for key in plan['cases']}
    with state() as jobs:
        latest = {job['spec']['name']: job['id'] for job in jobs if job['spec']['name'] in names}
    if names != latest.keys():
        raise RuntimeError('Not all case reports were scheduled')
    schedule('summarize', 'summary', code=plan['code'], priority=20, after=list(latest.values()),
             complete=OUT/'summary/REPORT_COMPLETE.json')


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
        return progress(['--match', NAME])
    if mode == 'stats':
        from runs.dory_loopbehind_recovery.analysis import bbeh_report
        return bbeh_report(FROZEN, OUT/'bbeh_paired', PROTOCOL['bootstrap_draws'], PROTOCOL['seed'])
    if mode == 'report-case':
        from runs.dory_loopbehind_recovery.analysis import case_report
        return case_report(OUT/args[0])
    if mode == 'summarize':
        from runs.dory_loopbehind_recovery.analysis import study_report
        return study_report(OUT, PROTOCOL['bootstrap_draws'], PROTOCOL['seed'])
    actions = dict(profile=calibrate, register=register, **{
        'prepare-judge': prepare_judge, 'smoke-judge': smoke_judge, 'submit-summary': submit_summary,
    })
    if mode not in actions:
        raise SystemExit(f'Unknown stage {mode}')
    return actions[mode](*args)


if __name__ == '__main__':
    main()
