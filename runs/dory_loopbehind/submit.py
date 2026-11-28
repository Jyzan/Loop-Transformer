"""Submit resumable Dory policy shards using a measured GPU profile."""

import argparse
import math
from pathlib import Path
import re
import subprocess
import sys

from scripts.common import ROOT, read, revision, write
from scripts.queue import submit


CONFIG = read(Path(__file__).with_name('config.json'))
BENCHMARKS, POLICIES = CONFIG['benchmarks'], CONFIG['policies']
ARTIFACT = Path('artifacts/dory_loopbehind')
PREFLIGHT_INPUTS = (
    'runs/dory_loopbehind', ':(exclude)runs/dory_loopbehind/submit.py',
    'datasets/bbeh', 'datasets/imo_answerbench', 'datasets/omni_math',
    'scripts/common.py', 'scripts/eval/shards.py', 'requirements.txt',
)


def preflight_unchanged(commit):
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        return False
    return subprocess.run(['git', 'diff', '--quiet', commit, '--', *PREFLIGHT_INPUTS],
                          cwd=ROOT, check=False).returncode == 0


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--benchmark', choices=BENCHMARKS, required=True)
    cli.add_argument('--shards', type=int, default=CONFIG['default_shards'])
    cli.add_argument('--gpus', type=int, nargs='+')
    cli.add_argument('--policies', nargs='+', choices=POLICIES, default=POLICIES)
    cli.add_argument('--profile', type=Path, default=ARTIFACT/'calibration/PROFILE.json')
    cli.add_argument('--smoke', type=Path, default=ARTIFACT/'smoke/SMOKE.json')
    cli.add_argument('--model', type=Path, default=Path('models/Dory1.0-4B-BF16'))
    cli.add_argument('--priority', type=int, default=50)
    cli.add_argument('--reuse-compatible-preflight', action='store_true',
                     help='Reuse recorded receipts when Dory code, data and dependency pins are identical')
    args = cli.parse_args(argv)
    if not 1 <= args.shards <= BENCHMARKS[args.benchmark] or len(set(args.policies)) != len(args.policies):
        cli.error('Invalid shard count or duplicate policies')
    profile, smoke = read(args.profile), read(args.smoke)
    code = revision()
    for kind, report in (('calibration', profile), ('smoke', smoke)):
        if report['status'] != 'COMPLETE' or Path(report['model']).resolve() != args.model.resolve():
            cli.error(f'{kind} must be COMPLETE and use the requested model')
        if report['code'] != code:
            if not args.reuse_compatible_preflight or not preflight_unchanged(report['code']):
                cli.error(f'{kind} is from {report["code"][:7]}, current checkout is {code[:7]}')
            print(f'Reusing {kind} from {report["code"][:7]} with identical Dory preflight inputs')
    if profile['gpu'] != smoke['gpu']:
        cli.error('Use a calibration and smoke measured on the same GPU type')
    options = {}
    for policy in args.policies:
        good = [p for p in profile['candidates'] if p['policy'] == policy and p['status'] == 'ok']
        if not good:
            cli.error(f'No passing calibration for {policy}')
        options[policy] = [dict(batch_size=p['batch_size'], peak_mib=math.ceil(p['peak_mib']),
                                samples_per_second=p['tokens_per_second']) for p in good]
    out = ARTIFACT/args.benchmark
    plan_path = out/'PLAN.json'
    plan = dict(code=code, benchmark=args.benchmark, policies=list(args.policies), shards=args.shards,
                rows=BENCHMARKS[args.benchmark], cap=CONFIG['context_limit'], model=str(args.model),
                reserve_gib=profile['reserve_gib'], profile=str(args.profile))
    if any(report['code'] != code for report in (profile, smoke)):
        plan['preflight'] = dict(smoke=str(args.smoke), smoke_code=smoke['code'], profile_code=profile['code'])
    if plan_path.exists() and read(plan_path) != plan:
        cli.error(f'{out} contains a different plan')
    write(plan_path, plan)
    command = [sys.executable, '-u', 'runs/dory_loopbehind/main.py']
    common = ['--out', str(out), '--plan', str(plan_path)]
    dependencies = []
    for policy in args.policies:
        for rank in range(args.shards):
            name = f'{args.benchmark}.{policy}.{rank}'
            job = submit(dict(name=f'dory.{name}', priority=args.priority, gpu_indices=args.gpus,
                              batch_profiles=options[policy], max_retries=2,
                              complete=str(out/f'{name}.COMPLETE.json'),
                              argv=command+['shard', *common, '--policies', policy, '--shard',str(rank),
                                            '--batch-size','{batch_size}']))
            if job:
                dependencies.append(job)
    omni = args.benchmark == 'omni_math'
    submit(dict(name=f'dory.{args.benchmark}.collect', priority=args.priority,
                gpu_count=int(omni), gpu_indices=args.gpus if omni else None, after=dependencies,
                complete=str(out/'COMPLETE.json'),argv=command+['collect', *common]))
    print(f'{len(args.policies)} policies, {args.shards} shards, {out}')


if __name__ == '__main__':
    main()
