"""Warmup / Key Replay experiment entry point."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from scripts.common import read, revision, utc, write


def submission_parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument('--gpus', type=int, nargs='+')
    cli.add_argument('--priority', type=int, default=50)
    return cli


def submit_workflow(experiment, argv):
    from scripts.workflow import submit_stage

    cli = submission_parser('Queue dataset preparation, preflight, training, evaluation and reporting.')
    cli.add_argument('--after', nargs='+', default=[], metavar='TASK_ID',
                     help='Wait for these existing queue tasks to complete')
    args = cli.parse_args(argv)
    if args.gpus is not None and (min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus))):
        cli.error('--gpus must list distinct nonnegative physical GPU indices')
    run, out = Path('runs')/experiment, Path('artifacts')/experiment
    protocol = read(run/'PROTOCOL.json')
    model = protocol['models']['tsinghua']['path']
    if not (Path(model)/'config.json').is_file():
        cli.error(f'Download the configured model to {model} first')
    code = revision()
    plan_path = out/'PLAN.json'
    plan = dict(code=code, experiment=experiment, model=model)
    if plan_path.exists() and read(plan_path) != plan:
        cli.error(f'{plan_path} already pins this experiment to a different checkout or model')
    published = out/'REPORT_COMPLETE.json'
    if plan_path.exists() and published.exists() and read(published).get('status') == 'COMPLETE':
        print(f'Already reported: {out/"REPORT.md"}')
        return
    receipt = out/'calibration/COMPLETE.json'
    if receipt.exists():
        done = read(receipt)
        if done.get('status') == 'COMPLETE' and (done.get('code'), done.get('model')) != (code, model):
            cli.error(f'{receipt} is from a different checkout or model')
    write(plan_path, plan)
    entry = run/'main.py'
    common = dict(code=code, priority=args.priority)
    prepare = submit_stage(entry, experiment+'.prepare', 'prepare',
                           after=args.after, complete=out/'DATA_READY.json', **common)
    probe = submit_stage(entry, experiment+'.preflight', 'preflight', gpu_count=1,
                         gpu_indices=args.gpus, after=[*args.after, prepare], complete=receipt, **common)
    forward = ['--priority', args.priority]
    if args.gpus is not None:
        forward += ['--gpus', *args.gpus]
    submit_stage(entry, experiment+'.submit-workers', 'submit-workers', forward,
                 after=[*args.after, prepare, probe], **common)


def preflight(experiment, argv):
    from runs.warmup_key_replay.calibrate import main as calibrate
    from runs.warmup_key_replay.smoke import smoke
    from runs.warmup_key_replay.campaign import main as worker

    cli = argparse.ArgumentParser(description='Run CUDA and end-to-end smoke plus memory calibration.')
    cli.add_argument('--batches',type=int,nargs='+',default=[2,4,8,16,32])
    args = cli.parse_args(argv)
    out = Path('artifacts')/experiment
    protocol = read(Path('runs')/experiment/'PROTOCOL.json')
    model = protocol['models']['tsinghua']['path']
    smoke(Path(model),protocol['adapters']['rms_epsilon'],out/'smoke/KERNEL.json',revision())
    profile = calibrate(['--experiment',experiment,'--model',model,'--batches',*map(str,args.batches)])
    choice = max(profile['profiles']['natural'],key=lambda p:p['samples_per_second'])
    worker(['--line','natural','--arm','G5-C','--seed',str(protocol['seeds'][0]),'--model',model,
            '--data','datasets/warmup_key_replay/e2e-smoke','--out',str(out/'smoke/e2e'),
            '--context-limit',str(protocol['models']['tsinghua']['context_limit']),
            '--microbatch',str(choice['batch_size']),
            '--train-token-budget',str(choice['token_budget']),'--eval-batch','8'])
    write(out/'calibration/COMPLETE.json',dict(status='COMPLETE',code=revision(),model=model,utc=utc()))


def submit_campaign(experiment, argv):
    from scripts.workflow import submit_stage

    cli = submission_parser('Submit calibrated fits and reports after a successful preflight.')
    args = cli.parse_args(argv)
    run,out = Path('runs')/experiment,Path('artifacts')/experiment
    protocol = read(run/'PROTOCOL.json')
    profile = read(out/'calibration/PROFILE.json')
    finish = read(out/'calibration/COMPLETE.json')
    code = revision()
    for doc in (profile,finish):
        if doc['status']!='COMPLETE' or doc['code']!=code:
            cli.error('Run the preflight for this checkout before submission')
    model = protocol['models']['tsinghua']
    if any(doc['model'] != model['path'] for doc in (profile, finish)):
        cli.error('Profile was measured using a different model')
    entry = run/'main.py'
    common = dict(code=code, priority=args.priority)
    arms = list(protocol['repeat'])
    arms.sort(key=lambda arm: ['G5-B','G5-C','G5','G1','G2','G3','G4','G5-template'].index(arm))
    workers = []
    for line,eval_batch in (('natural',8),('mechanism',16)):
        for arm in arms:
            if arm=='G5-template' and line=='mechanism':
                continue
            for seed in protocol['seeds']:
                worker = ['--line', line, '--arm', arm, '--seed', seed, '--model', model['path'],
                          '--context-limit', model['context_limit'], '--data', f'datasets/{experiment}/{line}',
                          '--out', out, '--microbatch', '{batch_size}', '--train-token-budget', '{token_budget}',
                          '--eval-batch', eval_batch, '--epochs', protocol['training']['epochs']]
                base = out/line/arm/str(seed)
                config = base/'train/CONFIG.json'
                if config.exists() and read(config)['code'] != code:
                    cli.error(f'{config} belongs to a different checkout')
                workers.append((f'{experiment}.{line}.{arm}.{seed}', worker, line, base/'eval/COMPLETE.json'))
    after = [
        submit_stage(entry, name, 'worker', worker, gpu_count=1, gpu_indices=args.gpus,
                     effective_batch_size=protocol['training']['effective_batch'],
                     batch_profiles=profile['profiles'][line], complete=receipt, **common)
        for name, worker, line, receipt in workers
    ]
    collect = submit_stage(entry, experiment+'.collect', 'collect', after=after,
                           complete=out/'COMPLETE.json', **common)
    submit_stage(entry, experiment+'.report', 'report', ['--append'], after=[collect],
                 complete=out/'REPORT_COMPLETE.json', **common)


def main(argv=None, experiment='warmup_key_replay'):
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else '--help'
    tail = args[1:]
    if action in ('prepare', 'preflight', 'submit-workers', 'worker', 'collect', 'report'):
        from scripts.workflow import check_checkout
        check_checkout()
    if action in ('-h','--help'):
        print(f'{experiment}: submit, progress, report')
        print('Manual stages: prepare, submit-smoke, submit-workers')
    elif action=='prepare':
        from scripts.prepare_datasets import main as prepare
        prepare((['--short'] if experiment.endswith('_deadline') else [])+tail)
        write(Path('artifacts')/experiment/'DATA_READY.json',dict(status='COMPLETE',code=revision(),utc=utc()))
    elif action=='submit-smoke':
        from scripts.smoke.jobs import submit_probe
        submit_probe(experiment+'.preflight',Path('runs')/experiment/'main.py','preflight',
                     Path('artifacts')/experiment/'calibration','COMPLETE.json',tail)
    elif action=='preflight':
        preflight(experiment,tail)
    elif action=='submit':
        submit_workflow(experiment,tail)
    elif action=='submit-workers':
        submit_campaign(experiment,tail)
    elif action=='worker':
        from runs.warmup_key_replay.campaign import main as worker
        worker(tail)
    elif action=='collect':
        from scripts.report.warmup_collect import main as collect
        collect(['--experiment',experiment,*tail])
    elif action=='report':
        from scripts.report.append_results import main as report
        report(['--experiment',experiment,*tail])
    elif action=='progress':
        from scripts.report.progress import main as progress
        progress(['--match',experiment+'.',*tail])
    else:
        raise SystemExit(f'Unknown action: {action}')


if __name__ == '__main__':
    main()
