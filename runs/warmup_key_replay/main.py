"""Warmup / Key Replay experiment entry point."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from scripts.common import read,revision,write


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
    write(out/'calibration/COMPLETE.json',dict(status='COMPLETE',code=revision(),model=model))


def submit_campaign(experiment, argv):
    from scripts.queue import submit

    cli = argparse.ArgumentParser(description='Submit one independent fit per arm and seed.')
    cli.add_argument('--gpus',type=int,nargs='+')
    cli.add_argument('--priority',type=int,default=50)
    args = cli.parse_args(argv)
    run,out = Path('runs')/experiment,Path('artifacts')/experiment
    protocol = read(run/'PROTOCOL.json')
    profile = read(out/'calibration/PROFILE.json')
    finish = read(out/'calibration/COMPLETE.json')
    for doc in (profile,finish):
        if doc['status']!='COMPLETE' or doc['code']!=revision():
            cli.error('Run the preflight for this checkout before submission')
    model = protocol['models']['tsinghua']
    if profile['model'] != model['path']:
        cli.error('Profile was measured using a different model')
    command = [sys.executable,'-u',str(run/'main.py')]
    after = []
    arms = list(protocol['repeat'])
    arms.sort(key=lambda arm: ['G5-B','G5-C','G5','G1','G2','G3','G4','G5-template'].index(arm))
    for line,eval_batch in (('natural',8),('mechanism',16)):
        for arm in arms:
            if arm=='G5-template' and line=='mechanism':
                continue
            for seed in protocol['seeds']:
                argv = command+['worker','--line',line,'--arm',arm,'--seed',str(seed),'--model',model['path'],
                                '--context-limit',str(model['context_limit']),'--data',f'datasets/{experiment}/{line}',
                                '--out',str(out),'--microbatch','{batch_size}','--train-token-budget','{token_budget}',
                                '--eval-batch',str(eval_batch),'--epochs',str(protocol['training']['epochs'])]
                task = submit(dict(name=f'{experiment}.{line}.{arm}.{seed}',priority=args.priority,
                                   gpu_indices=args.gpus,effective_batch_size=protocol['training']['effective_batch'],
                                   batch_profiles=profile['profiles'][line],argv=argv,
                                   complete=str(out/line/arm/str(seed)/'eval/COMPLETE.json')))
                if task:
                    after.append(task)
    submit(dict(name=f'{experiment}.collect',gpu_count=0,priority=args.priority,after=after,
                complete=str(out/'COMPLETE.json'),argv=command+['collect']))


def main(argv=None, experiment='warmup_key_replay'):
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else '--help'
    tail = args[1:]
    if action in ('-h','--help'):
        print(f'{experiment}: prepare, submit-smoke, submit, progress, report')
    elif action=='prepare':
        from scripts.prepare_datasets import main as prepare
        prepare((['--short'] if experiment.endswith('_deadline') else [])+tail)
    elif action=='submit-smoke':
        from scripts.smoke.jobs import submit_probe
        submit_probe(experiment+'.preflight',Path('runs')/experiment/'main.py','preflight',
                     Path('artifacts')/experiment/'calibration','COMPLETE.json',tail)
    elif action=='preflight':
        preflight(experiment,tail)
    elif action=='submit':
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
