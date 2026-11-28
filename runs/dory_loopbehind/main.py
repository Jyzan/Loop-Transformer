"""Run or submit an experiment stage from the project root."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

ENTRY = Path('runs/dory_loopbehind/main.py')
OUT = Path('artifacts/dory_loopbehind')


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else '--help'
    if action == 'submit':
        from runs.dory_loopbehind.submit import main as submit
        submit(args[1:])
    elif action in ('submit-smoke','submit-calibration'):
        from scripts.smoke.jobs import submit_probe
        smoke = action == 'submit-smoke'
        out = OUT/('smoke' if smoke else 'calibration')
        defaults = ['--out',str(out)]
        if smoke:
            defaults += ['--cap','1024']
        submit_probe('dory.'+action,ENTRY,'smoke' if smoke else 'calibrate',out,
                     'SMOKE.json' if smoke else 'PROFILE.json',defaults+args[1:])
    elif action == 'progress':
        from scripts.report.progress import main as progress
        progress(['--match','dory.',*args[1:]])
    elif action == 'report':
        from scripts.report.append_results import main as report
        report(['--experiment','dory_loopbehind',*args[1:]])
    elif action in ('-h','--help'):
        print('Dory LoopBehind: data-check, submit-smoke, submit-calibration, submit, progress, report')
        print('Worker stages: smoke, calibrate, timing, shard, collect')
    else:
        from runs.dory_loopbehind.evaluate import main as evaluate
        evaluate(args)


if __name__ == '__main__':
    main()
