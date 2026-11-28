"""Assemble the formal campaign receipt after every selected checkpoint is scored."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    cli.add_argument('--experiment',choices=('warmup_key_replay','warmup_key_replay_deadline'),required=True)
    cli.add_argument('--results', type=Path)
    args = cli.parse_args(argv)
    run = root/'runs'/args.experiment
    out = args.results or root/'artifacts'/args.experiment
    protocol = load(run/'PROTOCOL.json')
    records, dates, models = [], [], set()
    for line in ('natural', 'mechanism'):
        arms = [a for a in protocol['repeat'] if line == 'natural' or a != 'G5-template']
        for seed in protocol['seeds']:
            for arm in arms:
                base = out/line/arm/str(seed)
                finish = load(base/'eval/COMPLETE.json')
                result = load(base/'eval/RESULTS.json')
                fit = load(base/'train/TRAIN_COMPLETE.json')
                cfg = fit['config']
                assert finish['status'] == 'COMPLETE' and cfg['arm'] == arm and cfg['seed'] == seed
                assert cfg['train_steps'] == protocol[line]['steps']
                assert result['selected_step'] == fit['best']['step']
                assert result['rows'] == protocol[line]['test']
                dates.append(finish['utc'])
                models.add(cfg['model'])
                records.append(dict(line=line, config=cfg, selected_step=result['selected_step'],
                                    eval_batch=result.get('batch'),
                                    train_seconds=sum(c['train_seconds'] for c in fit['candidates']),
                                    dev_seconds=sum(c['seconds'] for c in fit['candidates']),
                                    eval_seconds=result['seconds'], scores=result['scores'],
                                    latency=result['latency']))
    assert len(models) == 1
    comparisons = {}
    for line in ('natural', 'mechanism'):
        path = out/f'COMPARE_{line.upper()}.json'
        compare = root/'runs/warmup_key_replay/compare.py'
        subprocess.run([sys.executable, str(compare), '--results', str(out), '--line', line,
                        '--seed', *map(str, protocol['seeds']), '--draws', '10000', '--out', str(path)],
                       check=True)
        comparisons[line] = load(path)['comparisons']
    save(out/'RESULTS.json', dict(schema='warmup_key_replay', status='COMPLETE', model=models.pop(),
                                  new_trainings=len(records), runs=records, comparisons=comparisons))
    save(out/'COMPLETE.json', dict(status='COMPLETE', utc=max(dates)))


if __name__ == '__main__':
    main()
