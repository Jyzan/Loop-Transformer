"""Measure Warmup / Key Replay on representative and longest training rows."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from scripts.common import read, revision, write


def entry(module, *args):
    subprocess.run([sys.executable, '-um', module, *map(str,args)], check=True)


def calibrated(middle, longest):
    usable = [c for c in longest['candidates'] if c['status']=='ok']
    output = []
    for med in middle['candidates']:
        if med['status']!='ok' or not usable:
            continue
        size = med['size']
        worst = max((c for c in usable if c['size']<=size), key=lambda c:c['size'], default=None)
        if not worst:
            continue
        output.append(dict(batch_size=size,
                           token_budget=min(size*med['width'], worst['size']*worst['width']),
                           peak_mib=math.ceil(max(med['peak_reserved'],worst['peak_reserved'])/2**20),
                           samples_per_second=min(size/med['elapsed_s'],worst['size']/worst['elapsed_s'])))
    if not output:
        raise RuntimeError('No measured candidate fit the representative and longest rows')
    return output


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', choices=('warmup_key_replay','warmup_key_replay_deadline'), default='warmup_key_replay_deadline')
    cli.add_argument('--model', type=Path, default=Path('models/Qwen3-4B'))
    cli.add_argument('--batches', type=int, nargs='+', default=[1,2,4,8,16,32])
    args = cli.parse_args(argv)
    if any(b not in (1,2,4,8,16,32) for b in args.batches):
        cli.error('Each candidate must divide effective batch 32')
    import torch

    out = Path('artifacts')/args.experiment/'calibration'
    doc = dict(status='COMPLETE', code=revision(), model=str(args.model),
               gpu=torch.cuda.get_device_name(), profiles={})
    for line in ('natural','mechanism'):
        layout = out/line/'lengths'
        entry('runs.warmup_key_replay.profile_data', '--model',args.model,'--data',Path('datasets')/args.experiment/line,
              '--line',line,'--context-limit',32768,'--out',layout)
        for bank in ('median','longest'):
            entry('runs.warmup_key_replay.run','profile','--model',args.model,'--arm','G3','--seed',20260927,
                  '--context-limit',32768,'--train',layout/f'{bank}.jsonl','--out',out/line/bank,
                  '--microbatch', *args.batches)
        doc['profiles'][line] = calibrated(read(out/line/'median/PROFILE.json'), read(out/line/'longest/PROFILE.json'))
    write(out/'PROFILE.json',doc)
    print(json.dumps(doc,indent=2))
    return doc


if __name__ == '__main__':
    main()
