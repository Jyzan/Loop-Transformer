"""Submit the frozen Qwen3-0.6B LoopBehind MuSiQue comparison."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import tarfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.common import ROOT, jsonl, read, revision, rows, utc, write
from scripts.workflow import check_checkout, submit_stage


NAME = 'qwen06b_loopbehind'
ENTRY = Path('runs')/NAME/'main.py'
OUT = Path('artifacts')/NAME
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))


def enqueue(stage, task, *argv, **spec):
    return submit_stage(ENTRY, f'{NAME}.{task}', stage, argv, **spec)


def submit(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, nargs='+', default=PROTOCOL['gpu_indices'])
    args = parser.parse_args(argv)
    if min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus)):
        parser.error('Specify distinct nonnegative physical GPU indices')
    code = revision()
    plan = OUT/'PLAN.json'
    frozen = dict(code=code, protocol=PROTOCOL)
    if plan.exists() and read(plan) != frozen:
        raise ValueError(f'{plan} already freezes this study at another checkout')
    if (OUT/'REPORT_COMPLETE.json').is_file():
        print(OUT/'REPORT.md')
        return
    write(plan, frozen)
    prepare = enqueue('prepare', 'prepare', code=code, priority=80, complete=OUT/'DATA_READY.json')
    profile = enqueue('profile', 'profile', code=code, priority=70, gpu_count=1, gpu_indices=args.gpus,
                      after=[prepare], complete=OUT/'PROFILE.json', max_retries=0)
    enqueue('register', 'register', *args.gpus, code=code, priority=60, after=[prepare, profile])


def select_panel():
    spec = PROTOCOL['panel']
    grouped = defaultdict(list)
    with tarfile.open(ROOT/spec['archive'], 'r:gz') as bundle:
        with bundle.extractfile(spec['member']) as stream:
            for line in stream:
                row = json.loads(line)
                if row['source'] == 'musique' and row['hop'] in (3, 4):
                    grouped[row['hop']].append(row)
    def sample(rng, excluded):
        result = []
        for hop in (3, 4):
            cohort = sorted((r for r in grouped[hop] if r['id'] not in excluded), key=lambda row: row['id'])
            result.extend(rng.sample(cohort, spec['rows_per_hop']))
        return result

    excluded = {r['id'] for r in sample(random.Random(spec['exclude_pilot_seed']), set())}
    rng = random.Random(spec['seed'])
    panel = sample(rng, excluded)
    if len({row['id'] for row in panel}) != len(panel):
        raise ValueError('Duplicated MuSiQue IDs')
    rng.shuffle(panel)
    return panel


def prepare():
    model = PROTOCOL['model']
    target = Path(model['path'])
    if not ((target/'config.json').is_file() and (target/'tokenizer.json').is_file()
            and any(target.glob('*.safetensors'))):
        from huggingface_hub import snapshot_download

        snapshot_download(model['repo'], revision=model['revision'], local_dir=target)
    metadata = target/'.cache/huggingface/download/config.json.metadata'
    verified = metadata.read_text(encoding='utf-8').splitlines()[0] if metadata.is_file() else None
    if verified is not None and verified != model['revision']:
        raise ValueError(f'{target} reports model revision {verified}, expected {model["revision"]}')
    panel = select_panel()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'PANEL.jsonl'
    tmp = path.with_suffix('.partial')
    jsonl(tmp, panel)
    tmp.replace(path)
    write(OUT/'DATA_READY.json', dict(status='COMPLETE', utc=utc(), code=revision(), rows=len(panel),
                                    model=model, model_revision_verified=verified,
                                    by_hop={hop: sum(r['hop'] == hop for r in panel) for hop in (3, 4)}))


def register(gpus):
    from math import ceil

    code = revision()
    profile = read(OUT/'PROFILE.json')
    if profile['code'] != code or profile['status'] != 'COMPLETE':
        raise ValueError('Calibration receipt does not match the current study')
    after = []
    for arm, sizes in profile['profiles'].items():
        candidates = [dict(batch_size=p['batch_size'], peak_mib=ceil(p['peak_mib']),
                           samples_per_second=p['tokens_per_second']) for p in sizes if p['status'] == 'ok']
        for rank in range(PROTOCOL['shards']):
            task = enqueue('shard', f'{arm}.{rank}', arm, rank, '{batch_size}', code=code, priority=50,
                           gpu_count=1, gpu_indices=list(map(int, gpus)), batch_profiles=candidates,
                           complete=OUT/arm/f'{rank}.COMPLETE.json')
            after.append(task)
    enqueue('report', 'report', code=code, priority=40, after=after, complete=OUT/'REPORT_COMPLETE.json')


def main():
    os.chdir(ROOT)
    mode, *args = sys.argv[1:] or ['submit']
    if mode == 'submit' or mode.startswith('-'):
        return submit([mode, *args] if mode.startswith('-') else args)
    check_checkout()
    if mode == 'prepare':
        return prepare()
    if mode == 'register':
        return register(args)
    if mode == 'progress':
        from scripts.report.progress import main as progress
        return progress(['--match', NAME])
    if mode == 'report':
        from runs.qwen06b_loopbehind.report import report
        return report(PROTOCOL, OUT, list(rows(OUT/'PANEL.jsonl')))
    if mode in ('profile', 'shard'):
        from runs.qwen06b_loopbehind import evaluate
        panel = list(rows(OUT/'PANEL.jsonl'))
        if mode == 'profile':
            return evaluate.calibrate(PROTOCOL, panel, OUT/'PROFILE.json')
        arm, rank, batch = args
        if arm not in PROTOCOL['arms'] or not 0 <= int(rank) < PROTOCOL['shards']:
            raise ValueError('Unrecognized experiment shard')
        if evaluate.torch.cuda.get_device_name() != read(OUT/'PROFILE.json')['gpu']:
            raise RuntimeError('Formal jobs require the same GPU model as calibration')
        return evaluate.shard(PROTOCOL, panel, OUT/arm, arm, int(rank), int(batch))
    raise SystemExit(f'Unknown command {mode}')


if __name__ == '__main__':
    main()
