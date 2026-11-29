"""Submit a frozen Qwen3 LoopBehind MuSiQue comparison."""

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


ENTRY = Path('runs/qwen06b_loopbehind/main.py')
PROTOCOL = read(Path(__file__).with_name('PROTOCOL.json'))


def submit(argv, protocol, out, enqueue):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, nargs='+', default=protocol['gpu_indices'])
    args = parser.parse_args(argv)
    if min(args.gpus) < 0 or len(args.gpus) != len(set(args.gpus)):
        parser.error('Specify distinct nonnegative physical GPU indices')
    code = revision()
    plan = out/'PLAN.json'
    frozen = dict(code=code, protocol=protocol)
    if plan.exists() and read(plan) != frozen:
        raise ValueError(f'{plan} already freezes this study at another checkout')
    if (out/'REPORT_COMPLETE.json').is_file():
        print(out/'REPORT.md')
        return
    write(plan, frozen)
    prepare = enqueue('prepare', 'prepare', code=code, priority=80, complete=out/'DATA_READY.json')
    profile = enqueue('profile', 'profile', code=code, priority=70, gpu_count=1, gpu_indices=args.gpus,
                      after=[prepare], complete=out/'PROFILE.json', max_retries=0)
    enqueue('register', 'register', *args.gpus, code=code, priority=60, after=[prepare, profile])


def select_panel(spec):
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

    pilot_seed = spec.get('exclude_pilot_seed')
    excluded = set() if pilot_seed is None else {r['id'] for r in sample(random.Random(pilot_seed), set())}
    rng = random.Random(spec['seed'])
    panel = sample(rng, excluded)
    if len({row['id'] for row in panel}) != len(panel):
        raise ValueError('Duplicated MuSiQue IDs')
    rng.shuffle(panel)
    return panel


def prepare(protocol, out, panel_builder):
    model = protocol['model']
    target = Path(model['path'])
    if not ((target/'config.json').is_file() and (target/'tokenizer.json').is_file()
            and any(target.glob('*.safetensors'))):
        from huggingface_hub import snapshot_download

        snapshot_download(model['repo'], revision=model['revision'], local_dir=target)
    metadata = target/'.cache/huggingface/download/config.json.metadata'
    verified = metadata.read_text(encoding='utf-8').splitlines()[0] if metadata.is_file() else None
    if verified is not None and verified != model['revision']:
        raise ValueError(f'{target} reports model revision {verified}, expected {model["revision"]}')
    panel = panel_builder(protocol['panel'])
    out.mkdir(parents=True, exist_ok=True)
    path = out/'PANEL.jsonl'
    tmp = path.with_suffix('.partial')
    jsonl(tmp, panel)
    tmp.replace(path)
    receipt = dict(status='COMPLETE', utc=utc(), code=revision(), rows=len(panel),
                   model=model, model_revision_verified=verified,
                   by_hop={hop: sum(r['hop'] == hop for r in panel) for hop in (3, 4)})
    if 'official_dev' in protocol['panel']:
        receipt.update(matched_06b=sum(bool(row.get('matched_06b')) for row in panel),
                       pilot_rows=sum(bool(row.get('pilot')) for row in panel))
    write(out/'DATA_READY.json', receipt)


def register(gpus, protocol, out, enqueue):
    from math import ceil

    code = revision()
    profile = read(out/'PROFILE.json')
    if profile['code'] != code or profile['status'] != 'COMPLETE':
        raise ValueError('Calibration receipt does not match the current study')
    after = []
    for arm, sizes in profile['profiles'].items():
        candidates = [dict(batch_size=p['batch_size'], peak_mib=ceil(p['peak_mib']),
                           samples_per_second=p['tokens_per_second']) for p in sizes if p['status'] == 'ok']
        for rank in range(protocol['shards']):
            task = enqueue('shard', f'{arm}.{rank}', arm, rank, '{batch_size}', code=code, priority=50,
                           gpu_count=1, gpu_indices=list(map(int, gpus)), batch_profiles=candidates,
                           complete=out/arm/f'{rank}.COMPLETE.json')
            after.append(task)
    enqueue('report', 'report', code=code, priority=40, after=after, complete=out/'REPORT_COMPLETE.json')


def main(entry=ENTRY, protocol=PROTOCOL, panel_builder=select_panel):
    os.chdir(ROOT)
    name = entry.parent.name
    out = Path('artifacts')/name

    def enqueue(stage, task, *argv, **spec):
        return submit_stage(entry, f'{name}.{task}', stage, argv, **spec)

    mode, *args = sys.argv[1:] or ['submit']
    if mode == 'submit' or mode.startswith('-'):
        return submit([mode, *args] if mode.startswith('-') else args, protocol, out, enqueue)
    check_checkout()
    if mode == 'prepare':
        return prepare(protocol, out, panel_builder)
    if mode == 'register':
        return register(args, protocol, out, enqueue)
    if mode == 'progress':
        from scripts.report.progress import main as progress
        return progress(['--match', name])
    if mode == 'report':
        from runs.qwen06b_loopbehind.report import report
        return report(protocol, out, list(rows(out/'PANEL.jsonl')))
    if mode in ('profile', 'shard'):
        from runs.qwen06b_loopbehind import evaluate
        panel = list(rows(out/'PANEL.jsonl'))
        if mode == 'profile':
            return evaluate.calibrate(protocol, panel, out/'PROFILE.json')
        arm, rank, batch = args
        if arm not in protocol['arms'] or not 0 <= int(rank) < protocol['shards']:
            raise ValueError('Unrecognized experiment shard')
        if evaluate.torch.cuda.get_device_name() != read(out/'PROFILE.json')['gpu']:
            raise RuntimeError('Formal jobs require the same GPU model as calibration')
        return evaluate.shard(protocol, panel, out/arm, arm, int(rank), int(batch))
    raise SystemExit(f'Unknown command {mode}')


if __name__ == '__main__':
    main()
