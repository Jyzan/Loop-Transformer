"""Compare complete runs using paired questions or complete families."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def predictions(path, depth):
    assert read(path/'COMPLETE.json')['status'] == 'COMPLETE', path
    report = read(path/'RESULTS.json')
    with (path/f'predictions-k{depth}.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == len({r['id'] for r in rows}) == report['rows']
    return rows, report


def outcomes(rows, line):
    values = defaultdict(dict)
    if line == 'natural':
        for r in rows:
            if r['source'] == 'musique':
                values[r['hop']][r['id']] = int(r['em'])
    else:
        groups = defaultdict(list)
        for r in rows:
            groups[(r['source'], r['hop']), r['family']].append(r)
        for (stratum, family), records in groups.items():
            assert len(records) == len({r['world'] for r in records}) == 4
            values[stratum][family] = int(all(r['em'] for r in records))
    return values


def paired(left, right, draws, rng):
    strata = []
    per_seed = []
    for stratum in sorted(left[0]):
        ids = sorted(left[0][stratum])
        assert all(set(part[stratum]) == set(ids) for part in left+right)
        left_scores = np.array([[s[stratum][i] for i in ids] for s in left])
        right_scores = np.array([[s[stratum][i] for i in ids] for s in right])
        strata.append((left_scores-right_scores).mean(axis=0))
        per_seed.append(dict(stratum=str(stratum), n=len(ids),
                             left=left_scores.mean(axis=1).tolist(), right=right_scores.mean(axis=1).tolist(),
                             corrected=(left_scores > right_scores).sum(axis=1).tolist(),
                             regressed=(left_scores < right_scores).sum(axis=1).tolist()))
    n = sum(map(len, strata))
    bootstrap = np.zeros(draws)
    for part in strata:
        bootstrap += part[rng.integers(len(part), size=(draws, len(part)))].sum(axis=1) / n
    return dict(n=n, diff_pp=100*float(np.concatenate(strata).mean()),
                ci95_pp=(100*np.quantile(bootstrap, (.025, .975))).tolist(), per_seed=per_seed)


def timings(reports, depth):
    result = defaultdict(list)
    for report in reports:
        for row in report['latency']:
            if row['depth'] == depth and row['status'] == 'ok':
                result[row['size']].append(dict(width=row['width'], seconds=median(row['prefill_seconds']),
                                                kv_bytes=row['kv_bytes']))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results', type=Path, required=True)
    cli.add_argument('--line', choices=('natural', 'mechanism'), required=True)
    cli.add_argument('--seed', type=int, nargs='+', required=True)
    cli.add_argument('--draws', type=int, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    rng = np.random.default_rng(args.seed[0])
    comparisons = [('G5', 3, 'G1', 2), ('G5', 3, 'G2', 3), ('G3', 3, 'G2', 3),
                   ('G5', 3, 'G4', 3), ('G5-B', 3, 'G5', 3), ('G5-C', 3, 'G5', 3)]
    if args.line == 'natural':
        comparisons.append(('G5-template', 3, 'G5', 3))
    comparisons.extend((arm, 3, arm, 2) for arm in ('G5', 'G5-B', 'G5-C'))
    cache = {}

    def load(arm, depth):
        key = arm, depth
        if key not in cache:
            pairs = [predictions(args.results/args.line/arm/str(seed)/'eval', depth) for seed in args.seed]
            cache[key] = ([outcomes(rows, args.line) for rows, _ in pairs], [r for _, r in pairs])
        return cache[key]

    results = {}
    for arm, depth, control, base_depth in comparisons:
        scored, reports = load(arm, depth)
        baseline, controls = load(control, base_depth)
        tag = f'{arm}/K{depth} vs {control}/K{base_depth}'
        metrics = paired(scored, baseline, args.draws, rng)
        metrics.update(left_latency=timings(reports, depth), right_latency=timings(controls, base_depth),
                       left_selected_step=[r['selected_step'] for r in reports],
                       right_selected_step=[r['selected_step'] for r in controls])
        results[tag] = metrics
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(line=args.line, seeds=args.seed, comparisons=results), indent=2)+'\n',
                        encoding='utf-8')


if __name__ == '__main__':
    main()
