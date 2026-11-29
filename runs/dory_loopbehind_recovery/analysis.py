"""Validate frozen BBEH shards and compute paired accuracy intervals."""

from collections import defaultdict
from datetime import datetime

import numpy as np

from scripts.common import ROOT, read, revision, rows, utc, write
from scripts.eval.shards import load_shards
from scripts.report.append_results import BEIJING, dory, publish, table


def bbeh_ids():
    data = read(ROOT/'datasets/bbeh/bbeh_data.json')
    groups = defaultdict(list)
    for index, row in enumerate(data):
        if row['mini'] == 1:
            groups[row['task']].append(str(index))
    if len(groups) != 23 or any(len(ids) != 20 for ids in groups.values()):
        raise ValueError('Expected the frozen BBEH-Mini panel of 23 tasks with 20 items each')
    return dict(sorted(groups.items()))


def paired(groups, left, right, rng, draws):
    estimates, per_task = [], []
    boot_total = np.zeros(draws)
    total = 0
    for name, ids in groups.items():
        a = np.array([left[i] for i in ids], dtype=np.int8)
        b = np.array([right[i] for i in ids], dtype=np.int8)
        diffs = a - b
        boot = diffs[rng.integers(len(ids), size=(draws, len(ids)))].sum(axis=1)
        boot_total += boot
        total += len(ids)
        estimates.append(diffs)
        per_task.append(dict(task=name, n=len(ids), left=int(sum(a)), right=int(sum(b)),
                             improved=int(sum(diffs > 0)), regressed=int(sum(diffs < 0)),
                             delta_pp=float(100 * diffs.mean()),
                             ci95_pp=(100 * np.quantile(boot / len(ids), [.025, .975])).tolist()))
    diffs = np.concatenate(estimates)
    return dict(n=total, delta_pp=float(100 * diffs.mean()),
                ci95_pp=(100 * np.quantile(boot_total / total, [.025, .975])).tolist(),
                improved=int(sum(diffs > 0)), regressed=int(sum(diffs < 0)), by_task=per_task)


def bbeh_report(source, out, draws, seed):
    plan, result, finish = (read(source/f'{name}.json') for name in ('PLAN', 'RESULTS', 'COMPLETE'))
    if plan['benchmark'] != 'bbeh' or plan['rows'] != 460 or any(
        record['status'] != 'COMPLETE' for record in (result, finish)
    ) or result['code'] != plan['code']:
        raise ValueError('BBEH results must match the completed frozen plan')
    groups = bbeh_ids()
    all_ids = {item for ids in groups.values() for item in ids}
    category = {item: group for group, ids in groups.items() for item in ids}
    seeds = {item: result['base_seed'] + i for i, item in enumerate(sorted(all_ids, key=int))}
    scores = {}
    for policy in plan['policies']:
        stems = [source/f'bbeh.{policy}.{rank}' for rank in range(plan['shards'])]
        records, _ = load_shards(stems, plan, all_ids)
        totals = result['results']['bbeh'][policy]
        if any(type(row['correct']) is not bool or row['category'] != category[row['id']]
               or row['seed'] != seeds[row['id']] for row in records) or (
            len(records), sum(row['correct'] for row in records)
        ) != (totals['total'], totals['correct']):
            raise ValueError(f'Frozen BBEH counts disagree with per-item rows for {policy}')
        scores[policy] = {row['id']: row['correct'] for row in records}
    comparisons = {}
    rng = np.random.default_rng(seed)
    for control in ('lb_o1', 'lb_o4', 'native_last'):
        comparisons[control] = paired(groups, scores['lb_progress'], scores[control], rng, draws)
    out.mkdir(parents=True, exist_ok=True)
    now = utc()
    write(out/'RESULTS.json', dict(status='COMPLETE', utc=now, code=revision(), source_code=plan['code'],
                                  source=str(source), source_utc=finish['utc'], draws=draws,
                                  seed=seed, comparisons=comparisons))

    def estimate(row):
        lo, hi = row['ci95_pp']
        return f"{row['delta_pp']:+.2f}", f'[{lo:+.2f}, {hi:+.2f}]'

    body = [f'## Dory BBEH 逐题配对统计\n\n原结果 commit `{plan["code"][:7]}`。'
            f'按 23 个子任务分层，在同一题上配对重采样 {draws:,} 次，bootstrap seed {seed}。']
    for control, row in comparisons.items():
        wins = sum(task['delta_pp'] > 0 for task in row['by_task'])
        ties = sum(task['delta_pp'] == 0 for task in row['by_task'])
        delta, ci = estimate(row)
        body.append(f'### lb_progress 对 {control}\n\n总体 {delta} pp，95% CI {ci} pp。'
                    f'改对 {row["improved"]} 题，改错 {row["regressed"]} 题。'
                    f'子任务正向 {wins} 项、持平 {ties} 项、负向 {23-wins-ties} 项。')
        body.append(table(['子任务', '题数', '两者答对数', '改对', '改错', 'Δ pp', '95% CI pp'],
                          [[r['task'], r['n'], f'{r["left"]}/{r["right"]}', r['improved'],
                            r['regressed'], *estimate(r)] for r in row['by_task']]))
    text = '\n\n'.join(body) + '\n\n子任务区间用于探索，每项 20 题，未做多重比较校正。\n'
    (out/'REPORT.md').write_text(text, encoding='utf-8')
    publish(out, 'dory_loopbehind_recovery.bbeh_paired', datetime.fromisoformat(now).astimezone(BEIJING), text)
    write(out/'COMPLETE.json', dict(status='COMPLETE', utc=now))


def complete_case(out):
    plan, finish, result = (read(out/f'{kind}.json') for kind in ('PLAN', 'COMPLETE', 'RESULTS'))
    if (finish['status'] != 'COMPLETE' or result['status'] != 'COMPLETE'
            or result['code'] != plan['code']):
        raise ValueError(f'Incomplete case {out}')
    return plan, finish, result


def case_report(out):
    plan, finish, result = complete_case(out)
    key = out.relative_to(ROOT/'artifacts').as_posix().replace('/', '.') if out.is_absolute() else (
        out.relative_to('artifacts').as_posix().replace('/', '.')
    )
    bench = plan['benchmark']
    text = (f"## {key}\n\nDory K{plan['loop_depth']}，Output KV 刷新 {plan['refresh']}，"
            f"基准 {bench}，`{plan['code'][:7]}`。\n\n{dory(result, bench)}\n\n"
            f"原始结果位于 `{out.as_posix()}`。\n")
    (out/'REPORT.md').write_text(text, encoding='utf-8')
    publish(out, key, datetime.fromisoformat(finish['utc']).astimezone(BEIJING), text)


def matched_scores(out, plan):
    benchmark = plan['benchmark']
    if benchmark == 'bbeh':
        ids = {key for keys in bbeh_ids().values() for key in keys}
    elif benchmark == 'imo_answerbench':
        import pyarrow.parquet as pq

        p = ROOT/'datasets/imo_answerbench/data/train-00000-of-00001.parquet'
        ids = set(pq.read_table(p, columns=['Problem ID']).column('Problem ID').to_pylist())
    else:
        p = ROOT/'datasets/omni_math/test.jsonl'
        ids = {str(i) for i, r in enumerate(rows(p)) if float(r['difficulty']) >= 7 and str(r['answer'] or '').strip()}
    if 'item_ids' in plan:
        ids &= set(plan['item_ids'])
    if len(ids) != plan['rows']:
        raise ValueError(f'Incorrect matched comparison panel in {out}')
    scores, groups = {}, defaultdict(list)
    judge_file = out/'omni_judge_scores.jsonl'
    judged = {(r['policy'], r['id']): r['judgement'] for r in rows(judge_file)} if judge_file.is_file() else {}
    for policy in plan['policies']:
        stems = [out/f'{benchmark}.{policy}.{rank}' for rank in range(plan['shards'])]
        records, _ = load_shards(stems, plan, ids)
        if not groups:
            for record in records:
                category = record['category']
                label = ' / '.join(sorted(map(str, category))) if isinstance(category, list) else str(category)
                groups[label].append(record['id'])
        scores[policy] = {r['id']: (judged[(policy, r['id'])] == 'TRUE'
                                   if (policy, r['id']) in judged else r['correct']) for r in records}
    return {name: sorted(ids) for name, ids in sorted(groups.items())}, scores


def study_report(out, draws, seed):
    study = read(out/'STUDY.json')
    cases = {key: complete_case(out/key) for key in study['cases']}
    rng = np.random.default_rng(seed)
    comparisons = {}

    def compare(key, label, left, right, groups):
        comparisons[f'{key} {label}'] = paired(groups, left, right, rng, draws)

    overview = []
    ablation = {}
    repeat_deltas = defaultdict(list)
    for key, (plan, _, result) in cases.items():
        groups, scores = matched_scores(out/key, plan)
        policies = result['results'][plan['benchmark']]
        for policy, value in policies.items():
            if sum(scores[policy].values()) != value['correct']:
                raise ValueError(f'{key} {policy}: per-item scores disagree with aggregate')
            tuning = [r['stats'] for r in result['shards'] if r['policy'] == policy and r.get('stats')]
            hours = sum(r['elapsed_seconds'] for r in tuning) / 3600
            decode = sum(r['decode_seconds'] for r in tuning)
            tokens = sum(r['generated_tokens'] for r in tuning)
            peak = max((r['peak_reserved_mib'] for r in tuning), default=0)
            overview.append([key, policy, value['total'], f"{value['acc_pp']:.2f}",
                             f"{value['mean_new_tokens']:.0f}", f'{hours:.2f}',
                             f'{tokens/decode:.1f}' if decode else '—', f'{peak:.0f}' if peak else '—'])
        if 'native_last' in scores:
            compare(key, 'progress − native_last', scores['lb_progress'], scores['native_last'], groups)
            compare(key, 'progress − o1', scores['lb_progress'], scores['lb_o1'], groups)
            if not key.startswith('ablation/'):
                for label in ('progress − native_last', 'progress − o1'):
                    repeat_deltas[(plan['benchmark'], label)].append(
                        (plan['seed'], comparisons[f'{key} {label}']['delta_pp']))
        if key.startswith('ablation/'):
            ablation[key] = (groups, scores)
    if ablation:
        ref_groups, ref = ablation['ablation/k4-all']
        for key, (groups, scores) in ablation.items():
            if cases[key][0]['refresh'] != 'all':
                if groups.keys() != ref_groups.keys() or any(set(groups[g]) != set(ref_groups[g]) for g in groups):
                    raise ValueError('Selective refresh must use the same K4 items')
                compare(key, 'selective − full refresh', scores['lb_progress'], ref['lb_progress'], groups)
        by_depth = sorted((cases[key][0]['loop_depth'], key) for key in ablation if cases[key][0]['refresh'] == 'all')
        _, base = by_depth[0]
        base_groups, base_scores = ablation[base]
        for depth, key in by_depth[1:]:
            groups, scores = ablation[key]
            if groups != base_groups:
                raise ValueError('Depth comparison requires the same question IDs and strata')
            for policy in ('lb_o1', 'lb_progress'):
                baseline = {i: int(base_scores['native_last'][i]) - int(base_scores[policy][i])
                            for i in base_scores[policy]}
                current = {i: int(scores['native_last'][i]) - int(scores[policy][i]) for i in scores[policy]}
                compare(key, f'{policy} loss gap vs K{by_depth[0][0]}', current, baseline, groups)
    repeat_rows = [[bench, label, ', '.join(f'{s}: {d:+.2f}' for s, d in pairs),
                    f'{np.mean([d for _, d in pairs]):+.2f}', f'{np.std([d for _, d in pairs], ddof=1):.2f}']
                   for (bench, label), pairs in repeat_deltas.items() if len(pairs) > 1]
    dest = out/'summary'
    when = max(datetime.fromisoformat(finish['utc']) for _, finish, _ in cases.values())
    dest.mkdir(parents=True, exist_ok=True)
    write(dest/'RESULTS.json', dict(status='COMPLETE', utc=when.isoformat(), code=study['code'],
                                   draws=draws, seed=seed, comparisons=comparisons, seed_spread=repeat_rows))
    text = '\n\n'.join([
        '## Dory LoopBehind 跨基准与恢复消融',
        table(['条件', '策略', '题数', '准确率 %', '平均输出 token', '生成 GPU 小时', '解码 tok/s', '峰值 MiB'], overview),
        table(['配对比较', '正向题数', '负向题数', '差值 pp', '95% CI pp'],
              [[key, r['improved'], r['regressed'], f"{r['delta_pp']:+.2f}",
                f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}]"] for key, r in comparisons.items()]),
        '按子任务或问题类别分层，对同一题配对。每个采样 seed 单独报告。消融子集用于机制筛选。',
        *([table(['基准', '配对比较', '各 seed 的差值 pp', '跨 seed 均值 pp', '跨 seed 标准差 pp'], repeat_rows)]
          if repeat_rows else []),
    ]) + '\n'
    (dest/'REPORT.md').write_text(text, encoding='utf-8')
    publish(dest, 'dory_loopbehind_recovery.summary', when.astimezone(BEIJING), text)
