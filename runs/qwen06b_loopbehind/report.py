"""Verify all MuSiQue predictions and report matched accuracy, KV and latency."""

from datetime import datetime

import numpy as np

from runs.dory_loopbehind_recovery.analysis import paired
from scripts.common import read, revision, rows, write
from scripts.report.append_results import BEIJING, publish, table


LABEL = {
    'k1': '原生 K1',
    'k2_per': '同步 Loop2 · 每轮独立 KV',
    'k2_last': '同步 Loop2 · 共用末轮 KV',
    'lb_refresh': 'LoopBehind · 第二轮刷新 Coda',
}


def report(protocol, out, panel):
    code = revision()
    profile = read(out/'PROFILE.json')
    data = read(out/'DATA_READY.json')
    if any(doc['status'] != 'COMPLETE' or doc['code'] != code for doc in (profile, data)):
        raise ValueError('Missing compatible calibration or panel receipt')
    arms = protocol['arms']
    repo = protocol['model']['repo']
    model = repo.rsplit('/', 1)[-1]
    statistics, predictions, timestamps = {}, {}, []
    for arm in arms:
        answers, batches = {}, set()
        elapsed, new_rows = 0., 0
        for rank in range(protocol['shards']):
            view = panel[rank::protocol['shards']]
            complete = read(out/arm/f'{rank}.COMPLETE.json')
            result = list(rows(out/arm/f'{rank}.jsonl'))
            if (complete['status'] != 'COMPLETE' or complete['code'] != code or complete['arm'] != arm
                    or complete['rows'] != len(result) or len(result) != len(view)
                    or {r['id'] for r in result} != {r['id'] for r in view}):
                raise ValueError(f'Incomplete {arm} shard {rank}')
            timestamps.append(datetime.fromisoformat(complete['utc']))
            answers.update({r['id']: r for r in result})
            batches.add(complete['batch_size'])
            elapsed += complete['elapsed_seconds']
            new_rows += complete['new_rows']
        predictions[arm] = {i: r['em'] for i, r in answers.items()}
        statistics[arm] = dict(rows=len(answers), correct=sum(predictions[arm].values()),
                               em=float(np.mean(list(predictions[arm].values()))),
                               f1=float(np.mean([r['f1'] for r in answers.values()])),
                               truncated=sum(r['truncated'] for r in answers.values()),
                               mean_output_tokens=float(np.mean([r['generated_tokens'] for r in answers.values()])),
                               batches=sorted(batches), final_attempt_seconds=elapsed, final_attempt_rows=new_rows)
        if protocol['decoding']['thinking']:
            statistics[arm].update(
                thinking_complete=sum(r['thinking_complete'] for r in answers.values()),
                mean_reasoning_tokens=float(np.mean([r['reasoning_tokens'] for r in answers.values()])),
                median_reasoning_tokens=float(np.median([r['reasoning_tokens'] for r in answers.values()])),
            )
    groups = {f'{hop} 跳': [r['id'] for r in panel if r['hop'] == hop] for hop in (3, 4)}
    rng = np.random.default_rng(protocol['panel']['seed'])
    comparisons = {
        f'{arm} − {base}': paired(groups, predictions[arm], predictions[base], rng, protocol['bootstrap_draws'])
        for arm, base in (('k2_per', 'k1'), ('k2_last', 'k2_per'), ('lb_refresh', 'k2_last'), ('lb_refresh', 'k1'))
    }
    by_batch = {arm: {p['batch_size']: p for p in profile['profiles'][arm] if p['status'] == 'ok'} for arm in arms}
    common = set.intersection(*(set(per_arm) for per_arm in by_batch.values()))
    measured = {batch: {arm: by_batch[arm][batch] for arm in arms} for batch in sorted({1, max(common)})}
    completed = max(timestamps)
    write(out/'RESULTS.json', dict(status='COMPLETE', schema=out.name, utc=completed.isoformat(),
                                  code=code, protocol=protocol, data=data, accuracy=statistics,
                                  comparisons=comparisons, timing=measured,
                                  profile=str(out/'PROFILE.json')))
    hops = '、'.join(f'{hop} 跳 {n} 题' for hop, n in data['by_hop'].items())
    source = 'MuSiQue-Ans 官方有标注验证集' if 'official_dev' in protocol['panel'] else 'MuSiQue-Ans 留出集'
    cfg = protocol['decoding']
    if cfg['thinking']:
        decoding = (f"Thinking enabled. Sampling T={cfg['temperature']}, top-p={cfg['top_p']}, "
                    f"top-k={cfg['top_k']}, seed {cfg['seed']}. Prompt and completion share {cfg['context_limit']} tokens.")
    else:
        decoding = f"Greedy, thinking disabled, at most {cfg['max_new_tokens']} new tokens."
    body = '\n\n'.join([
        f'## {model} LoopBehind · MuSiQue',
        f"后训练 {model}，零基 Prelude 0–6，循环 7–20，Coda 21–27。"
        f"冻结全部权重，新增训练为零，固定块残差步长 {protocol['step_size']}，commit `{code[:7]}`。"
        f'\u8bc4\u6d4b\u6765\u81ea {source}\uff0c{hops}\u3002' + decoding + f' [\u6a21\u578b\u5361](https://huggingface.co/{repo})',
        "Prompt 前缀只过一次循环块。最后一个 prompt token 在三个循环组均同步跑完两轮再过 Coda。"
        "LB 从生成 token 开始提前读出并刷新上一个生成 token 的 Coda KV。",
        table(['条件', '题数', '答对', 'EM %', 'F1 %', '截断', '实用 batch', '最终尝试生成秒 / 题数'],
              [[LABEL[arm], v['rows'], v['correct'], f"{100*v['em']:.2f}", f"{100*v['f1']:.2f}",
                v['truncated'], v['batches'], f"{v['final_attempt_seconds']:.1f} / {v['final_attempt_rows']}"]
               for arm, v in statistics.items()]),
        table(['配对比较', '改对', '改错', '差值 pp', '95% CI pp'],
              [[key, v['improved'], v['regressed'], f"{v['delta_pp']:+.2f}",
                f"[{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]"] for key, v in comparisons.items()]),
        f"同一张 {profile['gpu']} 上固定前缀和续写，BF16，PyTorch SDPA。TTFT 包含 prefill 和首次读出。"
        f"TPOT 为后续解码步均值，各速度取 {protocol['timing']['repeats']} 次实测中位数。"
        "KV 分开报告有效 token 负载与实际分配的缓存张量。",
        table(['条件', 'batch', 'TTFT ms', 'TPOT ms', '相对 K2-last 解码速度', 'tok/s',
               '有效 KV MiB', '分配 KV MiB', 'CUDA 峰值 MiB'],
              [[LABEL[arm], batch, f"{1e3*v['ttft_s']:.1f}", f"{v['tpot_ms']:.2f}",
                f"{report['k2_last']['tpot_ms']/v['tpot_ms']:.2f}×", f"{v['tokens_per_second']:.1f}",
                f"{v['kv_live_bytes']/2**20:.2f}", f"{v['kv_reserved_bytes']/2**20:.2f}", f"{v['peak_mib']:.0f}"]
               for batch, report in measured.items() for arm, v in report.items()]),
    ]) + '\n'
    if 'matched_06b' in data:
        body += (f"\n保留 0.6B 正式面板 {data['matched_06b']} 题，排除 16 道格式选点题，"
                 f"与旧模板试跑重叠 {data['pilot_rows']} 题。\n")
    (out/'REPORT.md').write_text(body, encoding='utf-8')
    write(out/'COMPLETE.json', dict(status='COMPLETE', utc=completed.isoformat()))
    publish(out, f'{out.name}.musique', completed.astimezone(BEIJING), body)
