"""Render completed warmup, suffix replay, and increment-source experiments."""


def score(cell, line):
    if line == 'mechanism':
        return cell['overall']['strict_em']
    scores = [cell['groups'][f'musique/{h}'] for h in (3, 4)]
    return sum(s['rows']*s['em'] for s in scores) / sum(s['rows'] for s in scores)


def render(result, protocol, table):
    cfg = next(model for model in protocol['models'].values() if model['path'] == result['model'])
    layer_path = ', '.join(f"{k} {v[0]}–{v[1]}" for k, v in cfg.items()
                           if k in ('prelude', 'core', 'suffix', 'coda'))
    training = protocol['training']
    seeds = ' / '.join(map(str, protocol['seeds']))
    qa, graph = protocol['natural'], protocol['mechanism']
    musique_test = sum(qa['musique']['test'].values())
    rows = []
    for record in result['runs']:
        run = record['config']
        value = lambda k: f'{100*score(record["scores"][k], record["line"]):.2f}%' if k in record['scores'] else '—'
        elapsed = ' / '.join(f'{record[name]:.0f}' for name in ('train_seconds', 'dev_seconds', 'eval_seconds'))
        rows.append([record['line'], run['arm'], run['seed'], record['selected_step'],
                     run['trainable_parameters'], f"{run.get('microbatch', '—')} / {record.get('eval_batch') or '—'}",
                     value('2'), value('3'), elapsed])
    comparisons = []
    for line, items in result['comparisons'].items():
        for label, metric in items.items():
            lo, hi = metric['ci95_pp']
            comparisons.append([line, label, metric['n'], f"{metric['diff_pp']:+.2f}", f'[{lo:+.2f}, {hi:+.2f}]'])
    return '\n\n'.join([
        f"{cfg['path'].split('/')[-1]}，0-based {layer_path}。全层共享 rank-8 LoRA 挂在 attention 的 q/k/v/o 和 FFN 的 gate/up/down，骨干冻结。LoRA 和门控峰值学习率分别为 {training['lora_lr']:.0e} 与 {training['gate_lr']:.2f}，有效 batch {training['effective_batch']}，seed {seeds}。 [{cfg['path'].split('/')[-1]} 模型卡]({cfg['source']})",
        f"自然线用 {qa['train']:,}／{qa['dev']:,}／{qa['test']:,} 条训练、开发、评测样本，{qa['steps']} 步。表中 EM 为 MuSiQue 官方 dev 本地留出的 {musique_test} 题。机制线用 {graph['train']:,} 条训练及 {graph['dev_families']}／{graph['test_families']} 个开发／评测家族，{graph['steps']} 步，报告四世界全对率。两线按独立开发集选点，统一贪心生成，新增上限 {protocol['decoding']['max_new_tokens']} token。",
        *(['短版从冻结完整面板抽取，区间用于筛选下一轮对照。1 pp 非劣效需用完整样本复核。'] if protocol.get('parent_protocol') else []),
        table(['数据线','组','Seed','选点步','可训练参数','微批上限 / 评测 batch',
               'K2','K3','训练 / Dev / 评测秒'], rows),
        table(['数据线','配对比较','题目或家族','差值 pp','配对 95% CI pp'], comparisons),
        'MuSiQue 与项目历史面板有重叠。两个固定 seed 在同一题或家族上配对，按跳数重采样。逐组截断、KV 缓存大小与前向计时保存在各任务的 `eval/` 中。',
    ])
