"""Collect completed math panels and preserve source-hardware provenance."""

from datetime import datetime

from scripts.common import read, revision, rows, utc, write
from scripts.eval.loop_math import read_panel
from scripts.report.append_results import BEIJING, publish, table


ARMS=('k1','full','shrunk')
FILES=dict(gsm8k='gsm8k_512.jsonl',math500='math500.jsonl')


def collect_pair(config, model, benchmark, out, data):
    import numpy as np

    panel=read_panel(benchmark,data/FILES[benchmark])
    counts=4 if (model,benchmark)==('qwen17b','gsm8k') else 8
    imported=read(out/'IMPORT.json')['rows'] if (out/'IMPORT.json').exists() else {}
    arms,records={},{}
    for arm in ARMS:
        by_id={}
        receipts=[]
        imported_n=0
        for shard in range(counts):
            root=out/'predictions'/model/benchmark/arm
            c=read(root/f'{shard}.COMPLETE.json')
            predictions=list(rows(root/f'{shard}.jsonl'))
            expected={r['id'] for r in panel[shard::counts]}
            if c['status']!='COMPLETE' or c['rows']!=len(expected) or len(predictions)!=len(expected) \
                    or {r['id'] for r in predictions}!=expected:
                raise ValueError(f'Incomplete shard {root}/{shard}')
            key=f'{model}/{benchmark}/{arm}/{shard}'
            reused=imported.get(key,0)
            imported_n+=reused
            hardware='ai4s RTX 3090' if reused==len(expected) else 'H200'
            receipts.append(dict(hardware=hardware,old_rows=reused,receipt=c))
            by_id.update((r['id'],r) for r in predictions)
        correct=sum(r['em'] for r in by_id.values())
        n=len(by_id)
        arms[arm]=dict(correct=correct,rows=n,accuracy=100*correct/n,imported=imported_n,
                       repetitions=sum(r['repetition_stop'] for r in by_id.values()),
                       truncated=sum(r['truncated'] for r in by_id.values()),
                       thinking_unfinished=sum(r['thinking_unfinished'] for r in by_id.values()),
                       answer_parsed=sum(r['numeric_parsed'] for r in by_id.values()),
                       mean_generated_tokens=sum(r['generated_tokens'] for r in by_id.values())/n,
                       shard_receipts=receipts)
        records[arm]=np.array([int(by_id[row['id']]['em']) for row in panel])
    paired={}
    draws=np.random.default_rng(20260928).integers(len(panel),size=(5000,len(panel)))
    for a,b in [('k1','full'),('k1','shrunk'),('full','shrunk')]:
        d=records[b]-records[a]
        paired[f'{b} minus {a}']=dict(delta_pp=float(d.mean()*100),
            ci95_pp=np.quantile(d[draws].mean(axis=1)*100,[.025,.975]).tolist(),
            improved=int((d>0).sum()),worsened=int((d<0).sum()))
    write(out/model/benchmark/'RESULTS.json',dict(status='COMPLETE',utc=utc(),code=revision(),
                    model=model,benchmark=benchmark,arms=arms,paired=paired))
    print('Collected',model,benchmark,flush=True)


def publish_math(config,out,data):
    result={key:{b:read(out/key/b/'RESULTS.json') for b in FILES} for key in config['models']}
    if any(x['status']!='COMPLETE' for ds in result.values() for x in ds.values()):
        raise ValueError('Only a complete sweep can be published')
    stamp=utc()
    plan=dict(config,data=read(data/'SOURCE.json'),trainable_parameters=0)
    history=read(out/'IMPORT.json') if (out/'IMPORT.json').exists() else None
    write(out/'RESULTS.json',dict(status='COMPLETE',utc=stamp,code=revision(),protocol=plan,
                                  imported_snapshot=history,models=result))
    write(out/'COMPLETE.json',dict(status='COMPLETE',utc=stamp,code=revision()))
    when=datetime.fromisoformat(stamp).astimezone(BEIJING)
    matrix=[]
    diagnostics=[]
    for key,cfg in config['models'].items():
        name=cfg['model']['repo'].split('/')[-1]
        material=[name]
        for b in FILES:
            arms=result[key][b]['arms']
            material.append(' / '.join(f"{arms[a]['accuracy']:.2f}" for a in ARMS))
            for a in ARMS:
                r=arms[a]
                diagnostics.append([name,b,a,r['imported'],r['truncated'],r['repetitions']])
        matrix.append(material)
    count=sum(r['imported'] for x in result.values() for b in x.values() for r in b['arms'].values())
    lines=[f'## {when:%m-%d %H:%M:%S} GSM8K 与 MATH-500 循环对照','',
           '准确率按 K1 / Full K2 / 缩减 K2 排列。新增训练为 0。','',
           table(['模型','GSM8K 512 题','MATH-500 500 题'],matrix),'',
           f'复用 ai4s RTX 3090 的 {count:,} 条逐题记录，其余样本由 H200 续跑。批量随平台与实测显存变化。',
           '生成和评分参数沿用冻结协议。配对区间使用同一题目的 5,000 次重采样。','',
           table(['模型','测试集','条件','复用条数','截断','重复停止'],diagnostics),'',
           '逐题输出、分片回执和配对区间见 artifacts/math_loop_transfer/。','']
    body='\n'.join(lines)+'\n'
    (out/'REPORT.md').write_text(body,encoding='utf-8')
    publish(out,'math_loop_transfer',when,body)
