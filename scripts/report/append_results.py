"""Render complete results and optionally append them to the two-day report."""

import argparse
from datetime import datetime, timedelta, timezone
import os
import re

from scripts.common import ROOT, read, utc, write
from scripts.report.warmup_render import render as render_warmup


BEIJING=timezone(timedelta(hours=8))
HEADER='# RESULTS\n'
SECTION=re.compile(r'(?m)^<!-- experiment ([a-z0-9_.-]+) (\d{4}-\d{2}-\d{2}) -->\n.*?^<!-- end experiment -->\n?',re.S|re.M)


def table(head, rows):
    def row(cells):
        return '| '+' | '.join(str(c) for c in cells)+' |'
    return '\n'.join([row(head),row(['---']*len(head)),*(row(x) for x in rows)])


def dory(data, name):
    results=data['results'][name]
    rows=[[p,s['total'],s['correct'],f"{s['acc_pp']:.2f}",f"{s['mean_new_tokens']:.0f}",s['eos'],
           s['forced_thinking_stop']] for p,s in results.items()]
    times=[r['stats']['elapsed_seconds'] for r in data['shards'] if r.get('stats')]
    batches={s['policy']:sorted({r['actual_batch'] for r in data['shards'] if r['policy']==s['policy']})
             for s in data['shards']}
    return '\n\n'.join([
        f"Dory1.0-4B-BF16，{data['num_shards']} 分片，seed 从 {data['base_seed']} 起按题固定。\n"
        f"上下文 {data['context_limit']}，思考上限 {data['reasoning_limit']}，"
        f"新增上限 {data['max_new_tokens']}，temperature {data['temperature']}，top-p {data['top_p']}。",
        table(['策略','题数','答对','准确率 %','平均输出 token','EOS','强制结束思考'],rows),
        f'每策略实用并发数 {batches}。本次各分片最终尝试记录的生成 GPU 小时合计 {sum(times)/3600:.2f}。',
    ])


def publish(out, key, when, snippet):
    today = datetime.now(BEIJING).date()
    cutoff = today - timedelta(days=1)
    recent = cutoff <= when.date() <= today
    report = ROOT/'RESULTS.md'
    with (ROOT/'artifacts/.report.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        text = report.read_text(encoding='utf-8') if report.exists() else HEADER
        text = SECTION.sub(lambda m: '' if m[1] == key or datetime.fromisoformat(m[2]).date() < cutoff else m[0], text)
        if recent:
            text = text.rstrip()+f'\n\n<!-- experiment {key} {when:%Y-%m-%d} -->\n{snippet}<!-- end experiment -->\n'
        tmp = report.with_name(f'.{report.name}.{os.getpid()}.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(report)
    write(out/'REPORT_COMPLETE.json', dict(status='COMPLETE', utc=utc(), result_utc=when.isoformat(),
                                          included_in_results=recent))


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment',choices=('dory_loopbehind','warmup_key_replay','warmup_key_replay_deadline'),required=True)
    cli.add_argument('--benchmark',choices=('bbeh','imo_answerbench','omni_math'))
    cli.add_argument('--append',action='store_true')
    args=cli.parse_args(argv)
    out=ROOT/'artifacts'/args.experiment
    key=args.experiment
    if key=='dory_loopbehind':
        if args.benchmark is None:
            cli.error('--benchmark is required for Dory')
        out=out/args.benchmark
        key+='.'+args.benchmark
    receipt=read(out/'COMPLETE.json')
    data=read(out/'RESULTS.json')
    if receipt.get('status')!='COMPLETE' or data.get('status')!='COMPLETE':
        raise ValueError(f'Incomplete result in {out}')
    when=datetime.fromisoformat(receipt['utc']).astimezone(BEIJING)
    body=dory(data,args.benchmark) if args.benchmark else render_warmup(data,read(ROOT/'runs'/args.experiment/'PROTOCOL.json'),table)
    snippet=f"## {when:%m-%d %H:%M:%S} {key}\n\n{body}\n\n原始结果位于 `{out.relative_to(ROOT).as_posix()}`。\n"
    (out/'REPORT.md').write_text(snippet,encoding='utf-8')
    if args.append:
        publish(out, key, when, snippet)
    print(out/'REPORT.md')


if __name__ == '__main__':
    main()
