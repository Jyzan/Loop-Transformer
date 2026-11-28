"""Summarize task states and give per-task ETAs from live attempt logs."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
import re

from scripts.common import ROOT, read


def follow(log, total_steps):
    with log.open('rb') as stream:
        end = stream.seek(0,2)
        stream.seek(max(0,end-65536))
        lines = stream.read().decode(errors='replace').splitlines()
    times = []
    for line in reversed(lines):
        if re.search(r'^\[\d+\].*? (\d+)/(\d+).*elapsed=([\d.]+)s',line):
            done,total,elapsed = re.search(r' (\d+)/(\d+).*elapsed=([\d.]+)s',line).groups()
            return int(done),int(total),float(elapsed)/max(1,int(done)), 'evaluation'
        if ('"step"' in line or '"depth"' in line) and line.startswith('{'):
            try:
                value=json.loads(line)
                if 'depth' in value:
                    return value['rows'],value['total'],None,f'evaluation K{value["depth"]}'
                if total_steps:
                    times.append(value)
                    if len(times)==5:
                        break
            except (ValueError,KeyError):
                continue
    if times:
        return times[0]['step'],total_steps,sum(x['seconds'] for x in times)/len(times),'training'
    return None


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--match',default='')
    args=cli.parse_args(argv)
    path=ROOT/'artifacts/.queue/jobs.json'
    jobs=[j for j in read(path) if args.match in j['spec']['name']] if path.exists() else []
    print(dict(Counter(j['state'] for j in jobs)))
    for j in jobs:
        if j['state'] not in ('running','failed','skipped'):
            continue
        attempts=j['attempts']
        report=None
        if attempts:
            log=ROOT/attempts[-1]['log']
            experiment=j['spec']['name'].split('.')[0]
            protocol=ROOT/'runs'/experiment/'PROTOCOL.json'
            command=j['spec'].get('argv',[])
            total=read(protocol)[command[command.index('--line')+1]]['steps'] if protocol.exists() and '--line' in command else None
            if j['state']=='running' and log.exists():
                report=follow(log,total)
        prefix=f"{j['id']} {j['state']:8} {j['spec']['name']}"
        if report:
            done,total,rate,stage=report
            eta=''
            if rate and len(attempts)==1:
                finish=datetime.now().astimezone()+timedelta(seconds=(total-done)*rate)
                eta=' stage ETA '+finish.strftime('%m-%d %H:%M')
            print(f'{prefix} {stage} {done}/{total}{eta}')
        else:
            reason=attempts[-1].get('reason','') if attempts else j.get('reason','')
            print(f'{prefix} {reason}')
        if attempts:
            print(f"  {attempts[-1]['log']}")


if __name__ == '__main__':
    main()
