"""Resume the frozen six-model math sweep on the local H200 queue."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'artifacts'/HERE.name
DATA=ROOT/'datasets'/HERE.name
RUNTIME=OUT/'runtime'
sys.path[:0]=[str(RUNTIME),str(ROOT)]
from scripts.common import read, revision, rows, utc, write
from scripts.eval.loop_math import read_panel

ARMS=('k1','full','shrunk')
BENCHMARKS=('gsm8k','math500')
PANEL_FILES={'gsm8k':'gsm8k_512.jsonl','math500':'math500.jsonl'}
RESERVE_MIB=8192
os.chdir(ROOT)


def protocol(config,key,benchmark):
    cfg=config['models'][key]
    return dict(cfg,step_size=0.5,shards=4 if (key,benchmark)==('qwen17b','gsm8k') else 8)


def panel(benchmark):
    return read_panel(benchmark,DATA/PANEL_FILES[benchmark])


def check(config):
    sources=read(DATA/'SOURCE.json')
    for benchmark in BENCHMARKS:
        path=DATA/PANEL_FILES[benchmark]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sources[benchmark]['sha256']:
            raise ValueError(f'{benchmark} differs from the ai4s frozen evaluation panel')
        print(benchmark,len(panel(benchmark)),sources[benchmark]['repo'])
    for key,model in config['models'].items():
        assert model['second_starts']['full']==model['layers']['block'][0]
        assert model['layers']['block'][0]<=model['second_starts']['shrunk']<model['layers']['block'][1],key


def bundle_records(config,archive):
    panels={b:panel(b) for b in BENCHMARKS}
    with tarfile.open(archive,'r:gz') as tf:
        metadata=json.load(tf.extractfile('SNAPSHOT.json'))
        if metadata['schema']!=1 or metadata['engine_commit']!=config['source_engine_commit']:
            raise ValueError('Snapshot uses a different evaluator')
        for key,n in metadata['rows'].items():
            model,b,arm,rank=key.split('/')
            if model not in config['models'] or b not in BENCHMARKS or arm not in ARMS:
                raise ValueError(f'Unexpected snapshot entry {key}')
            shards=protocol(config,model,b)['shards']
            if rank not in {str(i) for i in range(shards)}:
                raise ValueError(f'Invalid shard {key}')
            expected={r['id'] for r in panels[b][int(rank)::shards]}
            name=f'{key}.jsonl'
            member=tf.getmember(name)
            if not member.isfile():
                raise ValueError(f'Expected a regular archive member {name}')
            raw=tf.extractfile(member).read()
            ids={r['id'] for r in map(json.loads,raw.splitlines())}
            if len(raw.splitlines())!=n or len(ids)!=n or not ids<=expected:
                raise ValueError(f'Snapshot {key} has unexpected IDs or row counts')
            receipt=None
            path=f'{key}.COMPLETE.json'
            if path in tf.getnames():
                member=tf.getmember(path)
                if not member.isfile():
                    raise ValueError(f'Expected a regular archive member {path}')
                receipt=json.load(tf.extractfile(member))
                if receipt['status']!='COMPLETE' or receipt['rows']!=n or ids!=expected:
                    raise ValueError(f'Snapshot completion disagrees with the panel for {key}')
            yield metadata,key,raw,receipt


def import_resume(config,archive):
    from scripts.queue import state

    if (OUT/'IMPORT.json').exists():
        print('Using existing snapshot import',read(OUT/'IMPORT.json')['utc'])
        return
    with state() as jobs:
        if any(j['spec']['name'].startswith(HERE.name+'.') and j['state'] in ('queued','running','tracked')
               for j in jobs):
            raise ValueError('Import the snapshot before submitting evaluation tasks')
    records=list(bundle_records(config,archive))
    if not records:
        raise ValueError('Empty resume archive')
    for _,key,raw,receipt in records:
        path=OUT/'predictions'/f'{key}.jsonl'
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError(f'Existing output conflicts with snapshot {path}')
    for _,key,raw,receipt in records:
        path=OUT/'predictions'/f'{key}.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.incoming')
        tmp.write_bytes(raw)
        tmp.replace(path)
        if receipt is not None:
            write(path.with_suffix('.COMPLETE.json'),receipt)
    write(OUT/'IMPORT.json',records[0][0])
    print('Imported',sum(records[0][0]['rows'].values()),'predictions')


def runtime():
    ready=RUNTIME/'READY.json'
    if not ready.exists():
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--upgrade','--target',
                        str(RUNTIME),'-r',str(HERE/'requirements.txt')],check=True)
        write(ready,dict(status='COMPLETE',utc=utc()))
        importlib.invalidate_caches()


def prepare_model(cfg,download):
    model=cfg['model']
    path=ROOT/model['path']
    weights=cfg['weights']
    files=['config.json','generation_config.json','tokenizer.json','tokenizer_config.json',*weights]
    if len(weights)>1:
        files.append('model.safetensors.index.json')
    missing=[f for f in files if not (path/f).is_file() or
             (f in weights and (path/f).stat().st_size!=weights[f])]
    if missing and not download:
        raise FileNotFoundError(f'{path}: missing or wrong-size files {missing}; use --download-missing')
    if missing:
        if model.get('platform')=='modelscope':
            from urllib.parse import quote

            base=f"https://www.modelscope.cn/models/{model['distribution']}/resolve/{model['revision']}"
            path.mkdir(parents=True,exist_ok=True)
            for f in missing:
                temp=path/(f+'.download')
                subprocess.run(['curl','--fail','--location','--retry','2','--continue-at','-',
                                '--output',str(temp),f'{base}/{quote(f)}'],check=True)
                if f in weights and temp.stat().st_size!=weights[f]:
                    raise ValueError(f'Unexpected weight size for {f}')
                temp.replace(path/f)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(model.get('distribution',model['repo']),revision=model['revision'],
                              allow_patterns=files,local_dir=path,max_workers=4)
    for f in files:
        if not (path/f).is_file() or (f in weights and (path/f).stat().st_size!=weights[f]):
            raise ValueError(f'Incomplete snapshot file {path/f}')
    metadata=path/'.cache/huggingface/download/config.json.metadata'
    if metadata.is_file() and metadata.read_text().splitlines()[0]!=model['revision']:
        raise ValueError(f'{path} metadata points to a different revision than {model["revision"]}')
    return dict(path=str(path),revision=model['revision'],revision_metadata_checked=metadata.is_file())


def profile(config,key):
    import torch
    import transformers
    from scripts.eval.loop_math import gold_answer, math_score
    from scripts.smoke.loop_math import profile_benchmark

    assert transformers.__version__=='4.52.4'
    dataset=panel('math500')
    if any(not gold_answer(row['answer']) for row in dataset):
        raise ValueError('MATH-500 gold parsing failed')
    assert math_score(r'\boxed{0.5}',dict(id='fixture',answer=r'\frac{1}{2}'))['em']
    reports={}
    loaded=None
    start=time.perf_counter()
    for b in BENCHMARKS:
        cfg=protocol(config,key,b)
        loaded,reports[b]=profile_benchmark(cfg,panel(b),b,existing=loaded)
    write(OUT/key/'PROFILE.json',dict(status='COMPLETE',code=revision(),utc=utc(),model=key,
              gpu=torch.cuda.get_device_name(0),torch=torch.__version__,transformers=transformers.__version__,
              parameters=sum(x.numel() for x in loaded[0].parameters()),elapsed_seconds=time.perf_counter()-start,
              benchmarks=reports))


def spec(label,args,receipt,*,gpus=None,priority=100,batches=None):
    result=dict(name=f'{HERE.name}.{label}',cwd='.',
                argv=[sys.executable,'-u',str(HERE/'main.py'),*map(str,args)],
                complete=str(receipt),gpu_count=0 if gpus is None else 1,priority=priority,max_retries=2)
    if gpus is not None:
        result.update(gpu_indices=gpus,reserve_mib=RESERVE_MIB,
                      env={'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'})
    if batches:
        result['batch_profiles']=batches
    return result


def shard_path(model,b,arm):
    return OUT/'predictions'/model/b/arm


def shard_receipts(config,model,b):
    count=protocol(config,model,b)['shards']
    return {f'{model}.{b}.{a}.{i}':shard_path(model,b,a)/f'{i}.COMPLETE.json'
            for a in ARMS for i in range(count)}


def coordinate(config,gpus,download):
    from scripts.queue import complete, state, submit
    from scripts.report.loop_math import collect_pair, publish_math

    runtime()
    waiting=set()
    targets={}
    errors={}
    pending={}
    for key in config['models']:
        for b in BENCHMARKS:
            receipts=shard_receipts(config,key,b)
            missing={label:path for label,path in receipts.items() if not complete(str(path))}
            if not missing:
                collect_pair(config,key,b,OUT,DATA)
                continue
            pending[key,b]=missing
    for key in config['models']:
        if not any(m==key for m,b in pending):
            continue
        try:
            provenance=prepare_model(config['models'][key],download)
        except (ValueError,OSError,subprocess.SubprocessError) as error:
            errors[key]=str(error)
            print(key,error,flush=True)
            continue
        write(OUT/key/'MODEL.json',provenance)
        folder=OUT/key/'PROFILE.json'
        submit(spec(f'{key}.profile',['profile',key],folder,gpus=gpus,priority=120))
    waiting.update(pair for pair in pending if pair[0] not in errors)
    while waiting:
        with state() as jobs:
            states={j['spec']['name'].split('.',1)[-1]:j['state']
                    for j in jobs if j['spec']['name'].startswith(HERE.name+'.')}
        for key,b in sorted(waiting):
            folder=OUT/key/'PROFILE.json'
            if (key,b) not in targets:
                if not complete(str(folder)):
                    if states.get(f'{key}.profile') in ('failed','blocked','cancelled'):
                        errors[key]='GPU smoke failed'
                        waiting.remove((key,b))
                    continue
                p=read(folder)
                assert p['code']==revision()
                options=p['benchmarks'][b]['batches']
                targets[key,b]=pending[key,b]
                # Start the long MATH-500 shards early so their tails do not block publication.
                priority=(95 if b=='math500' else 80)+(3 if key=='qwen8b' else 0)
                for label,path in pending[key,b].items():
                    _,_,arm,i=label.split('.')
                    submit(spec(label,['shard',key,b,arm,i,'{batch_size}'],path,
                                gpus=gpus,batches=options,priority=priority))
                continue
            missing=[label for label,path in targets[key,b].items() if not complete(str(path))]
            if not missing:
                collect_pair(config,key,b,OUT,DATA)
                waiting.remove((key,b))
            elif any(states.get(n) in ('failed','blocked','cancelled') for n in missing):
                errors[f'{key}/{b}']=f'Incomplete shards: {missing}'
                waiting.remove((key,b))
        if waiting:
            time.sleep(10)
    if errors:
        raise RuntimeError(errors)
    publish_math(config,OUT,DATA)


def start_watcher():
    from scripts import queue

    queue.STATE.mkdir(parents=True,exist_ok=True)
    identity=queue.STATE/'watcher.json'
    if identity.is_file() and queue.alive(read(identity)):
        return
    with (queue.STATE/'watcher.log').open('ab') as log:
        subprocess.Popen([sys.executable,'-u','-m','scripts.queue','watch'],cwd=ROOT,
                         start_new_session=True,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)


def progress(config):
    from scripts.queue import state

    with state() as jobs:
        group={j['spec']['name']:j for j in jobs if j['spec']['name'].startswith(HERE.name+'.')}
    print(Counter(j['state'] for j in group.values()))
    for b in BENCHMARKS:
        n=sum(1 for p in (OUT/'predictions').glob(f'*/{b}/*/*.jsonl') for _ in rows(p))
        print(b,f'{n}/{len(panel(b))*len(config["models"])*len(ARMS)}')
    for j in group.values():
        if j['state'] in ('running','failed','blocked'):
            a=j['attempts'][-1] if j['attempts'] else {}
            print(j['id'],j['state'],j['spec']['name'],a.get('gpus',[]),a.get('log',''))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    for stage in ('check','submit'):
        sub=subs.add_parser(stage)
        sub.add_argument('--resume',type=Path)
        if stage=='submit':
            sub.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
            sub.add_argument('--download-missing',action='store_true')
    worker=subs.add_parser('coordinate')
    worker.add_argument('--gpus',type=int,nargs='+',required=True)
    worker.add_argument('--download-missing',action='store_true')
    subs.add_parser('profile').add_argument('model')
    shard=subs.add_parser('shard')
    shard.add_argument('model')
    shard.add_argument('benchmark')
    shard.add_argument('arm')
    shard.add_argument('rank',type=int)
    shard.add_argument('batch',type=int)
    subs.add_parser('progress')
    a=parser.parse_args()
    config=read(HERE/'PROTOCOL.json')
    if a.command=='check':
        check(config)
        if a.resume:
            records=list(bundle_records(config,a.resume))
            print('Verified snapshot with',sum(x[0]['rows'][x[1]] for x in records),'predictions')
    elif a.command=='submit':
        from scripts.queue import submit

        check(config)
        if min(a.gpus)<0 or len(set(a.gpus))!=len(a.gpus):
            parser.error('GPU indices must be distinct and nonnegative')
        if a.resume:
            import_resume(config,a.resume)
        OUT.mkdir(parents=True,exist_ok=True)
        start_watcher()
        args=['coordinate','--gpus',*a.gpus]
        if a.download_missing:
            args.append('--download-missing')
        submit(spec('coordinate',args,OUT/'REPORT_COMPLETE.json',priority=130))
    elif a.command=='coordinate':
        coordinate(config,a.gpus,a.download_missing)
    elif a.command=='profile':
        profile(config,a.model)
    elif a.command=='shard':
        from scripts.eval.loop_math import evaluate_shard

        cfg=protocol(config,a.model,a.benchmark)
        evaluate_shard(cfg,panel(a.benchmark),shard_path(a.model,a.benchmark,a.arm),
                       a.arm,a.rank,a.batch,a.benchmark)
    else:
        progress(config)


if __name__=='__main__':
    main()
