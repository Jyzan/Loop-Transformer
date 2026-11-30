#!/usr/bin/env python3
"""Persistent local priority queue for jobs on idle NVIDIA GPUs."""

import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'artifacts/.queue'
RUN_SCRIPT = Path(__file__).resolve()
OOM = re.compile(r'cuda[^\n]*out of memory|(?:torch\.cuda|torch)\.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED', re.I)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def put(path, data):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


@contextlib.contextmanager
def state(write=False):
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE/'state.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        path = STATE/'jobs.json'
        jobs = read(path) if path.is_file() else []
        yield jobs
        if write:
            put(path, jobs)


def project_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Path must stay inside the project: {value}')
    return path


def complete(path):
    if not path:
        return False
    try:
        return read(project_path(path)).get('status') == 'COMPLETE'
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        return False


def nonnegative(n, name):
    if type(n) is not int or n < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return n


def normalize(data):
    if not isinstance(data, dict) or not isinstance(data.get('name'), str) or not data['name'].strip():
        raise ValueError('A nonempty task name is required')
    cmd = data.get('argv')
    if not isinstance(cmd, list) or not cmd or any(not isinstance(s, str) or not s for s in cmd):
        raise ValueError('argv must be a nonempty list of command arguments')
    spec = dict(name=data['name'], argv=cmd, cwd=data.get('cwd', '.'),
                priority=data.get('priority', 0), gpu_count=data.get('gpu_count', 1),
                gpu_indices=data.get('gpu_indices'), min_free_mib=data.get('min_free_mib', 0),
                reserve_mib=data.get('reserve_mib', 1024), batch_profiles=data.get('batch_profiles', []),
                effective_batch_size=data.get('effective_batch_size'), max_retries=data.get('max_retries', 2),
                retry_delay_seconds=data.get('retry_delay_seconds', 15), complete=data.get('complete'),
                env=data.get('env', {}), after=data.get('after', []))
    if data.keys() - spec.keys():
        raise ValueError('Unknown keys: ' + ', '.join(sorted(data.keys() - spec.keys())))
    for key in ('gpu_count','min_free_mib','reserve_mib','max_retries','retry_delay_seconds'):
        nonnegative(spec[key], key)
    if type(spec['priority']) is not int:
        raise ValueError('priority must be an integer')
    count = spec['gpu_count']
    indices = spec['gpu_indices']
    if indices is not None:
        if not isinstance(indices,list) or len(indices) < count or len(set(indices)) != len(indices):
            raise ValueError('gpu_indices must contain distinct eligible GPU indices')
        for i in indices:
            nonnegative(i,'gpu_indices')
    if not project_path(spec['cwd']).is_dir():
        raise ValueError(f"Working directory does not exist: {spec['cwd']}")
    if spec['complete'] is not None:
        project_path(spec['complete'])
    if not isinstance(spec['env'],dict) or not all(isinstance(v,str) for v in spec['env'].values()):
        raise ValueError('env must map names to string values')
    if not isinstance(spec['after'], list) or not all(isinstance(i, str) for i in spec['after']):
        raise ValueError('after must list task IDs')
    profiles = spec['batch_profiles']
    if not isinstance(profiles, list) or (profiles and not count):
        raise ValueError('batch_profiles belongs to a GPU job')
    effective = spec['effective_batch_size']
    if effective is not None and (not nonnegative(effective,'effective_batch_size') or not profiles):
        raise ValueError('A positive effective_batch_size requires batch_profiles')
    batches = set()
    for option in profiles:
        b = nonnegative(option['batch_size'],'batch_size')
        if not b or b in batches or not nonnegative(option['peak_mib'],'peak_mib'):
            raise ValueError('Each batch profile needs a unique positive batch_size and peak_mib')
        batches.add(b)
        if 'token_budget' in option and not nonnegative(option['token_budget'], 'token_budget'):
            raise ValueError('token_budget must be positive')
        if effective is not None:
            if effective % (b*count):
                raise ValueError(f'Batch {b} cannot preserve effective batch {effective} on {count} GPUs')
            option['gradient_accumulation'] = effective // (b*count)
        if not nonnegative(option.get('gradient_accumulation',1),'gradient_accumulation'):
            raise ValueError('gradient_accumulation must be positive')
        throughput = option.get('samples_per_second')
        if throughput is not None and (type(throughput) not in (int,float) or not 0 < throughput < float('inf')):
            raise ValueError('samples_per_second must be a positive finite number')
    if not profiles and any('{batch_size}' in a or '{gradient_accumulation}' in a for a in cmd):
        raise ValueError('Batch placeholders require batch_profiles')
    return spec


def new_job(spec, **fields):
    return dict(id=uuid.uuid4().hex[:12], submitted=time.time(), state='queued',
                spec=spec, attempts=[], **fields)


def pending(jobs):
    return sorted((j for j in jobs if j['state']=='queued'),
                  key=lambda j:(-j['spec']['priority'],j['submitted']))


def submit(spec):
    spec = normalize(spec)
    with state(write=True) as jobs:
        if complete(spec['complete']):
            print(f"Already complete: {spec['name']}")
            return next((j['id'] for j in reversed(jobs) if j['spec']==spec), None)
        for j in jobs:
            if j['spec']['name']==spec['name'] and j['state'] in ('queued','running','tracked'):
                if j['spec'] == spec:
                    print(j['id'])
                    return j['id']
                raise ValueError(f"An active task with that name exists: {j['id']}")
        if not set(spec['after']) <= {j['id'] for j in jobs}:
            raise ValueError('Unknown prerequisite task ID')
        job = new_job(spec)
        jobs.append(job)
        print(job['id'])
        return job['id']


def gpu_snapshot():
    xml = subprocess.check_output(['nvidia-smi','-q','-x'], timeout=12, text=True)
    devices = []
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = set(visible.split(',')) if visible is not None else None
    idle_limit = int(os.environ.get('LOOP_QUEUE_IDLE_MIB', '256'))
    sharing = STATE/'shared_gpu_client.json'
    client = read(sharing) if sharing.is_file() else None
    for gpu in ET.fromstring(xml).findall('gpu'):
        processes = gpu.find('processes')
        fields = [gpu.findtext(k,'').split() for k in
                  ('minor_number','fb_memory_usage/used','fb_memory_usage/free','utilization/gpu_util')]
        if processes is None or any(not f or not f[0].isdigit() for f in fields):
            continue
        index, used, free, util = (int(f[0]) for f in fields)
        uuid = gpu.findtext('uuid')
        if visible is not None and not ({str(index), uuid} & visible):
            continue
        entries = processes.findall('process_info')
        pids = [int(p.text) for p in processes.findall('process_info/pid') if p.text and p.text.isdigit()]
        hint = (processes.text or '').strip().lower()
        busy = bool(len(processes) or hint not in ('', 'none') or used > idle_limit or util > 5)
        shared = []
        if client and index in client['gpu_indices'] and len(entries) == len(pids) == 1:
            memory = entries[0].findtext('used_memory', '').split()
            overhead_limit = max(idle_limit, 512)
            if (memory and memory[0].isdigit() and int(memory[0]) <= client['max_process_mib']
                    and used <= overhead_limit + int(memory[0])):
                try:
                    cmd = Path(f'/proc/{pids[0]}/cmdline').read_bytes().split(b'\0')
                except OSError:
                    cmd = []
                worker = cmd.index(b'--worker-gpu') if b'--worker-gpu' in cmd else -1
                if worker >= 0 and cmd[worker+1:worker+2] == [uuid.encode()] and os.fsencode(client['script']) in cmd:
                    shared = pids
                    busy = False
        devices.append(dict(index=index, uuid=uuid, name=gpu.findtext('product_name'), used_mib=used, free_mib=free,
                            utilization=util, pids=pids, shared_pids=shared, idle=not busy))
    if not devices or any(not gpu['uuid'] for gpu in devices):
        raise ValueError('No usable NVIDIA GPU telemetry in this server or container')
    return devices


def allocate(job, devices, held):
    spec = job['spec']
    count, indices = spec['gpu_count'], spec['gpu_indices']
    if not count:
        return [], None
    ready = sorted((g for g in devices if g['idle'] and g['index'] not in held
                    and (indices is None or g['index'] in indices)
                    and g['free_mib'] >= spec['min_free_mib']),
                   key=lambda g:(-g['free_mib'],g['utilization'],g['index']))
    if len(ready) < count:
        return None
    picked = ready[:count]
    options = spec['batch_profiles']
    if not options:
        return picked, None
    free = min(g['free_mib'] for g in picked)
    valid = [o for o in options if o['peak_mib'] + spec['reserve_mib'] <= free
             and o['batch_size'] <= job.get('batch_ceiling',float('inf'))]
    if not valid:
        return None
    speed_known = all(o.get('samples_per_second') is not None for o in valid)
    best = max(valid, key=lambda o:(o['samples_per_second'] if speed_known else o['batch_size'],o['batch_size']))
    return picked, best


def process(pid):
    try:
        info = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start=info[19]) if info[0] != 'Z' else None
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(identity):
    return bool(identity and process(identity['pid']) == identity)


def fail(job, reason, code=None):
    spec = job['spec']
    attempt = job['attempts'][-1]
    attempt.update(ended=time.time(), reason=reason, returncode=code)
    can_retry = reason not in ('cannot_start','invalid_spec') and len(job['attempts']) <= spec['max_retries']
    if reason == 'oom':
        profile = attempt['batch']
        smaller = [o['batch_size'] for o in spec['batch_profiles']
                   if profile and o['batch_size'] < profile['batch_size']]
        if smaller:
            job['batch_ceiling'] = max(smaller)
        else:
            can_retry = False
            attempt['reason'] = 'oom_no_smaller_profile'
    job['state'] = 'queued' if can_retry else 'failed'
    job['retry_at'] = time.time() + spec['retry_delay_seconds'] if can_retry else 0
    job['held'] = []
    job.pop('runner',None)


def reap(jobs):
    for job in jobs:
        spec = job['spec']
        if job['state']=='tracked':
            if complete(spec['complete']):
                job.update(state='complete',finished=time.time(),held=[])
            elif not alive(job['runner']):
                job.update(state='failed',reason='tracked_process_exited_without_completion',held=[])
        elif job['state']=='running' and not alive(job.get('runner')):
            if time.time() - job['attempts'][-1]['started'] >= 30:
                if complete(spec['complete']):
                    job.update(state='complete',finished=time.time(),held=[])
                else:
                    fail(job,'runner_lost')
        elif job['state']=='queued' and complete(spec['complete']):
            job.update(state='complete',finished=time.time(),held=[])


def dispatch(jobs, workers, holds=None):
    held = {i for j in jobs if j['state'] in ('running','tracked') for i in j.get('held',[])}
    states = {j['id']: j['state'] for j in jobs}
    pool_file = STATE / 'gpu_indices.json'
    pool = read(pool_file) if pool_file.exists() else None
    released = set()
    snapshot = None
    for job in pending(jobs):
        if job.get('retry_at',0)>time.time():
            continue
        dependencies = [states.get(i) for i in job['spec'].get('after', [])]
        if any(s in (None, 'failed', 'skipped') for s in dependencies):
            job.update(state='skipped', reason='prerequisite_failed')
            continue
        if any(s != 'complete' for s in dependencies):
            continue
        try:
            devices = []
            if job['spec']['gpu_count']:
                if snapshot is None:
                    snapshot = gpu_snapshot()
                    if pool is not None:
                        snapshot = [gpu for gpu in snapshot if gpu['index'] in pool]
                devices = holds.reclaimable(snapshot) if holds else snapshot
            alloc = allocate(job, devices, held)
            if alloc and holds:
                selected = [gpu['index'] for gpu in alloc[0]]
                if holds.release(selected):
                    released.update(selected)
                    snapshot = None
                    devices = [gpu for gpu in gpu_snapshot() if gpu['index'] in selected]
                    alloc = allocate(job, devices, held)
        except (subprocess.SubprocessError, OSError, ET.ParseError, ValueError) as exc:
            print(f'GPU polling deferred for {job["spec"]["name"]}: {exc}',flush=True)
            continue
        if alloc is None:
            continue
        gpus, batch = alloc
        chosen = [g['index'] for g in gpus]
        folder = STATE / 'logs' / job['id']
        folder.mkdir(parents=True,exist_ok=True)
        log = folder/f"attempt-{len(job['attempts'])+1}.log"
        attempt = dict(started=time.time(), batch=batch, gpus=chosen, gpu_uuids=[g['uuid'] for g in gpus],
                       log=str(log.relative_to(ROOT)))
        if any(g.get('shared_pids') for g in gpus):
            attempt['shared_gpu_pids'] = {str(g['index']): g['shared_pids'] for g in gpus if g.get('shared_pids')}
        job['attempts'].append(attempt)
        job.update(state='running',held=chosen)
        try:
            with log.open('ab') as stream:
                worker = subprocess.Popen([sys.executable,str(RUN_SCRIPT),'_execute',job['id']],
                                          cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,
                                          stderr=subprocess.STDOUT,start_new_session=True)
            workers.append(worker)
            job['runner'] = process(worker.pid)
            held.update(chosen)
            if chosen:
                # Recheck availability before assigning another GPU.
                snapshot = None
            print(f"{job['id']} {job['spec']['name']} GPUs {chosen} batch {batch}",flush=True)
        except OSError as error:
            with log.open('a',encoding='utf-8') as stream:
                print(error,file=stream)
            fail(job,'cannot_start')
    if holds:
        devices = gpu_snapshot()
        if pool is not None:
            devices = [gpu for gpu in devices if gpu['index'] in pool]
        holds.fill(devices, held | released)
        put(STATE/'keepalive.json', [
            dict(gpu=index, process=process(child.pid)) for index, (child, _) in holds.children.items()
        ])


def expanded(argv, batch):
    if batch is None:
        return argv
    values = {key: str(batch[key]) for key in ('batch_size', 'gradient_accumulation', 'token_budget') if key in batch}
    values.setdefault('gradient_accumulation','1')
    for key, value in values.items():
        argv = [arg.replace('{'+key+'}',value) for arg in argv]
    return argv


def execute(identity):
    with state() as jobs:
        job = next(j for j in jobs if j['id']==identity)
    if job['state']!='running' or job.get('runner')!=process(os.getpid()):
        return
    spec, attempt = job['spec'],job['attempts'][-1]
    batch = attempt['batch']
    env = dict(os.environ,**spec['env'])
    env.update(CUDA_VISIBLE_DEVICES=','.join(attempt['gpu_uuids']),LOOP_QUEUE_TASK_ID=identity)
    if batch:
        env.update(LOOP_QUEUE_BATCH_SIZE=str(batch['batch_size']),
                   LOOP_QUEUE_GRAD_ACCUM=str(batch.get('gradient_accumulation',1)))
    args = expanded(spec['argv'],batch)
    reason, rc = None, None
    try:
        rc = subprocess.run(args,cwd=project_path(spec['cwd']),env=env,stdin=subprocess.DEVNULL).returncode
        if rc:
            with (ROOT/attempt['log']).open('rb') as stream:
                stream.seek(max(0,os.fstat(stream.fileno()).st_size-256*1024))
                reason = 'oom' if OOM.search(stream.read().decode(errors='replace')) else 'command_failed'
        elif spec['complete'] and not complete(spec['complete']):
            reason = 'missing_completion'
    except OSError as error:
        print(error,flush=True)
        reason = 'cannot_start'
    with state(write=True) as jobs:
        job = next(j for j in jobs if j['id']==identity)
        if reason is None:
            job['attempts'][-1].update(ended=time.time(),returncode=rc)
            job.update(state='complete',finished=time.time(),held=[])
        else:
            fail(job,reason,rc)
        print(job['state'],reason,rc,flush=True)


def watch(interval, once=False, keepalive_gpus=()):
    if keepalive_gpus and (once or min(keepalive_gpus) < 0 or len(set(keepalive_gpus)) != len(keepalive_gpus)):
        raise ValueError('Keepalive requires a persistent watcher and distinct nonnegative GPU indices')
    holds = None
    if keepalive_gpus:
        if __package__:
            from scripts.keepalive import IdleHolds
        else:
            from keepalive import IdleHolds
        holds = IdleHolds(keepalive_gpus)
    STATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (STATE/'watch.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Queue watcher is already running',flush=True)
            return
        if not once:
            put(STATE/'watcher.json',process(os.getpid()))
            (STATE/'keepalive.json').unlink(missing_ok=True)
        workers = []
        try:
            while True:
                workers[:] = [p for p in workers if p.poll() is None]
                with state(write=True) as jobs:
                    reap(jobs)
                    try:
                        dispatch(jobs, workers, holds)
                    except (subprocess.SubprocessError, OSError, ET.ParseError, ValueError) as e:
                        print(f'GPU polling deferred: {e}',flush=True)
                if once:
                    return
                time.sleep(interval)
        finally:
            try:
                if holds:
                    holds.release(list(holds.children))
            finally:
                if not once:
                    (STATE/'keepalive.json').unlink(missing_ok=True)
                    (STATE/'watcher.json').unlink(missing_ok=True)


def stop_watcher():
    try:
        daemon = read(STATE/'watcher.json')
    except FileNotFoundError:
        daemon = None
    if not alive(daemon):
        print('No active queue watcher')
        return
    try:
        os.kill(daemon['pid'], signal.SIGTERM)
    except ProcessLookupError:
        return
    until = time.monotonic() + 30
    while alive(daemon) and time.monotonic() < until:
        time.sleep(.2)
    if alive(daemon):
        raise RuntimeError(f"Queue watcher {daemon['pid']} is still stopping")
    print(f"Stopped queue watcher {daemon['pid']}")


def track(args):
    path = str(project_path(args.complete).relative_to(ROOT))
    with state(write=True) as jobs:
        if complete(path):
            print(f'Already complete: {args.name}')
            return
        runner = process(args.pid)
        if not runner:
            raise ValueError(f'PID {args.pid} is not running')
        if any(j['spec']['complete']==path and j['state'] in ('queued','running','tracked') for j in jobs):
            raise ValueError(f'That completion path is already tracked: {path}')
        job = new_job(dict(name=args.name,priority=args.priority,complete=path))
        job.update(state='tracked',runner=runner,observed_gpus=args.gpu or [],held=[])
        jobs.append(job)
        print(job['id'])


def change(args):
    with state(write=True) as jobs:
        available = pending(jobs)
        target = next((j for j in available if args.id is None or args.id==j['id']),None)
        if target is None:
            raise ValueError('No matching pending task')
        if args.action=='pop':
            jobs.remove(target)
            print(json.dumps(target['spec'],ensure_ascii=False,indent=2))
        else:
            spec = read(args.spec) if args.spec else target['spec']
            if args.priority is not None:
                spec['priority'] = args.priority
            spec = normalize(spec)
            if set(spec['after']) != set(target['spec'].get('after', [])):
                raise ValueError('Pop and resubmit to change task dependencies')
            if any(j is not target and j['spec']['name']==spec['name']
                   and j['state'] in ('queued','running','tracked') for j in jobs):
                raise ValueError('That task name is in use')
            if args.spec and target['attempts']:
                raise ValueError('Pop and submit an edited spec to start a new retry history')
            target['spec'] = spec
            print(target['id'])


def status(with_gpu):
    with state() as jobs:
        watcher = STATE/'watcher.json'
        daemon = read(watcher) if watcher.is_file() else None
        try:
            holders = read(STATE/'keepalive.json')
        except FileNotFoundError:
            holders = []
        print(json.dumps(dict(watcher=daemon if alive(daemon) else None,
                              jobs=pending(jobs)+[j for j in jobs if j['state']!='queued'],
                              keepalive=[dict(gpu=h['gpu'], pid=h['process']['pid'])
                                         for h in holders if alive(h['process'])],
                              gpus=gpu_snapshot() if with_gpu else None),ensure_ascii=False,indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    add = sub.add_parser('submit',help='Submit a JSON task specification')
    add.add_argument('spec',type=Path)
    edit = sub.add_parser('edit',help='Edit a pending task or its priority')
    edit.add_argument('id')
    edit.add_argument('--spec',type=Path)
    edit.add_argument('--priority',type=int)
    pop = sub.add_parser('pop',help='Remove and print a pending task, or the first by priority')
    pop.add_argument('id',nargs='?')
    track_cli = sub.add_parser('track',help='Track a running launcher and its completion receipt')
    track_cli.add_argument('name')
    track_cli.add_argument('--pid',required=True,type=int)
    track_cli.add_argument('--complete',required=True)
    track_cli.add_argument('--gpu',action='append',type=int)
    track_cli.add_argument('--priority',type=int,default=0)
    show = sub.add_parser('list',help='List tasks by priority and show watcher health')
    show.add_argument('--gpu',action='store_true')
    watcher = sub.add_parser('watch',help='Run the queue daemon in the foreground')
    watcher.add_argument('--interval',type=int,default=10,choices=range(5,61),metavar='5..60')
    watcher.add_argument('--once',action='store_true')
    watcher.add_argument('--keepalive-gpus', type=int, nargs='+', default=[],
                         help='Hold idle CUDA contexts on these physical GPUs')
    sub.add_parser('stop', help='Stop the watcher and release its idle GPU contexts')
    child = sub.add_parser('_execute')
    child.add_argument('id')
    args = cli.parse_args()
    try:
        if args.action=='submit':
            submit(read(args.spec))
        elif args.action in ('edit','pop'):
            change(args)
        elif args.action=='track':
            track(args)
        elif args.action=='list':
            status(args.gpu)
        elif args.action=='watch':
            signal.signal(signal.SIGTERM,lambda signum,frame:sys.exit(0))
            watch(args.interval, args.once, args.keepalive_gpus)
        elif args.action=='stop':
            stop_watcher()
        else:
            execute(args.id)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ET.ParseError, subprocess.SubprocessError) as error:
        cli.exit(1,f'{error}\n')


if __name__ == '__main__':
    main()
