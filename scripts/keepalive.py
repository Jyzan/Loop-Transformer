"""Hold an idle CUDA context until the queue needs the device."""

import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


class IdleHolds:
    def __init__(self, indices):
        self.indices = set(indices)
        self.children = {}
        self.retry_at = {}

    def release(self, indices):
        released = False
        for index in indices:
            if index not in self.children:
                continue
            child, _ = self.children[index]
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=2)
            del self.children[index]
            released = True
            print(f'Keepalive released GPU {index}', flush=True)
        return released

    def reclaimable(self, devices):
        candidates = []
        for gpu in devices:
            hold = self.children.get(gpu['index'])
            if hold and hold[0].poll() is None and set(gpu['pids']) == {hold[0].pid}:
                gpu = dict(gpu, idle=True, free_mib=max(gpu['free_mib'], hold[1]))
            candidates.append(gpu)
        return candidates

    def fill(self, devices, held):
        by_index = {gpu['index']: gpu for gpu in devices if gpu['index'] in self.indices}
        now = time.monotonic()
        for index, (child, _) in list(self.children.items()):
            if child.poll() is not None:
                del self.children[index]
                self.retry_at[index] = now + 60
                print(f'Keepalive exited on GPU {index}: {child.returncode}', flush=True)
            elif index not in by_index or set(by_index[index]['pids']) - {child.pid}:
                self.release([index])
        for index, gpu in by_index.items():
            if (index in held or index in self.children or not gpu['idle'] or gpu['pids']
                    or now < self.retry_at.get(index, 0)):
                continue
            try:
                child = subprocess.Popen(
                    [sys.executable, '-u', '-m', 'scripts.keepalive', str(os.getpid())],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid']), stdin=subprocess.DEVNULL,
                    cwd=ROOT, start_new_session=True,
                )
            except OSError as exc:
                self.retry_at[index] = now + 60
                print(f'Keepalive could not start on GPU {index}: {exc}', flush=True)
                continue
            self.children[index] = (child, gpu['free_mib'])
            print(f'Keepalive starting on GPU {index} ({child.pid})', flush=True)


def hold_context(parent):
    if os.getppid() != parent:
        return
    import torch

    if os.getppid() != parent:
        return
    marker = torch.zeros(1, device='cuda:0')
    torch.cuda.synchronize()
    print(f'Keepalive CUDA context ready on {os.environ["CUDA_VISIBLE_DEVICES"]}', flush=True)
    while os.getppid() == parent:
        time.sleep(1)
    del marker


if __name__ == '__main__':
    hold_context(int(sys.argv[1]))
