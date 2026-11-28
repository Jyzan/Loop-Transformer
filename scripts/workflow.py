"""Submit dependent stages from an experiment entry point."""

import os
import sys

from scripts.common import revision


def submit_stage(entry, name, action, args=(), *, code, priority, complete=None, after=(),
                 gpu_count=0, gpu_indices=None, **resources):
    from scripts.queue import submit

    return submit(dict(
        name=name, argv=[sys.executable, '-u', str(entry), action, *map(str, args)],
        priority=priority, gpu_count=gpu_count, gpu_indices=gpu_indices,
        complete=str(complete) if complete is not None else None,
        after=[task for task in after if task], env={'LOOP_EXPERIMENT_COMMIT': code},
        **resources,
    ))


def check_checkout():
    expected = os.environ.get('LOOP_EXPERIMENT_COMMIT')
    if expected and revision() != expected:
        raise RuntimeError(f'This queued stage requires Git commit {expected}')
