"""Run a training stage and score its selected checkpoint."""

import subprocess

from scripts.common import read


def train_then_evaluate(train_command, eval_command, completion):
    if completion.is_file() and read(completion).get('status') == 'COMPLETE':
        return
    subprocess.run(train_command, check=True)
    subprocess.run(eval_command, check=True)
    if read(completion).get('status') != 'COMPLETE':
        raise RuntimeError(f'Evaluation did not finalize {completion}')
