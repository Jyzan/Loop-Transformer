"""Materialize the frozen cohorts shipped in the repository."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from scripts.common import ROOT


def extract(archive, target):
    with tarfile.open(archive, 'r:gz') as bundle:
        for item in bundle:
            dest = (target/item.name).resolve()
            if not item.isfile() or not dest.is_relative_to(target):
                raise ValueError(f'Unexpected cohort archive member: {item.name}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(f'.{dest.name}.{os.getpid()}.partial')
            with bundle.extractfile(item) as src, pending.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            pending.replace(dest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--short', action='store_true')
    args = cli.parse_args(argv)
    target = ROOT/'datasets/warmup_key_replay'
    for name in ('natural','mechanism','e2e-smoke'):
        extract(target/f'{name}-cohorts.tar.gz',target)
    if args.short:
        subprocess.run([sys.executable,'-m','runs.warmup_key_replay_deadline.prepare'],cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
