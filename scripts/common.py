"""Paths, run metadata, and atomic records shared by experiment entry points."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def utc():
    return datetime.now(timezone.utc).isoformat()


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8') as src:
        return [json.loads(line) for line in src if line.strip()]


def jsonl(path, values):
    with Path(path).open('w', encoding='utf-8') as dst:
        for value in values:
            dst.write(json.dumps(value, ensure_ascii=False) + '\n')
