"""Expand the original panel using labelled MuSiQue-Ans validation rows."""

from pathlib import Path
import random

from runs.qwen06b_loopbehind.main import PROTOCOL, select_panel
from scripts.common import rows


def expanded_panel(spec):
    source = Path(spec['official_dev'])
    if not source.is_file():
        from huggingface_hub import hf_hub_download

        source = Path(hf_hub_download('dgslibisey/MuSiQue', source.name, repo_type='dataset',
                                      revision='763b65f844118a148e92bb88e7de5cb191b4c5dc',
                                      local_dir=source.parent))
    previous = PROTOCOL['panel']
    pilot = select_panel(previous | {'seed': previous['exclude_pilot_seed'], 'exclude_pilot_seed': None})
    pilot_ids = {row['id'] for row in pilot}
    panel = [dict(row, matched_06b=True) for row in select_panel(previous)]
    seen = {row['id'] for row in panel}
    questions = {' '.join(row['question'].casefold().split()) for row in panel}
    excluded = set(Path(__file__).with_name('format_dev_ids.txt').read_text(encoding='utf-8').splitlines())
    candidates = sorted(rows(source), key=lambda row: row['id'])
    rng = random.Random(spec['seed'])
    rng.shuffle(candidates)
    candidates.sort(key=lambda row: 'musique/' + row['id'] in pilot_ids)
    for row in candidates:
        if len(panel) >= spec['rows']:
            break
        row_id = 'musique/' + row['id']
        question = ' '.join(row['question'].casefold().split())
        hop = int(row['id'][0])
        if hop not in (3, 4) or not row['answerable'] or row_id in excluded or row_id in seen or question in questions:
            continue
        panel.append(dict(id=row_id, source='musique', split='official_dev', hop=hop, question=row['question'],
                          documents=[[p['title'], p['paragraph_text']] for p in row['paragraphs']],
                          answer=row['answer'], aliases=row['answer_aliases'], pilot=row_id in pilot_ids))
        seen.add(row_id)
        questions.add(question)
    if len(panel) != spec['rows']:
        raise ValueError(f"Found {len(panel)} of {spec['rows']} required questions in {source}")
    rng.shuffle(panel)
    return panel
