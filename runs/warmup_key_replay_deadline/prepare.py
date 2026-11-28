"""Subsample the frozen QA and graph panels for the deadline campaign."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'datasets/warmup_key_replay'
DEST = ROOT/'datasets/warmup_key_replay_deadline'
SEED = 20260927


def load_rows(line, split):
    for path in (SOURCE/line/f'{line}-{split}.jsonl',):
        if path.exists():
            with path.open(encoding='utf-8') as stream:
                return [json.loads(r) for r in stream]
    raise FileNotFoundError(f'{line} {split}')


def sample(rows, quota, rng, key):
    bank = defaultdict(list)
    for row in rows:
        bank[key(row)].append(row)
    picked = [r for label, n in quota.items() for r in rng.sample(bank[label], n)]
    rng.shuffle(picked)
    return picked


def sample_families(rows, quota, rng):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source'], r.get('hop'), r['family']].append(r)
    winners = sample(list(groups.items()), quota, rng, lambda row: row[0][:2])
    return [row for _, group in winners for row in group]


def natural(split, bank, rng):
    if split == 'train':
        quotas = {('musique', 2): 19, ('musique', 3): 288, ('musique', 4): 77,
                  ('hotpot', False): 134, ('hotpot', True): 58, ('2wiki', None): 154, ('2wiki-swap', None): 38}

        def key(row):
            return row['source'], row.get('hop', row.get('shuffled'))

        return sample(bank, quotas, rng, key)
    quotas = ({('musique', 3): 35, ('musique', 4): 29, ('hotpot', None): 32, ('2wiki', None): 32}
              if split == 'dev' else
              {('musique', 3): 125, ('musique', 4): 67, ('hotpot', None): 32, ('2wiki', None): 32})
    result = sample(bank, quotas, rng, lambda r: (r['source'], r.get('hop')))
    if split == 'test':
        result.extend(sample_families([r for r in bank if r['source']=='2wiki-swap'], {('2wiki-swap', None): 16}, rng))
    return result


def mechanism(split, bank, rng):
    if split == 'train':
        graph = sample([r for r in bank if r['source']=='graph'], {(h,b):48 for h in (4,6,8,12) for b in (False,True)},
                       rng, lambda r: (r['hop'], r['world'].endswith('reorder')))
        return graph + sample_families([r for r in bank if r['source']=='fact-table'],
                                       {('fact-table', 2): 10, ('fact-table', 3): 11, ('fact-table', 4): 11}, rng)
    if split == 'dev':
        sizes = {**{('graph', h): 4 for h in (4,6,8,12)}, ('fact-table', 3):8, ('fact-table', 4):8}
    else:
        sizes = {('graph', 12):32, ('graph', 18):32, ('fact-table', 3):16, ('fact-table', 4):16}
    return sample_families(bank, sizes, rng)


def main():
    protocol = json.loads((HERE.parent/'warmup_key_replay/PROTOCOL.json').read_text(encoding='utf-8'))
    protocol['parent_protocol'] = 'runs/warmup_key_replay/PROTOCOL.json'
    protocol['purpose'] = 'Deadline screen. The full-data primary acceptance thresholds require an independent confirmation.'
    protocol['deadline_beijing'] = '2026-11-28T10:00:00+08:00'
    rng = random.Random(SEED)
    audit = {}
    for line, selector in (('natural', natural), ('mechanism', mechanism)):
        out = DEST/line
        out.mkdir(parents=True, exist_ok=True)
        audit[line] = {}
        seen_ids, seen_families = set(), set()
        for split in ('train', 'dev', 'test'):
            bank = selector(split, load_rows(line, split), rng)
            rng.shuffle(bank)
            ids = {r['id'] for r in bank}
            families = {r['family'] for r in bank if r.get('family')}
            assert len(ids) == len(bank) and not (seen_ids & ids or seen_families & families)
            seen_ids.update(ids)
            seen_families.update(families)
            with (out/f'{line}-{split}.jsonl').open('w', encoding='utf-8') as stream:
                for row in bank:
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
            audit[line][split] = dict(rows=len(bank), families=len(families),
                                     strata=Counter(f"{r['source']}/{r.get('hop')}" for r in bank))
            protocol[line][split] = len(bank)
        count = protocol[line]['train']
        assert count % 32 == 0
        protocol[line].update(steps=count//16, candidates=[count//32, count//16])
    protocol['natural']['musique'].update(train={'2': 19,'3': 288,'4': 77}, dev={'3': 35, '4': 29}, test={'3': 125, '4': 67})
    protocol['natural']['hotpot'].update(train=192, shuffled_train=58, dev=32, test=32)
    protocol['natural']['2wiki'].update(train=192, swapped_train=38, dev=32, test=32,
                                      swapped_test_families=16, swapped_test_rows=48)
    protocol['natural']['primary_metric'] = 'Normalized answer EM on the 192 MuSiQue items'
    protocol['natural']['acceptance'] = 'Screening only. Report paired differences and intervals; use the full protocol for acceptance.'
    protocol['mechanism'].update(train_graph_prompts=384, train_fact_table_families=32, dev_families=32, test_families=96)
    assert json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8')) == protocol
    (DEST/'AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
