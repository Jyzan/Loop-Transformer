"""Read a complete sharded panel and verify its identities before scoring."""

from scripts.common import read, rows


def load_shards(stems, plan, expected_ids):
    receipts, records = [], []
    for stem in stems:
        receipt = read(stem.parent/(stem.name+'.COMPLETE.json'))
        if receipt['status']!='COMPLETE' or receipt['config']!=plan:
            raise ValueError(f'Incomplete or incompatible shard {stem}')
        part = rows(stem.parent/(stem.name+'.jsonl'))
        if receipt['rows'] != len(part):
            raise ValueError(f'Row count changed for {stem}')
        receipts.append(receipt)
        records.extend(part)
    if len(records)!=len(expected_ids) or {r['id'] for r in records}!=expected_ids:
        raise ValueError('Incomplete or duplicate predictions')
    return records, receipts
