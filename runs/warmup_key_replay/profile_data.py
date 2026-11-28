"""Measure actual packed lengths and export representative profiling batches."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from .run import load_rows, pack, publish


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--line', choices=('natural', 'mechanism'), required=True)
    cli.add_argument('--context-limit', type=int, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    reports = {}
    for split in ('train', 'dev', 'test'):
        rows = load_rows(args.data/f'{args.line}-{split}.jsonl')
        lengths = []
        answer_tokens = Counter()
        for row in rows:
            example = pack(row, tok, config.model_type == 'qwen3', args.context_limit)
            tail = len(example['answer_ids'])
            lengths.append(len(example['prompt_ids']) + tail)
            answer_tokens[tail] += 1
        if args.line == 'mechanism' and set(answer_tokens) != {1}:
            raise ValueError(f'{split}: mechanism answers must be one token: {answer_tokens}')
        order = sorted(range(len(rows)), key=lengths.__getitem__)
        sorted_lengths = [lengths[i] for i in order]
        reports[split] = dict(rows=len(rows), mean=sum(lengths)/len(lengths),
                              quantiles={p: sorted_lengths[round(float(p)*(len(rows)-1))]
                                         for p in ('0', '.5', '.9', '.99', '1')},
                              answer_tokens=dict(sorted(answer_tokens.items())))
        if split == 'train':
            middle = len(order)//2
            for name, indices in (('median', order[middle-16:middle+16]), ('longest', order[-32:])):
                with (args.out/f'{name}.jsonl').open('w', encoding='utf-8') as stream:
                    for index in indices:
                        stream.write(json.dumps(rows[index], ensure_ascii=False) + '\n')
    publish(args.out/'LENGTHS.json', dict(model=str(args.model), context_limit=args.context_limit,
                                         line=args.line, splits=reports))
    print(json.dumps(reports), flush=True)


if __name__ == '__main__':
    main()
