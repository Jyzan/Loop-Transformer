"""Run a training arm and evaluate its development-selected checkpoint."""

import argparse
from pathlib import Path
import sys


from scripts.train.execution import train_then_evaluate


def worker(args):
    dev_target = 'first' if args.line == 'mechanism' else 'answer'
    result = args.out / args.line / args.arm / str(args.seed)
    train = result / 'train'
    ev = result / 'eval'
    if (ev / 'COMPLETE.json').is_file():
        return
    def data(split):
        return str(args.data / f'{args.line}-{split}.jsonl')
    budget = ['--train-token-budget', str(args.train_token_budget)] if args.train_token_budget else []
    training = [sys.executable, '-um','runs.warmup_key_replay.run','train', '--model', args.model,
                    '--arm', args.arm, '--seed', str(args.seed), '--context-limit', str(args.context_limit),
                    '--train', data('train'), '--dev', data('dev'), '--out', str(train),
                    '--microbatch', str(args.microbatch), '--dev-target', dev_target,
                    '--epochs', str(args.epochs), *budget]
    evaluation = [sys.executable, '-um','runs.warmup_key_replay.evaluate','--checkpoint', str(train/'best.pt'),
                    '--test', data('test'), '--out', str(ev), '--batch', str(args.eval_batch),
                    '--max-new-tokens', '96']
    train_then_evaluate(training,evaluation,ev/'COMPLETE.json')


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--line', choices=('natural', 'mechanism'), required=True)
    cli.add_argument('--arm', required=True)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--model', required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--context-limit', type=int, required=True)
    cli.add_argument('--microbatch', type=int, required=True)
    cli.add_argument('--train-token-budget', type=int)
    cli.add_argument('--eval-batch', type=int, required=True)
    cli.add_argument('--epochs', type=int, default=2)
    worker(cli.parse_args(argv))

if __name__ == '__main__':
    main()
