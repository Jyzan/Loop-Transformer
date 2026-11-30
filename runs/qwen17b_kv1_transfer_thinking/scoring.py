"""Answer-only scoring for the paired evaluation."""

from decimal import Decimal
import re

from runs.warmup_key_replay.evaluate import normalized, score


NUMERIC = re.compile(r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?')
POLAR = {'yes','no','noanswer'}


def answer_score(response, row):
    gold = row['answer']
    if row['source']=='gsm8k':
        values = NUMERIC.findall(response.rsplit('####',1)[-1].replace('\u2212','-'))
        expected=Decimal(gold.replace(',',''))
        correct=bool(values and Decimal(values[-1].replace(',',''))==expected)
        return dict(em=correct, f1=None, numeric_parsed=bool(values))
    a,b=' '.join(normalized(response)), ' '.join(normalized(gold))
    if a!=b and (a in POLAR or b in POLAR):
        return dict(em=False,f1=0.0)
    return score(response,[gold])
