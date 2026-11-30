"""Frozen BF16 math generation, grading and per-shard resume."""

from functools import lru_cache, partial
import logging
from unittest.mock import patch


def read_panel(benchmark, path):
    from scripts.common import rows

    data=list(rows(path))
    if benchmark=='math500':
        data=[dict(id='math500:'+str(r['unique_id']),source=benchmark,question=r['problem'],
                   answer=r['answer'],subject=r['subject'],level=r['level'],documents=[]) for r in data]
    expected=512 if benchmark=='gsm8k' else 500
    if len(data)!=expected or len({r['id'] for r in data})!=expected:
        raise ValueError(f'Unexpected size or repeated IDs for {benchmark}')
    return data


@lru_cache(maxsize=None)
def gold_answer(answer):
    from math_verify import LatexExtractionConfig, parse

    return parse('$'+answer.strip().strip('$')+'$',extraction_config=[LatexExtractionConfig()],
                 extraction_mode='first_match',fallback_mode='no_fallback')


def math_score(response, row):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    gold=gold_answer(row['answer'])
    if not gold:
        raise ValueError(f"Unparseable official answer: {row['id']}")
    latex=LatexExtractionConfig(boxed_match_priority=0)
    if '\\boxed' in response or '\\fbox' in response:
        target=parse(response,extraction_config=[latex],extraction_mode='first_match',
                     fallback_mode='no_fallback')
    else:
        line=next((x.strip() for x in reversed(response.splitlines()) if x.strip()),'')
        target=parse(line,extraction_config=[latex,ExprExtractionConfig()],
                     extraction_mode='first_match',fallback_mode='no_fallback')
    return dict(em=bool(target and verify(gold,target)),f1=None,numeric_parsed=bool(target))


def scorer_for(benchmark):
    if benchmark=='math500':
        logging.getLogger('math_verify').setLevel(logging.CRITICAL)
        return math_score
    from runs.qwen17b_kv1_transfer_thinking.scoring import answer_score
    return answer_score


def load_model(cfg, data, existing=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from runs.qwen06b_loopbehind.evaluate import pack

    path=cfg['model']['path']
    if existing is None:
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
                    attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    else:
        model,tok=existing
    if model.config.model_type!=cfg['model']['family'] or len(model.model.layers)!=cfg['layers']['coda'][1]:
        raise ValueError('Loaded model does not match the frozen layout')
    decoding=cfg['decoding']
    packed=[]
    for row in data:
        if decoding['thinking'] and row['source']=='gsm8k':
            item=pack(row,tok,decoding)
        else:
            if row['source']=='gsm8k':
                prompt=('Solve the following math word problem. Give only the final number, with no units or explanation.\n\n'
                        f'Question: {row["question"].strip()}')
            else:
                prompt=('Solve the following math problem. Put your final answer within \\boxed{}.\n\n'
                        f'Problem: {row["question"].strip()}')
            msgs=[dict(role='user',content=prompt)]
            options=dict(tokenize=True,add_generation_prompt=True)
            if decoding['thinking']:
                options['enable_thinking']=True
            else:
                options['date_string']=cfg['fixed_template_date']
            encoded=tok.apply_chat_template(msgs,**options)
            ids=encoded['input_ids'] if hasattr(encoded,'keys') else list(encoded)
            if ids and isinstance(ids[0],list):
                ids=ids[0]
            item=dict(row,prompt_ids=list(ids))
        if len(item['prompt_ids'])+(decoding['max_new_tokens'] or 1)>decoding['context_limit']:
            raise ValueError(f"Prompt exceeds context: {row['id']}")
        packed.append(item)
    return model,tok,packed


def evaluate_shard(cfg, data, out, arm, rank, batch, benchmark):
    from runs.qwen06b_loopbehind import evaluate
    from runs.qwen17b_kv1_transfer_thinking.generation import generate_with_fallback

    generate=partial(generate_with_fallback,smoke_cap=cfg['decoding']['max_new_tokens'])
    with patch.object(evaluate,'load',load_model),patch.object(evaluate,'generate',generate):
        evaluate.shard(cfg,data,out,arm,rank,batch,scorer=scorer_for(benchmark))
