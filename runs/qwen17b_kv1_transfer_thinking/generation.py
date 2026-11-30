"""Generate and score final answers with Thinking and the native Qwen context."""

import random

import torch

from runs.qwen06b_loopbehind.evaluate import padded, session
from .scoring import answer_score


def sample(logits, uniform, cfg):
    values, indices=logits.topk(cfg['top_k'],dim=-1)
    p=(values/cfg['temperature']).softmax(-1)
    p.masked_fill_(p.cumsum(-1)-p>cfg['top_p'],0)
    cutoff=p.sum(-1,keepdim=True)*uniform[:,None]
    pick=(p.cumsum(-1)<cutoff).sum(-1).clamp_max(indices.shape[-1]-1)
    return indices.gather(1,pick[:,None]).squeeze(1)


def compact(run,selected):
    run.valid=run.valid.index_select(0,selected)
    for i,pair in run.tensors.items():
        run.tensors[i]=tuple(x.index_select(0,selected) for x in pair)
    if run.pending is not None:
        run.pending=run.pending.index_select(0,selected)


def repeated_period(tokens,rule):
    for span in range(1,min(rule['max_period'],len(tokens)//rule['min_cycles'])+1):
        if tokens[-1]!=tokens[-span-1]:
            continue
        cycles=max(rule['min_cycles'],(rule['min_repeated_tokens']+span-1)//span)
        length=cycles*span
        if length<=len(tokens) and tokens[-length:]==tokens[-span:]*cycles:
            return span
    return None


def final_answer(tokens,tok,opening,closing):
    first=next((i for i,t in enumerate(tokens) if t==opening),None)
    last=next((i for i in range(len(tokens)-1,-1,-1) if tokens[i]==closing),None)
    if last is not None:
        begin=first+1 if first is not None and first<last else 0
        return tok.decode(tokens[last+1:],skip_special_tokens=True).strip(),last-begin,True,False
    if first is not None:
        return '',len(tokens)-first-1,False,True
    return tok.decode(tokens,skip_special_tokens=True).strip(),0,False,False


@torch.inference_mode()
def generate(model,tok,items,protocol,arm,*,scorer=None,smoke_cap=None):
    cfg=protocol['decoding']
    rule=cfg.get('repetition_guard')
    repeated={}
    ids,valid=padded(items,tok,model.device)
    prompt_width=ids.size(1)
    limits=[cfg['context_limit']-len(row['prompt_ids']) for row in items]
    if smoke_cap is not None:
        limits=[min(value,smoke_cap) for value in limits]
    horizon=max(limits)
    if horizon<=0 or min(limits)<=0:
        raise ValueError('Every prompt must leave room for a completion')
    stops=model.generation_config.eos_token_id
    stops=[stops] if isinstance(stops,int) else list(stops or [tok.eos_token_id])
    for extra in (cfg.get('eos_token_ids') or ()):
        if extra not in stops:
            stops.append(int(extra))
    end=torch.tensor(stops,device=model.device)
    opening=tok.convert_tokens_to_ids('<think>')
    closing=tok.convert_tokens_to_ids('</think>')
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    run=session(model,protocol,arm,ids)
    streams=[random.Random(f"{cfg['seed']}:{row['id']}") for row in items]
    uniforms=torch.tensor([[rng.random() for _ in range(horizon)] for rng in streams],device=model.device)
    limit_tensor=torch.tensor(limits,device=model.device)
    indices=torch.arange(len(items),device=model.device)
    outputs=torch.full((len(items),horizon),pad,dtype=ids.dtype,device=model.device)
    run.prefill(ids,valid)
    active=valid[:,-1].clone()
    logits=run.decode(ids[:,-1],active)
    for step in range(horizon):
        chosen=sample(logits,uniforms[indices,step],cfg)
        token=torch.where(active,chosen,pad)
        outputs[indices,step]=token
        active&=~torch.isin(token,end) & (step+1<limit_tensor[indices])
        if rule and (step+1)%rule['check_every']==0 and step+1>=rule['min_repeated_tokens']:
            selected=active.nonzero().flatten()
            if selected.numel():
                current=indices[selected]
                width=max(rule['max_period']*rule['min_cycles'],rule['min_repeated_tokens']+rule['max_period'])
                windows=outputs[current,max(0,step+1-width):step+1].tolist()
                stops_here=[]
                for i,j,window in zip(selected.tolist(),current.tolist(),windows,strict=True):
                    period=repeated_period(window,rule)
                    if period is None:
                        continue
                    stops_here.append(i)
                    repeated[j]=(step+1,period,tok.decode(window[-period:],skip_special_tokens=False)[:400])
                if stops_here:
                    active[stops_here]=False
                    print(arm,'repetition stop',[(items[j]['id'],repeated[j][:2]) for j in current.tolist() if j in repeated],flush=True)
        count=int(active.sum())
        if not count:
            break
        if count*2<=len(indices) or (run.length>=run.capacity and count<len(indices)):
            keep=active.nonzero().flatten()
            compact(run,keep)
            indices=indices[keep]
            token,active=token[keep],active[keep]
        if run.length==run.capacity:
            run.reserve(min(run.capacity+max(512,(run.capacity-prompt_width)//2),prompt_width+horizon))
        logits=run.decode(token,active)
    score=scorer or answer_score
    records=[]
    for i,(row,tokens,limit) in enumerate(zip(items,outputs[:,:step+1].tolist(),limits,strict=True)):
        repeat=repeated.get(i)
        tokens=tokens[:repeat[0] if repeat else limit]
        eos=next((i for i,t in enumerate(tokens) if t in stops),None)
        body=tokens if eos is None else tokens[:eos]
        answer,reasoning,closed,unfinished=final_answer(body,tok,opening,closing)
        metrics=score(answer,row)
        if repeat:
            metrics['em']=False
            if metrics.get('f1') is not None:
                metrics['f1']=0.
        records.append(dict(id=row['id'],output=answer,reasoning_tokens=reasoning,thinking_closed=closed,
                            thinking_unfinished=unfinished,truncated=eos is None and repeat is None,
                            repetition_stop=repeat is not None,repetition_period=repeat[1] if repeat else None,
                            repetition_preview=repeat[2] if repeat else None,
                            generated_tokens=len(tokens) if eos is None else eos+1,**metrics))
    return records


def generate_with_fallback(model,tok,items,protocol,arm,*,scorer=None,smoke_cap=None):
    try:
        return generate(model,tok,items,protocol,arm,scorer=scorer,smoke_cap=smoke_cap)
    except torch.cuda.OutOfMemoryError:
        if len(items)==1:
            raise
    torch.cuda.empty_cache()
    half=len(items)//2
    print(f'{arm} context growth OOM at batch {len(items)}, retry with smaller batches',flush=True)
    return (generate_with_fallback(model,tok,items[:half],protocol,arm,scorer=scorer,smoke_cap=smoke_cap)
            +generate_with_fallback(model,tok,items[half:],protocol,arm,scorer=scorer,smoke_cap=smoke_cap))
