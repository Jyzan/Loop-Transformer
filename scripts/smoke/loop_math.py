"""Calibrate long-context KV admission for a frozen looped math evaluator."""

from math import ceil
import time

from scripts.eval.loop_math import load_model, scorer_for


RESERVE_MIB=8192


def profile_benchmark(cfg, data, benchmark, *, existing=None):
    import torch
    from runs.qwen06b_loopbehind.evaluate import padded,session
    from runs.qwen17b_kv1_transfer_thinking.generation import generate,repeated_period

    model,tok,packed=load_model(cfg,data,existing)
    policy=cfg['decoding']
    ordered=sorted(packed,key=lambda row:len(row['prompt_ids']),reverse=True)
    assert repeated_period([7,8]*32,policy['repetition_guard'])==2
    scorer=scorer_for(benchmark)
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    backbone_mib=torch.cuda.memory_reserved()/2**20
    longest=len(ordered[0]['prompt_ids'])
    max_span=(longest+policy['max_new_tokens'] if policy['max_new_tokens'] is not None
              else policy['context_limit']+longest-len(ordered[-1]['prompt_ids']))
    first_capacity=longest+(policy['max_new_tokens'] or 512)
    # K/V, two bytes per BF16 value, and one KV1 bank per decoder layer.
    conf=model.config
    head_dim=getattr(conf,'head_dim',conf.hidden_size//conf.num_attention_heads)
    kv_per_token=conf.num_hidden_layers*conf.num_key_value_heads*head_dim*4
    profiles=[]
    route={}
    cap=min(policy['max_new_tokens'] or 256,256)
    with torch.inference_mode():
        ids,mask=padded(ordered[:1],tok,model.device)
        control=session(model,cfg,'k1',ids)
        control.prefill(ids,mask)
        logits=control.decode(ids[:,-1],mask[:,-1])
        if not torch.isfinite(logits).all():
            raise RuntimeError('K1 smoke produced nonfinite logits')
        for arm in ('full','shrunk'):
            loop=session(model,cfg,arm,ids)
            loop.prefill(ids,mask)
            logits=loop.decode(ids[:,-1],mask[:,-1])
            if not torch.isfinite(logits).all():
                raise RuntimeError(f'{arm} produced nonfinite logits')
            lo,hi=cfg['layers']['block']
            kv_diffs=[]
            for layer in range(lo,hi):
                for a,b in zip(control.tensors['shared',layer],loop.tensors['shared',layer]):
                    a_v,b_v=a[...,:control.length,:],b[...,:loop.length,:]
                    diff=float((a_v.float()-b_v.float()).abs().max())
                    kv_diffs.append(diff)
                    if not torch.allclose(a_v,b_v,atol=1e-2,rtol=1e-2):
                        raise RuntimeError(f'{arm} did not preserve recurrent KV1 at layer {layer}: max_diff={diff:.4f}')
            route[arm]=dict(kv1_equal=True,kv1_max_diff=max(kv_diffs),second_start=cfg['second_starts'][arm])
            del loop
        del control,logits
        for batch in (1,4,8,16,24,32,48,64,96,128):
            worst_kv=batch*max_span*kv_per_token/2**20
            if (worst_kv+RESERVE_MIB)*2**20>free:
                break
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            try:
                pred=generate(model,tok,ordered[:batch],cfg,'full',scorer=scorer,smoke_cap=cap)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                print('Calibration OOM',benchmark,batch,flush=True)
                break
            elapsed=time.perf_counter()-t
            observed=torch.cuda.max_memory_reserved()/2**20
            additional=batch*max(0,max_span-first_capacity)*kv_per_token/2**20
            conservative=ceil(max(observed+additional,backbone_mib+worst_kv))
            if conservative+RESERVE_MIB>free/2**20+backbone_mib:
                break
            record=dict(batch_size=batch,peak_mib=conservative,samples_per_second=batch/elapsed,
                        measured_peak_mib=round(observed),smoke_tokens_per_second=
                        sum(x['generated_tokens'] for x in pred)/elapsed,
                        smoke_seconds=elapsed,smoke_cap=cap,finished=sum(not x['truncated'] for x in pred))
            print(benchmark,record,flush=True)
            profiles.append(record)
    if not profiles:
        raise RuntimeError(f'No admissible full-context batch candidate for {benchmark}')
    return (model,tok),dict(max_prompt=longest,kv_bytes_per_token=kv_per_token,route=route,batches=profiles)
