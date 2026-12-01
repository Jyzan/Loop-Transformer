"""Compare HF and the paged serving model during prefill and during independent cached decode."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from transformers import AutoTokenizer

from .models import load_self_trained_arm
from .smoke import HERE, OUT, P, ROOT, write_json


@torch.inference_mode()
def reference(arm, path):
    model = load_self_trained_arm(ROOT/"models/Qwen3-1.7B-Base",arm).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(ROOT/P["data"]["tokenizer"],local_files_only=True)
    prompts = [tokenizer.apply_chat_template([{"role":"user","content":s}],add_generation_prompt=True,
               tokenize=True,return_dict=False,enable_thinking=True) for s in
               ("What is 1+1? Give a short answer.","Give a simple Python function that adds two integers.",
                "Compute 3 times 3.")]
    rows = []
    for prompt in prompts:
        generated, cache, ids = [], None, prompt
        for step in range(4):
            cached = model(torch.tensor([ids],device="cuda"),use_cache=True,past_key_values=cache,logits_to_keep=1)
            cache = cached.past_key_values
            full = model(torch.tensor([prompt+generated],device="cuda"),use_cache=False,logits_to_keep=1)
            logits = full.logits[0,-1].float()
            values,indices = logits.topk(20)
            chosen = int(cached.logits[0,-1].argmax())
            rows.append(dict(input_ids=prompt+generated,step=step,top_ids=indices.cpu(),
                             top_vals=values.cpu(),hf_decode_id=chosen,
                             hf_cached_top1_margin=(values[0]-logits[chosen]).item()))
            ids = [int(indices[0])]
            generated += ids
    torch.save(dict(prompts=prompts,rows=rows),path)


@torch.inference_mode()
def compare(arm):
    from .profile import serving_layout
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM
    root = OUT/"smoke"/arm
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        directory=Path(tmp)
        ref_path=directory/"reference.pt"
        subprocess.run([sys.executable,"-m","runs."+HERE.name+".parity","reference","--arm",arm,
                        "--reference",str(ref_path)],cwd=ROOT,check=True)
        ref=torch.load(ref_path,weights_only=True)
        export=directory/"model"
        export.mkdir()
        serving_layout(arm,export,initial=True)
        engine=LLM(str(export),max_running_req=2,cuda_graph_bs=[1,2],
                   max_seq_len_override=P["evaluation"]["checkpoint_context_limit"])
        try:
            rows=ref["rows"]
            scored=engine.score([r["input_ids"] for r in rows])
            prefill=[]
            for row,logits in zip(rows,scored,strict=True):
                observed=logits[-1].float()
                native=row["top_vals"]
                error=(observed[row["top_ids"]]-native).abs()
                prefill.append(dict(top1_matches=int(row["top_ids"][0])==int(observed.argmax()),
                                    reference_top2_margin=(native[0]-native[1]).item(),
                                    top20_mean_error=error.mean().item(),top20_max_error=error.max().item(),
                                    reference_cached_top1_margin=row["hf_cached_top1_margin"]))
            # Different caps return one slot to the scheduler while the other request continues.
            limits=(2,4,3)
            def greedy(prompt_list,caps):
                params=[SamplingParams(max_tokens=n,temperature=0,top_k=1,top_p=1) for n in caps]
                return [r["token_ids"] for r in engine.generate(prompt_list,params)]
            together=greedy(ref["prompts"],limits)
            separate=[greedy([prompt],[cap])[0] for prompt,cap in zip(ref["prompts"],limits)]
            if together!=separate:
                raise ValueError(f"Paged greedy decode differs between batched and individual requests in {arm}")
            write_json(root/"SERVING_PARITY.json",dict(status="COMPLETE",arm=arm,step=0,
                       prefill=prefill,batched_decode_matches_individual=True,
                       greedy_replies=together,reference_greedy=[[int(r["top_ids"][0]) for r in rows
                       if r["input_ids"][:len(pr)]==pr] for pr in ref["prompts"]]))
        finally:
            engine.shutdown()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["reference","compare"])
    parser.add_argument("--arm",choices=["G1","G3a","G3b"],required=True)
    parser.add_argument("--reference",type=Path)
    opts=parser.parse_args()
    if opts.action=="reference":
        reference(opts.arm,opts.reference)
    else:
        compare(opts.arm)
