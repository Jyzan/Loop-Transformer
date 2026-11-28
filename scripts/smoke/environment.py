"""Check CUDA, BF16, device capacity and optional Dory paged kernel import."""

import argparse
import inspect
import json
from pathlib import Path
import platform
import subprocess

import torch

from scripts.common import write, utc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--paged-fa2', action='store_true')
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if not torch.cuda.is_available():
        cli.error('PyTorch CUDA is unavailable. Check the driver and installed wheel.')
    if args.paged_fa2:
        import vllm
        from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
        parameters = set(inspect.signature(flash_attn_varlen_func).parameters)
        if not {'block_table','seqused_k'} <= parameters:
            cli.error('The installed Dory kernel lacks the required paged varlen parameters.')
        q = torch.zeros((1,16,256),dtype=torch.bfloat16,device='cuda:0')
        k = torch.zeros((1,16,4,256),dtype=q.dtype,device=q.device)
        v = torch.ones_like(k)
        def ints(values):
            return torch.tensor(values,dtype=torch.int32,device=q.device)
        got = flash_attn_varlen_func(q,k,v,cu_seqlens_q=ints([0,1]),max_seqlen_q=1,
                                    max_seqlen_k=1,seqused_k=ints([1]),block_table=ints([[0]]),
                                    causal=True,fa_version=2)
        if got.shape!=q.shape or not torch.equal(got,torch.ones_like(q)):
            raise RuntimeError('Paged FA2 did not reproduce the single-token value')
    cards = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free,total = torch.cuda.mem_get_info(i)
        cards.append(dict(visible_index=i,name=props.name,capability=[props.major,props.minor],
                          free_mib=free//2**20,total_mib=total//2**20))
    check = torch.ones((32,32),dtype=torch.bfloat16,device='cuda:0')
    if (check @ check)[0,0].item()!=32:
        raise RuntimeError('BF16 matmul smoke failed')
    report = dict(status='COMPLETE',utc=utc(),python=platform.python_version(),
                  torch=torch.__version__,cuda=torch.version.cuda,gpus=cards,
                  vllm=vllm.__version__ if args.paged_fa2 else None,
                  nvidia_smi=subprocess.check_output(['nvidia-smi','-L'],text=True).strip())
    if args.out:
        write(args.out,report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
