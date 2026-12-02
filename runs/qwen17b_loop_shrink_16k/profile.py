"""Measure continuous-batch inference at the two frozen context lengths on one H200."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from . import serving
from .checkpoints import serving_layout
from .smoke import OUT, P, write_json


@torch.inference_mode()
def run(arm):
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM
    from minisgl.scheduler import SchedulerConfig

    target = OUT / "calibration" / arm
    target.mkdir(exist_ok=True, parents=True)
    source = OUT / "data/packed"
    tokens = np.memmap(source/"tokens.i32", mode="r", dtype=np.int32)
    valid = np.load(source/"validation.npy")
    bounds = np.load(source/"offsets.npy", mmap_mode="r")
    # The validation stream supplies real model tokens without reading any benchmark answers.
    context_sizes = (P["training"]["sequence_length"], P["evaluation"]["checkpoint_context_limit"])
    prompt_stream = []
    for doc in valid:
        prompt_stream.extend(tokens[bounds[doc]:bounds[doc+1]].tolist())
        if len(prompt_stream) >= max(context_sizes) + SchedulerConfig.max_running_req:
            break
    with tempfile.TemporaryDirectory(dir=target) as temp:
        path = serving_layout(arm, Path(temp), initial=True)
        engine = LLM(str(path), max_seq_len_override=max(context_sizes))
        try:
            if engine.engine.max_seq_len != max(context_sizes):
                raise ValueError("Insufficient capacity for the official 32K total-context protocol")
            kv_capacity = engine.cache_manager.num_pages * engine.cache_manager.page_size
            rows = []
            for length in context_sizes:
                slots = min(SchedulerConfig.max_running_req, kv_capacity//(length+2*engine.cache_manager.page_size))
                if slots < 1:
                    raise ValueError(f"No measured KV capacity for {length} tokens")
                # The upstream GPU parity test generates 256 output positions.
                decode = 256
                prompt_length = length - decode
                for count in sorted({1,max(1,slots//2),slots}):
                    prompts = [prompt_stream[i:i+prompt_length] for i in range(count)]
                    if any(len(prompt) != prompt_length for prompt in prompts):
                        raise ValueError("Calibration prompt has the wrong length")
                    params = [SamplingParams(temperature=P["evaluation"]["temperature"],
                                             top_p=P["evaluation"]["top_p"], top_k=P["evaluation"]["top_k"],
                                             seed=i, max_tokens=decode, ignore_eos=True) for i in range(count)]
                    torch.cuda.reset_peak_memory_stats()
                    preemptions = engine.preemptions
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    outputs = engine.generate(prompts, params)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    # Offline minisgl strips a final stop ID, even in a fixed-length timing trial.
                    if len(outputs) != count or any(len(row["token_ids"]) not in (decode,decode-1) for row in outputs):
                        raise ValueError("Incomplete timing trial")
                    row = dict(context=length, input_tokens=prompt_length, decode_steps=decode,
                               slots=count, seconds=elapsed, generated_tokens_per_wall_second=count*decode/elapsed,
                               preemptions=engine.preemptions-preemptions,
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            write_json(target/"INFERENCE_PROFILE.json", dict(status="COMPLETE", arm=arm,
                       checkpoint_source=P["arms"][arm].get("id", P["base"]["id"]),
                       phase="released checkpoint" if arm=="G2_official" else "initialization",
                       gpu=torch.cuda.get_device_name(), source="minisgl continuous batching",
                       kv_token_capacity=kv_capacity, layer_visits=P["arms"][arm]["layer_calls"],trials=rows))
        finally:
            engine.shutdown()


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--arm", required=True, choices=P["arms"])
    run(cli.parse_args().arm)
