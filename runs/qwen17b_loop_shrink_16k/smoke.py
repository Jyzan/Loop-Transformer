"""H200 preflight of the frozen 16K packs and the full-sized self-trained arms."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .data import Document, collate_packs
from .models import load_self_trained_arm


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / HERE.name
P = json.loads((HERE / "protocol.json").read_text())


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Packs:
    def __init__(self):
        path = OUT / "data/packed"
        self.receipt = json.loads((path / "COMPLETE.json").read_text())
        if self.receipt["status"] != "COMPLETE":
            raise ValueError("Data preparation is incomplete")
        self.tokens = np.memmap(path / "tokens.i32", mode="r", dtype=np.int32)
        for name in ("offsets", "prompt_lengths", "validation", "math", "pack_offsets", "pack_docs"):
            setattr(self, name, np.load(path / (name + ".npy"), mmap_mode="r"))

    def document(self, index):
        start, end = self.offsets[index:index + 2]
        return Document(torch.tensor(self.tokens[start:end], dtype=torch.long),
                        int(self.prompt_lengths[index]), int(end - start))

    def pack(self, index):
        first, last = self.pack_offsets[index:index + 2]
        return [self.document(i) for i in self.pack_docs[first:last]]


def gpu_batch(packs, width):
    tensors = collate_packs(packs, sequence_length=width, pad_token_id=151643)
    return {key: val.cuda() if isinstance(val, torch.Tensor) else val for key, val in tensors.items()}


@torch.inference_mode()
def isolation(model, data):
    width = P["training"]["sequence_length"]
    pack_idx = next(i for i in range(len(data.pack_offsets) - 1)
                    if data.pack_offsets[i+1] - data.pack_offsets[i] >= 2)
    docs = data.pack(pack_idx)
    batch = gpu_batch([docs], width)
    original = batch.pop("input_ids")
    labels = batch.pop("labels")
    end = 0
    for doc in docs:
        start, end = end, end + doc.input_ids.numel()
        if not torch.all(labels[0, start:start + doc.assistant_start] == -100):
            raise ValueError("Prompt label leakage")
        if batch["position_ids"][0,start].item() != 0:
            raise ValueError("RoPE did not reset at the conversation boundary")
    left, right = (int(x) for x in batch["cu_seq_lens_q"][1:3])
    altered = original.clone()
    altered[0, left-1] = (original[0,left-1] + 1) % model.backbone.config.vocab_size
    hidden = model.hidden(original, **batch).last_hidden_state
    changed = model.hidden(altered, **batch).last_hidden_state
    head = model.backbone.lm_head
    maximum = 0.0
    for a, b in zip(hidden[:,left:right].split(128, 1), changed[:,left:right].split(128, 1)):
        maximum = max(maximum, (head(a).float() - head(b).float()).abs().max().item())
    if maximum != 0.0 or torch.equal(hidden[:,left-1], changed[:,left-1]):
        raise ValueError(f"FA2 isolation failed; second-document max logit difference {maximum}")
    native_difference = None
    if model.arm == "G0":
        native = model.backbone.model(input_ids=original, use_cache=False, **batch).last_hidden_state
        native_difference = (native - hidden).abs().max().item()
        if native_difference != 0.0:
            raise ValueError("G0 deviated from the native decoder")
    return dict(pack=pack_idx, width=width, first_doc_length=left, second_doc_length=right-left,
                max_second_document_logit_error=maximum, native_g0_hidden_error=native_difference)


def validation_packs(data, indices, width):
    """Keep the per-domain, ordered next-fit packs used by Val NLL."""
    pack, used = [], 0
    for index in indices:
        length = int(data.offsets[index + 1] - data.offsets[index])
        if pack and used + length > width:
            yield pack, used
            pack, used = [], 0
        pack.append(index)
        used += length
    if pack:
        yield pack, used


@torch.inference_mode()
def validation(model, data):
    width = P["training"]["sequence_length"]
    metrics = {}
    for domain, is_math in (("Math", True), ("Code", False)):
        indices = data.validation[data.math[data.validation] == is_math]
        nll, tokens = 0.0, 0
        def score(docs, length):
            batch = gpu_batch([docs], length)
            count = sum(d.assistant_stop - d.assistant_start for d in docs)
            return model(**batch, loss_reduction="sum").loss.item(), count
        for pack, length in validation_packs(data, indices, width):
            loss, count = score([data.document(index) for index in pack], length)
            nll += loss
            tokens += count
        metrics[domain] = dict(rows=len(indices), assistant_tokens=tokens, nll_sum=nll, nll=nll/tokens)
    metrics["all"] = dict(rows=sum(m["rows"] for m in metrics.values()),
                          assistant_tokens=sum(m["assistant_tokens"] for m in metrics.values()),
                          nll_sum=sum(m["nll_sum"] for m in metrics.values()))
    metrics["all"]["nll"] = metrics["all"]["nll_sum"] / metrics["all"]["assistant_tokens"]
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["G0", "G1", "G3a", "G3b"], required=True)
    args = parser.parse_args()
    from flash_attn import flash_attn_varlen_func
    data = Packs()
    started = time.monotonic()
    model = load_self_trained_arm(ROOT/"models"/"Qwen3-1.7B-Base", args.arm).cuda().eval()
    if model.backbone.config._attn_implementation != "flash_attention_2":
        raise ValueError("Expected FlashAttention-2")
    checks = isolation(model, data)
    print("FA2 isolation", checks, flush=True)
    val = validation(model, data)
    if val["all"]["rows"] != P["data"]["validation"]["count"]:
        raise ValueError("Validation coverage mismatch")
    receipt = dict(status="COMPLETE", arm=args.arm, data=data.receipt,
                   checkout=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
                   gpu=torch.cuda.get_device_name(), fa2=flash_attn_varlen_func.__module__,
                   isolation=checks, validation=val, seconds=time.monotonic()-started,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    write_json(OUT/"smoke"/args.arm/"VAL0.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
