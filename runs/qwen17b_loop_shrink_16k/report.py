"""Reconcile the nominal SFT budget with the frozen packs actually consumed."""

import argparse
import json

import numpy as np

from .smoke import OUT, P, write_json


def token_budget():
    directory = OUT / "data/packed"
    receipt = json.loads((directory / "COMPLETE.json").read_text())
    if receipt["status"] != "COMPLETE":
        raise ValueError("The dataset has no completed packing receipt")
    def array(name):
        return np.load(directory / (name + ".npy"), mmap_mode="r")

    train, val, docs = array("train"), array("validation"), array("pack_docs")
    pack_offsets = array("pack_offsets")
    lengths, prompts = np.diff(array("offsets")), array("prompt_lengths")
    seen = np.unique(docs)
    if np.intersect1d(seen, val).size or np.setdiff1d(seen, train).size:
        raise ValueError("A packed conversation is outside the frozen training split")
    cfg = P["training"]
    packs = cfg["steps"] * cfg["global_sequences_per_step"]
    if len(pack_offsets) != packs+1 or pack_offsets[0] != 0 or pack_offsets[-1] != len(docs):
        raise ValueError("Invalid frozen pack count or boundaries")
    allocated = packs * cfg["sequence_length"]
    nonpadding = int(lengths[docs].sum())
    supervised = int((lengths[docs] - prompts[docs]).sum())
    if (allocated, nonpadding) != (receipt["packed_training_positions"], receipt["nonpadding_training_positions"]):
        raise ValueError("Token counts differ from the original data receipt")
    if not 0 < supervised <= nonpadding <= allocated:
        raise ValueError("Invalid supervised or nonpadding token count")
    result = dict(status="COMPLETE", source=receipt["source"], steps=cfg["steps"], packs=packs,
                  sequence_length=cfg["sequence_length"], allocated_positions=allocated,
                  nonpadding_tokens=nonpadding, supervised_tokens=supervised,
                  padding_fraction=(allocated-nonpadding)/allocated, packed_document_visits=len(docs),
                  unique_training_conversations=len(seen), eligible_training_conversations=len(train),
                  conversation_coverage=len(seen)/len(train), validation_conversations=len(val))
    write_json(OUT/"data/TOKEN_BUDGET.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["budget"])
    cli.parse_args()
    token_budget()
