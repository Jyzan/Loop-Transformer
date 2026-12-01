"""Freeze the 8B-teacher conversations and one shared order of 16K packs."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "artifacts" / HERE.name
P = json.loads((HERE / "protocol.json").read_text())


def init_worker():
    from loopres.data import load_tokenizer, special_pattern
    global tokenizer, special
    tokenizer = load_tokenizer(str(ROOT / P["data"]["tokenizer"]))
    special = special_pattern(tokenizer)


def encode_line(line):
    from loopres.data import encode
    row = json.loads(line)
    question, answer = row["question"], row["generation"]
    if special.search(question) or special.search(answer):
        return "special", None
    tokens, prompt = encode(tokenizer, question, answer)
    length = len(tokens)
    if length > P["data"]["max_length"]:
        return "overlength", length
    if tokens[-2:] != P["data"]["template_suffix_ids"] or not 0 < prompt < length - 1:
        raise ValueError(f"Invalid template boundary for qid {row['qid']}")
    closed = "</think>" in answer and 151668 in tokens[prompt:-2]
    meta = (str(row["qid"]), " ".join(question.casefold().split()), row["domain"], prompt, closed)
    return "kept", (np.asarray(tokens, dtype=np.int32), meta)


def split_domains(metadata, count, seed):
    qids, questions = Counter(row[0] for row in metadata), Counter(row[1] for row in metadata)
    by_domain = defaultdict(list)
    totals = Counter(row[2] for row in metadata)
    if set(totals) != {"Math", "Code"}:
        raise ValueError(f"Unexpected domains: {totals}")
    for index, (qid, question, domain, *_) in enumerate(metadata):
        if qids[qid] == questions[question] == 1:
            by_domain[domain].append(index)
    domains = sorted(totals)
    allocation = {d: count * totals[d] // len(metadata) for d in domains}
    for d in sorted(domains, key=lambda d: -(count * totals[d] % len(metadata)))[:count - sum(allocation.values())]:
        allocation[d] += 1
    rng = np.random.default_rng(seed)
    val = np.sort(np.concatenate([rng.choice(by_domain[d], allocation[d], replace=False) for d in domains]))
    train = np.ones(len(metadata), dtype=bool)
    train[val] = False
    return np.flatnonzero(train), val


def prepare(workers):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    data = OUT / "data"
    final = data / "packed"
    data.mkdir(parents=True, exist_ok=True)
    with (data / ".prepare.lock").open("a") as lock, ExitStack() as cleanup:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (final / "COMPLETE.json").is_file():
            print((final / "COMPLETE.json").read_text(), flush=True)
            return
        stage = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="packing-", dir=data)))
        raw = data / "source" / P["data"]["file"]
        counts = Counter()
        histogram = Counter()
        metadata, offsets = [], [0]
        with raw.open("rb") as source, (stage / "tokens.i32").open("wb") as output, mp.Pool(
            workers, initializer=init_worker
        ) as pool:
            for n, (status, result) in enumerate(pool.imap(encode_line, source, chunksize=16), 1):
                counts[status] += 1
                if status == "kept":
                    tokens, info = result
                    output.write(tokens.tobytes())
                    offsets.append(offsets[-1] + len(tokens))
                    metadata.append(info)
                    histogram[len(tokens)] += 1
                if status == "overlength":
                    histogram[result] += 1
                if n % 5000 == 0:
                    print("encoded", n, dict(counts), flush=True)
        offsets = np.asarray(offsets, dtype=np.int64)
        lengths = np.diff(offsets)
        train, val = split_domains(metadata, P["data"]["validation"]["count"], P["training"]["seed"])
        domains = np.asarray([row[2] == "Math" for row in metadata])
        closed = np.asarray([row[4] for row in metadata])
        np.save(stage / "offsets.npy", offsets)
        np.save(stage / "prompt_lengths.npy", np.asarray([row[3] for row in metadata], dtype=np.int32))
        np.save(stage / "math.npy", domains)
        np.save(stage / "validation.npy", val)
        np.save(stage / "train.npy", train)
        (stage / "qids.json").write_text(json.dumps([row[0] for row in metadata]))
        width = P["data"]["max_length"]
        full_packs = P["training"]["steps"] * P["training"]["global_sequences_per_step"]
        ordered = np.random.default_rng(P["training"]["seed"]).permutation(train)
        pack_offsets, doc_order, used = [0], [], 0
        for index in itertools.cycle(ordered):
            length = int(lengths[index])
            if used + length > width:
                pack_offsets.append(len(doc_order))
                if len(pack_offsets) == full_packs + 1:
                    break
                used = 0
            used += length
            doc_order.append(index)
        np.save(stage / "pack_offsets.npy", np.asarray(pack_offsets, dtype=np.int64))
        np.save(stage / "pack_docs.npy", np.asarray(doc_order, dtype=np.int32))
        (stage / "encoded_length_histogram.json").write_text(json.dumps(histogram, sort_keys=True))
        total = sum(counts.values())
        report = dict(status="COMPLETE", source=P["data"]["file"], total_raw=total,
                      filtered_special=counts["special"], filtered_overlength=counts["overlength"],
                      filtered_overlength_fraction=counts["overlength"]/total, hard_truncated=0,
                      eos_suffix_fraction=1.0, train=len(train), validation=len(val), packs=full_packs,
                      train_close_think=float(closed[train].mean()), val_close_think=float(closed[val].mean()),
                      val_math=int(domains[val].sum()), val_code=int((~domains[val]).sum()),
                      nonpadding_training_positions=int(lengths[doc_order].sum()),
                      packed_training_positions=full_packs*width)
        if min(report["train_close_think"], report["val_close_think"]) < 0.995:
            (data / "INTEGRITY_FAILURE.json").write_text(json.dumps(report | {"status":"FAILED"}, indent=2))
            raise ValueError("Source close-think fraction below 99.5%")
        (stage / "COMPLETE.json").write_text(json.dumps(report, indent=2))
        stage.rename(final)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, required=True)
    prepare(parser.parse_args().workers)
