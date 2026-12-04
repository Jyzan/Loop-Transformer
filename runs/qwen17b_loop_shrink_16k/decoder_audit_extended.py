"""Measure token distributions and real paged KV against the independent HF reference."""

import argparse
import math
import subprocess

import torch

from . import decoder_audit as audit

def sampling_distribution(logits):
    from flashinfer import sampling
    from minisgl.utils import is_sm90_supported

    config = audit.E
    temperature = torch.full((logits.shape[0],), config["temperature"], device=logits.device)
    probs = sampling.softmax(logits.float().contiguous(), temperature, enable_pdl=is_sm90_supported())
    kept, order = probs.topk(config["top_k"], dim=-1)
    kept = kept / kept.sum(-1, keepdim=True)
    kept = kept.masked_fill(kept.cumsum(-1) - kept > config["top_p"], 0)
    kept = kept / kept.sum(-1, keepdim=True)
    return torch.zeros_like(probs).scatter_(-1, order, kept)


def divergence(p, q):
    p, q = p.double(), q.double()
    ph, qh = p > 0, q > 0
    both = ph & qh

    def kl(left, right, missing):
        positive = (left * (left.clamp_min(1e-300).log() - right.clamp_min(1e-300).log()))
        value = positive.masked_fill(~both, 0).sum(-1).clamp_min(0)
        return value.masked_fill(missing.any(dim=-1), torch.inf)

    missing_p, missing_q = ph & ~qh, qh & ~ph
    return dict(tv=(p - q).abs().sum(-1) * 0.5,
                kl_hf_to_mini=kl(p, q, missing_p), kl_mini_to_hf=kl(q, p, missing_q),
                hf_mass_outside_mini=p.masked_fill(~missing_p, 0).sum(-1),
                mini_mass_outside_hf=q.masked_fill(~missing_q, 0).sum(-1),
                support_hf=ph.sum(-1), support_mini=qh.sum(-1), support_overlap=both.sum(-1))


def distribution_rows(hf, mini):
    out = []
    for h, m in zip(hf.split(32), mini.split(32), strict=True):
        delta = (h - m).abs()
        hi = h.topk(20).indices
        mi = m.topk(20).indices
        joint = (hi[:, :, None] == mi[:, None, :])
        overlap = joint.any(-1).sum(-1)
        both_sum = delta.gather(1, hi).sum(1) + delta.gather(1, mi).masked_fill(joint.any(1), 0).sum(1)
        raw_h, raw_m = h.double().softmax(-1), m.double().softmax(-1)
        draw_h, draw_m = sampling_distribution(h), sampling_distribution(m)
        max_error, max_id = delta.max(-1)
        ids = torch.arange(h.shape[-1], device=h.device)

        def rank(logits):
            score = logits.gather(1, max_id[:, None])
            return ((logits > score) | ((logits == score) & (ids < max_id[:, None]))).sum(-1) + 1

        def values(prob):
            return prob.gather(1, max_id[:, None]).squeeze(-1)

        stats = dict(top20_union_mae=both_sum / (40 - overlap),
                     top20_overlap_fraction=overlap / 20, max_abs_diff=max_error, max_error_id=max_id,
                     hf_rank=rank(h), mini_rank=rank(m),
                     hf_raw_prob=values(raw_h), mini_raw_prob=values(raw_m),
                     hf_sample_prob=values(draw_h), mini_sample_prob=values(draw_m))
        for label, p, q in (("raw", raw_h, raw_m), ("sampling", draw_h, draw_m)):
            stats.update({f"{label}_{k}": v for k, v in divergence(p, q).items()})
        columns = {k: v.tolist() for k, v in stats.items()}
        for i in range(len(h)):
            out.append({k: (None if v[i] == math.inf else v[i]) for k, v in columns.items()})
    return out


def distribution_audit(engine, model, arm, samples):
    prior = audit.read(audit.RUN / f"{arm}.json")
    prompts = [s["ids"] for s in samples]
    traces = audit.trace_minisgl(engine, prompts, [audit.STEPS] * len(prompts))
    results = []
    for sample, old, trace in zip(samples, prior["samples"], traces, strict=True):
        if trace.tokens != [s["minisgl_token"] for s in old["steps"]]:
            raise ValueError(f"MiniSGL replay mismatch for {arm}/{sample['problem_id']}")
        cache, feed, aligned = None, sample["ids"], []
        for token, step in zip(trace.tokens, old["steps"], strict=True):
            logits, cache = audit.hf_step(model, feed, cache)
            if int(logits.argmax()) != step["hf_token"]:
                raise ValueError(f"HF replay mismatch for {arm}/{sample['problem_id']}/{step['step']}")
            aligned.append(logits)
            feed = [token]
        rows = distribution_rows(torch.stack(aligned).cuda(), torch.stack(trace.logits).cuda())
        results.extend(dict(problem=sample["problem_id"], step=step["step"],
                            historical_finish=sample["original_finish"], **row)
                       for step, row in zip(old["steps"], rows, strict=True))
        print(f"{arm}: {sample['problem_id']} distribution over {len(rows)} aligned positions", flush=True)
    return dict(sampling={k: audit.E[k] for k in ("temperature", "top_k", "top_p")}, rows=results)


def main():
    from . import decoder_audit_kv as kv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("distribution", "kv", "tiling"))
    parser.add_argument("arm", choices=audit.ARMS)
    parser.add_argument("--lengths", nargs="+", type=int, choices=kv.LENGTHS, default=kv.LENGTHS)
    args = parser.parse_args()
    if args.action != "distribution" and args.arm == "G0":
        parser.error("The per-round audit uses G3a or G3b")
    from . import serving
    from minisgl.llm import LLM

    arm = args.arm
    frozen = audit.read(audit.RUN / "STOP_AUDIT.json")
    path = audit.checkpoint(arm)
    export = audit.read(path / "EXPORT.json")
    if (export["arm"], export["step"]) != (arm, audit.FINAL):
        raise ValueError("Wrong extension checkpoint")
    upstream = subprocess.check_output(["git", "-C", str(audit.UP), "rev-parse", "HEAD"], text=True).strip()
    if upstream != audit.E["upstream_revision"]:
        raise ValueError("The miniSGL revision differs from the frozen evaluation")
    samples = frozen["samples"]
    pages = 4 * (max(len(s["ids"]) for s in samples) + audit.STEPS)
    if args.action != "distribution":
        max_context = kv.LENGTHS[-1] if args.action == "tiling" else max(args.lengths)
        pages = 2 * max_context + 1024
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with torch.inference_mode():
        engine = LLM(str(path), max_running_req=4, cuda_graph_bs=[1, 2, 4],
                     max_seq_len_override=audit.E["checkpoint_context_limit"], num_page_override=pages)
        try:
            model = audit.load_reference(arm, path)
            if args.action == "distribution":
                result = distribution_audit(engine, model, arm, samples)
            elif args.action == "kv":
                result = kv.run(engine, model, arm, samples, args.lengths)
            else:
                result = kv.prefill_tiling(engine, model, arm, samples)
            result.update(status="COMPLETE", arm=arm, checkpoint=audit.FINAL, checkout=checkout,
                          upstream=upstream, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
            label = args.action.upper()
            if args.action == "kv" and tuple(args.lengths) != kv.LENGTHS:
                label += "_" + "_".join(map(str, args.lengths))
            audit.save(audit.RUN / f"{arm}_{label}.json", result)
        finally:
            engine.shutdown()


if __name__ == "__main__":
    main()
