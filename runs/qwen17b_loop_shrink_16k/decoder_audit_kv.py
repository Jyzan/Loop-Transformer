"""Check per-visit KV storage, decode updates, and request isolation."""

from collections import Counter

import torch

from . import decoder_audit as audit

LENGTHS = (128, 1024, 4096, 16384, 30720)
DECODE = 3


def expected_slots():
    # Readout trajectory, deliberately independent of both models' cache-index code.
    return [(r, layer) for r, left, right in ((0, 0, 6), (1, 7, 20), (2, 10, 20),
                                             (3, 13, 20), (0, 21, 27))
            for layer in range(left, right + 1)]


def check_physical_routes(engine, layout):
    actual = []
    for layer, block in enumerate(engine.engine.model.model.layers.op_list):
        rounds = [r for r, physical in layout if physical == layer]
        if len(block._attn) != len(rounds):
            raise ValueError(f"Unexpected number of attention instances at L{layer}")
        actual.extend((attn.layer_id, r, layer) for attn, r in zip(block._attn, rounds, strict=True))
    expected = [(slot, r, layer) for slot, (r, layer) in enumerate(layout)]
    if sorted(actual) != expected or engine.engine.kv_cache.num_layers != len(layout):
        raise ValueError(f"Unexpected physical-layer/cache-slot routing: {actual}")
    return [dict(slot=s, round=r, layer=layer) for s, r, layer in expected]


def historical_replays(arm, samples, minimum):
    replays = []
    for sample in samples:
        if sample["original_finish"] != "truncated":
            continue
        replies = audit.OUT / "eval" / arm / sample["benchmark"] / "replies.jsonl"
        key = (sample["prompt_hash"], sample["seed"])
        tokens = next(row["tokens"] for row in audit.json_rows(replies) if (row["prompt"], row["seed"]) == key)
        ids = sample["ids"] + tokens
        if len(ids) < minimum + DECODE + 1:
            raise ValueError(f"Historical request does not cover {minimum} tokens: {sample['problem_id']}")
        replays.append((sample, ids))
    if len(replays) != 2:
        raise ValueError("KV audit requires two distinct history sequences")
    return replays


def sample_positions(length, base_length):
    positions = {0, 1, 127, 128, 511, 1023, 1024, 4095, 4096, 8191, 8192, 16383, 16384,
                 base_length // 3, base_length // 2, base_length - 2, *range(base_length - 1, length)}
    return sorted(p for p in positions if p < length)


class PagedProbe:
    def __init__(self, engine, base_length, eager_decode=False):
        self.engine = engine.engine
        self.pool = self.engine.kv_cache
        self.buffer = self.pool._kv_buffer.flatten(2, 3)
        self.base_length = base_length
        self.eager_decode = eager_decode
        self.snapshots = {}
        self.batch_counts = Counter()
        self.route_checks = 0
        self.unchanged_rows = 0

    def traced_eager(self, batch, columns, call):
        pool = self.pool
        store, read_k, read_v = pool.store_kv, pool.k_cache, pool.v_cache
        stores, keys, values, payload, physical_rows = [], [], [], [], []
        selection = torch.tensor(columns, device=self.buffer.device)

        def k_at(slot):
            keys.append(slot)
            return read_k(slot)

        def v_at(slot):
            values.append(slot)
            return read_v(slot)

        def traced_write(k, v, pages, slot):
            # Retain the exact original argument shapes and strides in the real call.
            stores.append(slot)
            payload.append(torch.stack(tuple(x.index_select(0, selection).reshape(
                len(columns), *self.buffer.shape[-2:]) for x in (k, v))))
            physical_rows.append(pages.index_select(0, selection))
            return store(k, v, pages, slot)

        pool.store_kv, pool.k_cache, pool.v_cache = traced_write, k_at, v_at
        try:
            result = call()
        finally:
            pool.store_kv, pool.k_cache, pool.v_cache = store, read_k, read_v
        expected = list(range(self.pool.num_layers))
        if stores != expected or keys != expected or values != expected:
            raise ValueError(f"Wrong runtime KV slot order at {batch.phase}: {(stores, keys, values)}")
        actual = self.buffer.index_select(2, batch.out_loc.index_select(0, selection).long())
        if not torch.equal(actual, torch.stack(payload, dim=1)):
            raise ValueError("Written paged K/V differ from the projected post-RoPE K or V")
        if not torch.equal(torch.stack(physical_rows), batch.out_loc.index_select(0, selection).expand(len(expected), -1)):
            raise ValueError("Inconsistent page indices between attention layers")
        self.route_checks += 1
        return result

    def __call__(self, batch, call):
        from minisgl.scheduler.prefill import ChunkedReq

        engine = self.engine
        batch_rows, columns, seen, offset = [], [], [], 0
        for req in batch.reqs:
            start, stop = req.cached_len, req.device_len
            indices = engine.page_table[req.table_idx, :stop].long()
            if not torch.equal(batch.positions[offset:offset + stop - start],
                               torch.arange(start, stop, dtype=batch.positions.dtype, device=indices.device)):
                raise ValueError(f"Unexpected RoPE positions for request {req.uid}")
            if not torch.equal(batch.out_loc[offset:offset + stop - start].long(), indices[start:]):
                raise ValueError(f"Unexpected physical write rows for request {req.uid}")
            columns.extend((offset, offset + stop - start - 1) if stop - start > 1 else (offset,))
            offset += stop - start
            seen.append(indices)
            if not isinstance(req, ChunkedReq):
                batch_rows.append((req.uid, start, stop, indices))
        combined = torch.cat(seen)
        if int(combined.unique().numel()) != len(combined):
            raise ValueError("A logical token within or across requests aliases the same physical KV row")
        old = torch.cat([p[:start] for _, start, _, p in batch_rows]) if batch.is_decode else None
        before = self.buffer.index_select(2, old) if old is not None else None
        graph = engine.graph_runner
        use_graph = graph.can_use_cuda_graph
        if self.eager_decode:
            graph.can_use_cuda_graph = lambda batch: False
        try:
            uses_graph = graph.can_use_cuda_graph(batch)
            result = call() if uses_graph else self.traced_eager(batch, columns, call)
        finally:
            if self.eager_decode:
                graph.can_use_cuda_graph = use_graph
        self.batch_counts[f"{batch.phase}_{len(batch.reqs)}_{'graph' if uses_graph else 'eager'}"] += 1
        if old is not None:
            if not torch.equal(before, self.buffer.index_select(2, old)):
                raise ValueError("A decode write changed existing K/V in at least one slot")
            self.unchanged_rows += len(old)
        for uid, _, stop, indices in batch_rows:
            if self.base_length <= stop <= self.base_length + DECODE:
                positions = sample_positions(stop, self.base_length)
                selection = indices[positions]
                self.snapshots[uid, stop] = self.buffer.index_select(2, selection)
        return result

    def metadata(self):
        return dict(batch_counts=dict(self.batch_counts), eager_route_checks=self.route_checks,
                    unchanged_decode_token_rows=self.unchanged_rows)


def tensor_metrics(a, b, layout):
    a, b = a.float().flatten(start_dim=2), b.float().flatten(start_dim=2)
    abs_err = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    stats = torch.stack((abs_err.amax(-1), abs_err.mean(-1), cos, a.square().mean(-1).sqrt(),
                         b.square().mean(-1).sqrt())).permute(1, 2, 0).tolist()
    return [dict(slot=s, round=r, layer=l, k=stats[0][s], v=stats[1][s])
            for s, (r, l) in enumerate(layout)]


def hf_snapshot(cache, positions, layout, expected_length):
    if len(cache.layers) != len(layout):
        raise ValueError("Unexpected HF past_key_values slot count")
    slots = [(slot.keys, slot.values) for slot in cache.layers]
    if any(k.shape[-2] != expected_length or v.shape[-2] != expected_length for k, v in slots):
        raise ValueError("Unexpected sequence length in an HF KV slot")
    selection = torch.tensor(positions, device=slots[0][0].device)
    return torch.stack([torch.stack([row[0].index_select(1, selection).transpose(0, 1)
                                    for row in pair]) for pair in slots], dim=1)


def wrong_round_cosines(mini, hf, layout):
    checks = []
    for s, (r, layer) in enumerate(layout):
        if r == 0 or layer < 10:
            continue
        other = [i for i, (rr, ll) in enumerate(layout) if ll == layer and rr != r]
        if not other:
            continue
        # Match the newest token's post-RoPE K and V to its same-slot and other-round references.
        a = mini[:, s, -1].float().flatten(1)
        b = hf[:, [s, *other], -1].float().flatten(2)
        k, v = torch.nn.functional.cosine_similarity(a.unsqueeze(1), b, dim=-1).tolist()
        checks.append(dict(slot=s, alternatives=other, k=k, v=v))
    return checks


def trace(engine, histories, length, *, extra=0, eager=False, standalone=False):
    full_length = length + extra
    probe = PagedProbe(engine, length, eager)
    cap = 1 if standalone else DECODE + 2
    prompts = [ids[:full_length] for ids in histories]
    forced = [[ids[full_length]] if standalone else ids[length:length + DECODE + 1] for ids in histories]
    output = audit.trace_minisgl(engine, prompts, [cap] * len(prompts), forced=forced, observe=probe,
                                 capture_forced_logits=True)
    return output, probe


def run(engine, model, arm, samples, lengths):
    layout = expected_slots()
    mapping = check_physical_routes(engine, layout)
    replays = historical_replays(arm, samples, max(lengths))
    histories = [ids for _, ids in replays]
    eos = set(engine.stop_ids)
    results = []
    for length in lengths:
        if any(eos.intersection(ids[length:length + DECODE + 1]) for ids in histories):
            raise ValueError(f"An EOS occurs inside the forced continuation at context {length}")
        concurrent, together = trace(engine, histories, length)
        if together.batch_counts["decode_2_graph"] < DECODE:
            raise ValueError(f"Both requests did not share graph decode for {length} context")
        isolated = [trace(engine, [ids], length) for ids in histories]
        eager_meta = None
        if length in (128, 30720):
            _, eager = trace(engine, histories, length, eager=True)
            if eager.batch_counts["decode_2_eager"] < DECODE:
                raise ValueError(f"Both requests did not share eager decode for context {length}")
            eager_meta = eager.metadata()
        levels = []
        for i, ((sample, ids), (alone, single)) in enumerate(zip(replays, isolated, strict=True)):
            hf_cache = None
            request = []
            for step in range(DECODE + 1):
                n = length + step
                positions = sample_positions(n, length)
                hf_logits, hf_cache = audit.hf_step(model, ids[:n] if step == 0 else [ids[n-1]], hf_cache)
                hfc = hf_snapshot(hf_cache, positions, layout, n)
                m = together.snapshots[i, n]
                mc = single.snapshots[0, n]
                comparisons = dict(hf_vs_mini=tensor_metrics(hfc, m, layout),
                                   mini_shared_vs_solo=tensor_metrics(m, mc, layout))
                rh, mr = hf_logits, concurrent[i].logits[step]
                logits = dict(hf_vs_mini=audit.logit_error(rh, mr),
                              mini_shared_vs_solo=audit.logit_error(mr, alone[0].logits[step]))
                if step == DECODE:
                    hf_full_logits, hf_full_cache = audit.hf_step(model, ids[:n])
                    hf_full = hf_snapshot(hf_full_cache, positions, layout, n)
                    del hf_full_cache
                    fresh, ref = trace(engine, [ids], length, extra=step, standalone=True)
                    mf = ref.snapshots[0, n]
                    comparisons["mini_cached_vs_full"] = tensor_metrics(mc, mf, layout)
                    comparisons["hf_cached_vs_full"] = tensor_metrics(hfc, hf_full, layout)
                    logits["mini_cached_vs_full"] = audit.logit_error(alone[0].logits[step], fresh[0].logits[0])
                    logits["hf_cached_vs_full"] = audit.logit_error(rh, hf_full_logits)
                    if eager_meta:
                        comparisons["mini_graph_vs_eager"] = tensor_metrics(m, eager.snapshots[i, n], layout)
                request.append(dict(step=step, positions=positions, tensor_metrics=comparisons,
                                    logits=logits, hf_mini_same_top1=int(rh.argmax()) == int(mr.argmax()),
                                    alternate_rounds=wrong_round_cosines(m, hfc, layout)))
            levels.append(dict(problem=sample["problem_id"], prompt_hash=sample["prompt_hash"],
                               seed=sample["seed"], checks=request))
        results.append(dict(context=length, concurrent=together.metadata(),
                            isolated=[p.metadata() for _, p in isolated], eager_concurrent=eager_meta,
                            requests=levels))
        print(f"{arm}: context {length}, two requests, {DECODE} decode steps, "
              f"{len(layout)} K/V slots per request checked", flush=True)
    return dict(slot_map=mapping, columns=["max_abs", "mae", "cosine", "left_rms", "right_rms"],
                decode_steps=DECODE, contexts=results)


def prefill_tiling(engine, model, arm, samples):
    length = LENGTHS[-1]
    layout = expected_slots()
    histories = historical_replays(arm, samples, length)
    reports = []
    old_budget = engine.prefill_budget
    for sample, ids in histories:
        chunked, chunked_probe = trace(engine, [ids], length)
        engine.prefill_budget = length + DECODE
        try:
            single, single_probe = trace(engine, [ids], length)
        finally:
            engine.prefill_budget = old_budget
        cache = None
        steps = []
        for step in range(DECODE + 1):
            n = length + step
            positions = sample_positions(n, length)
            hf_logits, cache = audit.hf_step(model, ids[:n] if step == 0 else [ids[n-1]], cache)
            hf = hf_snapshot(cache, positions, layout, n)
            c, s = chunked_probe.snapshots[0, n], single_probe.snapshots[0, n]
            c_logits, s_logits = chunked[0].logits[step], single[0].logits[step]
            steps.append(dict(step=step, positions=positions,
                chunked_vs_unchunked=tensor_metrics(c, s, layout),
                hf_vs_chunked=tensor_metrics(hf, c, layout),
                hf_vs_unchunked=tensor_metrics(hf, s, layout),
                logits=dict(chunked_vs_unchunked=audit.logit_error(c_logits, s_logits),
                            hf_vs_chunked=audit.logit_error(hf_logits, c_logits),
                            hf_vs_unchunked=audit.logit_error(hf_logits, s_logits)),
                top1=[int(x.argmax()) for x in (hf_logits, c_logits, s_logits)]))
        reports.append(dict(problem=sample["problem_id"], chunked=chunked_probe.metadata(),
                            unchunked=single_probe.metadata(), steps=steps))
        print(f"{arm}: 30K chunked/unchunked replays completed for {sample['problem_id']}", flush=True)
    return dict(context=length, original_prefill_budget=old_budget, control_prefill_budget=length + DECODE,
                requests=reports)
