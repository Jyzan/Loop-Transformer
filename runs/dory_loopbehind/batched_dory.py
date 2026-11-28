"""Batched Dory decoding with causal recurrent and output-block refresh."""

import time

import numpy as np
import torch

from .dory_engine import DoryAttentionLayer, DoryEngine, justnorm


POLICIES = ('native_per', 'native_last', 'lb_o1', 'lb_o4', 'lb_progress')


class DoryBatch:
    def __init__(self, engine: DoryEngine, prompts: list[list[int]], capacity: int, prefill_chunk: int = 128):
        self.engine = engine
        device = engine.device
        self.columns = torch.arange(capacity, device=device)
        self.prompt_width = max(map(len, prompts))
        self.pads = torch.tensor([self.prompt_width - len(p) for p in prompts], device=device)
        self.prompt = torch.tensor([[11] * (self.prompt_width - len(p)) + p for p in prompts], device=device)
        self.batch_size = len(prompts)
        self.capacity = capacity
        self.prefill_chunk = prefill_chunk
        self.window = engine.cfg.sliding_window
        self.ring_size = self.window + prefill_chunk
        self.kv = {}

    def geometry(self, first, stop, cols):
        rope_length = self.engine.rope['full_attention'][0].size(0)
        cell_positions = (cols[None, :] - self.pads[:, None]).clamp(0, rope_length - 1)
        geometry = {}
        for layer_type in ('sliding_attention', 'full_attention'):
            sliding = layer_type == 'sliding_attention'
            start = max(0, first - self.window + 1) if sliding else 0
            keys = self.columns[start:stop]
            causal = keys[None, :] <= cols[:, None]
            if sliding:
                causal &= keys[None, :] > cols[:, None] - self.window
            valid = keys[None, None, :] >= self.pads[:, None, None]
            mask = (causal[None, :, :] & valid) | (keys[None, :] == cols[:, None])
            bank_size = self.ring_size if sliding else self.capacity
            write_cols = cols.remainder(bank_size) if sliding else cols
            first_bank_col = start % bank_size
            count = stop - start
            geometry[layer_type] = (
                self.engine._get_rope(layer_type, cell_positions), mask[:, None],
                bank_size, write_cols, first_bank_col, count,
            )
        return geometry

    def block(self, h, first_layer, stop_layer, slot, geometry):
        for index in range(first_layer, stop_layer):
            layer = self.engine.layers[index]
            if not isinstance(layer, DoryAttentionLayer):
                h = layer(h)
                continue
            rope, mask, size, cols, start, count = geometry[layer.layer_type]
            q, k, v, gate = layer.project_qkvg(h, *rope)
            key = index, slot
            if key not in self.kv:
                shape = (self.batch_size, k.shape[1], size, k.shape[-1])
                self.kv[key] = k.new_empty(shape), v.new_empty(shape)
            kb, vb = self.kv[key]
            kb.index_copy_(2, cols, k)
            vb.index_copy_(2, cols, v)
            tail = start + count - size
            if tail <= 0:
                keys, values = kb[:, :, start:start + count], vb[:, :, start:start + count]
            else:
                keys = torch.cat((kb[:, :, start:], kb[:, :, :tail]), dim=2)
                values = torch.cat((vb[:, :, start:], vb[:, :, :tail]), dim=2)
            h = layer.finish(h, layer.attend(q, keys, values, mask), gate)
        return h

    def prefill(self, policy):
        engine = self.engine
        rec_start, out_start = engine.n_in, engine.n_in + engine.n_rec
        chunks = []
        for first in range(0, self.prompt_width, self.prefill_chunk):
            stop = min(first + self.prefill_chunk, self.prompt_width)
            chunks.append((first, stop))

        def apply_block(h, lo, hi, slot):
            pieces = []
            for first, stop in chunks:
                geo = self.geometry(first, stop, self.columns[first:stop])
                pieces.append(self.block(h[:, first:stop], lo, hi, slot, geo))
            return torch.cat(pieces, dim=1)

        prompt_h = apply_block(engine.embeddings(self.prompt), 0, rec_start, 0)
        state = prompt_h
        for loop in range(4):
            slot = loop if policy == 'native_per' else 0
            state = justnorm(apply_block(justnorm(state + prompt_h), rec_start, out_start, slot))
        state = apply_block(state, out_start, len(engine.layers), 0)
        return engine.compute_logits(state[:, -1])

    def step(self, ids, col, policy, pending):
        engine = self.engine
        rec_start, out_start = engine.n_in, engine.n_in + engine.n_rec
        point = self.geometry(col, col + 1, self.columns[col:col + 1])
        current = self.block(engine.embeddings(ids[:, None]), 0, rec_start, 0, point)
        if policy in ('native_per', 'native_last'):
            state = current
            for loop in range(4):
                slot = loop if policy == 'native_per' else 0
                state = justnorm(self.block(justnorm(state + current), rec_start, out_start, slot, point))
            out = self.block(state, out_start, len(engine.layers), 0, point)
        else:
            oldest = col - len(pending)
            recurrence = self.geometry(oldest, col + 1, self.columns[oldest:col + 1])
            input_h = torch.cat([x for x, _ in pending] + [current], dim=1)
            state = torch.cat([h for _, h in pending] + [current], dim=1)
            state = justnorm(self.block(justnorm(state + input_h), rec_start, out_start, 0, recurrence))
            if policy == 'lb_progress':
                out = self.block(state, out_start, len(engine.layers), 0, recurrence)
            elif policy == 'lb_o4' and len(pending) == 3:
                pair_positions = self.columns[oldest:col + 1:3]
                pair = self.geometry(oldest, col + 1, pair_positions)
                out = self.block(state[:, ::3], out_start, len(engine.layers), 0, pair)
            else:
                out = self.block(state[:, -1:], out_start, len(engine.layers), 0, point)
            pending[:] = list(zip(input_h[:, -3:].split(1, dim=1), state[:, -3:].split(1, dim=1)))
        return engine.compute_logits(out[:, -1])


@torch.inference_mode()
def generate_batch(
    engine, prompts, policy, *, max_context, max_new_tokens, reasoning_cap=None,
    reason_end=None, seeds=None, fixed_tokens=None, trace=None, prefill_chunk=128,
):
    if policy not in POLICIES:
        raise ValueError(f'Unrecognized Dory decode policy {policy}')
    device = engine.device
    width = max(map(len, prompts))
    budgets = [min(max_new_tokens, max_context - len(prompt)) for prompt in prompts]
    if min(budgets) <= 0:
        raise ValueError('Prompt fills the context')
    steps = max(budgets)
    if reasoning_cap is not None and reason_end is None:
        raise ValueError('A single-token reasoning delimiter is required')
    batch_size = len(prompts)
    replay = fixed_tokens is not None
    if replay and fixed_tokens.shape != (batch_size, steps):
        raise ValueError('Fixed continuation length must match the decode length')
    rng = None if seeds is None else torch.from_numpy(np.stack([
        np.random.default_rng(seed).random(steps, dtype=np.float32) for seed in seeds
    ])).to(device)
    batch = DoryBatch(engine, prompts, width + steps, prefill_chunk=prefill_chunk)
    end_tokens = (2, 11)
    pending = []
    raw = torch.empty((batch_size, steps), device=device, dtype=torch.long)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    thinking = torch.ones_like(finished)
    lengths = torch.tensor(budgets, device=device)
    forced = torch.zeros_like(finished)
    eos = torch.zeros_like(finished)
    prefill_start = time.perf_counter()
    logits = batch.prefill(policy)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    prefill_seconds = time.perf_counter() - prefill_start
    decode_start = time.perf_counter()

    for step in range(steps):
        if step == 1:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            decode_start = time.perf_counter()
        if step:
            logits = batch.step(ids, width + step - 1, policy, pending)
        if trace is not None:
            trace.append(logits)
        if rng is None:
            ids = logits.argmax(-1)
        else:
            sorted_logits, indices = logits.sort(descending=True)
            probs = sorted_logits.softmax(-1)
            cdf = probs.cumsum(-1)
            nucleus_end = torch.searchsorted(cdf.contiguous(), torch.full_like(rng[:, step:step + 1], 0.95))
            nucleus_mass = cdf.gather(1, nucleus_end.clamp_max(cdf.size(1) - 1))
            samples = torch.searchsorted(cdf.contiguous(), rng[:, step:step + 1] * nucleus_mass)
            ids = indices.gather(1, samples.clamp_max(cdf.size(1) - 1)).squeeze(1)
        if replay:
            ids = fixed_tokens[:, step]
            continue
        if reasoning_cap is not None:
            if step == reasoning_cap:
                forced = thinking & ~finished
                ids = torch.where(forced, reason_end, ids)
            thinking &= ids != reason_end
        raw[:, step] = ids
        stop = (ids == end_tokens[0]) | (ids == end_tokens[1])
        eos |= stop & ~finished
        ended = ~finished & (stop | (step + 1 >= lengths))
        lengths = torch.where(ended, step + 1, lengths)
        finished |= ended
        if step % 8 == 7 and finished.all():
            break

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    decode_seconds = time.perf_counter() - decode_start
    timing = dict(steps=step, prefill_seconds=prefill_seconds, decode_seconds=decode_seconds,
                  tpot_ms=1000 * decode_seconds / max(1, step))
    if device.type == 'cuda':
        timing['peak_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
    if replay:
        return [], timing
    generations = [
        dict(ids=row[:n], eos=ended, forced_thinking_stop=close)
        for row, n, ended, close in zip(raw[:, :step + 1].tolist(), lengths.tolist(), eos.tolist(), forced.tolist())
    ]
    return generations, timing
