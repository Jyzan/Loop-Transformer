"""Staircase K3, official TFLT (block_anchored), and longest-first slot-refill continuous batching."""

from functools import lru_cache
import hashlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import random
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from runs.qwen06b_loopbehind import evaluate
from runs.qwen06b_loopbehind.engine import Session, Slot, damped
from runs.qwen17b_kv1_transfer_thinking.generation import (
    compact,
    final_answer,
    repeated_period,
    sample,
)
from runs.qwen17b_kv1_transfer_thinking.scoring import answer_score
from runs.warmup_key_replay.model import attention_frame
from scripts.common import ROOT, read


VENDOR = ROOT / 'third_party/Training-Free-Looped-Transformer'


@lru_cache(maxsize=1)
def vendor_code():
    """Load the unmodified official TFLT implementation with manifest SHA256 check."""
    path = VENDOR / 'loop_qwen3.py'
    manifest = read(VENDOR / 'VENDOR_MANIFEST.json')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = manifest['files'][path.name]['sha256']
    if actual != expected:
        raise RuntimeError(f'TFLT vendor checksum mismatch: {actual} != {expected}')
    spec = spec_from_file_location('tflt_vendor_loop_qwen3', path)
    module = module_from_spec(spec)
    if find_spec('transformers.masking_utils') is None:
        def _unused(**kwargs):
            raise RuntimeError('Explicit causal mask must be supplied to vendored TFLT forward')

        masking = ModuleType('transformers.masking_utils')
        masking.create_causal_mask = _unused
        masking.create_sliding_window_causal_mask = _unused
        with patch.dict(sys.modules, {'transformers.masking_utils': masking}):
            spec.loader.exec_module(module)
    else:
        spec.loader.exec_module(module)
    return module


class StaircaseSession(Session):
    """Progressive staircase looping with first-visit Loop-1 anchors and persistent KV1."""

    def __init__(self, model, layout, batch, capacity, route, steps):
        super().__init__(model, 'k2_kv1', layout, steps[-1], batch, capacity, second_start=route[1])
        self.route = tuple(route)
        self.steps = tuple(steps)

    def decode(self, token, valid):
        start = self.length
        if start >= self.capacity:
            raise ValueError('Decode would exceed the reserved context')
        self.valid[:, start] = valid
        hidden = self.block(self.core.embed_tokens(token[:, None]), 'prelude', start)
        lo, hi = self.layout['block']
        anchors = {}
        for entry in self.route[1:]:
            hidden = self.block(hidden, 'block', start, layers=(lo, entry))
            anchors[entry] = hidden
            lo = entry
        last = self.block(hidden, 'block', start, layers=(lo, hi))
        mixed = last
        for entry, step in zip(self.route[1:], self.steps[:-1], strict=True):
            mixed = damped(anchors[entry], last, step)
            last = self.block(mixed, 'block', start, layers=(entry, hi), restore_current=True)
        coda = self.block(damped(mixed, last, self.steps[-1]), 'coda', start)
        self.length += 1
        return self.model.lm_head(self.core.norm(coda[:, -1])).float()


class Cursor:
    """Tracks one physical layer's logical KV length inside the vendored TFLT forward."""

    def __init__(self, length: int):
        self.length = length

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, length: int):
        assert 0 <= length <= self.length
        self.length = length


class TFLTLayerAdapter:
    """Bridges Qwen3/Llama decoder layers to the unmodified vendored TFLT forward."""

    attention_type = 'full_attention'

    def __init__(self, run, index: int):
        self.run = run
        self.index = index

    def __call__(self, hidden, *, past_key_values, use_cache, **kwargs):
        slot = None
        if use_cache:
            cursor = past_key_values.layers[self.index]
            assert cursor.length == self.run.length
            slot = Slot(self.run, ('shared', self.index), cursor.length)
            cursor.length += hidden.size(1)
        out = self.run.core.layers[self.index](hidden, **kwargs, **{self.run.cache_arg: slot})
        return out[0] if isinstance(out, tuple) else out


class TFLTSession(Session):
    """Official author TFLT (block_anchored, first-visit KV, full decode) on shared Session KV storage."""

    def __init__(self, model, num_loops: int, window: tuple[int, ...], beta: float, layout, batch: int, capacity: int):
        super().__init__(model, 'k1', layout, 1.0 / num_loops, batch, capacity)
        self.window = tuple(window)
        self.num_loops = int(num_loops)
        self.beta = float(beta)
        self.vendor = SimpleNamespace(
            config=self.core.config,
            embed_tokens=self.core.embed_tokens,
            rotary_emb=self.core.rotary_emb,
            norm=self.core.norm,
            layers=[TFLTLayerAdapter(self, i) for i in range(len(self.core.layers))],
        )
        vendor_code().patch_qwen3_with_loop(
            self.vendor,
            loop_indices=list(self.window),
            K=self.num_loops,
            strategy='block_anchored',
            loop_mode='block',
            anchor_beta=self.beta,
            cache_strategy='first',
            decode_mode='full',
        )

    def _forward(self, ids, valid):
        start = self.length
        end = start + ids.size(1)
        assert end <= self.capacity
        self.valid[:, start:end] = valid
        history = self.valid[:, :end]
        hidden = self.core.embed_tokens(ids)
        frame = attention_frame(self.core, hidden, history, start)
        positions = (history.long().cumsum(-1) - 1).clamp_min(0)[:, start:]
        cache = SimpleNamespace(layers=[Cursor(start) for _ in self.vendor.layers])
        out = self.vendor.forward(
            inputs_embeds=hidden,
            attention_mask={'full_attention': frame.mask},
            position_ids=positions,
            cache_position=torch.arange(start, end, device=ids.device),
            past_key_values=cache,
            use_cache=True,
        )
        assert all(layer.length == end for layer in cache.layers)
        self.length = end
        return out.last_hidden_state

    def prefill(self, ids, valid):
        assert not self.length and ids.size(1) >= 2 and valid[:, -1].all()
        self._forward(ids[:, :-1], valid[:, :-1])

    def decode(self, token, valid):
        hidden = self._forward(token[:, None], valid[:, None])
        return self.model.lm_head(hidden[:, -1]).float()


def make_session(model, cfg: dict, arm: str, batch: int, capacity: int):
    layout = cfg['layers']
    if arm in ('tflt2', 'tflt3'):
        k = 2 if arm == 'tflt2' else 3
        return TFLTSession(model, k, tuple(cfg['tflt_window']), float(cfg.get('tflt_beta', 0.5)),
                           layout, batch, capacity)
    if arm == 'staircase3':
        route = tuple(cfg['staircase3_route'])
        steps = tuple(cfg.get('staircase3_steps', (1.0 / 3.0,) * 3))
        return StaircaseSession(model, layout, batch, capacity, route, steps)
    second_start = cfg.get('second_starts', {}).get(arm)
    mode = 'k2_kv1' if second_start is not None else arm
    return Session(model, mode, layout, float(cfg.get('step_size', 0.5)), batch, capacity,
                   second_start=second_start)


def resolve_stops(model, tok, cfg: dict) -> list[int]:
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else list(stops or [tok.eos_token_id])
    for extra in (cfg.get('eos_token_ids') or ()):
        if int(extra) not in stops:
            stops.append(int(extra))
    return stops


def _finalize_record(row: dict, raw_tokens: list[int], limit: int, repeat, stops: list[int],
                     tok, opening, closing, scorer):
    tokens = raw_tokens[:repeat[0] if repeat else limit]
    eos = next((i for i, t in enumerate(tokens) if t in stops), None)
    body = tokens if eos is None else tokens[:eos]
    answer, reasoning, closed, unfinished = final_answer(body, tok, opening, closing)
    metrics = scorer(answer, row)
    if repeat:
        metrics['em'] = False
        if metrics.get('f1') is not None:
            metrics['f1'] = 0.0
    return dict(
        id=row['id'], output=answer, reasoning_tokens=reasoning,
        thinking_closed=closed, thinking_unfinished=unfinished,
        truncated=(eos is None and repeat is None),
        repetition_stop=(repeat is not None),
        repetition_period=repeat[1] if repeat else None,
        repetition_preview=repeat[2] if repeat else None,
        generated_tokens=len(tokens) if eos is None else eos + 1,
        **metrics,
    )


@torch.inference_mode()
def generate_continuous(
    model,
    tok,
    items: list[dict],
    cfg: dict,
    arm: str,
    max_slots: int,
    *,
    scorer=None,
    smoke_cap: int | None = None,
    max_refill_pos: int | None = None,
    trace_logits: dict | None = None,
    greedy_override: bool = False,
) -> list[dict]:
    """Longest-first slot-refill continuous batching preserving per-item RNG streams and logical positions."""
    if not items:
        return []
    dec = cfg['decoding']
    rule = dec.get('repetition_guard')
    score_fn = scorer or answer_score
    stops = resolve_stops(model, tok, dec)
    stop_set = set(stops)
    opening = tok.convert_tokens_to_ids('<think>')
    closing = tok.convert_tokens_to_ids('</think>')
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = model.device

    # Sort longest-prompt-first so every waiting item is guaranteed to fit inside [run.length - p_len : run.length].
    order = sorted(range(len(items)), key=lambda idx: len(items[idx]['prompt_ids']), reverse=True)
    results = [None] * len(items)
    q_ptr = 0

    def item_limit(row: dict) -> int:
        lim = int(dec['context_limit']) - len(row['prompt_ids'])
        if dec.get('max_new_tokens') is not None:
            lim = min(lim, int(dec['max_new_tokens']))
        if smoke_cap is not None:
            lim = min(lim, int(smoke_cap))
        if lim <= 0:
            raise ValueError(f"Prompt leaves no generation budget: {row['id']}")
        return lim

    if max_refill_pos is None:
        max_refill_pos = 1024 if dec.get('max_new_tokens') is not None else 12288

    while q_ptr < len(order):
        init_orig = order[q_ptr:q_ptr + max_slots]
        q_ptr += len(init_orig)
        init_rows = [items[i] for i in init_orig]
        ids, valid = evaluate.padded(init_rows, tok, device)
        prompt_w = ids.size(1)
        init_reserve = min(512, max(item_limit(r) for r in init_rows)) + 16
        run = make_session(model, cfg, arm, len(init_rows), prompt_w + init_reserve)
        run.prefill(ids, valid)

        # Per-slot state
        slot_orig = list(init_orig)
        slot_limits = [item_limit(r) for r in init_rows]
        slot_rngs = [random.Random(f"{dec['seed']}:{r['id']}") for r in init_rows]
        slot_tokens = [[] for _ in init_rows]
        slot_active = [True] * len(init_rows)
        slot_repeat = [None] * len(init_rows)

        next_tok = ids[:, -1].clone()
        active_t = valid[:, -1].clone()
        logits = run.decode(next_tok, active_t)

        while True:
            b = len(slot_orig)
            if trace_logits is not None:
                for si in range(b):
                    if slot_active[si]:
                        trace_logits.setdefault(items[slot_orig[si]]['id'], []).append(logits[si].detach().clone())

            if greedy_override:
                chosen = logits.argmax(dim=-1)
            else:
                u_vals = [slot_rngs[si].random() if slot_active[si] else 0.0 for si in range(b)]
                chosen = sample(logits, torch.tensor(u_vals, device=device, dtype=torch.float32), dec)

            chosen_list = chosen.tolist()
            finished_slots = []
            for si in range(b):
                if not slot_active[si]:
                    continue
                tid = chosen_list[si]
                slot_tokens[si].append(tid)
                cur_len = len(slot_tokens[si])
                done = (tid in stop_set) or (cur_len >= slot_limits[si])
                if (not done and rule and cur_len % rule['check_every'] == 0
                        and cur_len >= rule['min_repeated_tokens']):
                    w_len = max(rule['max_period'] * rule['min_cycles'],
                                rule['min_repeated_tokens'] + rule['max_period'])
                    tail = slot_tokens[si][max(0, cur_len - w_len):cur_len]
                    period = repeated_period(tail, rule)
                    if period is not None:
                        slot_repeat[si] = (cur_len, period, tok.decode(tail[-period:], skip_special_tokens=False)[:400])
                        done = True
                if done:
                    slot_active[si] = False
                    finished_slots.append(si)
                    orig_i = slot_orig[si]
                    results[orig_i] = _finalize_record(
                        items[orig_i], slot_tokens[si], slot_limits[si], slot_repeat[si],
                        stops, tok, opening, closing, score_fn,
                    )

            next_tok = torch.where(torch.tensor(slot_active, dtype=torch.bool, device=device), chosen, pad)

            # Refill finished slots from waiting queue whenever sequence length is within safe refill budget.
            if finished_slots and q_ptr < len(order) and run.length <= max_refill_pos:
                can_refill = []
                while finished_slots and q_ptr < len(order):
                    nxt_orig = order[q_ptr]
                    if len(items[nxt_orig]['prompt_ids']) - 1 <= run.length:
                        can_refill.append((finished_slots.pop(0), nxt_orig))
                        q_ptr += 1
                    else:
                        break
                if can_refill:
                    ref_slots = [x[0] for x in can_refill]
                    ref_origs = [x[1] for x in can_refill]
                    ref_rows = [items[i] for i in ref_origs]
                    r_ids, r_valid = evaluate.padded(ref_rows, tok, device)
                    l_new = r_ids.size(1) - 1
                    mini = make_session(model, cfg, arm, len(ref_rows), r_ids.size(1) + 2)
                    mini.prefill(r_ids, r_valid)
                    cur_l = run.length
                    for pos_i, si in enumerate(ref_slots):
                        run.valid[si, :cur_l] = False
                        run.valid[si, cur_l - l_new:cur_l] = mini.valid[pos_i, :l_new]
                    for key, (mk, mv) in mini.tensors.items():
                        rk, rv = run.tensors[key]
                        for pos_i, si in enumerate(ref_slots):
                            rk[si, :, cur_l - l_new:cur_l, :].copy_(mk[pos_i, :, :l_new, :])
                            rv[si, :, cur_l - l_new:cur_l, :].copy_(mv[pos_i, :, :l_new, :])
                    del mini
                    for pos_i, (si, orig_i) in enumerate(can_refill):
                        row = items[orig_i]
                        slot_orig[si] = orig_i
                        slot_limits[si] = item_limit(row)
                        slot_rngs[si] = random.Random(f"{dec['seed']}:{row['id']}")
                        slot_tokens[si] = []
                        slot_active[si] = True
                        slot_repeat[si] = None
                        next_tok[si] = r_ids[pos_i, -1]

            active_count = sum(slot_active)
            if active_count == 0:
                break

            # Compact inactive slots when queue can no longer refill or occupancy drops below half.
            if active_count * 2 <= len(slot_orig) or (run.length >= run.capacity and active_count < len(slot_orig)):
                keep_list = [si for si, act in enumerate(slot_active) if act]
                keep_t = torch.tensor(keep_list, dtype=torch.long, device=device)
                compact(run, keep_t)
                slot_orig = [slot_orig[si] for si in keep_list]
                slot_limits = [slot_limits[si] for si in keep_list]
                slot_rngs = [slot_rngs[si] for si in keep_list]
                slot_tokens = [slot_tokens[si] for si in keep_list]
                slot_active = [slot_active[si] for si in keep_list]
                slot_repeat = [slot_repeat[si] for si in keep_list]
                next_tok = next_tok[keep_t]

            if run.length >= run.capacity:
                rem_max = max(slot_limits[si] - len(slot_tokens[si]) for si in range(len(slot_orig)) if slot_active[si])
                grow = min(run.length + rem_max + 2, run.capacity + max(512, (run.capacity - prompt_w) // 2))
                run.reserve(max(run.length + 2, grow))

            active_t = torch.tensor(slot_active, dtype=torch.bool, device=device)
            logits = run.decode(next_tok, active_t)

        del run
        torch.cuda.empty_cache()

    assert all(r is not None for r in results), 'Missing result in generate_continuous'
    return results


def generate_continuous_with_fallback(model, tok, items: list[dict], cfg: dict, arm: str,
                                      max_slots: int, *, scorer=None, smoke_cap: int | None = None) -> list[dict]:
    cur_slots = max(1, int(max_slots))
    while True:
        try:
            return generate_continuous(model, tok, items, cfg, arm, cur_slots,
                                       scorer=scorer, smoke_cap=smoke_cap)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_slots <= 1:
                raise
            cur_slots = max(1, cur_slots // 2)
            print(f'[{arm}] OOM in continuous batching, retrying with max_slots={cur_slots}', flush=True)


@torch.inference_mode()
def verify_model_smoke(model, tok, packed_items: list[dict], cfg: dict, arms: tuple[str, ...]) -> dict:
    """Verify Staircase K3, author TFLT K2/K3, KV1 preservation, and slot-refill continuous parity."""
    ordered = sorted(packed_items, key=lambda r: len(r['prompt_ids']), reverse=True)
    probe = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    dec = cfg['decoding']
    lo, hi = cfg['layers']['block']
    n_layers = len(model.model.layers)
    checks = {}

    # 1. Verify each arm's layer visits, KV1 preservation, and batch-vs-single parity
    ids, valid = evaluate.padded(probe[:2], tok, model.device)
    ctrl = make_session(model, cfg, 'k1', len(probe[:2]), ids.size(1) + 8)
    ctrl.prefill(ids, valid)
    ctrl.decode(ids[:, -1], valid[:, -1])

    for arm in arms:
        run = make_session(model, cfg, arm, len(probe[:2]), ids.size(1) + 8)
        run.prefill(ids, valid)
        visits = []
        hooks = [model.model.layers[li].register_forward_pre_hook(
            lambda _m, _a, li=li: visits.append(li)) for li in range(n_layers)]
        try:
            logits = run.decode(ids[:, -1], valid[:, -1])
        finally:
            for h in hooks:
                h.remove()
        assert torch.isfinite(logits).all(), f'{arm} produced non-finite logits'

        if arm == 'staircase3':
            route = tuple(cfg['staircase3_route'])
            expected_visits = [*range(lo), *[li for st in route for li in range(st, hi)], *range(hi, n_layers)]
            assert visits == expected_visits, f'staircase3 visits mismatch: {visits[:20]} vs {expected_visits[:20]}'
            kv_ok = all(
                torch.allclose(a[..., :ctrl.length, :].float(), b[..., :run.length, :].float(), atol=2e-2, rtol=2e-2)
                for layer in range(lo, hi)
                for a, b in zip(ctrl.tensors['shared', layer], run.tensors['shared', layer])
            )
            max_diff = max(
                float((a[..., :ctrl.length, :].float() - b[..., :run.length, :].float()).abs().max())
                for layer in range(lo, hi)
                for a, b in zip(ctrl.tensors['shared', layer], run.tensors['shared', layer])
            )
            assert kv_ok, f'staircase3 KV1 drift exceeded rtol/atol=2e-2 (max_abs={max_diff})'
            checks[arm] = dict(layer_calls=len(visits), kv1_max_diff=max_diff, route=list(route))
        elif arm in ('tflt2', 'tflt3'):
            win = tuple(cfg['tflt_window'])
            k = 2 if arm == 'tflt2' else 3
            expected_visits = [*range(win[0]), *win * (k + 1), *range(win[-1] + 1, n_layers)]
            assert visits == expected_visits, f'{arm} visits mismatch: {len(visits)} vs {len(expected_visits)}'
            checks[arm] = dict(layer_calls=len(visits), window=list(win), k=k)
        else:
            checks[arm] = dict(layer_calls=len(visits))
        del run

    del ctrl
    torch.cuda.empty_cache()

    # 2. Verify continuous slot-refill (3 items with max_slots=2 forcing mid-decode refill!) vs B=1 single!
    ref_cfg = dict(cfg, decoding=dict(dec, max_new_tokens=4))
    refill_arms = [a for a in ('staircase3', 'tflt3') if a in arms] or [arms[0]]
    refill_checks = {}
    for test_arm in refill_arms:
        ref_traces = {}
        for row in probe:
            generate_continuous(model, tok, [row], ref_cfg, test_arm, max_slots=1,
                                smoke_cap=4, trace_logits=ref_traces, greedy_override=True)
        cb_traces = {}
        generate_continuous(model, tok, probe, ref_cfg, test_arm, max_slots=2,
                            smoke_cap=4, max_refill_pos=100000, trace_logits=cb_traces, greedy_override=True)
        max_tv = 0.0
        for row in probe:
            rid = row['id']
            assert 1 <= len(cb_traces[rid]) == len(ref_traces[rid]) <= 4, (
                f'Trace len mismatch for {rid}: cb={len(cb_traces[rid])} ref={len(ref_traces[rid])}'
            )
            for la, lb in zip(cb_traces[rid], ref_traces[rid]):
                tv = float((la.softmax(-1) - lb.softmax(-1)).abs().sum(-1) / 2)
                max_tv = max(max_tv, tv)
        assert max_tv < 0.04, f'Continuous slot-refill parity mismatch on {test_arm}: max_tv={max_tv:.4f}'
        refill_checks[test_arm] = dict(max_slots=2, items=3, steps=4, max_tv=max_tv)
    checks['continuous_refill_parity'] = refill_checks
    return checks
