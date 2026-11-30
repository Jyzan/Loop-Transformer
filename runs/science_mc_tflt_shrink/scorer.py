"""Cached (K1 / Shrink K2 / Staircase K3) and full-forward (native_full / official TFLT K2/K3) MC log-likelihood scoring."""

from collections import defaultdict
from types import SimpleNamespace

import torch
from torch.nn.functional import log_softmax

from runs.math_tflt_shrink.engine import make_session, vendor_code
from runs.qwen17b_kv1_transfer_thinking.generation import compact
from runs.warmup_key_replay.model import attention_frame


def encode_pair(tok, context: str, continuation: str, *, context_limit: int) -> tuple[list[int], list[int]]:
    """Replicate lm-eval TemplateLM._encode_pair with default causal tokenization."""
    n_spaces = len(context) - len(context.rstrip(' '))
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok.encode(context + continuation, add_special_tokens=False)
    ctx_ids = tok.encode(context, add_special_tokens=False)
    cont_ids = whole[len(ctx_ids):]
    if not cont_ids:
        cont_ids = tok.encode(continuation, add_special_tokens=False)
    if len(ctx_ids) < 2:
        raise ValueError(f'Context too short after tokenization ({len(ctx_ids)} tokens)')
    if not cont_ids:
        raise ValueError('Empty continuation after tokenization')
    if len(ctx_ids) + len(cont_ids) > context_limit:
        keep = context_limit - len(cont_ids)
        if keep < 2:
            raise ValueError('Continuation exceeds context_limit')
        ctx_ids = ctx_ids[-keep:]
    return ctx_ids, cont_ids


def choice_char_len(continuation: str) -> float:
    """Match lm-eval doc_to_choice length (strip leading target_delimiter space)."""
    s = continuation[1:] if continuation.startswith(' ') else continuation
    return float(max(1, len(s)))


def group_units(raw_rows: list[dict], tok, *, context_limit: int):
    """Tokenize all (context, continuation) pairs and group by identical prompt prefix."""
    by_context = defaultdict(list)
    for row in raw_rows:
        for opt_idx, (ctx_str, cont_str) in enumerate(row['pairs']):
            ctx_ids, cont_ids = encode_pair(tok, ctx_str, cont_str, context_limit=context_limit)
            by_context[tuple(ctx_ids)].append((row['id'], opt_idx, cont_ids))
    units = [(ctx, opts) for ctx, opts in by_context.items()]
    units.sort(key=lambda u: (len(u[0]), max(len(c) for _, _, c in u[1])))
    return units


class _NoCacheLayerAdapter:
    """Adapter for running vendored TFLT forward with use_cache=False on Qwen3 and Llama."""

    attention_type = 'full_attention'

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, hidden, **kwargs):
        past = kwargs.pop('past_key_values', None)
        use_cache = kwargs.pop('use_cache', False)
        assert past is None and not use_cache
        out = self.layer(hidden, **kwargs)
        return out[0] if isinstance(out, tuple) else out


def _tflt_nocache_runner(model, num_loops: int, window: tuple[int, ...], beta: float):
    core = model.model
    runner = SimpleNamespace(
        config=core.config,
        embed_tokens=core.embed_tokens,
        rotary_emb=core.rotary_emb,
        norm=core.norm,
        layers=[_NoCacheLayerAdapter(layer) for layer in core.layers],
    )
    vendor_code().patch_qwen3_with_loop(
        runner,
        loop_indices=list(window),
        K=int(num_loops),
        strategy='block_anchored',
        loop_mode='block',
        anchor_beta=float(beta),
        cache_strategy='first',
        decode_mode='bypass',
    )
    return runner


@torch.inference_mode()
def score_batch_cached(model, tok, cfg: dict, arm: str, units: list) -> dict:
    """Score grouped (prefix, [(doc_id, opt_idx, cont_ids), ...]) using shared KV1 Session / StaircaseSession."""
    device = model.device
    width = max(len(ctx) for ctx, _ in units)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.tensor([[pad] * (width - len(ctx)) + list(ctx) for ctx, _ in units], device=device)
    mask = torch.arange(width, device=device)[None, :] >= ids.new_tensor([width - len(ctx) for ctx, _ in units])[:, None]
    options = [(owner, doc_id, opt_idx, cont) for owner, (_, opts) in enumerate(units) for doc_id, opt_idx, cont in opts]
    steps = max(len(cont) for _, _, _, cont in options)

    run = make_session(model, cfg, arm, len(units), width + steps)
    run.prefill(ids, mask)
    logits = run.decode(ids[:, -1], mask[:, -1])

    parents = ids.new_tensor([owner for owner, _, _, _ in options])
    targets = ids.new_tensor([cont + [pad] * (steps - len(cont)) for _, _, _, cont in options])
    total = log_softmax(logits, dim=-1)[parents, targets[:, 0]]
    greedy = logits.argmax(-1)[parents] == targets[:, 0]
    del logits

    if steps > 1:
        branch = [j for j, opt in enumerate(options) if len(opt[3]) > 1]
        branches = ids.new_tensor(branch)
        compact(run, parents[branches])
        for step in range(1, steps):
            keep = [i for i, j in enumerate(branch) if len(options[j][3]) > step]
            if len(keep) * 2 <= len(branch):
                selected = ids.new_tensor(keep)
                compact(run, selected)
                branch = [branch[i] for i in keep]
                branches = branches[selected]
            active = torch.zeros(len(branch), dtype=torch.bool, device=device)
            active_idx = [i for i, j in enumerate(branch) if len(options[j][3]) > step]
            active[ids.new_tensor(active_idx)] = True
            logits = run.decode(targets[branches, step - 1], active)
            y = targets[branches, step]
            lp = log_softmax(logits, dim=-1).gather(-1, y[:, None]).squeeze(1)
            total[branches] += torch.where(active, lp, 0.0)
            greedy[branches] &= ~active | (logits.argmax(-1) == y)
            del logits

    return {(doc_id, opt_idx): (float(ll), bool(g))
            for (_, doc_id, opt_idx, _), ll, g in zip(options, total.tolist(), greedy.tolist(), strict=True)}


@torch.inference_mode()
def score_batch_full(model, tok, cfg: dict, arm: str, units: list, *, tflt_runner=None) -> dict:
    """Score grouped units with full causal forward (use_cache=False) for native_full and official TFLT K2/K3."""
    distinct, requests, indices = [], [], {}
    for ctx, opts in units:
        for doc_id, opt_idx, cont in opts:
            seq = tuple(ctx) + tuple(cont[:-1])
            j = indices.setdefault(seq, len(distinct))
            if j == len(distinct):
                distinct.append(seq)
            requests.append((doc_id, opt_idx, j, len(ctx) - 1, cont))

    device = model.device
    lengths = [len(seq) for seq in distinct]
    width = max(lengths)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.tensor([list(seq) + [pad] * (width - len(seq)) for seq in distinct], device=device)
    valid = torch.arange(width, device=device)[None, :] < ids.new_tensor(lengths)[:, None]

    core = model.model
    if arm == 'native_full':
        out = core(input_ids=ids, attention_mask=valid.long(), use_cache=False)
        hidden = out.last_hidden_state
    else:
        if tflt_runner is None:
            k = 2 if arm == 'tflt2' else 3
            tflt_runner = _tflt_nocache_runner(model, k, tuple(cfg['tflt_window']), float(cfg.get('tflt_beta', 0.5)))
        embeds = core.embed_tokens(ids)
        frame = attention_frame(core, embeds, valid, 0)
        positions = (valid.long().cumsum(-1) - 1).clamp_min(0)
        out = tflt_runner.forward(
            inputs_embeds=embeds,
            attention_mask={'full_attention': frame.mask},
            position_ids=positions,
            cache_position=torch.arange(width, device=device),
            use_cache=False,
        )
        assert out.past_key_values is None
        hidden = out.last_hidden_state

    points = [(j, pos + t, y) for _, _, j, pos, cont in requests for t, y in enumerate(cont)]
    nats, matches = [], []
    for off in range(0, len(points), 512):
        row, pos, gold = torch.tensor(points[off:off + 512], device=device).T
        logits = model.lm_head(hidden[row, pos]).float()
        nats.append(log_softmax(logits, dim=-1).gather(-1, gold[:, None]).squeeze(1))
        matches.append(logits.argmax(-1) == gold)
    durations = [len(r[-1]) for r in requests]
    scores = [float(t.sum()) for t in torch.cat(nats).cpu().split(durations)]
    greedies = [bool(t.all()) for t in torch.cat(matches).cpu().split(durations)]
    return {(doc_id, opt_idx): (ll, g) for (doc_id, opt_idx, *_), ll, g in zip(requests, scores, greedies, strict=True)}


def score_panel(model, tok, cfg: dict, arm: str, units: list, *, max_batch: int, is_full: bool) -> dict:
    """Score all units in a benchmark with dynamic token-budget chunking and OOM fallback."""
    tflt_runner = None
    if is_full and arm in ('tflt2', 'tflt3'):
        k = 2 if arm == 'tflt2' else 3
        tflt_runner = _tflt_nocache_runner(model, k, tuple(cfg['tflt_window']), float(cfg.get('tflt_beta', 0.5)))

    token_budget = 320_000 if is_full else 260_000
    results = {}
    idx = 0
    cur_batch = max(1, int(max_batch))
    while idx < len(units):
        chunk = []
        max_len = 0
        opt_count = 0
        while idx + len(chunk) < len(units) and len(chunk) < cur_batch:
            ctx, opts = units[idx + len(chunk)]
            u_max = len(ctx) + max(len(c) for _, _, c in opts)
            u_opts = len(opts) if is_full else 1
            cand_max = max(max_len, u_max)
            cand_opts = opt_count + u_opts
            if chunk and cand_max * cand_opts > token_budget:
                break
            chunk.append((ctx, opts))
            max_len = cand_max
            opt_count = cand_opts
        try:
            if is_full:
                part = score_batch_full(model, tok, cfg, arm, chunk, tflt_runner=tflt_runner)
            else:
                part = score_batch_cached(model, tok, cfg, arm, chunk)
            results.update(part)
            idx += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_batch <= 1:
                raise
            cur_batch = max(1, cur_batch // 2)
            token_budget = max(32_000, token_budget // 2)
            print(f'[{arm}] OOM in MC scoring, retrying with max_batch={cur_batch}, budget={token_budget}', flush=True)
    return results


@torch.inference_mode()
def verify_mc_smoke(model, tok, cfg: dict, probe_units: list, arms: tuple[str, ...]) -> dict:
    """Verify FP32 log-likelihood parity (cached K1 vs native_full, batch vs single) and exact layer visits."""
    torch.set_float32_matmul_precision('highest')
    orig_dtype = next(model.parameters()).dtype
    model.float()
    lo, hi = cfg['layers']['block']
    n_layers = len(model.model.layers)
    checks = {}
    try:
        native_scores = score_batch_full(model, tok, cfg, 'native_full', probe_units)
        for arm in arms:
            is_full = arm in ('native_full', 'tflt2', 'tflt3')
            visits = []
            hooks = [model.model.layers[li].register_forward_pre_hook(
                lambda _m, _a, li=li: visits.append(li)) for li in range(n_layers)]
            try:
                batch_scores = (
                    score_batch_full(model, tok, cfg, arm, probe_units)
                    if is_full else score_batch_cached(model, tok, cfg, arm, probe_units)
                )
            finally:
                for h in hooks:
                    h.remove()

            # Check batch-vs-single parity
            diffs = []
            for u in probe_units:
                single = (
                    score_batch_full(model, tok, cfg, arm, [u])
                    if is_full else score_batch_cached(model, tok, cfg, arm, [u])
                )
                for key, (ll, _) in single.items():
                    diffs.append(abs(ll - batch_scores[key][0]))
            max_batch_diff = max(diffs)
            assert max_batch_diff < 5e-3, f'{arm} batch-vs-single parity drift: {max_batch_diff}'

            entry = dict(max_batch_diff=max_batch_diff)
            if arm == 'k1':
                k1_native_diff = max(abs(batch_scores[k][0] - native_scores[k][0]) for k in native_scores)
                assert k1_native_diff < 5e-3, f'k1 cached vs native_full drift: {k1_native_diff}'
                entry['k1_vs_native_diff'] = k1_native_diff
            elif arm == 'staircase3':
                route = tuple(cfg['staircase3_route'])
                one_decode_expected = [*range(lo), *[li for st in route for li in range(st, hi)], *range(hi, n_layers)]
                # Prefill visits 0..n_layers-1 once; first decode visits one_decode_expected
                assert visits[:n_layers] == list(range(n_layers)), 'staircase3 prefill visit mismatch'
                assert visits[n_layers:n_layers + len(one_decode_expected)] == one_decode_expected, (
                    'staircase3 decode visit mismatch'
                )
                entry['decode_layer_calls'] = len(one_decode_expected)
            elif arm in ('tflt2', 'tflt3'):
                win = tuple(cfg['tflt_window'])
                k = 2 if arm == 'tflt2' else 3
                expected = [*range(win[0]), *win * k, *range(win[-1] + 1, n_layers)]
                assert visits == expected, f'{arm} full-forward visit mismatch: {len(visits)} vs {len(expected)}'
                entry['layer_calls'] = len(expected)
            checks[arm] = entry
    finally:
        model.to(dtype=orig_dtype)
        torch.cuda.empty_cache()
    return checks
