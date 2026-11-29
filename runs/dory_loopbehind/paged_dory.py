"""High-throughput FlashInfer/FA2 Paged-KV continuous batching engine for Dory1.0-4B."""

import math

import torch
from torch.nn import functional as F
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

from .batched_dory import POLICIES
from .dory_engine import DoryAttentionLayer, DoryEngine, justnorm


BLOCK_SIZE = 16
SWA_RING_BLOCKS = 112  # Covers sliding_window (1024) + max chunk (512) + alignment slack cleanly.


def _qk_rope_norm_fn(qkvg: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     sqk_sq: torch.Tensor, q_size: int, kv_size: int, n_q: int, n_kv: int, head_dim: int):
    q, k, v, gate = qkvg.split([q_size, kv_size, kv_size, q_size], dim=-1)
    q = q.view(-1, n_q, head_dim)
    k = k.view(-1, n_kv, head_dim)
    v = v.view(-1, n_kv, head_dim)
    d2 = head_dim // 2
    q_rot = torch.cat((-q[..., d2:], q[..., :d2]), dim=-1)
    k_rot = torch.cat((-k[..., d2:], k[..., :d2]), dim=-1)
    q = q.float() * cos + q_rot.float() * sin
    k = k.float() * cos + k_rot.float() * sin
    q = (sqk_sq * justnorm(q).float()).to(qkvg.dtype)
    k = justnorm(k).to(qkvg.dtype)
    return q, k, v, gate


def _attn_post_fn(residual: torch.Tensor, attn_out: torch.Tensor, gate: torch.Tensor,
                  sgate_sq: torch.Tensor, w_o: torch.Tensor, alpha_abs: torch.Tensor, q_size: int):
    out = attn_out.reshape(-1, q_size)
    out = (out.float() * torch.sigmoid(gate.float() * sgate_sq)).to(residual.dtype)
    out = justnorm(out)
    out = F.linear(out, w_o)
    ya, yb = justnorm(residual).float(), justnorm(out).float()
    return justnorm(ya + alpha_abs * (yb - ya)).to(residual.dtype)


def _mlp_fn(h: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor,
            suv_g: torch.Tensor, suv_u: torch.Tensor, alpha_abs: torch.Tensor, ffn: int):
    g, u = F.linear(h, w_gu).split([ffn, ffn], dim=-1)
    m = justnorm((F.silu(g.float() * suv_g) * (u.float() * suv_u)).to(h.dtype))
    out = F.linear(m, w_down)
    ya, yb = justnorm(h).float(), justnorm(out).float()
    return justnorm(ya + alpha_abs * (yb - ya)).to(h.dtype)


def _compile_or_keep(fn, enable: bool):
    if not enable:
        return fn
    return torch.compile(fn, fullgraph=True, dynamic=True)


class CompiledDoryWeights:
    """Packs Dory linear weights and precomputes frozen scales once without duplicating model VRAM."""

    def __init__(self, engine: DoryEngine, *, compile_ops: bool = True, free_unpacked: bool = False):
        self.device = engine.device
        self.dtype = engine.dtype
        self.cfg = engine.cfg
        self.n_in = engine.n_in
        self.n_rec = engine.n_rec
        self.n_out = engine.n_out
        self.window = engine.cfg.sliding_window
        self.rope = engine.rope
        self.embeddings = engine.embeddings
        self.lm_head_w = engine.lm_head.weight
        self.lm_scale = (engine.lm_head_logit_scale.float() / engine.cfg.initializer_range).view(1, -1)

        self.qk_rope_norm = _compile_or_keep(_qk_rope_norm_fn, compile_ops)
        self.attn_post = _compile_or_keep(_attn_post_fn, compile_ops)
        self.mlp_step = _compile_or_keep(_mlp_fn, compile_ops)

        self.layers_meta = []
        self.full_layer_indices = []
        self.swa_layer_indices = []
        for idx, layer in enumerate(engine.layers):
            if isinstance(layer, DoryAttentionLayer):
                w_qkvg = torch.cat(
                    (layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight, layer.g_proj.weight), dim=0,
                ).contiguous()
                sqk_sq = (layer.sqk.float() * layer._sqk_factor).square().view(1, layer.num_heads, layer.head_dim).contiguous()
                sgate_sq = (layer.s_gate.float() * layer._s_gate_factor).square().view(1, layer.q_size).contiguous()
                alpha_abs = (layer.attn_alpha.float() * layer._alpha_scale).abs().view(1, layer.hidden_size).contiguous()
                if layer.is_sliding:
                    self.swa_layer_indices.append(idx)
                else:
                    self.full_layer_indices.append(idx)
                self.layers_meta.append(dict(
                    kind='attn', idx=idx, layer_type=layer.layer_type, sliding=layer.is_sliding, scale=layer.scale,
                    q_size=layer.q_size, kv_size=layer.kv_size, n_q=layer.num_heads, n_kv=layer.num_kv_heads, d=layer.head_dim,
                    w_qkvg=w_qkvg, w_o=layer.o_proj.weight, sqk_sq=sqk_sq, sgate_sq=sgate_sq, alpha_abs=alpha_abs,
                ))
                if free_unpacked:
                    layer.q_proj = None
                    layer.k_proj = None
                    layer.v_proj = None
                    layer.g_proj = None
            else:
                w_gu = torch.cat((layer.gate_proj.weight, layer.up_proj.weight), dim=0).contiguous()
                suv_g = (layer.suv_gate.float() * layer._suv_factor).view(1, layer.ffn).contiguous()
                suv_u = (layer.suv_up.float() * layer._suv_factor).view(1, layer.ffn).contiguous()
                alpha_abs = (layer.mlp_alpha.float() * layer._alpha_scale).abs().view(1, layer.hidden_size).contiguous()
                self.layers_meta.append(dict(
                    kind='mlp', idx=idx, ffn=layer.ffn,
                    w_gu=w_gu, w_down=layer.down_proj.weight, suv_g=suv_g, suv_u=suv_u, alpha_abs=alpha_abs,
                ))
                if free_unpacked:
                    layer.gate_proj = None
                    layer.up_proj = None
        if free_unpacked:
            torch.cuda.empty_cache()

    def get_rope_flat(self, layer_type: str, positions_1d: torch.Tensor):
        cos_tbl, sin_tbl = self.rope[layer_type]
        return cos_tbl[positions_1d][:, None, :], sin_tbl[positions_1d][:, None, :]

    def compute_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.lm_head_w).float() * self.lm_scale


class PagedKVPool:
    """Block-paged KV pool: fixed cyclic blocks for SWA + dynamic page allocator for Full attention."""

    def __init__(self, weights: CompiledDoryWeights, policy: str, max_active: int, reserve_gib: float = 8.0,
                 loop_depth: int = 4):
        self.weights = weights
        self.policy = policy
        self.device = weights.device
        self.dtype = weights.dtype
        self.n_kv = weights.cfg.num_key_value_heads
        self.head_dim = weights.cfg.head_dim
        self.rec_start = weights.n_in
        self.out_start = weights.n_in + weights.n_rec
        self.n_rec_slots = loop_depth if policy == 'native_per' else 1

        # Build (layer_idx, slot) -> cache index maps separately for full and sliding attention.
        self.full_map: dict[tuple[int, int], int] = {}
        self.swa_map: dict[tuple[int, int], int] = {}
        for m in weights.layers_meta:
            if m['kind'] != 'attn':
                continue
            li = m['idx']
            slots = range(self.n_rec_slots) if (self.rec_start <= li < self.out_start) else (0,)
            target = self.swa_map if m['sliding'] else self.full_map
            for s in slots:
                target[(li, s)] = len(target)

        self.n_full_caches = len(self.full_map)
        self.n_swa_caches = len(self.swa_map)

        # Allocate SWA ring blocks (max_active * SWA_RING_BLOCKS blocks per SWA cache).
        n_swa_blocks = max_active * SWA_RING_BLOCKS
        self.swa_k = [
            torch.zeros((n_swa_blocks, BLOCK_SIZE, self.n_kv, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.n_swa_caches)
        ]
        self.swa_v = [torch.zeros_like(self.swa_k[0]) for _ in range(self.n_swa_caches)]

        # Size full-attention block pool from remaining free GPU memory minus activation/workspace reserve.
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        avail = max(512 * 1024**2, free_bytes - int(reserve_gib * (1024**3)))
        bytes_per_block = self.n_full_caches * 2 * BLOCK_SIZE * self.n_kv * self.head_dim * torch.empty((), dtype=self.dtype).element_size()
        self.max_full_blocks = max(64, avail // bytes_per_block)
        self.full_k = [
            torch.zeros((self.max_full_blocks, BLOCK_SIZE, self.n_kv, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.n_full_caches)
        ]
        self.full_v = [torch.zeros_like(self.full_k[0]) for _ in range(self.n_full_caches)]
        self.free_full_blocks = list(range(self.max_full_blocks - 1, -1, -1))
        self.req_full_blocks: dict[int, list[int]] = {}
        self.req_swa_base: dict[int, int] = {}
        self.free_swa_slots = list(range(max_active - 1, -1, -1))

    def allocate_slot(self, req_id: int, num_tokens: int) -> bool:
        need_full = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        if len(self.free_full_blocks) < need_full or not self.free_swa_slots:
            return False
        self.req_full_blocks[req_id] = [self.free_full_blocks.pop() for _ in range(need_full)]
        self.req_swa_base[req_id] = self.free_swa_slots.pop() * SWA_RING_BLOCKS
        return True

    def ensure_capacity(self, req_id: int, num_tokens: int) -> bool:
        need_full = (num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
        cur = self.req_full_blocks[req_id]
        extra = need_full - len(cur)
        if extra <= 0:
            return True
        if len(self.free_full_blocks) < extra:
            return False
        cur.extend(self.free_full_blocks.pop() for _ in range(extra))
        return True

    def release(self, req_id: int):
        blocks = self.req_full_blocks.pop(req_id, [])
        self.free_full_blocks.extend(blocks)
        if req_id in self.req_swa_base:
            self.free_swa_slots.append(self.req_swa_base.pop(req_id) // SWA_RING_BLOCKS)


class _ReqState:
    __slots__ = (
        'req_id', 'orig_idx', 'prompt', 'max_new', 'seed', 'rng_vals',
        'len_committed', 'pending', 'gen_ids', 'thinking', 'forced_stop', 'eos',
    )

    def __init__(self, req_id: int, orig_idx: int, prompt: list[int], max_new: int, seed: int | None):
        self.req_id = req_id
        self.orig_idx = orig_idx
        self.prompt = prompt
        self.max_new = max_new
        self.seed = seed
        self.rng_vals = None
        self.len_committed = 0
        self.pending = []  # list of (pos_int, input_h[1, H], state[1, H], depth_int)
        self.gen_ids = []
        self.thinking = True
        self.forced_stop = False
        self.eos = False


def _sample_next(logits: torch.Tensor, rng_u: torch.Tensor | None) -> torch.Tensor:
    if rng_u is None:
        return logits.argmax(dim=-1)
    sorted_logits, indices = logits.sort(descending=True)
    probs = sorted_logits.softmax(-1)
    cdf = probs.cumsum(-1)
    nucleus_end = torch.searchsorted(cdf.contiguous(), torch.full_like(rng_u, 0.95))
    nucleus_mass = cdf.gather(1, nucleus_end.clamp_max(cdf.size(1) - 1))
    samples = torch.searchsorted(cdf.contiguous(), rng_u * nucleus_mass)
    return indices.gather(1, samples.clamp_max(cdf.size(1) - 1)).squeeze(1)


class PagedDoryRunner:
    """Runs continuous-batching Dory decoding across arbitrary sequence lengths with FA2 Paged KV."""

    def __init__(self, weights: CompiledDoryWeights, policy: str, max_active: int = 32, reserve_gib: float = 8.0,
                 loop_depth: int = 4, refresh: str = 'all'):
        assert policy in POLICIES, policy
        self.w = weights
        self.policy = policy
        self.max_active = max_active
        if not 2 <= loop_depth <= 8 or refresh not in ('all', 'swa', 'full', 'k', 'v'):
            raise ValueError('Invalid Dory depth or refresh setting')
        if refresh != 'all' and policy != 'lb_progress':
            raise ValueError('Selective refresh requires lb_progress')
        self.loop_depth = loop_depth
        self.refresh = refresh
        self.pool = PagedKVPool(weights, policy, max_active=max_active, reserve_gib=reserve_gib,
                                loop_depth=loop_depth)

    def _build_attn_plan(self, req_ids: list[int], total_lens: list[int], q_lens: list[int], write_positions: list[list[int]]):
        """Build GPU tensors for Full and SWA varlen_fwd + flat KV scatter slots for one ragged call."""
        device = self.w.device
        b = len(req_ids)
        # Full attention plan
        max_blk_full = max((tl + BLOCK_SIZE - 1) // BLOCK_SIZE for tl in total_lens)
        bt_full_rows = []
        slots_full = []
        # SWA attention plan (cyclic ring keeping trailing blocks starting from min_k_needed)
        win = self.w.window
        swa_seq_lens = []
        swa_rows = []
        slots_swa = []

        for rid, tl, ql, wpos in zip(req_ids, total_lens, q_lens, write_positions):
            # Full
            blks = self.pool.req_full_blocks[rid]
            nb = (tl + BLOCK_SIZE - 1) // BLOCK_SIZE
            bt_full_rows.append(blks[:nb] + [0] * (max_blk_full - nb))
            for p in wpos:
                slots_full.append(blks[p // BLOCK_SIZE] * BLOCK_SIZE + (p % BLOCK_SIZE))

            # SWA: keep blocks covering [max(0, (tl - ql) - (win - 1)) .. tl - 1]
            first_q = tl - ql
            min_k = max(0, first_q - (win - 1))
            first_blk = min_k // BLOCK_SIZE
            last_blk = (tl - 1) // BLOCK_SIZE
            base = self.pool.req_swa_base[rid]
            swa_rows.append([base + (lb % SWA_RING_BLOCKS) for lb in range(first_blk, last_blk + 1)])
            swa_seq_lens.append(tl - first_blk * BLOCK_SIZE)
            for p in wpos:
                slots_swa.append((base + ((p // BLOCK_SIZE) % SWA_RING_BLOCKS)) * BLOCK_SIZE + (p % BLOCK_SIZE))

        max_blk_swa = max(len(r) for r in swa_rows)
        for r in swa_rows:
            if len(r) < max_blk_swa:
                r.extend([0] * (max_blk_swa - len(r)))

        cu_q = [0]
        for ql in q_lens:
            cu_q.append(cu_q[-1] + ql)

        return dict(
            max_q=max(q_lens),
            cu_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
            max_k_full=max(total_lens),
            seq_full=torch.tensor(total_lens, dtype=torch.int32, device=device),
            bt_full=torch.tensor(bt_full_rows, dtype=torch.int32, device=device),
            slots_full=torch.tensor(slots_full, dtype=torch.long, device=device),
            max_k_swa=max(swa_seq_lens),
            seq_swa=torch.tensor(swa_seq_lens, dtype=torch.int32, device=device),
            bt_swa=torch.tensor(swa_rows, dtype=torch.int32, device=device),
            slots_swa=torch.tensor(slots_swa, dtype=torch.long, device=device),
        )

    def _run_layer_block(self, h: torch.Tensor, lo: int, hi: int, slot: int, cos: torch.Tensor, sin: torch.Tensor,
                         plan: dict, write_kv: bool = True) -> torch.Tensor:
        pool = self.pool
        for li in range(lo, hi):
            m = self.w.layers_meta[li]
            if m['kind'] == 'mlp':
                h = self.w.mlp_step(h, m['w_gu'], m['w_down'], m['suv_g'], m['suv_u'], m['alpha_abs'], m['ffn'])
                continue
            q, k, v, gate = self.w.qk_rope_norm(
                F.linear(h, m['w_qkvg']), cos, sin, m['sqk_sq'],
                m['q_size'], m['kv_size'], m['n_q'], m['n_kv'], m['d'],
            )
            if m['sliding']:
                cidx = pool.swa_map[(li, slot)]
                kc, vc = pool.swa_k[cidx], pool.swa_v[cidx]
                if write_kv:
                    kc.view(-1, pool.n_kv, pool.head_dim).index_copy_(0, plan['slots_swa'], k)
                    vc.view(-1, pool.n_kv, pool.head_dim).index_copy_(0, plan['slots_swa'], v)
                aout = flash_attn_varlen_func(
                    q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_swa'],
                    seqused_k=plan['seq_swa'], softmax_scale=m['scale'], causal=True,
                    window_size=(self.w.window - 1, 0), block_table=plan['bt_swa'], fa_version=2,
                )
            else:
                cidx = pool.full_map[(li, slot)]
                kc, vc = pool.full_k[cidx], pool.full_v[cidx]
                if write_kv:
                    kc.view(-1, pool.n_kv, pool.head_dim).index_copy_(0, plan['slots_full'], k)
                    vc.view(-1, pool.n_kv, pool.head_dim).index_copy_(0, plan['slots_full'], v)
                aout = flash_attn_varlen_func(
                    q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_full'],
                    seqused_k=plan['seq_full'], softmax_scale=m['scale'], causal=True,
                    window_size=(-1, -1), block_table=plan['bt_full'], fa_version=2,
                )
            h = self.w.attn_post(h, aout, gate, m['sgate_sq'], m['w_o'], m['alpha_abs'], m['q_size'])
        return h

    def _prefill_single(self, req: _ReqState, prefill_chunk: int = 512) -> torch.Tensor:
        """Prefill one newly admitted prompt in chunks with exact blockwise order, returning first step logits."""
        device = self.w.device
        p_len = len(req.prompt)
        inp_ids = torch.tensor(req.prompt, dtype=torch.long, device=device)
        embs = self.w.embeddings(inp_ids)
        chunks = [(s, min(s + prefill_chunk, p_len)) for s in range(0, p_len, prefill_chunk)]
        plans = []
        ropes = []
        for s, e in chunks:
            wpos = list(range(s, e))
            plans.append(self._build_attn_plan([req.req_id], [e], [e - s], [wpos]))
            pos_t = torch.arange(s, e, dtype=torch.long, device=device)
            ropes.append({
                'sliding_attention': self.w.get_rope_flat('sliding_attention', pos_t),
                'full_attention': self.w.get_rope_flat('full_attention', pos_t),
            })

        def apply_chunked_block(h_full: torch.Tensor, lo: int, hi: int, slot: int) -> torch.Tensor:
            outs = []
            for (s, e), plan, rp in zip(chunks, plans, ropes):
                # Input, Recurrent, and Output blocks share the exact rope tables cleanly by layer type?
                # Wait: mixed layer_types within lo..hi require per-layer rope. Pass combined flat positions or slice!
                sub = h_full[s:e]
                for li in range(lo, hi):
                    m = self.w.layers_meta[li]
                    if m['kind'] == 'mlp':
                        sub = self.w.mlp_step(sub, m['w_gu'], m['w_down'], m['suv_g'], m['suv_u'], m['alpha_abs'], m['ffn'])
                        continue
                    cos, sin = rp[m['layer_type']]
                    q, k, v, gate = self.w.qk_rope_norm(
                        F.linear(sub, m['w_qkvg']), cos, sin, m['sqk_sq'],
                        m['q_size'], m['kv_size'], m['n_q'], m['n_kv'], m['d'],
                    )
                    if m['sliding']:
                        cidx = self.pool.swa_map[(li, slot)]
                        kc, vc = self.pool.swa_k[cidx], self.pool.swa_v[cidx]
                        kc.view(-1, self.pool.n_kv, self.pool.head_dim).index_copy_(0, plan['slots_swa'], k)
                        vc.view(-1, self.pool.n_kv, self.pool.head_dim).index_copy_(0, plan['slots_swa'], v)
                        aout = flash_attn_varlen_func(
                            q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_swa'],
                            seqused_k=plan['seq_swa'], softmax_scale=m['scale'], causal=True,
                            window_size=(self.w.window - 1, 0), block_table=plan['bt_swa'], fa_version=2,
                        )
                    else:
                        cidx = self.pool.full_map[(li, slot)]
                        kc, vc = self.pool.full_k[cidx], self.pool.full_v[cidx]
                        kc.view(-1, self.pool.n_kv, self.pool.head_dim).index_copy_(0, plan['slots_full'], k)
                        vc.view(-1, self.pool.n_kv, self.pool.head_dim).index_copy_(0, plan['slots_full'], v)
                        aout = flash_attn_varlen_func(
                            q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_full'],
                            seqused_k=plan['seq_full'], softmax_scale=m['scale'], causal=True,
                            window_size=(-1, -1), block_table=plan['bt_full'], fa_version=2,
                        )
                    sub = self.w.attn_post(sub, aout, gate, m['sgate_sq'], m['w_o'], m['alpha_abs'], m['q_size'])
                outs.append(sub)
            return torch.cat(outs, dim=0)

        rec_start, out_start = self.w.n_in, self.w.n_in + self.w.n_rec
        prompt_h = apply_chunked_block(embs, 0, rec_start, 0)
        state = prompt_h
        for loop in range(self.loop_depth):
            slot = loop if self.policy == 'native_per' else 0
            state = justnorm(apply_chunked_block(justnorm(state + prompt_h), rec_start, out_start, slot))
        state = apply_chunked_block(state, out_start, len(self.w.layers_meta), 0)
        req.len_committed = p_len
        return self.w.compute_logits(state[-1:])

    def _run_mixed_block(self, h: torch.Tensor, lo: int, hi: int, slot: int, pos_flat: torch.Tensor, plan: dict,
                         current_rows=None) -> torch.Tensor:
        rp_swa = self.w.get_rope_flat('sliding_attention', pos_flat)
        rp_full = self.w.get_rope_flat('full_attention', pos_flat)
        pool = self.pool
        for li in range(lo, hi):
            m = self.w.layers_meta[li]
            if m['kind'] == 'mlp':
                h = self.w.mlp_step(h, m['w_gu'], m['w_down'], m['suv_g'], m['suv_u'], m['alpha_abs'], m['ffn'])
                continue
            cos, sin = rp_swa if m['sliding'] else rp_full
            q, k, v, gate = self.w.qk_rope_norm(
                F.linear(h, m['w_qkvg']), cos, sin, m['sqk_sq'],
                m['q_size'], m['kv_size'], m['n_q'], m['n_kv'], m['d'],
            )
            if m['sliding']:
                cidx = pool.swa_map[(li, slot)]
                kc, vc = pool.swa_k[cidx], pool.swa_v[cidx]
                self._write_decode_kv(kc, vc, k, v, plan['slots_swa'], current_rows, 'swa')
                aout = flash_attn_varlen_func(
                    q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_swa'],
                    seqused_k=plan['seq_swa'], softmax_scale=m['scale'], causal=True,
                    window_size=(self.w.window - 1, 0), block_table=plan['bt_swa'], fa_version=2,
                )
            else:
                cidx = pool.full_map[(li, slot)]
                kc, vc = pool.full_k[cidx], pool.full_v[cidx]
                self._write_decode_kv(kc, vc, k, v, plan['slots_full'], current_rows, 'full')
                aout = flash_attn_varlen_func(
                    q, kc, vc, plan['max_q'], plan['cu_q'], plan['max_k_full'],
                    seqused_k=plan['seq_full'], softmax_scale=m['scale'], causal=True,
                    window_size=(-1, -1), block_table=plan['bt_full'], fa_version=2,
                )
            h = self.w.attn_post(h, aout, gate, m['sgate_sq'], m['w_o'], m['alpha_abs'], m['q_size'])
        return h

    def _write_decode_kv(self, kc, vc, k, v, slots, current_rows, attention):
        for component, cache, values in (('k', kc, k), ('v', vc, v)):
            dst = cache.view(-1, self.pool.n_kv, self.pool.head_dim)
            if current_rows is not None and self.refresh not in (attention, component):
                dst.index_copy_(0, slots[current_rows], values[current_rows])
            else:
                dst.index_copy_(0, slots, values)

    def _decode_step(self, active: list[_ReqState], next_toks: list[int]) -> torch.Tensor:
        """Advance all active requests by 1 decode token using fused FA2 PagedKV."""
        device = self.w.device
        rec_start, out_start = self.w.n_in, self.w.n_in + self.w.n_rec
        tot_layers = len(self.w.layers_meta)
        req_ids = [r.req_id for r in active]
        cur_positions = [r.len_committed for r in active]
        new_lens = [p + 1 for p in cur_positions]

        # 1. Input block (q=1 per active request)
        pos_1 = torch.tensor(cur_positions, dtype=torch.long, device=device)
        tok_t = torch.tensor(next_toks, dtype=torch.long, device=device)
        plan_1 = self._build_attn_plan(req_ids, new_lens, [1] * len(active), [[p] for p in cur_positions])
        current = self._run_mixed_block(self.w.embeddings(tok_t), 0, rec_start, 0, pos_1, plan_1)

        if self.policy in ('native_per', 'native_last'):
            state = current
            for loop in range(self.loop_depth):
                slot = loop if self.policy == 'native_per' else 0
                state = justnorm(self._run_mixed_block(justnorm(state + current), rec_start, out_start, slot, pos_1, plan_1))
            out = self._run_mixed_block(state, out_start, tot_layers, 0, pos_1, plan_1)
            for r in active:
                r.len_committed += 1
            return self.w.compute_logits(out)

        # 2. Loop-Behind Recurrent block: pack pending (oldest->newest) + current per request!
        in_parts, st_parts, q_lens, wpos_list, pos_flat_list = [], [], [], [], []
        last_indices = []
        offset = 0
        for bi, r in enumerate(active):
            cp = cur_positions[bi]
            cur_row = current[bi:bi + 1]
            row_positions = []
            for p_pos, p_in, p_st, _ in r.pending:
                in_parts.append(p_in)
                st_parts.append(p_st)
                row_positions.append(p_pos)
            in_parts.append(cur_row)
            st_parts.append(cur_row)
            row_positions.append(cp)
            ql = len(row_positions)
            q_lens.append(ql)
            wpos_list.append(row_positions)
            pos_flat_list.extend(row_positions)
            offset += ql
            last_indices.append(offset - 1)

        in_cat = torch.cat(in_parts, dim=0)
        st_cat = torch.cat(st_parts, dim=0)
        pos_rec = torch.tensor(pos_flat_list, dtype=torch.long, device=device)
        plan_rec = self._build_attn_plan(req_ids, new_lens, q_lens, wpos_list)
        rec_out = justnorm(self._run_mixed_block(justnorm(st_cat + in_cat), rec_start, out_start, 0, pos_rec, plan_rec))

        # 3. Output block
        if self.policy == 'lb_progress':
            current_rows = None
            if self.refresh != 'all':
                current_rows = torch.tensor(last_indices, dtype=torch.long, device=device)
            out_all = self._run_mixed_block(rec_out, out_start, tot_layers, 0, pos_rec, plan_rec,
                                            current_rows=current_rows)
            out_final = out_all[last_indices]
        elif self.policy == 'lb_o4':
            # Refresh oldest rows that just completed loop 4 before current rows read Output KV!
            o4_reqs, o4_lens, o4_wpos, o4_states, o4_pos = [], [], [], [], []
            off = 0
            for bi, r in enumerate(active):
                ql = q_lens[bi]
                if len(r.pending) == self.loop_depth - 1:
                    oldest_pos = r.pending[0][0]
                    o4_reqs.append(r.req_id)
                    o4_lens.append(oldest_pos + 1)
                    o4_wpos.append([oldest_pos])
                    o4_states.append(rec_out[off:off + 1])
                    o4_pos.append(oldest_pos)
                off += ql
            if o4_reqs:
                plan_o4 = self._build_attn_plan(o4_reqs, o4_lens, [1] * len(o4_reqs), o4_wpos)
                _ = self._run_mixed_block(
                    torch.cat(o4_states, dim=0), out_start, tot_layers, 0,
                    torch.tensor(o4_pos, dtype=torch.long, device=device), plan_o4,
                )
            out_final = self._run_mixed_block(rec_out[last_indices], out_start, tot_layers, 0, pos_1, plan_1)
        else:
            # lb_o1: only current new rows run through Output block.
            out_final = self._run_mixed_block(rec_out[last_indices], out_start, tot_layers, 0, pos_1, plan_1)

        # Update pending buffers for next step.
        off = 0
        for bi, r in enumerate(active):
            ql = q_lens[bi]
            cur_cp = cur_positions[bi]
            new_pend = []
            for j, (p_pos, p_in, _, p_depth) in enumerate(r.pending):
                if p_depth < self.loop_depth - 1:
                    new_pend.append((p_pos, p_in, rec_out[off + j:off + j + 1], p_depth + 1))
            new_pend.append((cur_cp, current[bi:bi + 1], rec_out[off + ql - 1:off + ql], 1))
            r.pending = new_pend
            r.len_committed += 1
            off += ql

        return self.w.compute_logits(out_final)

    @torch.inference_mode()
    def generate_all(
        self,
        prompts: list[list[int]],
        *,
        max_context: int,
        max_new_tokens: int,
        reasoning_cap: int | None = None,
        reason_end: int | None = None,
        seeds: list[int] | None = None,
        prefill_chunk: int = 512,
        fixed_tokens: list[list[int]] | None = None,
        trace_out: dict[int, list[torch.Tensor]] | None = None,
        on_finish=None,
    ) -> tuple[list[dict], dict]:
        """Generate continuations for all prompts via continuous paged-KV batching."""
        import numpy as np
        import time

        end_tokens = (2, 11)
        n = len(prompts)
        waiting = []
        for idx, p in enumerate(prompts):
            budget = min(max_new_tokens, max_context - len(p))
            if fixed_tokens is not None:
                budget = len(fixed_tokens[idx])
            if budget <= 0:
                raise ValueError('Prompt fills context')
            req = _ReqState(idx, idx, p, budget, None if seeds is None else seeds[idx])
            if req.seed is not None:
                req.rng_vals = torch.from_numpy(np.random.default_rng(req.seed).random(budget, dtype=np.float32)).to(self.w.device)
            waiting.append(req)
        # Process shortest prompts first so steady-state concurrency builds cleanly (unless parity tracing).
        if fixed_tokens is None:
            waiting.sort(key=lambda r: len(r.prompt))

        active: list[_ReqState] = []
        next_tokens: list[int] = []
        finished_out: dict[int, dict] = {}
        total_steps = 0
        total_tokens = 0
        preemptions = 0
        peak_active = 0
        torch.cuda.synchronize(self.w.device)
        t_start = time.perf_counter()

        def try_admit():
            while waiting and len(active) < self.max_active:
                # Keep a safety buffer of free full blocks so active requests don't stall on step 1.
                if len(self.pool.free_full_blocks) < max(64, (len(waiting[0].prompt) // BLOCK_SIZE) + 128):
                    if active:
                        break
                req = waiting.pop(0)
                if not self.pool.allocate_slot(req.req_id, len(req.prompt) + 1):
                    waiting.insert(0, req)
                    break
                logits0 = self._prefill_single(req, prefill_chunk=prefill_chunk)
                if trace_out is not None:
                    trace_out.setdefault(req.orig_idx, []).append(logits0[0].detach().clone())
                if fixed_tokens is not None:
                    tok0 = fixed_tokens[req.orig_idx][0]
                else:
                    step_u = None if req.rng_vals is None else req.rng_vals[0:1].unsqueeze(0)
                    tok0 = int(_sample_next(logits0, step_u).item())
                if reasoning_cap is not None and 0 == reasoning_cap:
                    if req.thinking:
                        req.forced_stop = True
                        tok0 = reason_end
                if reason_end is not None and tok0 == reason_end:
                    req.thinking = False
                req.gen_ids.append(tok0)
                if (fixed_tokens is None and tok0 in end_tokens) or len(req.gen_ids) >= req.max_new:
                    req.eos = tok0 in end_tokens
                    res = dict(ids=list(req.gen_ids), eos=req.eos, forced_thinking_stop=req.forced_stop)
                    finished_out[req.orig_idx] = res
                    if on_finish is not None:
                        on_finish(req.orig_idx, res)
                    self.pool.release(req.req_id)
                else:
                    active.append(req)
                    next_tokens.append(tok0)

        try_admit()
        torch.cuda.synchronize(self.w.device)
        t_decode = time.perf_counter()
        while active:
            # Ensure block capacity for next step; preempt newest tail requests first if memory pool fills.
            idx_a = 0
            while idx_a < len(active):
                req = active[idx_a]
                if not self.pool.ensure_capacity(req.req_id, req.len_committed + 1):
                    if len(active) == 1:
                        raise RuntimeError('Single request exhausted full GPU block pool')
                    victim = active.pop()
                    preemptions += 1
                    next_tokens.pop()
                    self.pool.release(victim.req_id)
                    victim.len_committed = 0
                    victim.pending.clear()
                    victim.gen_ids.clear()
                    victim.thinking = True
                    victim.forced_stop = False
                    victim.eos = False
                    waiting.insert(0, victim)
                    if victim is req:
                        break
                    continue
                idx_a += 1

            peak_active = max(peak_active, len(active))
            logits = self._decode_step(active, next_tokens)
            total_steps += 1
            total_tokens += len(active)

            if trace_out is not None:
                for bi, req in enumerate(active):
                    trace_out.setdefault(req.orig_idx, []).append(logits[bi].detach().clone())

            if fixed_tokens is not None:
                sampled = [fixed_tokens[r.orig_idx][len(r.gen_ids)] for r in active]
            else:
                if active[0].rng_vals is not None:
                    rng_u = torch.stack([r.rng_vals[len(r.gen_ids)] for r in active]).unsqueeze(1)
                else:
                    rng_u = None
                sampled = _sample_next(logits, rng_u).tolist()

            still_active = []
            still_toks = []
            for req, tid in zip(active, sampled):
                step_idx = len(req.gen_ids)
                if reasoning_cap is not None and step_idx == reasoning_cap and req.thinking:
                    req.forced_stop = True
                    tid = reason_end
                if reason_end is not None and tid == reason_end:
                    req.thinking = False
                req.gen_ids.append(tid)
                is_eos = (fixed_tokens is None) and (tid in end_tokens)
                if is_eos or len(req.gen_ids) >= req.max_new:
                    res = dict(ids=list(req.gen_ids), eos=is_eos, forced_thinking_stop=req.forced_stop)
                    finished_out[req.orig_idx] = res
                    if on_finish is not None:
                        on_finish(req.orig_idx, res)
                    self.pool.release(req.req_id)
                else:
                    still_active.append(req)
                    still_toks.append(tid)
            active, next_tokens = still_active, still_toks
            try_admit()

        if waiting:
            raise torch.cuda.OutOfMemoryError('Dory could not admit the remaining requests into its KV pool')
        torch.cuda.synchronize(self.w.device)
        t_end = time.perf_counter()
        elapsed = t_end - t_start
        decode_sec = t_end - t_decode
        stats = dict(
            elapsed_seconds=elapsed,
            prefill_seconds=t_decode - t_start,
            decode_seconds=decode_sec,
            steps=total_steps,
            tpot_ms=1000.0 * decode_sec / max(total_steps, 1),
            generated_tokens=total_tokens,
            tokens_per_second=total_tokens / max(decode_sec, 1e-6),
            peak_mib=torch.cuda.max_memory_allocated(self.w.device) / (1024**2),
            peak_reserved_mib=torch.cuda.max_memory_reserved(self.w.device) / (1024**2),
            full_page_tokens=self.pool.max_full_blocks * BLOCK_SIZE,
            preemptions=preemptions,
            peak_active=peak_active,
        )
        return [finished_out[i] for i in range(n)], stats
