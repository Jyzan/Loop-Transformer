"""Training, evaluation, telemetry, and smoke verification for Ouro Loop-Boundary Depth AttnRes."""

import contextlib
import gc
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from runs.dory_loopbehind.grading import last_box
from scripts.common import jsonl, read, rows, utc, write
from .ouro_engine import (
    OuroBatchEngine,
    build_train_dev_splits,
    extract_last_number,
    grade_math,
    load_eval_datasets,
    rms_norm,
)


ARM_SPEC = {
    'stock': dict(lora=False, interface='none'),
    'reinject': dict(lora=False, interface='reinject'),
    'static_mix': dict(lora=False, interface='static_mix'),
    'attnres': dict(lora=False, interface='attnres'),
    'lora_r8': dict(lora=True, interface='none'),
    'lora_r8_reinject': dict(lora=True, interface='reinject'),
    'lora_r8_static': dict(lora=True, interface='static_mix'),
    'lora_r8_attnres': dict(lora=True, interface='attnres'),
}


class SharedLoRALayer(nn.Module):
    """Standard rank-r LoRA (Kaiming A, zero B, alpha=r -> scale=1.0) for one Ouro layer."""

    def __init__(self, hidden: int, kv_dim: int, ffn: int, rank: int, device: torch.device):
        super().__init__()
        self.rank = rank
        specs = dict(q=(hidden, hidden), k=(hidden, kv_dim), v=(hidden, kv_dim), o=(hidden, hidden),
                     gate=(hidden, ffn), up=(hidden, ffn), down=(ffn, hidden))
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for name, (d_in, d_out) in specs.items():
            a = nn.Parameter(torch.empty((rank, d_in), dtype=torch.float32, device=device))
            b = nn.Parameter(torch.zeros((d_out, rank), dtype=torch.float32, device=device))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.A[name] = a
            self.B[name] = b

    def delta(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x.float(), self.A[name]), self.B[name]).to(x.dtype)


class InputReinjectInterface(nn.Module):
    """Per-channel zero-init gated mixing of current state with h_0_norm and h_1."""

    def __init__(self, width: int, device: torch.device):
        super().__init__()
        self.g_h0 = nn.Parameter(torch.zeros(width, dtype=torch.float32, device=device))
        self.g_h1 = nn.Parameter(torch.zeros(width, dtype=torch.float32, device=device))

    def forward(self, history: list[torch.Tensor], return_weights: bool = False):
        base = history[0].float()
        h0 = history[-1].float()
        h1 = history[-2].float()
        out = base + torch.tanh(self.g_h0) * (h0 - base) + torch.tanh(self.g_h1) * (h1 - base)
        out = out.to(history[0].dtype)
        return (out, None) if return_weights else out

    def summary(self) -> dict:
        g0 = torch.tanh(self.g_h0.detach())
        g1 = torch.tanh(self.g_h1.detach())
        return dict(
            g_h0_abs_mean=float(g0.abs().mean().cpu()),
            g_h1_abs_mean=float(g1.abs().mean().cpu()),
            g_h0_mean=float(g0.mean().cpu()),
            g_h1_mean=float(g1.mean().cpu()),
        )


class StaticDepthMixInterface(nn.Module):
    """Global scalar softmax over variable-length visit history (no token-adaptive Q/K)."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.recency_slope = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.first_bias = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.h0_bias = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))

    def forward(self, history: list[torch.Tensor], return_weights: bool = False):
        default = history[0]
        vals = torch.stack([c.float() for c in history], dim=-2)
        m = vals.size(-2)
        ages = torch.arange(m, device=vals.device, dtype=torch.float32)
        logits = -self.recency_slope * ages + self.h0_bias * (ages == (m - 1)).float()
        if m >= 2:
            logits = logits + self.first_bias * (ages == (m - 2)).float()
        w = torch.softmax(logits, dim=-1)
        mixed = torch.einsum('m,btmd->btd', w, vals)
        base = vals[:, :, 0, :]
        out = (base + torch.tanh(self.gate) * (mixed - base)).to(default.dtype)
        if return_weights:
            b, t = default.shape[:2]
            return out, w.view(1, 1, m).expand(b, t, m)
        return out

    def summary(self) -> dict:
        return dict(
            gate=float(self.gate.detach().cpu()),
            tanh_gate=float(torch.tanh(self.gate.detach()).cpu()),
            recency_slope=float(self.recency_slope.detach().cpu()),
            first_bias=float(self.first_bias.detach().cpu()),
            h0_bias=float(self.h0_bias.detach().cpu()),
        )


class LoopBoundaryAttnRes(nn.Module):
    """Token-adaptive RMSNorm depth attention over variable-length visit history [h_u..h_1, h_0_norm]."""

    def __init__(self, width: int, qk_rank: int, device: torch.device):
        super().__init__()
        self.width = width
        self.qk_rank = qk_rank
        self.q_static = nn.Parameter(torch.zeros(width, dtype=torch.float32, device=device))
        self.w_q = nn.Linear(width, qk_rank, bias=False, dtype=torch.float32, device=device)
        self.w_k = nn.Linear(width, qk_rank, bias=False, dtype=torch.float32, device=device)
        nn.init.normal_(self.w_q.weight, std=1.0 / math.sqrt(width))
        nn.init.normal_(self.w_k.weight, std=1.0 / math.sqrt(width))
        self.recency_slope = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.first_bias = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.h0_bias = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))

    def forward(self, history: list[torch.Tensor], return_weights: bool = False):
        default = history[0]
        vals = torch.stack([c.float() for c in history], dim=-2)
        normed = vals * torch.rsqrt(vals.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        static_score = torch.einsum('d,btmd->btm', self.q_static, normed) / math.sqrt(self.width)
        q_dyn = self.w_q(normed[:, :, 0, :])
        k_dyn = self.w_k(normed)
        dyn_score = torch.einsum('btr,btmr->btm', q_dyn, k_dyn) / math.sqrt(self.qk_rank)
        m = vals.size(-2)
        ages = torch.arange(m, device=vals.device, dtype=torch.float32)
        bias = -self.recency_slope * ages + self.h0_bias * (ages == (m - 1)).float()
        if m >= 2:
            bias = bias + self.first_bias * (ages == (m - 2)).float()
        weights = torch.softmax(static_score + dyn_score + bias, dim=-1)
        mixed = torch.einsum('btm,btmd->btd', weights, vals)
        base = vals[:, :, 0, :]
        out = (base + torch.tanh(self.gate) * (mixed - base)).to(default.dtype)
        return (out, weights) if return_weights else out

    def summary(self) -> dict:
        return dict(
            gate=float(self.gate.detach().cpu()),
            tanh_gate=float(torch.tanh(self.gate.detach()).cpu()),
            q_static_norm=float(self.q_static.detach().norm().cpu()),
            recency_slope=float(self.recency_slope.detach().cpu()),
            first_bias=float(self.first_bias.detach().cpu()),
            h0_bias=float(self.h0_bias.detach().cpu()),
        )


class OuroBoundaryAdapter(nn.Module):
    """Wraps optional shared LoRA + unified loop-boundary interface for frozen Ouro."""

    def __init__(self, engine: OuroBatchEngine, arm: str, protocol: dict):
        super().__init__()
        spec = ARM_SPEC[arm]
        self.arm = arm
        self.use_lora = spec['lora']
        self.interface_kind = spec['interface']
        self.lr_cfg = protocol['lr']
        ffn = engine.layers[0]['gate'].shape[0]
        kv_dim = engine.num_kv_heads * engine.head_dim
        self.loras = nn.ModuleList([
            SharedLoRALayer(engine.hidden_size, kv_dim, ffn, int(protocol['lora_rank']), engine.device)
            for _ in range(engine.num_layers)
        ]) if self.use_lora else None
        if self.interface_kind == 'reinject':
            self.interface = InputReinjectInterface(engine.hidden_size, engine.device)
        elif self.interface_kind == 'static_mix':
            self.interface = StaticDepthMixInterface(engine.device)
        elif self.interface_kind == 'attnres':
            self.interface = LoopBoundaryAttnRes(engine.hidden_size, int(protocol['qk_rank']), engine.device)
        else:
            self.interface = None

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self) -> list[dict]:
        lora_p, new_p, gate_p = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('loras.'):
                lora_p.append(p)
            elif name.endswith('.gate') or name.endswith('.g_h0') or name.endswith('.g_h1'):
                gate_p.append(p)
            else:
                new_p.append(p)
        groups = []
        if lora_p:
            groups.append(dict(name='lora', params=lora_p, lr=float(self.lr_cfg['lora'])))
        if new_p:
            groups.append(dict(name='new', params=new_p, lr=float(self.lr_cfg['new'])))
        if gate_p:
            groups.append(dict(name='gate', params=gate_p, lr=float(self.lr_cfg['gate'])))
        return groups

    def summary(self) -> dict:
        return self.interface.summary() if self.interface is not None else {}


def _project_qkv_adapted(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None, li: int,
                         h: torch.Tensor, pos: torch.Tensor):
    w = engine.layers[li]
    x = rms_norm(h, w['in_ln'], engine.rms_eps)
    b, t, _ = x.shape
    q = F.linear(x, w['q'])
    k = F.linear(x, w['k'])
    v = F.linear(x, w['v'])
    if adapter is not None and adapter.loras is not None:
        lr = adapter.loras[li]
        q = q + lr.delta('q', x)
        k = k + lr.delta('k', x)
        v = v + lr.delta('v', x)
    q = q.view(b, t, engine.num_heads, engine.head_dim).transpose(1, 2)
    k = k.view(b, t, engine.num_kv_heads, engine.head_dim).transpose(1, 2)
    v = v.view(b, t, engine.num_kv_heads, engine.head_dim).transpose(1, 2)
    q, k = engine._apply_rope(q, k, pos)
    return q, k, v


def _finish_layer_adapted(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None, li: int,
                          h: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
    w = engine.layers[li]
    b, _, t, _ = attn_out.shape
    out_in = attn_out.transpose(1, 2).contiguous().view(b, t, -1)
    out = F.linear(out_in, w['o'])
    if adapter is not None and adapter.loras is not None:
        out = out + adapter.loras[li].delta('o', out_in)
    h = h + rms_norm(out, w['in_ln2'], engine.rms_eps)
    m_in = rms_norm(h, w['post_ln'], engine.rms_eps)
    g = F.linear(m_in, w['gate'])
    u = F.linear(m_in, w['up'])
    if adapter is not None and adapter.loras is not None:
        lr = adapter.loras[li]
        g = g + lr.delta('gate', m_in)
        u = u + lr.delta('up', m_in)
    act = F.silu(g) * u
    m = F.linear(act, w['down'])
    if adapter is not None and adapter.loras is not None:
        m = m + adapter.loras[li].delta('down', act)
    return h + rms_norm(m, w['post_ln2'], engine.rms_eps)


def _sdpa(engine: OuroBatchEngine, q, k, v, *, attn_mask=None, is_causal: bool = False):
    kw = dict(scale=engine.scaling)
    if engine.use_gqa:
        kw['enable_gqa'] = True
    if attn_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kw)
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, **kw)


def _run_ut_step_dense(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None,
                       h_in: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    h = h_in
    for li in range(engine.num_layers):
        q, k, v = _project_qkv_adapted(engine, adapter, li, h, pos)
        attn = _sdpa(engine, q, k, v, is_causal=True)
        h = _finish_layer_adapted(engine, adapter, li, h, attn)
    return rms_norm(h, engine.norm_w, engine.rms_eps)


def forward_train_dense(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None,
                        input_ids: torch.Tensor, num_loops: int,
                        use_checkpoint: bool = True, collect_weights: bool = False):
    """Parallel teacher-forced forward pass across K UT loops with boundary interface at u >= 1."""
    b, t = input_ids.shape
    pos = torch.arange(t, dtype=torch.long, device=engine.device).unsqueeze(0).expand(b, t)
    h0 = F.embedding(input_ids, engine.embed_w)
    h0_norm = rms_norm(h0, engine.norm_w, engine.rms_eps)
    history = [h0_norm]
    weights_by_u = {}
    has_lora = adapter is not None and adapter.loras is not None

    for u in range(num_loops):
        if u >= 1:
            if adapter is not None and adapter.interface is not None:
                if collect_weights:
                    h_in, w = adapter.interface(history, return_weights=True)
                    weights_by_u[u] = w
                else:
                    h_in = adapter.interface(history)
            else:
                h_in = history[0]
        else:
            h_in = h0

        if u == 0 and not has_lora:
            with torch.no_grad():
                h_out = _run_ut_step_dense(engine, adapter, h_in, pos)
        elif use_checkpoint and torch.is_grad_enabled():
            if u == 0 and not h_in.requires_grad:
                h_in = h_in.detach().requires_grad_(True)
            h_out = grad_ckpt(lambda x: _run_ut_step_dense(engine, adapter, x, pos), h_in, use_reentrant=False)
        else:
            h_out = _run_ut_step_dense(engine, adapter, h_in, pos)
        history = [h_out] + history

    logits = F.linear(history[0], engine.lm_head_w).float()
    return (logits, weights_by_u) if collect_weights else logits


@contextlib.contextmanager
def merged_lora_weights(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None):
    """Temporarily merge shared LoRA deltas into frozen engine weights for inference."""
    if adapter is None or adapter.loras is None:
        yield adapter
        return
    saved_layers = []
    saved_loras = adapter.loras
    try:
        with torch.no_grad():
            for li, lr in enumerate(saved_loras):
                w = engine.layers[li]
                orig = {}
                for name in ('q', 'k', 'v', 'o', 'gate', 'up', 'down'):
                    orig[name] = w[name]
                    delta_w = lr.B[name].float() @ lr.A[name].float()
                    w[name] = (w[name].float() + delta_w).to(w[name].dtype)
                saved_layers.append(orig)
        adapter.loras = None
        yield adapter
    finally:
        for li, orig in enumerate(saved_layers):
            engine.layers[li].update(orig)
        adapter.loras = saved_loras


@torch.inference_mode()
def generate_adapted_k(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None,
                       prompts: list[str], *, num_loops: int, max_new_tokens: int,
                       stop_marker: str, trace_logits: list | None = None,
                       fixed_tokens: list[int] | None = None) -> list[dict]:
    """Batched greedy decode for adapted Ouro at arbitrary loop depth K."""
    inp, pos, pad_t, p_lens_t, max_p = engine._prepare_left_padded(prompts)
    b = len(prompts)
    cap = max_p + max_new_tokens + 2
    k_bank = torch.empty((engine.num_layers, num_loops, b, engine.num_kv_heads, cap, engine.head_dim),
                         dtype=engine.dtype, device=engine.device)
    v_bank = torch.empty_like(k_bank)

    k_idx = torch.arange(max_p, device=engine.device).view(1, 1, 1, max_p)
    q_idx = torch.arange(max_p, device=engine.device).view(1, 1, max_p, 1)
    prefill_mask = (k_idx <= q_idx) & ((k_idx >= pad_t[:, None, None, None]) | (k_idx == q_idx))

    h0 = F.embedding(inp, engine.embed_w)
    history = [rms_norm(h0, engine.norm_w, engine.rms_eps)]
    for u in range(num_loops):
        if u == 0:
            h = h0
        elif adapter is not None and adapter.interface is not None:
            h = adapter.interface(history)
        else:
            h = history[0]
        for li in range(engine.num_layers):
            q, k, v = _project_qkv_adapted(engine, adapter, li, h, pos)
            k_bank[li, u, :, :, :max_p, :] = k
            v_bank[li, u, :, :, :max_p, :] = v
            attn = _sdpa(engine, q, k, v, attn_mask=prefill_mask)
            h = _finish_layer_adapted(engine, adapter, li, h, attn)
        history = [rms_norm(h, engine.norm_w, engine.rms_eps)] + history

    logits0 = F.linear(history[0][:, -1], engine.lm_head_w).float()
    if trace_logits is not None:
        trace_logits.append(logits0.detach().clone())
    next_tok = (torch.full((b,), fixed_tokens[0], dtype=torch.long, device=engine.device)
                if fixed_tokens is not None else logits0.argmax(dim=-1))

    gen_lists = [[] for _ in range(b)]
    done = [False] * b
    for bi, t0 in enumerate(next_tok.tolist()):
        gen_lists[bi].append(t0)
        if fixed_tokens is None and t0 == engine.eos_id:
            done[bi] = True

    steps = len(fixed_tokens) if fixed_tokens is not None else max_new_tokens
    for step in range(1, steps):
        if fixed_tokens is None and all(done):
            break
        col = max_p + step - 1
        cur_pos = p_lens_t + step - 1
        cols = torch.arange(col + 1, device=engine.device).view(1, 1, 1, col + 1)
        mask = cols >= pad_t[:, None, None, None]
        ht0 = F.embedding(next_tok[:, None], engine.embed_w)
        pt = cur_pos[:, None]
        h_hist = [rms_norm(ht0, engine.norm_w, engine.rms_eps)]
        for u in range(num_loops):
            if u == 0:
                ht = ht0
            elif adapter is not None and adapter.interface is not None:
                ht = adapter.interface(h_hist)
            else:
                ht = h_hist[0]
            for li in range(engine.num_layers):
                q, k, v = _project_qkv_adapted(engine, adapter, li, ht, pt)
                k_bank[li, u, :, :, col:col + 1, :] = k
                v_bank[li, u, :, :, col:col + 1, :] = v
                attn = _sdpa(engine, q, k_bank[li, u, :, :, :col + 1, :], v_bank[li, u, :, :, :col + 1, :],
                             attn_mask=mask)
                ht = _finish_layer_adapted(engine, adapter, li, ht, attn)
            h_hist = [rms_norm(ht, engine.norm_w, engine.rms_eps)] + h_hist
        logits_s = F.linear(h_hist[0][:, 0], engine.lm_head_w).float()
        if trace_logits is not None:
            trace_logits.append(logits_s.detach().clone())
        next_tok = (torch.full((b,), fixed_tokens[step], dtype=torch.long, device=engine.device)
                    if fixed_tokens is not None else logits_s.argmax(dim=-1))
        for bi, tid in enumerate(next_tok.tolist()):
            if done[bi]:
                continue
            gen_lists[bi].append(tid)
            if fixed_tokens is None:
                if tid == engine.eos_id:
                    done[bi] = True
                elif step >= 8 and (step % 4 == 0 or tid in (198, 271, 628)):
                    txt = engine.tok.decode(gen_lists[bi], skip_special_tokens=True)
                    if stop_marker in txt or ('\n' + stop_marker) in txt:
                        done[bi] = True

    del k_bank, v_bank
    outputs = []
    for bi in range(b):
        txt = engine.tok.decode(gen_lists[bi], skip_special_tokens=True)
        txt = txt.split(stop_marker)[0].strip()
        outputs.append(dict(output=txt, tokens=len(gen_lists[bi]), stopped=done[bi]))
    return outputs


def collate_batch(items: list[dict], pad_id: int, device: torch.device):
    seqs = [r['prompt_ids'] + r['sol_ids'] for r in items]
    max_t = max(len(s) for s in seqs)
    b = len(items)
    inp = torch.full((b, max_t), pad_id, dtype=torch.long, device=device)
    labels = torch.full((b, max_t), -100, dtype=torch.long, device=device)
    for bi, (r, s) in enumerate(zip(items, seqs)):
        n = len(s)
        p_len = len(r['prompt_ids'])
        inp[bi, :n] = torch.tensor(s, dtype=torch.long, device=device)
        labels[bi, p_len:n] = torch.tensor(r['sol_ids'], dtype=torch.long, device=device)
    return inp, labels


def answer_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    n_tok = int(valid.sum().item())
    loss = F.cross_entropy(shift_logits[valid], shift_labels[valid], reduction='mean')
    return loss, n_tok


@torch.inference_mode()
def eval_dev_nll(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter | None,
                 dev_items: list[dict], depths: tuple[int, ...], bs: int = 16) -> dict:
    per_k = {}
    for k in depths:
        tot_loss, tot_toks = 0.0, 0
        for start in range(0, len(dev_items), bs):
            inp, labels = collate_batch(dev_items[start:start + bs], engine.eos_id, engine.device)
            logits = forward_train_dense(engine, adapter, inp, num_loops=k, use_checkpoint=False)
            loss, n_tok = answer_nll(logits, labels)
            tot_loss += float(loss.item()) * n_tok
            tot_toks += n_tok
        per_k[f'K{k}'] = tot_loss / max(1, tot_toks)
    per_k['mean'] = float(np.mean([per_k[f'K{k}'] for k in depths]))
    return per_k


@torch.inference_mode()
def collect_attention_telemetry(engine: OuroBatchEngine, adapter: OuroBoundaryAdapter,
                                dev_items: list[dict], depths=(4, 6, 8), n_items: int = 48) -> dict:
    if adapter.interface_kind not in ('attnres', 'static_mix'):
        return {}
    sub = dev_items[:n_items]
    uniq_ids = {tid for r in sub for tid in (r['prompt_ids'] + r['sol_ids'])}
    digit_ids = {tid for tid in uniq_ids if any(ch.isdigit() for ch in engine.tok.decode([tid]))}
    out = {}
    for k in depths:
        stats = {grp: dict(w_prev=[], w_h1=[], w_h0=[], entropy=[]) for grp in ('prompt', 'solution', 'digit', 'non_digit')}
        for r in sub:
            inp, _ = collate_batch([r], engine.eos_id, engine.device)
            _, weights_by_u = forward_train_dense(engine, adapter, inp, num_loops=k, use_checkpoint=False, collect_weights=True)
            w = weights_by_u[k - 1][0]
            p_len = len(r['prompt_ids'])
            ids = inp[0].tolist()
            is_dig = torch.tensor([tid in digit_ids for tid in ids], dtype=torch.bool, device=w.device)
            ent = -(w * (w.clamp_min(1e-8)).log()).sum(dim=-1)
            masks = dict(
                prompt=torch.arange(len(ids), device=w.device) < p_len,
                solution=torch.arange(len(ids), device=w.device) >= p_len,
                digit=is_dig,
                non_digit=~is_dig,
            )
            for grp, msk in masks.items():
                if int(msk.sum()) == 0:
                    continue
                wg = w[msk]
                stats[grp]['w_prev'].append(float(wg[:, 0].mean()))
                stats[grp]['w_h1'].append(float(wg[:, -2].mean()))
                stats[grp]['w_h0'].append(float(wg[:, -1].mean()))
                stats[grp]['entropy'].append(float(ent[msk].mean()))
        out[f'K{k}'] = {grp: {m: float(np.mean(v)) for m, v in d.items() if v} for grp, d in stats.items()}
    return out


def set_lr(optimizer: torch.optim.Optimizer, step: int, total_steps: int, warmup_steps: int):
    if step < warmup_steps:
        mult = float(step + 1) / max(1, warmup_steps)
    else:
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    for pg in optimizer.param_groups:
        pg['lr'] = pg['base_lr'] * mult


def eval_batch_size(bench: str, k: int, engine: OuroBatchEngine) -> int:
    total_gib = torch.cuda.get_device_properties(engine.device).total_memory / (1024 ** 3)
    kv_scale = (24 * 16) / max(1, engine.num_layers * engine.num_kv_heads)
    if total_gib >= 120.0:
        base = {2: 64, 4: 44, 6: 32, 8: 24} if bench == 'math500' else {2: 144, 4: 88, 6: 64, 8: 48}
    else:
        base = {2: 48, 4: 28, 6: 20, 8: 16} if bench == 'math500' else {2: 96, 4: 56, 6: 44, 8: 32}
    raw = base[min(base, key=lambda x: abs(x - k))]
    return max(4, int(raw * min(1.0, kv_scale)))


def train_one(engine: OuroBatchEngine, arm: str, seed: int, train_items: list[dict],
              dev_items: list[dict], out_dir: Path, protocol: dict,
              steps_override: int | None = None, checks_override: tuple[int, ...] | None = None) -> dict:
    run_dir = out_dir / 'runs' / f'{arm}_seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / 'TRAIN_META.json'
    ckpt_path = run_dir / 'selected.pt'
    if meta_path.exists() and (arm == 'stock' or ckpt_path.exists()):
        return read(meta_path)

    steps = int(steps_override if steps_override is not None else protocol['steps'])
    checks = tuple(checks_override if checks_override is not None else protocol['checks'])
    warmup_steps = int(protocol['warmup_steps'])
    train_depths = tuple(protocol['train_depths'])
    dev_depths = tuple(protocol['dev_depths'])
    eff_batch = int(protocol['effective_batch'])
    micro_per_depth = int(protocol['micro_per_depth'])

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    adapter = OuroBoundaryAdapter(engine, arm, protocol)

    if arm == 'stock':
        t0 = time.monotonic()
        dev0 = eval_dev_nll(engine, None, dev_items, dev_depths)
        meta = dict(arm=arm, seed=seed, params=0, selected_step=0, dev_curves={'0': dev0},
                    train_seconds=0.0, dev_seconds=time.monotonic() - t0, peak_mib=0.0,
                    summary={}, attention_telemetry={})
        write(meta_path, meta)
        return meta

    groups = adapter.param_groups()
    for g in groups:
        g['base_lr'] = g['lr']
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    order = list(train_items)
    rng.shuffle(order)
    cursor = 0

    def next_slice(n: int) -> list[dict]:
        nonlocal cursor, order
        out = []
        while len(out) < n:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            take = min(n - len(out), len(order) - cursor)
            out.extend(order[cursor:cursor + take])
            cursor += take
        return out

    dev_curves = {}
    best_step = 0
    best_nll = float('inf')
    best_state = None
    dev_seconds = 0.0
    train_seconds = 0.0
    torch.cuda.reset_peak_memory_stats(engine.device)

    per_depth_micros = eff_batch // (len(train_depths) * micro_per_depth)
    n_micro = len(train_depths) * per_depth_micros

    for step in range(steps + 1):
        if step in checks:
            td = time.monotonic()
            dev_res = eval_dev_nll(engine, adapter, dev_items, dev_depths)
            dev_seconds += time.monotonic() - td
            dev_curves[str(step)] = dev_res
            print(f'[train {arm} s{seed}] step={step:3d} dev={dev_res} iface={adapter.summary()}', flush=True)
            if dev_res['mean'] < best_nll:
                best_nll = dev_res['mean']
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
        if step == steps:
            break
        t_step = time.monotonic()
        set_lr(opt, step, steps, warmup_steps)
        opt.zero_grad(set_to_none=True)
        for k in train_depths:
            for _ in range(per_depth_micros):
                mb = next_slice(micro_per_depth)
                inp, labels = collate_batch(mb, engine.eos_id, engine.device)
                logits = forward_train_dense(engine, adapter, inp, num_loops=k, use_checkpoint=True)
                loss, _ = answer_nll(logits, labels)
                (loss / n_micro).backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        train_seconds += time.monotonic() - t_step

    peak_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
    adapter.load_state_dict({k: v.to(engine.device) for k, v in best_state.items()})
    torch.save(best_state, ckpt_path)
    telemetry = collect_attention_telemetry(engine, adapter, dev_items, depths=dev_depths)
    meta = dict(
        arm=arm, seed=seed, params=adapter.param_count(), selected_step=best_step,
        selected_dev_nll=best_nll, dev_curves=dev_curves, train_seconds=train_seconds,
        dev_seconds=dev_seconds, peak_mib=peak_mib, summary=adapter.summary(),
        attention_telemetry=telemetry,
    )
    write(meta_path, meta)
    del adapter, opt
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def eval_arm_seed(engine: OuroBatchEngine, arm: str, seed: int, datasets: dict[str, list[dict]],
                  out_dir: Path, protocol: dict, benchmarks: list[str] | None = None,
                  depths: tuple[int, ...] | None = None, limit: int | None = None) -> dict:
    run_dir = out_dir / 'runs' / f'{arm}_seed{seed}'
    eval_path = run_dir / 'EVAL.json'
    if eval_path.exists():
        return read(eval_path)

    benchmarks = list(benchmarks if benchmarks is not None else protocol['benchmarks'])
    depths = tuple(depths if depths is not None else protocol['eval_depths'])

    adapter = None
    if arm != 'stock':
        adapter = OuroBoundaryAdapter(engine, arm, protocol)
        state = torch.load(run_dir / 'selected.pt', map_location=engine.device, weights_only=True)
        adapter.load_state_dict(state)
        adapter.eval()

    results = {}
    t_all = time.monotonic()
    with merged_lora_weights(engine, adapter):
        for bench in benchmarks:
            items = datasets[bench][:limit] if limit is not None else datasets[bench]
            results[bench] = {}
            for k in depths:
                rec_path = run_dir / f'{bench}.k{k}.jsonl'
                if rec_path.exists() and len(rows(rec_path)) == len(items):
                    records = rows(rec_path)
                    elapsed = 0.0
                    peak_mib = 0.0
                    bs = eval_batch_size(bench, k, engine)
                else:
                    bs = min(eval_batch_size(bench, k, engine), max(1, len(items)))
                    order_idx = sorted(range(len(items)), key=lambda idx: len(items[idx]['prompt']))
                    ordered_items = [items[idx] for idx in order_idx]
                    torch.cuda.reset_peak_memory_stats(engine.device)
                    t0 = time.monotonic()
                    ordered_records = []
                    for start in range(0, len(ordered_items), bs):
                        chunk = ordered_items[start:start + bs]
                        gens = generate_adapted_k(
                            engine, adapter, [r['prompt'] for r in chunk],
                            num_loops=k, max_new_tokens=chunk[0]['max_new'], stop_marker=chunk[0]['stop'],
                        )
                        for row, gen in zip(chunk, gens):
                            if bench == 'math500':
                                ok, method = grade_math(row['gold'], gen['output'])
                                pred = last_box(gen['output'])
                            else:
                                pred = extract_last_number(gen['output'])
                                ok = (pred is not None and pred == row['gold'])
                                method = 'last_number'
                            ordered_records.append(dict(
                                id=row['id'], gold=row['gold'], pred=pred, correct=ok, grade=method,
                                tokens=gen['tokens'], stopped=gen['stopped'], output=gen['output'],
                            ))
                    records = [None] * len(items)
                    for orig_i, rec in zip(order_idx, ordered_records):
                        records[orig_i] = rec
                    elapsed = time.monotonic() - t0
                    peak_mib = torch.cuda.max_memory_allocated(engine.device) / (1024 ** 2)
                    jsonl(rec_path, records)
                acc = 100.0 * sum(r['correct'] for r in records) / len(records)
                capped = sum(not r['stopped'] for r in records)
                results[bench][f'K{k}'] = dict(
                    total=len(records), correct=sum(r['correct'] for r in records), acc_pp=acc,
                    capped=capped, mean_tokens=float(np.mean([r['tokens'] for r in records])),
                    batch_size=bs, seconds=elapsed, peak_mib=peak_mib,
                )
                print(f'[eval {arm} s{seed}] {bench:8s} K={k} bs={bs}: {sum(r["correct"] for r in records)}/{len(records)} '
                      f'({acc:.2f}%) capped={capped} time={elapsed:.1f}s peak={peak_mib:.0f}MiB', flush=True)
                gc.collect()
                torch.cuda.empty_cache()

    out = dict(status='COMPLETE', arm=arm, seed=seed, gpu=torch.cuda.get_device_name(engine.device),
               eval_seconds=time.monotonic() - t_all, results=results)
    write(eval_path, out)
    del adapter
    gc.collect()
    torch.cuda.empty_cache()
    return out


def paired_bootstrap(left: list[int], right: list[int], draws: int = 5000, seed: int = 42) -> dict:
    a = np.array(left, dtype=np.int8)
    b = np.array(right, dtype=np.int8)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(d), size=(draws, len(d)))
    means = d[idx].mean(axis=1) * 100.0
    return dict(
        n=len(d), delta_pp=float(d.mean() * 100.0),
        ci95_pp=[float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        improved=int((d > 0).sum()), regressed=int((d < 0).sum()),
    )


def run_smoke(model_dir: Path, out_dir: Path, protocol: dict, regime: str):
    device = torch.device('cuda:0')
    engine = OuroBatchEngine(model_dir, device)
    train_items, dev_items = build_train_dev_splits(
        engine.tok, train_per_source=protocol['train_per_source'],
        dev_per_source=protocol['dev_per_source'], max_tokens=protocol['max_train_tokens'],
        seed=protocol['split_seed'],
    )
    datasets = load_eval_datasets()
    print(f'[smoke] gpu={torch.cuda.get_device_name(device)} splits: train={len(train_items)} dev={len(dev_items)} '
          f'tests={{gsm8k:{len(datasets["gsm8k"])}, svamp:{len(datasets["svamp"])}, math500:{len(datasets["math500"])}}}',
          flush=True)

    # 1. Right-padded batch parity (is_causal=True vs single unpadded sequence)
    b_inp, _ = collate_batch(train_items[:4], engine.eos_id, device)
    s_inp, s_lab = collate_batch([train_items[0]], engine.eos_id, device)
    with torch.inference_mode():
        b_log = forward_train_dense(engine, None, b_inp, num_loops=4, use_checkpoint=False)[0, :s_inp.shape[1]]
        s_log = forward_train_dense(engine, None, s_inp, num_loops=4, use_checkpoint=False)[0]
        pad_mean_tv = float(((b_log.softmax(-1) - s_log.softmax(-1)).abs().sum(-1) / 2).mean())
        nll_b, _ = answer_nll(b_log.unsqueeze(0), s_lab)
        nll_s, _ = answer_nll(s_log.unsqueeze(0), s_lab)
        pad_nll_diff = abs(float(nll_b) - float(nll_s))
        assert pad_mean_tv < 0.03 and pad_nll_diff < 0.02, f'Right-pad mismatch: mean_tv={pad_mean_tv} nll={pad_nll_diff}'

    # 2. Step-0 identity, cached vs dense parity, and merged vs unmerged LoRA parity
    sample_prompt = datasets['gsm8k'][0]['prompt']
    cont = engine.tok.encode(' First, we add 2 and 3 to get 5. The answer is 5.', add_special_tokens=False)[:8]
    p_ids = engine.tok.encode(sample_prompt, add_special_tokens=False)
    full_t = torch.tensor([p_ids + cont[:-1]], dtype=torch.long, device=device)
    with torch.inference_mode():
        ref_dense = forward_train_dense(engine, None, full_t, num_loops=6, use_checkpoint=False)[0, -len(cont):]

    parity = {'right_pad_mean_tv': pad_mean_tv, 'right_pad_nll_diff': pad_nll_diff}
    check_arms = ('lora_r8_reinject', 'lora_r8_static', 'lora_r8_attnres') if regime == 'lora' else ('reinject', 'static_mix', 'attnres')
    for arm in check_arms:
        adapter = OuroBoundaryAdapter(engine, arm, protocol)
        with torch.inference_mode():
            got0 = forward_train_dense(engine, adapter, full_t, num_loops=6, use_checkpoint=False)[0, -len(cont):]
            max_diff0 = float((got0 - ref_dense).abs().max())
            assert max_diff0 == 0.0, f'Step-0 identity violated for {arm}: {max_diff0}'
            if adapter.interface is not None:
                for name, p in adapter.interface.named_parameters():
                    if name in ('gate', 'g_h0', 'g_h1'):
                        p.fill_(0.35)
            got_nz = forward_train_dense(engine, adapter, full_t, num_loops=6, use_checkpoint=False)[0, -len(cont):]
            tr = []
            generate_adapted_k(engine, adapter, [sample_prompt], num_loops=6, max_new_tokens=len(cont),
                               stop_marker='\nQuestion:', trace_logits=tr, fixed_tokens=cont)
            tv = (got_nz.softmax(-1) - torch.stack([x[0] for x in tr]).softmax(-1)).abs().sum(-1) / 2
            mean_tv, max_tv = float(tv.mean()), float(tv.max())
            assert mean_tv < 0.05 and max_tv < 0.25, f'Cached mismatch for {arm}: mean_tv={mean_tv} max_tv={max_tv}'
            entry = dict(step0_max_diff=max_diff0, nonzero_cache_mean_tv=mean_tv,
                         nonzero_cache_max_tv=max_tv, params=adapter.param_count())
            if adapter.loras is not None and arm == 'lora_r8_attnres':
                for lr in adapter.loras:
                    for bp in lr.B.values():
                        bp.normal_(0.0, 0.01)
                tr_u, tr_m = [], []
                generate_adapted_k(engine, adapter, [sample_prompt], num_loops=6, max_new_tokens=len(cont),
                                   stop_marker='\nQuestion:', trace_logits=tr_u, fixed_tokens=cont)
                with merged_lora_weights(engine, adapter):
                    generate_adapted_k(engine, adapter, [sample_prompt], num_loops=6, max_new_tokens=len(cont),
                                       stop_marker='\nQuestion:', trace_logits=tr_m, fixed_tokens=cont)
                mtv = (torch.stack([x[0] for x in tr_u]).softmax(-1) - torch.stack([x[0] for x in tr_m]).softmax(-1)).abs().sum(-1) / 2
                assert float(mtv.mean()) < 0.03 and float(mtv.max()) < 0.12, f'Merged LoRA mismatch: {float(mtv.mean())} / {float(mtv.max())}'
                entry['merged_lora_mean_tv'] = float(mtv.mean())
                entry['merged_lora_max_tv'] = float(mtv.max())
            parity[arm] = entry
        del adapter
        torch.cuda.empty_cache()
    print(f'[smoke] parity PASS: {parity}', flush=True)

    # 3. 2-step gradient flow check across every trainable tensor
    grad_check = {}
    for arm in check_arms:
        adapter = OuroBoundaryAdapter(engine, arm, protocol)
        opt = torch.optim.AdamW(adapter.param_groups(), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        for st in range(2):
            opt.zero_grad(set_to_none=True)
            for k in protocol['train_depths']:
                inp, lab = collate_batch(train_items[st * 2:st * 2 + 2], engine.eos_id, device)
                logits = forward_train_dense(engine, adapter, inp, num_loops=k, use_checkpoint=True)
                loss, _ = answer_nll(logits, lab)
                (loss / len(protocol['train_depths'])).backward()
            if st == 1:
                zero_g = [n for n, p in adapter.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
                assert not zero_g, f'Zero/missing grad after step 2 for {arm}: {zero_g[:10]}'
                grad_check[arm] = dict(n_tensors=sum(1 for _ in adapter.parameters()), zero_grads=0)
            opt.step()
        del adapter, opt
        torch.cuda.empty_cache()
    print(f'[smoke] grad_check PASS: {grad_check}', flush=True)

    # 4. Mini train + save/reload + merged eval timing smoke
    target_arm = 'lora_r8_attnres' if regime == 'lora' else 'attnres'
    t0 = time.monotonic()
    meta = train_one(engine, target_arm, int(protocol['seeds'][0]), train_items[:128], dev_items[:32],
                     out_dir, protocol, steps_override=4, checks_override=(0, 4))
    ev = eval_arm_seed(engine, target_arm, int(protocol['seeds'][0]), datasets, out_dir, protocol,
                       benchmarks=['gsm8k', 'math500'], depths=(4, 6, 8), limit=8)
    smoke_run = dict(
        arm=target_arm, params=meta['params'], selected_step=meta['selected_step'],
        step_seconds=meta['train_seconds'] / 4.0, peak_train_mib=meta['peak_mib'],
        dev_curves=meta['dev_curves'], iface=meta['summary'],
        eval_results=ev['results'], wall_seconds=time.monotonic() - t0,
    )
    out = dict(
        status='COMPLETE', parity_status='PASS', utc=utc(), regime=regime,
        gpu=torch.cuda.get_device_name(device), model=str(model_dir),
        parity=parity, grad_check=grad_check, smoke_run=smoke_run,
    )
    write(out_dir / 'SMOKE.json', out)
    print(f'[smoke] COMPLETE -> {out_dir / "SMOKE.json"}', flush=True)
    return out
