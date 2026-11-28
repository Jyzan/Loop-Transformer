"""Pure-PyTorch implementation of NVIDIA Dory1.0-4B with decoupled K/V cache and Loop-Behind scheduling.

Matches NVIDIA's vLLM PR #60149 (vllm/model_executor/models/dory.py, commit 876edc97) while exposing
per-layer, per-loop separate K and V caches for training-free Loop-Behind diagnostics and decoding.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open


EPS = 1e-6


def justnorm(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).sum(dim=dim, keepdim=True) + EPS)
    return y.to(x.dtype)


def slerp_alpha(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float) -> torch.Tensor:
    ya, yb = justnorm(a).float(), justnorm(b).float()
    lr = (alpha.float() * alpha_scale).abs()
    return justnorm(ya + lr * (yb - ya)).to(a.dtype)


def build_rope_cache(max_pos: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX-style rotary embedding. x: (B, T, H, D), cos/sin: (B, T, 1, D)."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


def make_causal_mask(q_pos: torch.Tensor, k_len: int, window: int | None, device: torch.device) -> torch.Tensor:
    """Boolean mask (B, 1, T_q, k_len) where True means attend."""
    k_pos = torch.arange(k_len, device=device).view(1, 1, 1, k_len)
    qp = q_pos[:, None, :, None]
    mask = k_pos <= qp
    if window is not None:
        mask = mask & (k_pos > qp - window)
    return mask


class SeparateKVCache:
    """Stores separate K and V buffers keyed by (layer_idx, slot) with in-place write support."""

    def __init__(self, batch: int, capacity: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device):
        self.batch = batch
        self.capacity = capacity
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.k_slots: dict[tuple[int, int], torch.Tensor] = {}
        self.v_slots: dict[tuple[int, int], torch.Tensor] = {}

    def _ensure(self, table: dict, key: tuple[int, int]) -> torch.Tensor:
        buf = table.get(key)
        if buf is None:
            buf = torch.empty((self.batch, self.num_kv_heads, self.capacity, self.head_dim),
                              dtype=self.dtype, device=self.device)
            table[key] = buf
        return buf

    def write(self, layer_idx: int, slot: int, positions: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              write_k: bool = True, write_v: bool = True):
        """positions: (T,) or (B, T) long indices. k, v: (B, H_kv, T, D)."""
        if positions.ndim == 1:
            if write_k:
                buf = self._ensure(self.k_slots, (layer_idx, slot))
                buf[:, :, positions, :] = k
            if write_v:
                buf = self._ensure(self.v_slots, (layer_idx, slot))
                buf[:, :, positions, :] = v
        else:
            b_idx = torch.arange(self.batch, device=self.device)[:, None]
            if write_k:
                buf = self._ensure(self.k_slots, (layer_idx, slot))
                for bi in range(self.batch):
                    buf[bi, :, positions[bi], :] = k[bi]
            if write_v:
                buf = self._ensure(self.v_slots, (layer_idx, slot))
                for bi in range(self.batch):
                    buf[bi, :, positions[bi], :] = v[bi]

    def read(self, layer_idx: int, k_slot: int, v_slot: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.k_slots[(layer_idx, k_slot)][:, :, :length, :],
            self.v_slots[(layer_idx, v_slot)][:, :, :length, :],
        )


class DoryAttentionLayer(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.is_sliding = self.layer_type == 'sliding_attention'
        self.window = cfg.sliding_window if self.is_sliding else None
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        std = cfg.initializer_range
        self._alpha_scale = cfg.ngpt_alpha_init / std
        self._sqk_factor = math.sqrt(self.head_dim) / std
        g0 = cfg.attention_output_gate_logit_scale_init
        if g0 is None:
            g0 = math.sqrt(cfg.hidden_size)
        self._s_gate_factor = math.sqrt(g0) / std

        self.q_proj = nn.Linear(self.hidden_size, self.q_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_size, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.q_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False)
        self.sqk = nn.Parameter(torch.empty(self.q_size))
        self.s_gate = nn.Parameter(torch.empty(self.q_size))
        self.attn_alpha = nn.Parameter(torch.empty(self.hidden_size))

    def project_qkvg(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim)
        gate = self.g_proj(hidden_states)

        q = apply_neox_rope(q, cos, sin)
        k = apply_neox_rope(k, cos, sin)

        sqk = (self.sqk.float() * self._sqk_factor).view(1, 1, self.num_heads, self.head_dim)
        q = (sqk.square() * justnorm(q).float()).to(q.dtype)
        k = justnorm(k)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), gate

    def finish(self, residual: torch.Tensor, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        b, _, t, _ = attn_out.shape
        out = attn_out.transpose(1, 2).contiguous().view(b, t, self.q_size)
        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = (out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype)
        out = justnorm(out)
        out = self.o_proj(out)
        return slerp_alpha(residual, out, self.attn_alpha, self._alpha_scale)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale, is_causal=(mask is None))


class DoryMLPLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.ffn = cfg.intermediate_size
        self._alpha_scale = cfg.ngpt_alpha_init / cfg.initializer_range
        self._suv_factor = math.sqrt(cfg.hidden_size)

        self.gate_proj = nn.Linear(self.hidden_size, self.ffn, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.ffn, bias=False)
        self.down_proj = nn.Linear(self.ffn, self.hidden_size, bias=False)
        self.suv_gate = nn.Parameter(torch.empty(self.ffn))
        self.suv_up = nn.Parameter(torch.empty(self.ffn))
        self.mlp_alpha = nn.Parameter(torch.empty(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        g = (self.gate_proj(hidden_states).float() * (self.suv_gate.float() * self._suv_factor)).to(hidden_states.dtype)
        u = (self.up_proj(hidden_states).float() * (self.suv_up.float() * self._suv_factor)).to(hidden_states.dtype)
        m = (F.silu(g.float()) * u.float()).to(hidden_states.dtype)
        m = justnorm(m)
        out = self.down_proj(m)
        return slerp_alpha(hidden_states, out, self.mlp_alpha, self._alpha_scale)


class DoryEngine(nn.Module):
    """Pure-PyTorch Dory1.0-4B engine with full KV & Loop-Behind hooks."""

    def __init__(self, model_dir: str | Path, device: torch.device | str = 'cuda:0',
                 max_rope_pos: int = 32768, dtype=torch.bfloat16):
        super().__init__()
        model_dir = Path(model_dir)
        raw_cfg = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
        self.cfg = SimpleNamespace(**raw_cfg)
        self.device = torch.device(device)
        self.dtype = dtype

        self.n_in = self.cfg.n_input_layers
        self.n_rec = self.cfg.n_recurrent_layers
        self.n_out = self.cfg.n_output_layers
        assert self.n_in + self.n_rec + self.n_out == self.cfg.num_hidden_layers == 72

        self.embeddings = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList([
            DoryMLPLayer(self.cfg) if self.cfg.layer_types[i] == 'mlp' else DoryAttentionLayer(self.cfg, i)
            for i in range(self.cfg.num_hidden_layers)
        ])
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)
        self.lm_head_logit_scale = nn.Parameter(torch.empty(self.cfg.vocab_size))

        self.rec_attn_indices = [i for i in range(self.n_in, self.n_in + self.n_rec) if self.cfg.layer_types[i] != 'mlp']
        self.rec_swa_indices = [i for i in self.rec_attn_indices if self.cfg.layer_types[i] == 'sliding_attention']
        self.rec_full_indices = [i for i in self.rec_attn_indices if self.cfg.layer_types[i] == 'full_attention']

        self._load_safetensors(model_dir / 'model.safetensors')
        self.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)

        self.rope = {
            'sliding_attention': build_rope_cache(
                max_rope_pos, self.cfg.head_dim, self.cfg.rope_parameters['sliding_attention']['rope_theta'], self.device
            ),
            'full_attention': build_rope_cache(
                max_rope_pos, self.cfg.head_dim, self.cfg.rope_parameters['full_attention']['rope_theta'], self.device
            ),
        }

    def _load_safetensors(self, path: Path):
        loaded = 0
        with safe_open(str(path), framework='pt', device='cpu') as f:
            keys = set(f.keys())
            with torch.no_grad():
                self.embeddings.weight.copy_(f.get_tensor('backbone.embeddings.weight'))
                self.lm_head.weight.copy_(f.get_tensor('lm_head.weight'))
                self.lm_head_logit_scale.copy_(f.get_tensor('lm_head.logit_scale'))
                loaded += 3
                for i, layer in enumerate(self.layers):
                    prefix = f'backbone.layers.{i}'
                    if isinstance(layer, DoryAttentionLayer):
                        layer.q_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.q_proj.weight'))
                        layer.k_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.k_proj.weight'))
                        layer.v_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.v_proj.weight'))
                        layer.g_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.g_proj.weight'))
                        layer.o_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.o_proj.weight'))
                        layer.sqk.copy_(f.get_tensor(f'{prefix}.mixer.sqk'))
                        layer.s_gate.copy_(f.get_tensor(f'{prefix}.mixer.s_gate'))
                        layer.attn_alpha.copy_(f.get_tensor(f'{prefix}.attn_alpha'))
                        loaded += 8
                    else:
                        layer.gate_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.gate_proj.weight'))
                        layer.up_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.up_proj.weight'))
                        layer.down_proj.weight.copy_(f.get_tensor(f'{prefix}.mixer.down_proj.weight'))
                        layer.suv_gate.copy_(f.get_tensor(f'{prefix}.mixer.suv_gate'))
                        layer.suv_up.copy_(f.get_tensor(f'{prefix}.mixer.suv_up'))
                        layer.mlp_alpha.copy_(f.get_tensor(f'{prefix}.mlp_alpha'))
                        loaded += 6
        assert loaded == len(keys), f'Loaded {loaded} tensors, expected {len(keys)}'

    def _get_rope(self, layer_type: str, positions: torch.Tensor):
        cos_tbl, sin_tbl = self.rope[layer_type]
        if positions.ndim == 1:
            return cos_tbl[positions][None, :, None, :], sin_tbl[positions][None, :, None, :]
        return cos_tbl[positions][:, :, None, :], sin_tbl[positions][:, :, None, :]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states).float()
        return logits * (self.lm_head_logit_scale.float() / self.cfg.initializer_range)

    @torch.inference_mode()
    def forward_dense(self, input_ids: torch.Tensor, num_loops: int = 2, capture_kv: bool = False):
        """Dense prefill forward pass for a single sequence or padded-free batch (B, T)."""
        b, t = input_ids.shape
        positions = torch.arange(t, device=self.device)
        pos_2d = positions[None, :].expand(b, t)
        masks = {
            'sliding_attention': make_causal_mask(pos_2d, t, self.cfg.sliding_window, self.device),
            'full_attention': make_causal_mask(pos_2d, t, None, self.device),
        }
        ropes = {lt: self._get_rope(lt, positions) for lt in ('sliding_attention', 'full_attention')}

        h = self.embeddings(input_ids)
        for i in range(self.n_in):
            layer = self.layers[i]
            if isinstance(layer, DoryAttentionLayer):
                q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                h = layer.finish(h, layer.attend(q, k, v, masks[layer.layer_type]), gate)
            else:
                h = layer(h)
        input_h = h

        captured = {} if capture_kv else None
        state = input_h
        for loop_idx in range(num_loops):
            h = justnorm(state + input_h)
            for i in range(self.n_in, self.n_in + self.n_rec):
                layer = self.layers[i]
                if isinstance(layer, DoryAttentionLayer):
                    q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                    if capture_kv:
                        captured[(i, loop_idx)] = (k.detach(), v.detach())
                    h = layer.finish(h, layer.attend(q, k, v, masks[layer.layer_type]), gate)
                else:
                    h = layer(h)
            state = justnorm(h)

        h = state
        for i in range(self.n_in + self.n_rec, self.cfg.num_hidden_layers):
            layer = self.layers[i]
            if isinstance(layer, DoryAttentionLayer):
                q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                h = layer.finish(h, layer.attend(q, k, v, masks[layer.layer_type]), gate)
            else:
                h = layer(h)

        logits = self.compute_logits(h)
        if capture_kv:
            return logits, captured, input_h
        return logits

    @torch.inference_mode()
    def run_input_block_cached(self, input_ids: torch.Tensor, positions: torch.Tensor, cache: SeparateKVCache, cache_len: int):
        b, t = input_ids.shape
        pos_2d = positions[None, :].expand(b, t) if positions.ndim == 1 else positions
        masks = {
            'sliding_attention': make_causal_mask(pos_2d, cache_len, self.cfg.sliding_window, self.device),
            'full_attention': make_causal_mask(pos_2d, cache_len, None, self.device),
        }
        ropes = {lt: self._get_rope(lt, positions) for lt in ('sliding_attention', 'full_attention')}
        h = self.embeddings(input_ids)
        for i in range(self.n_in):
            layer = self.layers[i]
            if isinstance(layer, DoryAttentionLayer):
                q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                cache.write(i, 0, positions, k, v)
                k_all, v_all = cache.read(i, 0, 0, cache_len)
                h = layer.finish(h, layer.attend(q, k_all, v_all, masks[layer.layer_type]), gate)
            else:
                h = layer(h)
        return h

    @torch.inference_mode()
    def run_recurrent_step_cached(
        self,
        state: torch.Tensor,
        input_h: torch.Tensor,
        positions: torch.Tensor,
        cache: SeparateKVCache,
        cache_len: int,
        write_slot: int,
        read_k_slot: int | dict[int, int],
        read_v_slot: int | dict[int, int],
        write_k_mask: dict[int, bool] | None = None,
        write_v_mask: dict[int, bool] | None = None,
    ) -> torch.Tensor:
        """Run one pass of the 40-layer recurrent block with full control over K/V read & write slots."""
        b, t, _ = state.shape
        pos_2d = positions[None, :].expand(b, t) if positions.ndim == 1 else positions
        masks = {
            'sliding_attention': make_causal_mask(pos_2d, cache_len, self.cfg.sliding_window, self.device),
            'full_attention': make_causal_mask(pos_2d, cache_len, None, self.device),
        }
        ropes = {lt: self._get_rope(lt, positions) for lt in ('sliding_attention', 'full_attention')}
        h = justnorm(state + input_h)
        for i in range(self.n_in, self.n_in + self.n_rec):
            layer = self.layers[i]
            if isinstance(layer, DoryAttentionLayer):
                q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                wk = True if write_k_mask is None else write_k_mask.get(i, True)
                wv = True if write_v_mask is None else write_v_mask.get(i, True)
                cache.write(i, write_slot, positions, k, v, write_k=wk, write_v=wv)
                ks = read_k_slot[i] if isinstance(read_k_slot, dict) else read_k_slot
                vs = read_v_slot[i] if isinstance(read_v_slot, dict) else read_v_slot
                k_all, v_all = cache.read(i, ks, vs, cache_len)
                # Ensure the current positions always attend to their own freshly computed K/V if slot differs.
                if ks != write_slot or vs != write_slot:
                    k_use = k_all.clone() if ks != write_slot else k_all
                    v_use = v_all.clone() if vs != write_slot else v_all
                    if ks != write_slot:
                        k_use[:, :, positions, :] = k
                    if vs != write_slot:
                        v_use[:, :, positions, :] = v
                else:
                    k_use, v_use = k_all, v_all
                h = layer.finish(h, layer.attend(q, k_use, v_use, masks[layer.layer_type]), gate)
            else:
                h = layer(h)
        return justnorm(h)

    @torch.inference_mode()
    def run_output_block_cached(self, state: torch.Tensor, positions: torch.Tensor, cache: SeparateKVCache,
                                cache_len: int, out_slot: int = 0) -> torch.Tensor:
        b, t, _ = state.shape
        pos_2d = positions[None, :].expand(b, t) if positions.ndim == 1 else positions
        masks = {
            'sliding_attention': make_causal_mask(pos_2d, cache_len, self.cfg.sliding_window, self.device),
            'full_attention': make_causal_mask(pos_2d, cache_len, None, self.device),
        }
        ropes = {lt: self._get_rope(lt, positions) for lt in ('sliding_attention', 'full_attention')}
        h = state
        for i in range(self.n_in + self.n_rec, self.cfg.num_hidden_layers):
            layer = self.layers[i]
            if isinstance(layer, DoryAttentionLayer):
                q, k, v, gate = layer.project_qkvg(h, *ropes[layer.layer_type])
                cache.write(i, out_slot, positions, k, v)
                k_all, v_all = cache.read(i, out_slot, out_slot, cache_len)
                h = layer.finish(h, layer.attend(q, k_all, v_all, masks[layer.layer_type]), gate)
            else:
                h = layer(h)
        return h

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        num_loops: int = 2,
        mode: str = 'native_last',
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        eos_ids: tuple[int, ...] = (2, 11),
        entropy_sync_thresh: float | None = None,
        margin_sync_thresh: float | None = None,
        key_freeze_layers: set[int] | None = None,
        sparse_drift_thresh: float | None = None,
        flush_recent: int = 0,
        refresh_output_block: bool = False,
    ) -> dict:
        """Autoregressive single-sequence generation supporting Native, LB, K/V-anchored LB, and Sync-Barrier LB.

        Modes:
          - 'native_per': Native L-loop decoding with per-loop KV cache.
          - 'native_last': Native L-loop decoding with last-loop KV cache (single slot 0).
          - 'lb': Exact Loop-Behind decoding (Algorithm 1, single slot 0, L-1 pending tokens).
        Optional training-free extensions on top of 'lb':
          - key_freeze_layers: set of recurrent attn layer indices where background loops do NOT overwrite K
            (preserving loop-1 K for Q^(1) alignment while still upgrading V to loop L).
          - flush_recent: number of most-recent pending tokens (up to L-2) to flush to depth L before reading out.
          - entropy_sync_thresh / margin_sync_thresh: if loop-1 readout entropy >= thresh (or top1-top2 prob margin <= thresh),
            flush all pending tokens to depth L and finish all L loops of the current token before emitting!
          - sparse_drift_thresh: skip background loops for token t if ||h^(1)_t - input_h_t||_2 < thresh.
        """
        assert mode in ('native_per', 'native_last', 'lb'), mode
        p_len = len(prompt_ids)
        cap = p_len + max_new_tokens + 4
        cache = SeparateKVCache(1, cap, self.cfg.num_key_value_heads, self.cfg.head_dim, self.dtype, self.device)
        rng = torch.Generator(device=self.device).manual_seed(seed)

        def sample_next(logits_1d: torch.Tensor) -> int:
            if temperature <= 0.0:
                return int(logits_1d.argmax().item())
            scaled = logits_1d / temperature
            probs = torch.softmax(scaled, dim=-1)
            if top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                remove = cdf - sorted_p > top_p
                sorted_p = sorted_p.masked_fill(remove, 0.0)
                sorted_p = sorted_p / sorted_p.sum()
                pick = torch.multinomial(sorted_p, 1, generator=rng)
                return int(sorted_idx[pick].item())
            return int(torch.multinomial(probs, 1, generator=rng).item())

        def dist_stats(logits_1d: torch.Tensor) -> tuple[float, float]:
            p = torch.softmax(logits_1d, dim=-1)
            ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
            top2 = torch.topk(p, 2).values
            margin = float((top2[0] - top2[1]).item())
            return ent, margin

        # Prefill prompt x_<t0 with full L loops (matches Algorithm 1 line 1).
        p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        p_pos = torch.arange(p_len, device=self.device)
        p_in = self.run_input_block_cached(p_tensor, p_pos, cache, p_len)

        p_state = p_in
        for li in range(num_loops):
            slot = li if mode == 'native_per' else 0
            wk = None
            if mode == 'lb' and li > 0 and key_freeze_layers:
                wk = {idx: (idx not in key_freeze_layers) for idx in self.rec_attn_indices}
            p_state = self.run_recurrent_step_cached(p_state, p_in, p_pos, cache, p_len,
                                                     write_slot=slot, read_k_slot=slot, read_v_slot=slot,
                                                     write_k_mask=wk)
        p_out = self.run_output_block_cached(p_state, p_pos, cache, p_len, out_slot=0)
        first_logits = self.compute_logits(p_out[0, -1])

        generated = []
        next_tok = sample_next(first_logits)
        generated.append(next_tok)
        if next_tok in eos_ids or max_new_tokens == 1:
            return dict(tokens=generated, eos=(next_tok in eos_ids), sync_triggers=0, skipped_bg=0, total_steps=1)

        # Pending buffer for LB: list of dicts {pos, state, input_h, completed_loops} ordered oldest -> newest.
        pending = []
        sync_triggers = 0
        skipped_bg = 0
        recurrent_calls = 0

        for step_idx in range(1, max_new_tokens):
            cur_pos = p_len + step_idx - 1
            cur_len = cur_pos + 1
            tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            pos_t = torch.tensor([cur_pos], dtype=torch.long, device=self.device)

            if mode in ('native_per', 'native_last'):
                in_h = self.run_input_block_cached(tok_tensor, pos_t, cache, cur_len)
                st = in_h
                for li in range(num_loops):
                    slot = li if mode == 'native_per' else 0
                    st = self.run_recurrent_step_cached(st, in_h, pos_t, cache, cur_len,
                                                        write_slot=slot, read_k_slot=slot, read_v_slot=slot)
                    recurrent_calls += 1
                out_h = self.run_output_block_cached(st, pos_t, cache, cur_len, out_slot=0)
                logits = self.compute_logits(out_h[0, 0])
            else:
                # Loop-Behind Decoding (Algorithm 1):
                # 1. Advance pending tokens by 1 loop in parallel (batched across pending positions + new token in real serving).
                #    Here we advance pending tokens sequentially oldest->newest (mathematically identical to Algorithm 1
                #    lines 4-6; verified in smoke test!).
                in_h = self.run_input_block_cached(tok_tensor, pos_t, cache, cur_len)
                wk_bg = ({idx: (idx not in key_freeze_layers) for idx in self.rec_attn_indices}
                         if key_freeze_layers else None)

                next_pending = []
                for item in pending:
                    p_idx = torch.tensor([item['pos']], dtype=torch.long, device=self.device)
                    item_len = item['pos'] + 1
                    item['state'] = self.run_recurrent_step_cached(
                        item['state'], item['input_h'], p_idx, cache, item_len,
                        write_slot=0, read_k_slot=0, read_v_slot=0, write_k_mask=wk_bg,
                    )
                    item['completed_loops'] += 1
                    recurrent_calls += 1
                    if item['completed_loops'] < num_loops:
                        next_pending.append(item)
                    elif refresh_output_block:
                        _ = self.run_output_block_cached(item['state'], p_idx, cache, item_len, out_slot=0)
                pending = next_pending

                # Optional fixed flush of the L-2 recent stale tokens before current token's loop 1.
                if flush_recent > 0 and pending:
                    to_flush = pending[-flush_recent:]
                    remaining = pending[:-flush_recent]
                    for item in to_flush:
                        p_idx = torch.tensor([item['pos']], dtype=torch.long, device=self.device)
                        item_len = item['pos'] + 1
                        while item['completed_loops'] < num_loops:
                            item['state'] = self.run_recurrent_step_cached(
                                item['state'], item['input_h'], p_idx, cache, item_len,
                                write_slot=0, read_k_slot=0, read_v_slot=0, write_k_mask=wk_bg,
                            )
                            item['completed_loops'] += 1
                            recurrent_calls += 1
                        if refresh_output_block:
                            _ = self.run_output_block_cached(item['state'], p_idx, cache, item_len, out_slot=0)
                    pending = remaining

                # 2. Run loop 1 of new token t (always writes loop-1 K and V).
                st = self.run_recurrent_step_cached(
                    in_h, in_h, pos_t, cache, cur_len, write_slot=0, read_k_slot=0, read_v_slot=0,
                )
                recurrent_calls += 1
                out_h = self.run_output_block_cached(st, pos_t, cache, cur_len, out_slot=0)
                logits = self.compute_logits(out_h[0, 0])

                # 3. Optional Entropy / Margin-Gated Sync Barrier:
                trigger_sync = False
                if (entropy_sync_thresh is not None or margin_sync_thresh is not None) and num_loops > 1:
                    ent, margin = dist_stats(logits)
                    if entropy_sync_thresh is not None and ent >= entropy_sync_thresh:
                        trigger_sync = True
                    if margin_sync_thresh is not None and margin <= margin_sync_thresh:
                        trigger_sync = True

                if trigger_sync:
                    sync_triggers += 1
                    # Flush any remaining pending tokens to full depth L.
                    for item in pending:
                        p_idx = torch.tensor([item['pos']], dtype=torch.long, device=self.device)
                        item_len = item['pos'] + 1
                        while item['completed_loops'] < num_loops:
                            item['state'] = self.run_recurrent_step_cached(
                                item['state'], item['input_h'], p_idx, cache, item_len,
                                write_slot=0, read_k_slot=0, read_v_slot=0, write_k_mask=wk_bg,
                            )
                            item['completed_loops'] += 1
                            recurrent_calls += 1
                        if refresh_output_block:
                            _ = self.run_output_block_cached(item['state'], p_idx, cache, item_len, out_slot=0)
                    pending = []
                    # Finish loops 2..L of current token t and recompute output block at position cur_pos.
                    for _ in range(1, num_loops):
                        st = self.run_recurrent_step_cached(
                            st, in_h, pos_t, cache, cur_len, write_slot=0, read_k_slot=0, read_v_slot=0,
                            write_k_mask=wk_bg,
                        )
                        recurrent_calls += 1
                    out_h = self.run_output_block_cached(st, pos_t, cache, cur_len, out_slot=0)
                    logits = self.compute_logits(out_h[0, 0])
                elif num_loops > 1:
                    # Optional sparse background skipping based on loop-1 state drift.
                    drift = float((st.float() - in_h.float()).norm().item())
                    if sparse_drift_thresh is not None and drift < sparse_drift_thresh:
                        skipped_bg += 1
                    else:
                        pending.append(dict(pos=cur_pos, state=st, input_h=in_h, completed_loops=1))

            next_tok = sample_next(logits)
            generated.append(next_tok)
            if next_tok in eos_ids:
                break

        return dict(
            tokens=generated,
            eos=(generated[-1] in eos_ids),
            sync_triggers=sync_triggers,
            skipped_bg=skipped_bg,
            recurrent_calls=recurrent_calls,
            total_steps=len(generated),
        )
