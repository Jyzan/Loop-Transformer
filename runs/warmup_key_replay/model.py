"""Shared-LoRA warmup with same-layer reentry and optional evidence Key replay."""

from dataclasses import dataclass
from inspect import signature
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM


LAYOUTS = {"llama": (4, 8, 12, 16), "qwen3": (12, 16, 21, 36)}
ARMS = {
    "G1": (False, False, "A", False),
    "G2": (False, False, "A", False),
    "G3": (False, True, "A", False),
    "G4": (True, False, "A", False),
    "G5": (True, True, "A", False),
    "G5-B": (True, True, "B", False),
    "G5-C": (True, True, "C", False),
    "G5-template": (True, True, "A", True),
}
TARGETS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


class LoRA(nn.Module):
    """Use the project's unit-scale, zero-up initialization at rank eight."""

    def __init__(self, projection, rank=8):
        super().__init__()
        self.base = projection
        opts = dict(device=projection.weight.device, dtype=torch.float32, bias=False)
        self.down = nn.Linear(projection.in_features, rank, **opts)
        self.up = nn.Linear(rank, projection.out_features, **opts)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        update = F.linear(F.linear(x, self.down.weight.to(x.dtype)), self.up.weight.to(x.dtype))
        return self.base(x) + update


class AttentionSlot:
    """Intercept the model's actual post-RoPE Key before it enters SDPA."""

    def __init__(self, past, donor, evidence):
        self.past = past
        self.donor = donor
        self.evidence = evidence
        self.current = None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if self.donor is not None:
            key = torch.where(self.evidence[:, None, :, None], self.donor, key)
        if self.past is not None:
            key = torch.cat((self.past[0], key), dim=2)
            value = torch.cat((self.past[1], value), dim=2)
        self.current = (key, value)
        return self.current


@dataclass(frozen=True)
class Frame:
    rope: tuple
    mask: torch.Tensor


def attention_frame(core, hidden, valid, offset):
    end = valid.size(1)
    assert end == offset + hidden.size(1)
    aligned = (end + 7) // 8 * 8
    pos = (valid.long().cumsum(-1) - 1).clamp_min(0)[:, offset:]
    q = torch.arange(offset, end, device=hidden.device)[:, None]
    k = torch.arange(aligned, device=hidden.device)[None, :]
    allow_key = F.pad(valid, (0, aligned-end))[:, None, None, :]
    mask = (((k <= q)[None, None] & allow_key) | (k == q)[None, None])[..., :end]
    return Frame(core.rotary_emb(hidden, pos), mask)


def rms(vector):
    return torch.linalg.vector_norm(vector.float(), dim=-1, keepdim=True) / math.sqrt(vector.size(-1))


def inject(anchor, delta, alpha, epsilon, allow=None):
    delta = delta.float()
    step = delta * (rms(anchor) / (rms(delta) + epsilon))
    if allow is not None:
        step = step * allow.unsqueeze(-1)
    return (anchor.float() + alpha * step).to(anchor.dtype)


class WarmupLoop(nn.Module):
    """Dense prompt warmups and visit-specific continuation and readout caches."""

    def __init__(self, path, arm, epsilon, device="cuda", checkpoint_layers=True):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).requires_grad_(False)
        self.arm = arm
        self.epsilon = epsilon
        self.checkpoint_layers = checkpoint_layers
        self.core_start, self.short_start, self.core_end, self.end = LAYOUTS[self.model.config.model_type]
        assert len(self.core.layers) == self.end
        self.short, self.replay, self.delta_mode, self.exempt_template = ARMS[arm]
        self.alpha2 = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        if arm != "G1":
            self.alpha3 = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        arguments = signature(self.core.layers[0].forward).parameters
        self.cache_arg = "past_key_values" if "past_key_values" in arguments else "past_key_value"
        for layer in self.core.layers:
            for block, names in TARGETS.items():
                module = getattr(layer, block)
                for name in names:
                    setattr(module, name, LoRA(getattr(module, name)))

    @property
    def core(self):
        return self.model.model

    def trainable_state(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}

    def layer(self, hidden, i, frame, past=None, donor=None, evidence=None, capture=False):
        layer = self.core.layers[i]

        def compute(x, key_source):
            slot = AttentionSlot(past, key_source, evidence)
            out = layer(x, attention_mask=frame.mask, position_embeddings=frame.rope,
                        **{self.cache_arg: slot})
            hidden = out[0] if isinstance(out, tuple) else out
            if capture:
                return (hidden, *slot.current)
            return hidden

        if self.checkpoint_layers and self.training and torch.is_grad_enabled():
            return checkpoint(compute, hidden, donor, use_reentrant=False, preserve_rng_state=False)
        return compute(hidden, donor)

    def states(self, ids, valid, evidence, depths, *, bank=None, template=None):
        """Return normalized exit states and advance an optional one-exit cache."""
        if bank is not None:
            assert len(depths) == 1
        assert all(k in (1, 2, 3) for k in depths)
        if self.arm == "G1":
            assert 3 not in depths
        offset = valid.size(1) - ids.size(1)
        assert offset >= 0 and (offset == 0 or bank is not None)
        assert evidence.shape == ids.shape
        active_evidence = evidence & valid[:, offset:]
        needs_current_replay = self.replay and 3 in depths and offset == 0
        if offset:
            assert not active_evidence.any()
        if self.exempt_template:
            assert template is not None and template.shape == ids.shape
        donor_keys = {}
        h = self.core.embed_tokens(ids)
        frame = attention_frame(self.core, h, valid, offset)

        def step(x, i, slot):
            save_key = needs_current_replay and slot == 2 and i >= (
                self.short_start if self.short else self.core_start)
            donor = donor_keys.get(i) if slot == 3 else None
            old = None if bank is None else bank.get((slot, i))
            capture = bank is not None or save_key
            result = self.layer(x, i, frame, past=old, donor=donor, evidence=active_evidence,
                                capture=capture)
            if not capture:
                return result
            state, key, value = result
            if save_key:
                donor_keys[i] = key
            if bank is not None:
                bank[slot, i] = (key, value)
            return state

        def run(start, first, last, slot):
            for i in range(first, last):
                start = step(start, i, slot)
            return start

        def readout(state, depth):
            return self.core.norm(run(state, self.core_end, self.end, ("coda", depth)))

        h1 = run(h, 0, self.core_start, "prelude")
        k1_anchor = run(h1, self.core_start, self.short_start, 1)
        h1_out = run(k1_anchor, self.short_start, self.core_end, 1)
        exits = {}
        if 1 in depths:
            exits[1] = readout(h1_out, 1)
        if max(depths) == 1:
            return exits
        h2 = inject(h1, h1_out.float()-h1.float(), self.alpha2, self.epsilon)
        k2_anchor = run(h2, self.core_start, self.short_start, 2)
        h2_out = run(k2_anchor, self.short_start, self.core_end, 2)
        if 2 in depths:
            exits[2] = readout(h2_out, 2)
        if 3 in depths:
            anchor = k2_anchor if self.short else h2
            if self.delta_mode == "C":
                delta = k2_anchor.float()-k1_anchor.float()
            else:
                reference = k2_anchor if self.delta_mode == "B" else h2
                delta = h2_out.float()-reference.float()
            allow = ~template if self.exempt_template else None
            h3 = inject(anchor, delta, self.alpha3, self.epsilon, allow)
            first = self.short_start if self.short else self.core_start
            exits[3] = readout(run(h3, first, self.core_end, 3), 3)
        return exits

    def loss(self, ids, valid, evidence, template, labels, reduction="sum"):
        depths = (2,) if self.arm == "G1" else (2, 3)
        exits = self.states(ids, valid, evidence, depths, template=template)
        keep = labels.ne(-100)
        return {k: F.cross_entropy(self.model.lm_head(x[keep]).float(), labels[keep], reduction=reduction)
                for k, x in exits.items()}

    def logits(self, ids, valid, evidence, template, depth, bank=None):
        state = self.states(ids, valid, evidence, (depth,), bank=bank, template=template)[depth]
        if valid.size(1) == ids.size(1):
            state = state[torch.arange(len(ids), device=ids.device), valid.sum(1)-1]
        else:
            state = state[:, -1]
        return self.model.lm_head(state).float()
