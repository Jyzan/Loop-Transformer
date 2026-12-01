"""Full-parameter Qwen3 SFT arms. Layer numbers and cache slots are zero-based."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache, Qwen3ForCausalLM
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


class Bridge(nn.Module):
    def __init__(self, arm, width, *, device, dtype):
        super().__init__()
        self.concat = arm == "G3b"
        self.norm = Qwen3RMSNorm(width, eps=1e-6).to(device=device, dtype=dtype)
        self.proj = nn.Linear(width * (2 if self.concat else 1), width, bias=False,
                              device=device, dtype=dtype)
        with torch.no_grad():
            self.proj.weight.zero_()
            if self.concat:
                self.proj.weight[:, :width].fill_diagonal_(1)

    def forward(self, anchor, previous):
        previous = self.norm(previous)
        if self.concat:
            return self.proj(torch.cat((anchor, previous), dim=-1))
        return anchor + self.proj(previous)


class VisitCache:
    """Route this invocation of a shared HF attention layer to its own cache slot."""

    def __init__(self, cache, slot):
        self.cache = cache
        self.slot = slot

    def update(self, keys, values, layer_idx, *args, **kwargs):
        return self.cache.update(keys, values, self.slot, *args, **kwargs)


class LoopCausalLM(nn.Module):
    def __init__(self, backbone: Qwen3ForCausalLM, arm: str):
        super().__init__()
        if arm not in {"G0", "G1", "G3a", "G3b"}:
            raise ValueError(f"Unknown self-trained arm: {arm}")
        cfg = backbone.config
        if (cfg.model_type != "qwen3" or len(backbone.model.layers) != 28
                or cfg.rms_norm_eps != 1e-6 or set(cfg.layer_types) != {"full_attention"}):
            raise ValueError("Expected 28 full-attention Qwen3 layers and RMSNorm epsilon 1e-6")
        self.arm = arm
        self.backbone = backbone
        self.bridges = nn.ModuleDict()
        if arm in ("G3a", "G3b"):
            ref = backbone.model.embed_tokens.weight
            for start in (10, 13):
                self.bridges[str(start)] = Bridge(arm, cfg.hidden_size, dtype=ref.dtype, device=ref.device)

    def hidden(self, input_ids, *, position_ids=None, attention_mask=None, past_key_values=None,
               use_cache=False, **attention_kwargs):
        """Return final normalized hidden states; pass explicit FA2 varlen kwargs for packed SFT."""
        if past_key_values is not None and not use_cache:
            raise ValueError("A persistent cache requires use_cache=True")
        core = self.backbone.model
        if self.arm == "G0":
            return core(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
                        past_key_values=past_key_values, use_cache=use_cache, **attention_kwargs)

        cache = past_key_values
        if use_cache and cache is None:
            # Lazy allocation allows all 47 or 56 virtual layer slots.
            cache = DynamicCache()
        hidden = core.embed_tokens(input_ids)
        past = cache.get_seq_length() if cache is not None else 0
        positions = torch.arange(past, past + input_ids.shape[1], device=input_ids.device)
        if position_ids is None:
            position_ids = positions.unsqueeze(0)
        mask = create_causal_mask(config=core.config, inputs_embeds=hidden, attention_mask=attention_mask,
                                  cache_position=positions, past_key_values=cache, position_ids=position_ids)
        rotary = core.rotary_emb(hidden, position_ids)
        slot = 0

        def visit(index, state):
            nonlocal slot
            cache_view = VisitCache(cache, slot) if cache is not None else None
            slot += 1
            return core.layers[index](
                state, position_ids=position_ids, position_embeddings=rotary, attention_mask=mask,
                past_key_values=cache_view, use_cache=use_cache, cache_position=positions, **attention_kwargs,
            )

        anchors = {}
        for index in range(21):
            if str(index) in self.bridges:
                anchors[index] = hidden
            hidden = visit(index, hidden)
        for start in ((7, 7) if self.arm == "G1" else (10, 13)):
            if self.bridges:
                hidden = self.bridges[str(start)](anchors[start], hidden)
            for index in range(start, 21):
                hidden = visit(index, hidden)
        for index in range(21, 28):
            hidden = visit(index, hidden)
        return BaseModelOutputWithPast(last_hidden_state=core.norm(hidden), past_key_values=cache)

    def forward(self, input_ids, *, labels=None, logits_to_keep=0, loss_reduction="mean", **kwargs):
        kwargs.setdefault("use_cache", False)
        if labels is not None:
            if loss_reduction not in {"sum", "mean"}:
                raise ValueError("Expected sum or mean CE")
            if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
                raise ValueError("Packed teacher forcing does not consume a persistent cache")
            kwargs["use_cache"] = False
            hidden = self.hidden(input_ids, **kwargs).last_hidden_state
            targets = labels[:, 1:]
            keep = targets != -100
            selected, targets = hidden[:, :-1][keep], targets[keep]

            def summed_ce(states, ids):
                return F.cross_entropy(self.backbone.lm_head(states).float(), ids, reduction="sum")

            # At the full vocab size, saving the logits for a 16K pack costs several GiB.
            if targets.numel() == 0:
                return CausalLMOutputWithPast(loss=selected.sum())
            chunks = []
            for states, ids in zip(selected.split(512), targets.split(512)):
                chunks.append(checkpoint(summed_ce, states, ids, use_reentrant=False)
                              if torch.is_grad_enabled() else summed_ce(states, ids))
            loss = torch.stack(chunks).sum()
            if loss_reduction == "mean":
                loss = loss / targets.numel()
            return CausalLMOutputWithPast(loss=loss)
        if self.arm == "G0":
            return self.backbone(input_ids=input_ids, logits_to_keep=logits_to_keep, **kwargs)
        result = self.hidden(input_ids, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.backbone.lm_head(result.last_hidden_state[:, indices, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=result.past_key_values)


def load_self_trained_arm(base_directory: Path, arm: str, *, dtype=torch.bfloat16,
                          attention_backend="flash_attention_2"):
    model = Qwen3ForCausalLM.from_pretrained(base_directory, local_files_only=True, dtype=dtype,
                                             attn_implementation=attention_backend)
    cfg = model.config
    if (cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads,
        cfg.head_dim, cfg.rope_parameters["rope_theta"]) != (2048, 6144, 16, 8, 128, 1_000_000):
        raise ValueError("Backbone dimensions or RoPE differ from Qwen3-1.7B-Base")
    return LoopCausalLM(model, arm)
