"""Causal Qwen decode with in-place, same-position recurrent and Coda KV updates."""

from inspect import signature

import torch

from runs.warmup_key_replay.model import attention_frame


def damped(anchor, output, step):
    return (anchor.float() + step * (output.float() - anchor.float())).to(anchor.dtype)


class Slot:
    def __init__(self, bank, index, start):
        self.bank = bank
        self.index = index
        self.start = start

    def update(self, key, value, layer_idx, cache_kwargs=None):
        end = self.start + key.shape[-2]
        if end > self.bank.capacity:
            raise ValueError('KV update would exceed the reserved token span')
        if self.index not in self.bank.tensors:
            def allocate(x):
                return x.new_empty((*x.shape[:-2], self.bank.capacity, x.shape[-1]))

            self.bank.tensors[self.index] = (allocate(key), allocate(value))
        keys, values = self.bank.tensors[self.index]
        keys[..., self.start:end, :].copy_(key)
        values[..., self.start:end, :].copy_(value)
        return keys[..., :end, :], values[..., :end, :]


class Session:
    def __init__(self, model, arm, layout, step, batch, capacity, *, second_start=None):
        self.model = model
        self.core = model.model
        self.arm = arm
        self.layout = layout
        lo, hi = layout['block']
        self.second_start = lo if second_start is None else second_start
        if not lo <= self.second_start < hi or (self.second_start != lo and arm != 'k2_kv1'):
            raise ValueError('A shortened second round requires the KV1 history policy')
        self.step = step
        self.capacity = capacity
        self.valid = torch.zeros((batch, capacity), dtype=torch.bool, device=model.device)
        self.tensors = {}
        self.pending = None
        self.length = 0
        self.prompt_tail = None
        arguments = signature(self.core.layers[0].forward).parameters
        self.cache_arg = 'past_key_values' if 'past_key_values' in arguments else 'past_key_value'
        self.second = 'second' if arm == 'k2_per' else 'shared'

    def reserve(self, capacity):
        if capacity <= self.capacity:
            return
        for index, pair in self.tensors.items():
            expanded = []
            for tensor in pair:
                new = tensor.new_empty((*tensor.shape[:-2], capacity, tensor.shape[-1]))
                new[..., :self.length, :].copy_(tensor[..., :self.length, :])
                expanded.append(new)
            self.tensors[index] = tuple(expanded)
        self.valid = torch.nn.functional.pad(self.valid, (0, capacity - self.capacity))
        self.capacity = capacity

    def block(self, hidden, name, start, visit='shared', *, restore_current=False, layers=None):
        lo, hi = self.layout[name] if layers is None else layers
        end = start + hidden.size(1)
        frame = attention_frame(self.core, hidden, self.valid[:, :end], start)
        for layer in range(lo, hi):
            slot = Slot(self, (visit, layer), start)
            if restore_current:
                current = [x[..., start:end, :] for x in self.tensors[visit, layer]]
                saved = [x.clone() for x in current]
            value = self.core.layers[layer](hidden, attention_mask=frame.mask, position_embeddings=frame.rope,
                                            **{self.cache_arg: slot})
            if restore_current:
                for target, source in zip(current, saved):
                    target.copy_(source)
            hidden = value[0] if isinstance(value, tuple) else value
        return hidden

    def prefill(self, ids, valid):
        if self.length or ids.size(1) < 2 or not valid[:, -1].all():
            raise ValueError('Expected an uninitialized session and a left-padded prompt')
        end = ids.size(1) - 1
        self.valid[:, :end] = valid[:, :end]
        anchor = self.block(self.core.embed_tokens(ids[:, :end]), 'prelude', 0)
        first = self.block(anchor, 'block', 0)
        self.block(first, 'coda', 0)
        if self.arm == 'k2_per':
            lo, hi = self.layout['block']
            for layer in range(lo, hi):
                key, value = self.tensors['shared', layer]
                Slot(self, ('second', layer), 0).update(key[..., :end, :], value[..., :end, :], layer)
        self.length = end
        self.prompt_tail = end

    def decode(self, token, valid, *, serial_reference=False):
        start = self.length
        if start >= self.capacity:
            raise ValueError('Decode would exceed the reserved context')
        self.valid[:, start] = valid
        anchor = self.block(self.core.embed_tokens(token[:, None]), 'prelude', start)
        if self.arm == 'lb_refresh' and self.pending is not None:
            previous = self.pending
            if serial_reference:
                # Slow causal reference for parity: complete the older position first.
                second = self.block(previous, 'block', start-1)
                self.block(damped(previous, second, self.step), 'coda', start-1)
                first = self.block(anchor, 'block', start)
                coda = self.block(first, 'coda', start)
            else:
                # The older row writes KV2 before the newer row reads it under the causal mask.
                second, first = self.block(torch.cat((previous, anchor), dim=1), 'block', start-1).split(1, dim=1)
                background = damped(previous, second, self.step)
                coda = self.block(torch.cat((background, first), dim=1), 'coda', start-1)[:, -1:]
            self.pending = damped(anchor, first, self.step)
        else:
            lo, hi = self.layout['block']
            if self.second_start != lo:
                anchor = self.block(anchor, 'block', start, layers=(lo, self.second_start))
            recurrent = (self.second_start, hi)
            first = self.block(anchor, 'block', start, layers=recurrent)
            if self.arm.startswith('k2') or (self.arm == 'lb_refresh' and start == self.prompt_tail):
                midpoint = damped(anchor, first, self.step)
                second = self.block(midpoint, 'block', start, self.second,
                                    restore_current=self.arm == 'k2_kv1', layers=recurrent)
                first = damped(midpoint, second, self.step)
            elif self.arm == 'lb_refresh':
                self.pending = damped(anchor, first, self.step)
            coda = self.block(first, 'coda', start)
        self.length += 1
        return self.model.lm_head(self.core.norm(coda[:, -1])).float()

    def kv_bytes(self):
        reserved = sum(x.numel() * x.element_size() for pair in self.tensors.values() for x in pair)
        per_token = reserved // self.valid.numel()
        live = per_token * int(self.valid[:, :self.length].sum())
        pending = 0 if self.pending is None else self.pending.numel() * self.pending.element_size()
        return dict(kv_reserved_bytes=reserved, kv_live_bytes=live, kv_bytes_per_token=per_token,
                    cache_slots=len(self.tensors), pending_bytes=pending)
