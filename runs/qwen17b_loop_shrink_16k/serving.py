"""Serve the self-trained recurrent arms with the pinned minisgl scheduler and paged KV."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = ROOT / "tmp/loopres-tools/upstream"
sys.path.insert(0, str(UPSTREAM))

import torch
from minisgl.layers import BaseOP, RMSNorm
from minisgl.models.loop.common import LoopLayer, LoopModel
from minisgl.models.register import _MODEL_REGISTRY

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
ARCHITECTURES = {f"LoopShrink{arm}ForCausalLM": arm for arm in ("G1", "G3a", "G3b")}


class Projection(BaseOP):
    def __init__(self, width, concat):
        self.weight = torch.empty(width, width * (2 if concat else 1))

    def forward(self, state):
        return torch.nn.functional.linear(state, self.weight)


class InferenceBridge(BaseOP):
    def __init__(self, config, concat):
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.proj = Projection(config.hidden_size, concat)
        self._concat = concat

    def forward(self, anchor, previous):
        update = self.norm.forward(previous)
        if self._concat:
            return self.proj.forward(torch.cat((anchor, update), dim=-1))
        return anchor + self.proj.forward(update)


class BridgePair(BaseOP):
    def __init__(self, config, arm, starts):
        for start in starts:
            setattr(self, str(start), InferenceBridge(config, arm == "G3b"))


class ServedLoop(LoopModel):
    def __init__(self, config):
        arm = ARCHITECTURES[config.architectures[0]]
        schedule = PROTOCOL["arms"][arm]["core"]
        a, b = PROTOCOL["prelude"]
        c, d = PROTOCOL["coda"]
        segments = [[a,b], *schedule, [c,d]]
        slots = [[] for _ in range(d + 1)]
        self._segments = []
        cursor = 0
        for left, right in segments:
            visits = []
            for layer in range(left, right + 1):
                visits.append((layer, len(slots[layer])))
                slots[layer].append(cursor)
                cursor += 1
            self._segments.append(visits)
        if cursor != config.num_layers or cursor != PROTOCOL["arms"][arm]["layer_calls"]:
            raise ValueError("The paged KV layer count differs from the visit schedule")
        super().__init__(config, [LoopLayer(config, visits) for visits in slots])
        self._starts = [] if arm == "G1" else [left for left, _ in schedule[1:]]
        self.bridges = BridgePair(config, arm, self._starts)

    def hidden(self, input_ids):
        state = self.model.embed_tokens.forward(input_ids)
        residual = None
        anchors = {}
        for segment, visits in enumerate(self._segments):
            if self._starts and segment in (2, 3):
                start = visits[0][0]
                state = getattr(self.bridges, str(start)).forward(anchors[start], state + residual)
                residual = None
            for layer, slot in visits:
                if segment == 1 and layer in self._starts:
                    # Fused attention modifies the residual stream in place.
                    anchors[layer] = state + residual
                state, residual = self.model.layers.op_list[layer].forward(state, residual, slot)
        return self.model.norm.forward(state, residual)[0]


# Multiprocessing spawn imports this entry point in each scheduler process.
for name in ARCHITECTURES:
    _MODEL_REGISTRY[name] = ("runs.qwen17b_loop_shrink_16k.serving", "ServedLoop")

if __name__ == "__main__":
    from minisgl.server import launch_server
    launch_server()
