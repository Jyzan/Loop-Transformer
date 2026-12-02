"""Checkpoint-specific output paths and benchmark scheduling."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))
FINAL = PROTOCOL["training"]["main_eval_step"]
STEPS = tuple(PROTOCOL["training"]["full_checkpoints"])
ARMS = ("G0", "G1", "G3a", "G3b")
TIER1 = ("math500", "humaneval_plus", "mbpp_plus")
TIER2 = ("amc23", "olympiadbench", "aime25", "aime26")


def eval_path(arm, step):
    if arm not in ARMS or step not in STEPS:
        raise ValueError(f"Unknown evaluation checkpoint: {arm}/{step}")
    parent = Path("eval") / arm
    return parent if step == FINAL else parent / f"step_{step}"


def check_benchmark(arm, step, name):
    if arm == "G2_official":
        if step is not None:
            raise ValueError("The official checkpoint has no self-training step")
        return
    eval_path(arm, step)
    if step != FINAL and name not in TIER1:
        raise ValueError(f"{name} is restricted to the final checkpoint")


def serving_layout(arm, dest, *, initial):
    base = HERE.parents[1] / "models/Qwen3-1.7B-Base"
    official = HERE.parents[1] / PROTOCOL["data"]["tokenizer"]
    if arm == "G2_official":
        return official
    cfg = json.loads((base/"config.json").read_text())
    cfg["max_position_embeddings"] = PROTOCOL["evaluation"]["checkpoint_context_limit"]
    cfg["num_hidden_layers"] = PROTOCOL["arms"][arm]["layer_calls"]
    if arm != "G0":
        cfg["architectures"] = [f"LoopShrink{arm}ForCausalLM"]
    (dest/"config.json").write_text(json.dumps(cfg))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
                 "generation_config.json"):
        if (official/name).exists():
            (dest/name).symlink_to(official/name)
    if initial:
        for source in base.glob("*.safetensors"):
            (dest/source.name).symlink_to(source)
    if initial and arm in ("G3a", "G3b"):
        import torch
        from safetensors.torch import save_file
        from .models import Bridge
        state = {}
        for start, _ in PROTOCOL["arms"][arm]["core"][1:]:
            bridge = Bridge(arm, cfg["hidden_size"], device="cpu", dtype=torch.bfloat16)
            state.update({f"bridges.{start}.{k}": v for k,v in bridge.state_dict().items()})
        save_file(state, dest/"bridges.safetensors")
    return dest
