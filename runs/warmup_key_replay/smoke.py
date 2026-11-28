"""Check initialization, replay, cached decoding, and the zero-start gradient."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .model import ARMS, WarmupLoop, attention_frame, inject


def example(tokenizer, family):
    content = (
        "Use only the supplied passages. Give a short answer.\n\n"
        "[1] Martin\nMartin is the author of The Elm House. Martin was born in Bristol.\n"
        "[2] Bristol\nBristol is on the River Avon.\n"
        "[3] Oxford\nOxford lies on the River Thames.\n\n"
        "Question: On which river is the birthplace of the author of The Elm House?"
    )
    messages = [{"role": "user", "content": content}]
    settings = {"enable_thinking": False} if family == "qwen3" else {}
    plain = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **settings)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **settings)
    assert prompt.startswith(plain)
    lo, hi = prompt.index("[1] Martin"), prompt.index("\n\nQuestion:")
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    answer = tokenizer(" Avon", add_special_tokens=False)["input_ids"]
    batch = encoded["input_ids"] + answer
    ids = torch.tensor([batch], device="cuda")
    evidence = torch.tensor([[lo < b and a < hi for a, b in encoded["offset_mapping"]]
                             + [False] * len(answer)], device="cuda")
    body_end = prompt.index(content) + len(content)
    template = torch.tensor([[not (lo < b and a < body_end) for a, b in encoded["offset_mapping"]]
                             + [True] * len(answer)], device="cuda")
    labels = torch.full_like(ids, -100)
    labels[0, len(encoded["input_ids"])-1:-1] = torch.tensor(answer, device="cuda")
    labels[0, -1] = tokenizer.eos_token_id
    return ids, torch.ones_like(ids, dtype=torch.bool), evidence, template, labels


def use(model, arm):
    model.arm = arm
    model.short, model.replay, model.delta_mode, model.exempt_template = ARMS[arm]


def update(model, batch, optimizer):
    opt = optimizer
    opt.zero_grad(set_to_none=True)
    errors = model.loss(*batch, reduction="mean")
    loss = .3 * errors[2] + .7 * errors[3] if 3 in errors else errors[2]
    assert torch.isfinite(loss)
    loss.backward()
    grad = {name: float(p.grad) for name, p in model.named_parameters() if name.startswith("alpha")}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(loss.detach()), gradients=grad,
                alpha={name: float(p.detach()) for name, p in model.named_parameters() if name.startswith("alpha")})


def smoke(path, epsilon, output, commit):
    torch.manual_seed(20260927)
    model = WarmupLoop(path, "G5", epsilon)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    family = model.model.config.model_type
    ids, valid, evidence, template, labels = example(tokenizer, family)
    batch = ids, valid, evidence, template, labels
    initial = {k: v.clone() for k, v in model.trainable_state().items()}
    model.eval()

    def native_logits(mask):
        state = model.core(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return model.model.lm_head(state[:, -1]).float()

    with torch.no_grad():
        native = native_logits(valid)
    with torch.no_grad(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        k1 = model.logits(ids, valid, evidence, template, 1)
        native_delta = float((native-k1).abs().max())
        frame = attention_frame(model.core, model.core.embed_tokens(ids), valid, 0)
        matched_mask = frame.mask
        if model.cache_arg == 'past_key_value':
            dtype = model.core.embed_tokens.weight.dtype
            matched_mask = torch.zeros_like(matched_mask, dtype=dtype).masked_fill_(
                ~matched_mask, torch.finfo(dtype).min)
        matched = native_logits(matched_mask)
        matched_delta = float((matched-k1).abs().max())
        for arm in ARMS:
            use(model, arm)
            depths = (2,) if arm == "G1" else (2, 3)
            assert all(torch.equal(model.logits(ids, valid, evidence, template, k), k1) for k in depths), arm
        use(model, "G5")
        bank = {}
        prefill = model.logits(ids, valid, evidence, template, 3, bank=bank)
        assert torch.equal(prefill, k1)
        for layer in range(model.short_start, model.core_end):
            assert torch.equal(bank[2, layer][0][:, :, evidence[0]], bank[3, layer][0][:, :, evidence[0]])
        old = {k: v[0].clone() for k, v in bank.items()}
        token = prefill.argmax(-1, keepdim=True)
        extended = torch.cat((valid, torch.ones_like(token, dtype=torch.bool)), dim=1)
        blank = torch.zeros_like(token, dtype=torch.bool)
        cached = model.logits(token, extended, blank, blank, 3, bank=bank)
        full = model.logits(torch.cat((ids, token), dim=1), extended, torch.cat((evidence, blank), dim=1),
                            torch.cat((template, blank), dim=1), 3)
        for slot, key in old.items():
            assert bank[slot][0].size(2) == ids.size(1)+1
            assert torch.equal(bank[slot][0][:, :, :-1], key)
        assert torch.isfinite(cached).all() and torch.isfinite(full).all()
        assert torch.equal(cached.argmax(-1), full.argmax(-1))
        decode_delta = float((full-cached).abs().max())
        ones = torch.ones_like(ids, dtype=torch.float32).unsqueeze(-1).expand(-1, -1, 2)
        masked = inject(ones, ones, torch.tensor(.25, device=ids.device), epsilon, ~template)
        assert torch.equal(masked[template], ones[template]) and (masked[~template] > 1).all()

    model.train()
    timeline = {}
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for arm in ("G5", "G5-B", "G5-C"):
            use(model, arm)
            model.load_state_dict(initial, strict=False)
            parameters = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("alpha")]
            optimizer = torch.optim.AdamW([dict(params=parameters, lr=1e-4),
                                          dict(params=[model.alpha2, model.alpha3], lr=2e-2)],
                                          betas=(.9, .95), weight_decay=0.)
            timeline[arm] = [update(model, batch, optimizer)]
            if arm == "G5-C":
                assert timeline[arm][0]["gradients"]["alpha3"] == 0.0
                timeline[arm].append(update(model, batch, optimizer))
                assert timeline[arm][1]["gradients"]["alpha3"] != 0.0
            else:
                assert timeline[arm][0]["gradients"]["alpha3"] != 0.0
        model.eval()
        with torch.no_grad():
            use(model, 'G5')
            replayed = {}
            model.logits(ids, valid, evidence, template, 3, bank=replayed)
            use(model, 'G4')
            fresh = {}
            model.logits(ids, valid, evidence, template, 3, bank=fresh)
            first = model.short_start
            ev = evidence[0]
            for i in range(first, model.core_end):
                assert torch.equal(replayed[2, i][0][:, :, ev], replayed[3, i][0][:, :, ev])
            assert torch.equal(replayed[3, first][0][:, :, ~ev], fresh[3, first][0][:, :, ~ev])
            assert torch.equal(replayed[3, first][1], fresh[3, first][1])
            changed = int((replayed[3, first][0][:, :, ev] != fresh[3, first][0][:, :, ev]).sum())
            assert changed > 0
        output.parent.mkdir(parents=True, exist_ok=True)
        snapshot = output.with_suffix(".pt")
        tmp = snapshot.with_suffix(".partial")
        torch.save(model.trainable_state(), tmp)
        tmp.replace(snapshot)
        reloaded = torch.load(snapshot, map_location="cpu", weights_only=True)
        assert all(torch.equal(reloaded[k], v) for k, v in model.trainable_state().items())
        model.load_state_dict(reloaded, strict=False)
    report = dict(status="COMPLETE", code=commit, model=str(path), model_type=family,
                  gpu=torch.cuda.get_device_name(), tokens=ids.size(1), zero_gate_bitwise=True,
                  native_max_abs=native_delta, matched_mask_max_abs=matched_delta,
                  cached_dense_max_abs=decode_delta,
                  replayed_evidence_key_changes=changed,
                  epsilon=epsilon, trainable_parameters=sum(p.numel() for p in model.parameters()
                                                           if p.requires_grad),
                  alpha=timeline)
    tmp = output.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(output)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[2]
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip()
    smoke(args.model, args.epsilon, args.out, code)
