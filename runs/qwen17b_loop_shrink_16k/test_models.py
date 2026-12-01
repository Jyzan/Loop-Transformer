"""CPU regression checks for the shared layers, bridges and packed SFT labels."""

import io
import unittest
from copy import deepcopy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from .data import Document, collate_packs
from .models import LoopCausalLM


class LoopModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=41, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=8, rms_norm_eps=1e-6, tie_word_embeddings=True,
                             attn_implementation="sdpa")
        cls.base = Qwen3ForCausalLM(config).eval()
        cls.ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    @torch.no_grad()
    def test_identity_and_independent_caches(self):
        reference = self.base(self.ids, use_cache=False).logits
        for arm, slots in (("G0", 28), ("G1", 56), ("G3a", 47), ("G3b", 47)):
            with self.subTest(arm=arm):
                model = LoopCausalLM(deepcopy(self.base), arm).eval()
                full = model(self.ids, use_cache=False).logits
                if arm != "G1":
                    torch.testing.assert_close(full, reference, rtol=0, atol=0)
                for bridge in model.bridges.values():
                    bridge.proj.weight.add_(torch.randn_like(bridge.proj.weight) * 0.025)
                padded = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
                pos = (padded.cumsum(1) - 1).clamp_min(0)
                full = model(self.ids, attention_mask=padded, position_ids=pos, use_cache=False).logits
                prefix = model(self.ids[:, :3], attention_mask=padded[:, :3], position_ids=pos[:, :3],
                               use_cache=True)
                decoded = model(self.ids[:, 3:], attention_mask=padded, position_ids=pos[:, 3:],
                                past_key_values=prefix.past_key_values, use_cache=True)
                torch.testing.assert_close(decoded.logits, full[:, 3:], atol=2e-6, rtol=2e-5)
                cache = decoded.past_key_values
                self.assertEqual(len(cache.layers), slots)
                self.assertEqual([cache.get_seq_length(i) for i in range(slots)], [4] * slots)
                self.assertEqual(len({layer.keys.data_ptr() for layer in cache.layers}), slots)

    @torch.no_grad()
    def test_bf16_identity(self):
        base = deepcopy(self.base).to(torch.bfloat16)
        native = base(self.ids, use_cache=False).logits
        for arm in ("G3a", "G3b"):
            model = LoopCausalLM(deepcopy(base), arm).eval()
            torch.testing.assert_close(model(self.ids, use_cache=False).logits, native, atol=0, rtol=0)

    def test_packed_labels_isolation_and_gradient(self):
        sample = lambda ids: Document(torch.tensor(ids), 1, len(ids))
        packed = collate_packs([[sample([1, 2, 3]), sample([4, 5, 6])],
                                [sample([7, 8, 9, 10])]], sequence_length=8, pad_token_id=0)
        self.assertEqual(packed["labels"].tolist(),
                         [[-100, 2, 3, -100, 5, 6, -100, -100], [-100, 8, 9, 10] + [-100] * 4])
        self.assertEqual(packed["cu_seq_lens_q"].tolist(), [0, 3, 6, 8, 12, 16])
        self.assertEqual(packed["position_ids"].tolist(),
                         [[0, 1, 2, 0, 1, 2, 0, 1], [0, 1, 2, 3, 0, 1, 2, 3]])

        # CPU SDPA uses the explicit block mask; the H200 gate must test native FA2 varlen.
        pos = packed["position_ids"]
        doc = (pos == 0).cumsum(1)
        mask = ((doc[:, :, None] == doc[:, None, :]) & (pos[:, :, None] >= pos[:, None, :]))[:, None]
        ids, labels = packed["input_ids"], packed["labels"]
        inputs = dict(position_ids=pos, attention_mask=mask)
        gold = self.base(ids, **inputs, labels=labels, use_cache=False).loss
        for arm in ("G0", "G1", "G3a", "G3b"):
            with self.subTest(arm=arm):
                model = LoopCausalLM(deepcopy(self.base), arm).train()
                model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                with torch.no_grad():
                    logits = model(ids, **inputs, use_cache=False).logits
                    changed = ids.clone()
                    changed[0, 2] = 29
                    altered = model(changed, **inputs, use_cache=False).logits
                    torch.testing.assert_close(altered[0, 3:6], logits[0, 3:6], rtol=0, atol=0)
                loss = model(ids, labels=labels, **inputs).loss
                if arm != "G1":
                    torch.testing.assert_close(loss, gold)
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
                if model.bridges:
                    self.assertGreater(model.bridges["13"].proj.weight.grad.norm().item(), 0)
                torch.optim.SGD(model.parameters(), lr=0.01).step()
                checkpoint = io.BytesIO()
                torch.save(model.state_dict(), checkpoint)
                checkpoint.seek(0)
                restored = LoopCausalLM(deepcopy(self.base), arm)
                restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(ids, **inputs, use_cache=False).logits,
                                               restored.eval()(ids, **inputs, use_cache=False).logits,
                                               rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
