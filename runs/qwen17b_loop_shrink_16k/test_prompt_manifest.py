"""Regression checks for the official request identity and G2's original receipt format."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import prompt_manifest as pm


class PromptManifestTests(unittest.TestCase):
    def test_logged_arguments_and_official_seed(self):
        prompt = "<|im_start|>user\n2 + 2?"
        self.assertTrue(pm.has_prompt([[prompt, {"until": []}]], prompt))
        self.assertFalse(pm.has_prompt([[prompt + " ", {}]], prompt))
        self.assertEqual(pm.request_seed("4c8d5ecb0756a2d6e9c0ab99c6869c1018fb52da", 0),
                         5351772040836546334)

    def test_g2_legacy_question_and_request_matching(self):
        name = "math500"
        ids = [34, 21]
        digest = pm.prompt_hash(ids)
        seed = pm.request_seed(digest, 0)
        cap = pm.E["checkpoint_context_limit"] - len(ids)
        row = dict(benchmark=name, problem_id=0, prompt_text="A question", prompt_token_ids=ids,
                   prompt_length=2, prompt_hash=digest, sample_seeds=[seed],
                   requested_max_new_tokens=pm.E["requested_max_new_tokens"], effective_max_new_tokens=cap)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pm, "OUT", Path(tmp)), \
                patch.object(pm, "DIRECTORY", Path(tmp) / "manifest"), patch.object(pm, "PROBLEMS", {name: 1}):
            pm.DIRECTORY.mkdir()
            pm.write_json(pm.DIRECTORY / "COMPLETE.json", dict(status="COMPLETE",
                          tokenizer_revision=pm.P["data"]["tokenizer_revision"], upstream_revision=pm.E["upstream_revision"]))
            (pm.DIRECTORY / "manifest.jsonl").write_text(json.dumps(row) + "\n")
            scored = Path(tmp) / "eval/G2_official"
            bench = scored / name
            bench.mkdir(parents=True)
            pm.write_json(scored / "G2_RECONCILIATION.json", dict(status="COMPLETE", arm="G2_official",
                          checkpoint=pm.P["arms"]["G2_official"]["revision"], scorer_revision=pm.E["upstream_revision"],
                          seed=pm.E["seed"], benchmarks={name: dict(problems=1, requests=1, samples=1)}))
            pm.write_json(bench / "GENERATION_COMPLETE.json", dict(status="COMPLETE", benchmark=name,
                          official_revision=pm.E["upstream_revision"]))
            response = dict(prompt=digest, seed=seed, tokens=[7])
            lengths = dict(prompt=digest, seed=seed, prompt_tokens=2, requested_max_new_tokens=pm.E["requested_max_new_tokens"],
                           effective_max_new_tokens=cap, gen_tokens=2, hit_eos=True)
            for file, record in (("replies", response), ("lengths", lengths),
                                 (name, {"doc_id": 0, "filter": "none", "arguments": [[row["prompt_text"], {}]]})):
                (bench / f"{file}.jsonl").write_text(json.dumps(record) + "\n")
            self.assertEqual(pm.reconcile_g2()["matched_requests"], 1)
            (bench / f"{name}.jsonl").write_text(json.dumps({"doc_id": 0, "filter": "none",
                                                              "arguments": [["swapped", {}]]}) + "\n")
            with self.assertRaisesRegex(ValueError, "arguments"):
                pm.reconcile_g2()


if __name__ == "__main__":
    unittest.main()

