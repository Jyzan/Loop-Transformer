"""Regression checks for the historical G2 repeat criterion and auxiliary request aggregation."""

import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.common import write
from . import generation_quality as quality


class RepeatTest(unittest.TestCase):
    def test_periodic_suffix(self):
        cases = [
            ("a"*3000, False), ("a"*3001, True), (("a1b2" * 751) + "a4", True),
            ("random prefix" + ("ab"*1502), True), ("x"*5000 + "!", False),
            ("a"*4000 + "b"*3000, False),
        ]
        for text, result in cases:
            with self.subTest(size=len(text)):
                self.assertEqual(quality.periodic_suffix(text), result)

    def test_tail_alignment(self):
        unique = list(range(512))
        self.assertFalse(quality.repeated_token_tail(unique+unique))
        self.assertTrue(quality.repeated_token_tail(unique*3))
        rng = random.Random(42)
        def historical(ids):
            seen = set()
            hits = [0] * (len(ids) // 512)
            for i in range(len(ids)-15):
                if i >= 16:
                    seen.add(tuple(ids[i-16:i]))
                window, j = divmod(i - len(ids)%512,512)
                if window >= 0 and j <= 496:
                    hits[window] += tuple(ids[i:i+16]) in seen
            return len(hits)>=2 and all(v/497 >= .75 for v in hits[-2:])
        for tail in (0,1,15,16,259,511):
            ids=[rng.randrange(4000) for _ in range(tail)] + unique*3 + list(range(10000,10000+tail))
            self.assertEqual(quality.repeated_token_tail(ids), historical(ids))


class ReceiptTest(unittest.TestCase):
    def test_official_legacy_and_strict_completion(self):
        e=quality.PROTOCOL["evaluation"]
        arm, bench="G2_official", "math500"
        with TemporaryDirectory() as temporary:
            parent=Path(temporary); folder=parent/bench
            folder.mkdir()
            write(folder/"GENERATION_COMPLETE.json",dict(status="COMPLETE",official_revision=e["upstream_revision"],
                  benchmark=bench, scores=dict(documents=2), checkout="frozen", seconds=60))
            write(parent/"G2_RECONCILIATION.json",dict(status="COMPLETE",arm=arm,
                  checkpoint=quality.PROTOCOL["arms"][arm]["revision"],scorer_revision=e["upstream_revision"]))
            manifest=[]; lengths=[]; replies=[]
            for i,ids in enumerate(([151668,99],[44]*4)):
                key=str(i); eos=(i==0); prompt_len=32764
                manifest.append(dict(prompt_hash=key,sample_seeds=[i],prompt_length=prompt_len,
                        requested_max_new_tokens=32768,effective_max_new_tokens=4))
                lengths.append(dict(prompt=key,seed=i,gen_tokens=len(ids)+int(eos),
                        has_close_think=eos,hit_eos=eos,truncated=not eos,prompt_tokens=prompt_len,
                        requested_max_new_tokens=32768,effective_max_new_tokens=4))
                replies.append(dict(prompt=key,seed=i,tokens=ids,text="</think> answer" if eos else "unfinished"))
            def lines(name,data):
                (folder/name).write_text("".join(json.dumps(r)+"\n" for r in data),encoding="utf8")
            lines("lengths.jsonl",lengths)
            lines("replies.jsonl",replies)
            with patch.dict(quality.PROBLEMS,{bench:2}), patch.object(quality,"load_benchmark",return_value=manifest):
                r=quality.summarize(parent,arm,None,bench)
                self.assertEqual(r["counts"]["eos_and_closed"],1)
                self.assertEqual(r["counts"]["truncated"],1)
                self.assertEqual(r["estimated_decode_layer_token_visits"],56*(7-2))
                self.assertEqual(r["measured_generation_stage_seconds"],60)
                lines("replies.jsonl",[replies[0],replies[0]])
                with self.assertRaisesRegex(ValueError,"repeated response"):
                    quality.summarize(parent,arm,None,bench)


if __name__=="__main__":
    unittest.main()

