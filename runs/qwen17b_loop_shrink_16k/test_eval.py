import json
import socket
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from types import SimpleNamespace
from .eval import E, bind_manifest, find_serving_port, finish_interrupted_cache, length_diagnostics, restore_response_lengths


class MinisglResponseTests(unittest.TestCase):
    def test_http_and_worker_ports_are_available_for_each_server(self):
        with ExitStack() as sockets:
            base = find_serving_port(2)
            for port in range(base, base + 4):
                sock = sockets.enter_context(socket.socket())
                sock.bind(("127.0.0.1", port))
            alternate = find_serving_port(2)
            self.assertFalse(set(range(base, base + 4)) & set(range(alternate, alternate + 4)))

    def test_frozen_prompts_cover_cached_and_new_requests(self):
        ids = [11, 22]
        row = {"prompt_token_ids":ids, "prompt_hash":"a", "sample_seeds":[7, 8]}
        client = SimpleNamespace(saved={("a", 7):[3]}, generate=lambda prompts:prompts)
        self.assertEqual(bind_manifest(client, [row]), {("a", 7), ("a", 8)})
        self.assertIs(client.generate([[11, 22]])[0], ids)
        with self.assertRaisesRegex(ValueError, "outside"):
            client.generate([[11, 33]])
        with self.assertRaisesRegex(ValueError, "Cached reply"):
            bind_manifest(SimpleNamespace(saved={("a", 10):[3]}), [row])

    def test_length_stop_with_overlapping_decode(self):
        cap = 32628
        prompt_length = E["checkpoint_context_limit"] - cap
        for gap in (0,1):
            with self.subTest(gap=gap):
                row = length_diagnostics(prompt_length,[42]*(cap-gap))
                self.assertEqual(row["effective_cap_minus_returned"],gap)
                self.assertEqual(row["hit_effective_cap"],gap==0)
                self.assertEqual(row["termination_reason"],"length")
                self.assertTrue(row["truncated"])
                self.assertFalse(row["hit_eos"])

    def test_eos_at_cap_or_earlier_is_preserved(self):
        for n in (3,4):
            row = length_diagnostics(E["checkpoint_context_limit"]-4,[42]*(n-1)+[E["eos_token_ids"][0]])
            self.assertTrue(row["hit_eos"])
            self.assertFalse(row["truncated"])

    def test_invalid_response(self):
        for ids in ([],[42]*5):
            with self.assertRaises(ValueError):
                length_diagnostics(E["checkpoint_context_limit"]-4,ids)

    def test_retry_preserves_committed_replies_and_removes_orphan_diagnostics(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "replies.jsonl"
            reply = {"prompt": "a", "seed": 0, "tokens": [5]}
            raw = json.dumps(reply).encode()
            cache.write_bytes(raw + b'\n{"prompt":')
            finish_interrupted_cache(cache)
            self.assertEqual(cache.read_bytes(), raw + b"\n")
            cache.write_bytes(raw)
            finish_interrupted_cache(cache)
            self.assertEqual(cache.read_bytes(), raw + b"\n")
            lengths = Path(directory) / "lengths.jsonl"
            good = {"prompt": "a", "seed": 0, "gen_tokens": 2, "hit_eos": True}
            orphan = dict(good, prompt="b")
            lengths.write_text("\n".join(json.dumps(row) for row in (good, good, orphan)) + '\n{"prompt":')
            saved = {("a", 0): [5]}
            restore_response_lengths(lengths, saved)
            self.assertEqual([json.loads(line) for line in lengths.read_text().splitlines()], [good])
            with self.assertRaisesRegex(ValueError, "disagree"):
                restore_response_lengths(lengths, {("a", 0): [5, 6]})


if __name__ == "__main__":
    unittest.main()
