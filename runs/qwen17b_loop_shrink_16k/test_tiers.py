"""Regression coverage for mid-checkpoint isolation and live dependency migration."""

import copy
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import tiers
from .checkpoints import ARMS, FINAL, STEPS, TIER1, TIER2, check_benchmark, eval_path
from .score_exchange import REV, save_scores
from scripts.common import write


class TierScheduleTest(unittest.TestCase):
    def test_checkpoint_scoring_receipts(self):
        arm,step="G0",4000
        sizes={"humaneval_plus":4,"mbpp_plus":2}
        with TemporaryDirectory() as tmp, patch.object(tiers,"BASE",Path(tmp)):
            folder=Path(tmp)/eval_path(arm,step)
            ref={b:dict(problems=1,requests=sizes.get(b,1)) for b in TIER1}
            write(Path(tmp)/"eval/G2_official/G2_RECONCILIATION.json",dict(benchmarks=ref))
            write(folder/"CODE_EXPORT.json",dict(arm=arm,step=step,official_revision=REV,status="COMPLETE",benchmarks=ref))
            stages=dict(arm=arm,step=step,official_revision=REV,status="COMPLETE")
            for b in TIER1:
                write(folder/b/"GENERATION_COMPLETE.json",dict(stages,benchmark=b,requests=sizes.get(b,1),
                      scores={"math_verify,none":1}))
            (folder/"math500/math500.jsonl").write_text('{"doc_id":0,"filter":"none","math_verify":1}\n')
            scores=dict(stages,mode="benchmark",results={b:{"pass_at_1,plus":.5,"scored_problems":1,
                        "submitted_requests":n} for b,n in sizes.items()})
            response=dict(scores=scores,items={b:{"id":{"plus":.5}} for b in sizes})
            with self.assertRaises(ValueError):
                save_scores(folder,arm,8000,response)
            save_scores(folder,arm,step,response)
            result=tiers.results(arm,step,1)
            self.assertEqual(result["percent"],dict(math500=100,humaneval_plus=50,mbpp_plus=50))

    def test_checkpoint_scope(self):
        for arm in ARMS:
            for step in STEPS:
                for bench in TIER1:
                    check_benchmark(arm,step,bench)
                for bench in TIER2:
                    if step != FINAL:
                        with self.assertRaises(ValueError):
                            check_benchmark(arm,step,bench)
                    else:
                        check_benchmark(arm,step,bench)
            self.assertEqual(len({eval_path(arm,s) for s in STEPS}),3)

    def test_live_queue_migration(self):
        from scripts import queue as q
        prefix=tiers.HERE.name+"."
        jobs=[q.new_job({"name":prefix+"train."+a}) | {"state":"running"} for a in ARMS]
        @contextmanager
        def transaction(write=False):
            self.assertTrue(write)
            yield jobs
        profile={"status":"COMPLETE","inference":{a:{"selected_slots":{"32768":2},"trials":[{
            "context":32768,"preemptions":0,"slots":2,"peak_reserved_mib":100,
            "generated_tokens_per_wall_second":8,"decode_steps":4}]} for a in ARMS}}
        with TemporaryDirectory() as tmp,patch.object(tiers,"BASE",Path(tmp)),patch.object(q,"state",transaction),patch.object(tiers,"read",return_value=profile):
            tiers.install([0,1])
            owned={j["spec"]["name"].removeprefix(prefix):j for j in jobs}
            gate=owned["tier2.confirmation"]
            self.assertEqual(gate["spec"]["after"],[owned[f"tier1.table.{FINAL}"]["id"]])
            for arm in ARMS:
                for bench in TIER2:
                    spec=owned[f"evaluate.{arm}.{bench}"]["spec"]
                    self.assertIn(gate["id"],spec["after"])
                for step in STEPS:
                    label=arm if step==FINAL else f"{arm}.step_{step}"
                    export=owned["export-code."+label]
                    self.assertEqual(set(export["spec"]["after"]),
                        {owned[f"evaluate.{label}.{b}"]["id"] for b in TIER1[1:]})
                    if step!=FINAL:
                        self.assertTrue(all(f"evaluate.{label}.{b}" not in owned for b in TIER2))
                        for b in TIER1:
                            j=owned[f"evaluate.{label}.{b}"]
                            self.assertEqual(j["spec"]["after"],[owned["checkpoint."+label]["id"]])
            target=copy.deepcopy(jobs)
            legacy=[j for j in jobs if ".train." in j["spec"]["name"] or
                    (".step_" not in j["spec"]["name"] and
                     any(x in j["spec"]["name"] for x in (".evaluate.",".export-code.")))]
            self.assertEqual(len(legacy),36)
            jobs[:]=legacy
            for j in jobs:
                if ".evaluate." in j["spec"]["name"] or ".export-code." in j["spec"]["name"]:
                    j["spec"]["priority"]=0
                    j["spec"]["after"]=[p for p in j["spec"]["after"] if p!=gate["id"]]
            prior=[j["id"] for j in jobs]
            tiers.install([0,1])
            self.assertTrue(set(prior)<=set(j["id"] for j in jobs))
            self.assertEqual(len(jobs),len(target))
            once=copy.deepcopy(jobs)
            tiers.install([0,1])
            self.assertEqual(jobs,once)
