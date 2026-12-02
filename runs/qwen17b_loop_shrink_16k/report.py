"""Reconcile the nominal SFT budget with the frozen packs actually consumed."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .smoke import HERE, OUT, P, ROOT, write_json


def token_budget():
    directory = OUT / "data/packed"
    receipt = json.loads((directory / "COMPLETE.json").read_text())
    if receipt["status"] != "COMPLETE":
        raise ValueError("The dataset has no completed packing receipt")
    def array(name):
        return np.load(directory / (name + ".npy"), mmap_mode="r")

    train, val, docs = array("train"), array("validation"), array("pack_docs")
    pack_offsets = array("pack_offsets")
    lengths, prompts = np.diff(array("offsets")), array("prompt_lengths")
    seen = np.unique(docs)
    if np.intersect1d(seen, val).size or np.setdiff1d(seen, train).size:
        raise ValueError("A packed conversation is outside the frozen training split")
    cfg = P["training"]
    packs = cfg["steps"] * cfg["global_sequences_per_step"]
    if len(pack_offsets) != packs+1 or pack_offsets[0] != 0 or pack_offsets[-1] != len(docs):
        raise ValueError("Invalid frozen pack count or boundaries")
    allocated = packs * cfg["sequence_length"]
    nonpadding = int(lengths[docs].sum())
    supervised = int((lengths[docs] - prompts[docs]).sum())
    if (allocated, nonpadding) != (receipt["packed_training_positions"], receipt["nonpadding_training_positions"]):
        raise ValueError("Token counts differ from the original data receipt")
    if not 0 < supervised <= nonpadding <= allocated:
        raise ValueError("Invalid supervised or nonpadding token count")
    result = dict(status="COMPLETE", source=receipt["source"], steps=cfg["steps"], packs=packs,
                  sequence_length=cfg["sequence_length"], allocated_positions=allocated,
                  nonpadding_tokens=nonpadding, supervised_tokens=supervised,
                  padding_fraction=(allocated-nonpadding)/allocated, packed_document_visits=len(docs),
                  unique_training_conversations=len(seen), eligible_training_conversations=len(train),
                  conversation_coverage=len(seen)/len(train), validation_conversations=len(val))
    write_json(OUT/"data/TOKEN_BUDGET.json", result)
    print(json.dumps(result), flush=True)


def read_status(relative, status="COMPLETE"):
    result = json.loads((OUT/relative).read_text())
    if result["status"] != status:
        raise ValueError(f"{relative} has status {result['status']}")
    return result


def export_codes(arm, step=None):
    from .score_codes import FILES
    from .checkpoints import FINAL, eval_path
    if arm != "G2_official" and step is None:
        step = FINAL
    rel = Path("eval")/arm if arm == "G2_official" else eval_path(arm, step)
    parent = OUT/rel
    receipt = dict(status="COMPLETE",arm=arm,official_revision=P["evaluation"]["upstream_revision"],
                   benchmarks={})
    archive_path = parent/"CODE_EXPORT.zip"
    if step is not None:
        receipt["step"] = step
    temporary = archive_path.with_suffix(".tmp")
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED) as archive:
        for name in FILES:
            stage = read_status(rel/name/"GENERATION_COMPLETE.json")
            if step is not None and (stage.get("arm"),stage.get("step")) != (arm,step):
                raise ValueError(f"Wrong generation checkpoint in {parent/name}")
            if (stage["stage"] != "solutions_exported" or stage["benchmark"] != name
                    or stage["official_revision"] != receipt["official_revision"]
                    or stage["requests"] != stage["problems"]*P["evaluation"]["samples"][name]):
                raise ValueError(f"Unverified code generations in {arm}/{name}")
            archive.write(parent/name/(name+".jsonl"),name+".jsonl")
            receipt["benchmarks"][name] = stage
        archive.writestr("CODE_EXPORT.json",json.dumps(receipt))
    temporary.replace(archive_path)
    write_json(parent/"CODE_EXPORT.json",receipt)


def preflight():
    audit = read_status("smoke/OFFICIAL_AUDIT.json", "APPROVED")
    data = read_status("data/packed/COMPLETE.json")
    budget = read_status("data/TOKEN_BUDGET.json")
    eos = read_status("smoke/G2_official/EOS.json")
    if (data["hard_truncated"] or data["eos_suffix_fraction"] != 1.0 or
            min(data["train_close_think"], data["val_close_think"]) < 0.995):
        raise ValueError("Data integrity gate failed")
    queue = json.loads(subprocess.check_output([sys.executable, str(ROOT/"scripts/queue.py"), "list"],
                                               cwd=ROOT))
    jobs = {j["spec"]["name"]: j for j in sorted(queue["jobs"], key=lambda j:j["submitted"])}
    vals, training, inference = {}, {}, {}
    for arm in ("G0", "G3a", "G3b", "G1"):
        val = read_status(f"smoke/{arm}/VAL0.json")
        if val["isolation"]["max_second_document_logit_error"] != 0 or val["validation"]["all"]["rows"] != 1500:
            raise ValueError(f"Invalid FA2 or validation coverage in {arm}")
        if arm == "G0" and val["isolation"]["native_g0_hidden_error"] != 0:
            raise ValueError("G0 is not identical to native HF")
        if arm in ("G3a","G3b"):
            for domain, reference in vals["G0"]["validation"].items():
                actual = val["validation"][domain]
                error = abs(actual["nll"] - reference["nll"])
                bf16_ulp = math.ldexp(1.0, math.frexp(reference["nll"])[1] - 8)
                if (actual["assistant_tokens"] != reference["assistant_tokens"] or
                        actual["rows"] != reference["rows"] or not error <= bf16_ulp):
                    raise ValueError(f"Step-zero NLL differs beyond BF16 precision in {arm}/{domain}")
        vals[arm] = {k:val[k] for k in ("validation","isolation","seconds","gpu","checkout")}
        trials = []
        for micro in (1,2):
            rel = f"calibration/{arm}/mb{micro}/TRAIN_PROFILE.json"
            if not (OUT/rel).exists():
                job = jobs.get(f"{HERE.name}.calibrate.{arm}.mb{micro}")
                if job and job["state"] == "failed" and job["attempts"][-1]["reason"].startswith("oom"):
                    continue
            row = read_status(rel)
            if row["steps"] != 10 or row["world"] != 2 or not row["exact_reload_logits"]:
                raise ValueError(f"Incomplete full-step or checkpoint calibration in {rel}")
            trials.append(row)
        if not trials:
            raise ValueError(f"No viable two-GPU microbatch for {arm}")
        best = min(trials, key=lambda t: mean(t["step_seconds"]))
        cfg = P["training"]
        eta = (cfg["steps"] * mean(best["step_seconds"]) + len(cfg["full_checkpoints"])*best["save_seconds"]
               + (cfg["steps"]//cfg["validation"]["every_steps"])*val["seconds"])
        training[arm] = dict(selected_microbatch=best["microbatch"], grad_accum=best["grad_accum"],
                             estimated_train_val_save_seconds=eta, trials=trials)
    for arm in P["arms"]:
        perf = read_status(f"calibration/{arm}/INFERENCE_PROFILE.json")
        selected = {}
        for length in (P["training"]["sequence_length"],P["evaluation"]["checkpoint_context_limit"]):
            trials = [t for t in perf["trials"] if t["context"]==length and t["preemptions"]==0]
            if not trials:
                raise ValueError(f"No steady profile at context {length} in {arm}")
            selected[length] = max(trials, key=lambda t:t["generated_tokens_per_wall_second"])["slots"]
        inference[arm] = dict(selected_slots=selected, **perf)
    checkout = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    profile = dict(status="COMPLETE",checkout=checkout, training=training, inference=inference,
                   four_groups_concurrent_eta_seconds=max(r["estimated_train_val_save_seconds"] for r in training.values()),
                   eta_scope="12k training steps, 12 validations and 3 saves; 2 GPUs per group; excludes queue and generation")
    write_json(OUT/"calibration/PROFILE.json",profile)
    write_json(OUT/"smoke/SMOKE.json",dict(status="COMPLETE",checkout=checkout,official_audit=audit,
               data_integrity=data, budget=budget, step_zero=vals, eos=eos, calibration="calibration/PROFILE.json"))
    print("Verified training, inference, EOS, document isolation, validation and data coverage.")


def reconcile_official():
    entry = P["evaluation"]
    base = OUT / "eval/G2_official"
    code = read_status("eval/G2_official/CODE_SCORES.json")
    if (code["mode"] != "benchmark" or code.get("arm","G2_official") != "G2_official"
            or code["official_revision"] != entry["upstream_revision"]):
        raise ValueError("Missing full official-revision EvalPlus results")
    code_items = json.loads((base/"CODE_ITEMS.json").read_text())
    reference = entry["reference_percent"]
    results = {}
    bootstrap = np.random.default_rng(42)
    macro_draws = np.zeros(10000)
    for i,name in enumerate(reference["order"]):
        stage = read_status(f"eval/G2_official/{name}/GENERATION_COMPLETE.json")
        if name in code["results"]:
            score = code["results"][name]
            problems = score["scored_problems"]
            fraction = score["pass_at_1,plus"]
            extra = {"base_percent":100*score["pass_at_1,base"]}
            if stage["requests"] != score["submitted_requests"] or stage["problems"] != problems:
                raise ValueError(f"EvalPlus export and offline scorer disagree for {name}")
            items = list(item["plus"] for item in code_items[name].values())
        else:
            score = stage["scores"]
            problems = score["documents"]
            fraction = score["math_verify,none"]
            extra = {}
            items = {}
            with (base/name/(name+".jsonl")).open() as source:
                for line in source:
                    row = json.loads(line)
                    if row["filter"] != "none":
                        continue
                    item = row["doc_id"]
                    if item in items:
                        raise ValueError(f"Repeated benchmark item in {name}: {item}")
                    items[item] = row["math_verify"]
            items = list(items.values())
        per_item = np.asarray(items, dtype=float)
        if (len(per_item) != problems or not np.all((0 <= per_item) & (per_item <= 1))
                or not math.isclose(per_item.mean(),fraction,abs_tol=1e-12)):
            raise ValueError(f"Per-question scores do not reproduce the official {name} score")
        draws = np.empty_like(macro_draws)
        for chunk in np.array_split(draws, 50):
            picked = bootstrap.integers(0,problems,size=(len(chunk),problems))
            chunk[:] = 100*per_item[picked].mean(axis=1)
        macro_draws += draws/len(reference["order"])
        extra["question_bootstrap_95_percent"] = np.quantile(draws,[0.025,0.975]).tolist()
        with (base/name/"lengths.jsonl").open() as source:
            lengths = {}
            for line in source:
                row = json.loads(line)
                key = (row["prompt"],row["seed"])
                if key in lengths and lengths[key] != row:
                    raise ValueError(f"Conflicting duplicate response for {name}: {key}")
                lengths[key] = row
        total = problems * entry["samples"][name]
        if len(lengths) != total:
            raise ValueError(f"{name} has {len(lengths)} unique responses for {total} expected requests")
        rows = list(lengths.values())
        trunc = sum(row["truncated"] for row in rows)
        trunc_gaps = {}
        for row in rows:
            if row["truncated"]:
                gap = row["effective_max_new_tokens"] - row["gen_tokens"]
                trunc_gaps[gap] = trunc_gaps.get(gap,0) + 1
        pct = 100*fraction
        results[name] = dict(problems=problems,samples=entry["samples"][name],requests=total,percent=pct,
                             card_percent=reference["model_card"][i],paper_percent=reference["paper_table_1"][i],
                             delta_card_pp=pct-reference["model_card"][i],delta_paper_pp=pct-reference["paper_table_1"][i],
                             truncated=trunc,truncated_fraction=trunc/total,
                             length_stops_by_cap_minus_returned=trunc_gaps,
                             hit_eos=sum(r["hit_eos"] for r in rows),
                             mean_output_tokens=mean(r["gen_tokens"] for r in rows),**extra)
    macro = mean(r["percent"] for r in results.values())
    total = sum(r["requests"] for r in results.values())
    truncated = sum(r["truncated"] for r in results.values())
    report = dict(status="COMPLETE",arm="G2_official",checkpoint=P["arms"]["G2_official"]["revision"],
                  scorer_revision=entry["upstream_revision"],seed=entry["seed"],benchmarks=results,
                  seven_macro_percent=macro,delta_card_pp=macro-reference["model_card_macro"],
                  delta_paper_pp=macro-reference["paper_macro"],requests=total,truncated=truncated,
                  seven_macro_question_bootstrap_95_percent=np.quantile(macro_draws,[0.025,0.975]).tolist(),
                  uncertainty=dict(unit="whole question with all its replies", draws=10000, seed=42,
                      stratify="benchmark", method="percentile", target="question composition",
                      reference_comparison="published aggregates only; paired reference uncertainty unavailable"),
                  truncated_fraction=truncated/total,nominal_generation_cap=entry["requested_max_new_tokens"],
                  effective_generation_cap="32768 - prompt tokens",training_release=entry["formal_training_release"])
    write_json(base/"G2_RECONCILIATION.json",report)
    print(json.dumps(report,indent=2),flush=True)


def await_preflight():
    expected = {f"{HERE.name}.inference-profile.{arm}" for arm in P["arms"]}
    expected.update(f"{HERE.name}.calibrate.{arm}.mb{micro}" for micro in (1,2)
                    for arm in ("G0","G1","G3a","G3b"))
    while True:
        queue = json.loads(subprocess.check_output([sys.executable,str(ROOT/"scripts/queue.py"),"list"],cwd=ROOT))
        jobs = {j["spec"]["name"]:j for j in sorted(queue["jobs"],key=lambda j:j["submitted"])
                if j["spec"]["name"] in expected}
        if set(jobs) != expected:
            raise ValueError(f"Missing submitted calibration jobs: {sorted(expected-jobs.keys())}")
        for name, job in jobs.items():
            if job["state"] == "failed":
                reason = job["attempts"][-1]["reason"] if job["attempts"] else job.get("reason")
                if ".calibrate." in name and str(reason).startswith("oom"):
                    continue
                failure = dict(status="FAILED", stage=name, job=job["id"], reason=reason,
                               log=job["attempts"][-1].get("log") if job["attempts"] else None)
                write_json(OUT/"smoke/PREFLIGHT_FAILURE.json",failure)
                raise RuntimeError(failure)
        if all(j["state"] in ("complete","failed") for j in jobs.values()):
            preflight()
            return
        time.sleep(30)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["budget","preflight","await-preflight","reconcile-official","export-code"])
    cli.add_argument("--arm",choices=P["arms"])
    cli.add_argument("--step",type=int,choices=P["training"]["full_checkpoints"])
    args = cli.parse_args()
    if args.action == "export-code":
        if not args.arm:
            cli.error("--arm is required for code export")
        export_codes(args.arm,args.step)
    else:
        {"budget":token_budget,"preflight":preflight,"await-preflight":await_preflight,
         "reconcile-official":reconcile_official}[args.action]()
