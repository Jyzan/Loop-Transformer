"""Queue the two evaluation tiers and publish scores as each checkpoint finishes."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import time

from scripts.common import read, write, utc
from .checkpoints import ARMS, FINAL, PROTOCOL, STEPS, TIER1, TIER2, eval_path
from .main import HERE, ROOT, OUT, PYTHON, evaluation_batches

MODULE = "runs." + HERE.name
BASE = ROOT / OUT
APPROVAL = Path("tiered/TIER1_CONFIRMED.json")


def install(gpus, *, retry_after_training=False):
    from scripts import queue as q
    profiles = read(BASE/"calibration/PROFILE.json")
    if profiles["status"] != "COMPLETE":
        raise ValueError("GPU calibration is incomplete")
    if set(TIER1 + TIER2) != set(PROTOCOL["evaluation"]["samples"]):
        raise ValueError("Tier partition differs from the frozen benchmark list")
    with q.state(write=True) as jobs:
        latest = {j["spec"]["name"]:j for j in jobs}
        names = {name:j for name,j in latest.items() if j["state"] not in ("failed","skipped")}
        training = {a:names[HERE.name+".train."+a] for a in ARMS}
        training_ids = [j["id"] for j in training.values()]
        retried = []

        def ensure(name, module, args, receipt, after=(), priority=0, batches=None, tier1=False):
            name = HERE.name + "." + name
            after = list(after)
            job = names.get(name)
            previous = latest.get(name)
            retry = (retry_after_training and tier1 and job is None
                     and previous is not None and previous["state"] == "failed")
            if retry or (job is not None and job.get("retry_after_training")):
                priority = 0
                after = list(dict.fromkeys([*after, *training_ids]))
            spec = q.normalize(dict(name=name, argv=[str(PYTHON),"-u","-m",MODULE+"."+module,*map(str,args)],
                complete=(OUT/receipt).as_posix(), cwd=".", after=after, priority=priority,
                gpu_count=int(batches is not None), gpu_indices=list(gpus) if batches else None,
                batch_profiles=batches or [], max_retries=len(batches)-1 if batches else 0))
            if job is None:
                job = q.new_job(spec)
                if retry:
                    job["retry_after_training"] = True
                    retried.append((name, previous["id"], job["id"]))
                names[name]=job
                jobs.append(job)
            elif job["spec"] != spec:
                old=job["spec"]
                if any(old.get(k)!=v for k,v in spec.items() if k not in ("after","priority")):
                    raise ValueError(f"Conflicting existing task {name}")
                if job["state"] != "queued" or job["attempts"]:
                    raise ValueError(f"Cannot reorder dispatched task {name}")
                job["spec"]=spec
            return job["id"]

        reports = {s:[] for s in STEPS}
        for step in STEPS:
            for arm in ARMS:
                final = step == FINAL
                label = arm if final else f"{arm}.step_{step}"
                rel = eval_path(arm,step)
                opts = [] if final else ["--step",step]
                cp = training[arm]["id"] if final else ensure(f"checkpoint.{label}","tiers",
                    ["checkpoint",arm,step,training[arm]["id"]], Path("runs")/arm/f"serving_{step}/EXPORT.json")
                batches=evaluation_batches(profiles["inference"][arm],PROTOCOL["evaluation"]["checkpoint_context_limit"])
                ids = [ensure(f"evaluate.{label}.{b}","eval",
                         ["generate","--arm",arm,"--benchmark",b,"--slots","{batch_size}",*opts],
                         rel/b/"GENERATION_COMPLETE.json",[cp],100 if final else 50,batches,tier1=True) for b in TIER1]
                export=ensure("export-code."+label,"report",["export-code","--arm",arm,*opts],
                              rel/"CODE_EXPORT.json",ids[1:],110)
                reports[step].append(ensure("tier1."+label,"tiers",["report",arm,step,1],
                    rel/"TIER1.json",[ids[0],export],110))
                ensure("quality.tier1."+label,"generation_quality",["--arm",arm,"--step",step,"--tier","tier1"],
                    rel/"QUALITY_TIER1.json",[reports[step][-1]])
        compare = {s:ensure(f"tier1.table.{s}","tiers",["table",s,1],
            Path("tiered")/f"step_{s}/TIER1.json",ids,110) for s,ids in reports.items()}
        gate=ensure("tier2.confirmation","tiers",["await-confirmation"],APPROVAL,[compare[FINAL]])
        final_reports=[]
        for arm in ARMS:
            batches=evaluation_batches(profiles["inference"][arm],PROTOCOL["evaluation"]["checkpoint_context_limit"])
            rel=eval_path(arm,FINAL)
            ids=[ensure(f"evaluate.{arm}.{b}","eval",["generate","--arm",arm,"--benchmark",b,"--slots","{batch_size}"],
                    rel/b/"GENERATION_COMPLETE.json",[training[arm]["id"],gate],-10,batches) for b in TIER2]
            final_reports.append(ensure("seven."+arm,"tiers",["report",arm,FINAL,2],rel/"SEVEN.json",ids))
            ensure("quality.seven."+arm,"generation_quality",["--arm",arm,"--step",FINAL,"--tier","seven"],
                rel/"QUALITY_SEVEN.json",[final_reports[-1]])
        ensure("seven.table","tiers",["table",FINAL,2],Path("tiered")/f"step_{FINAL}/SEVEN.json",final_reports)
        snapshot = {}
        for step in STEPS:
            snapshot[str(step)] = {}
            for arm in ARMS:
                label = arm if step == FINAL else f"{arm}.step_{step}"
                group = {}
                for bench in TIER1 + (TIER2 if step == FINAL else ()):
                    j = names[HERE.name+f".evaluate.{label}.{bench}"]
                    group[bench] = dict(job=j["id"], priority=j["spec"]["priority"], after=j["spec"]["after"])
                snapshot[str(step)][arm] = group
    write(BASE/"tiered/SCHEDULE.json",dict(status="COMPLETE",utc=utc(),checkpoints=snapshot,
          train_jobs={a:j["id"] for a,j in training.items()},tier1_tables=compare,
          final_tier2_gate=gate,confirmation=APPROVAL.as_posix()))
    print(f"Tier 1: {len(STEPS)*len(ARMS)*len(TIER1)} GPU jobs. Tier 2: {len(ARMS)*len(TIER2)} final jobs behind {gate}.")
    if retry_after_training:
        for name, previous, current in retried:
            print(f"Retry {name}: {previous} -> {current}")


def checkpoint(arm,step,training):
    from scripts import queue as q
    parent=BASE/"runs"/arm
    source=parent/f"step_{step}.pt"
    dest=parent/f"serving_{step}"
    while not source.exists():
        with q.state() as jobs:
            state=next(j["state"] for j in jobs if j["id"]==training)
        if state in ("failed","skipped","complete") and not source.exists():
            raise RuntimeError(f"{training} {state} without {source}")
        time.sleep(20)
    import torch
    from safetensors.torch import save_file
    from .checkpoints import serving_layout
    torch.set_num_threads(2)
    state=torch.load(source,map_location="cpu",mmap=True,weights_only=True)
    if (state["arm"],state["step"])!=(arm,step):
        raise ValueError("Training checkpoint identity mismatch")
    tensors={k.removeprefix("backbone."):v.to(torch.bfloat16).contiguous()
             for k,v in zip(state["names"],state["master"],strict=True)}
    n=sum(t.numel() for t in tensors.values())
    if len(tensors)!=len(state["master"]) or n!=PROTOCOL["arms"][arm]["trainable_parameters"]:
        raise ValueError("Incomplete checkpoint parameters")
    with tempfile.TemporaryDirectory(dir=parent) as scratch:
        stage=Path(scratch)/"serving"
        stage.mkdir()
        serving_layout(arm,stage,initial=False)
        save_file(tensors,stage/"model.safetensors")
        write(stage/"EXPORT.json",dict(status="COMPLETE",arm=arm,step=step,trainable_parameters=n,source=source.name))
        stage.rename(dest)


def results(arm,step,tier):
    parent=BASE/eval_path(arm,step)
    names=TIER1 if tier==1 else TIER1+TIER2
    while not (parent/"CODE_SCORES.json").is_file():
        time.sleep(20)
    code=read(parent/"CODE_SCORES.json")
    items=read(parent/"CODE_ITEMS.json")
    ref=read(BASE/"eval/G2_official/G2_RECONCILIATION.json")["benchmarks"]
    rev=PROTOCOL["evaluation"]["upstream_revision"]
    if (code["status"],code["mode"],code["arm"],code["step"],code["official_revision"])!=("COMPLETE","benchmark",arm,step,rev):
        raise ValueError("Offline scores do not match the checkpoint")
    scores={}
    for name in names:
        d=parent/name
        gen=read(d/"GENERATION_COMPLETE.json")
        if (gen["status"],gen["arm"],gen["step"],gen["benchmark"],gen["official_revision"])!=("COMPLETE",arm,step,name,rev):
            raise ValueError(f"Wrong generation receipt in {d}")
        if name in ("mbpp_plus","humaneval_plus"):
            score=code["results"][name]
            value=score["pass_at_1,plus"]
            per=[v["plus"] for v in items[name].values()]
            if (gen["requests"],score["submitted_requests"])!=(ref[name]["requests"],)*2:
                raise ValueError("Incomplete code generation or scoring")
        else:
            value=gen["scores"]["math_verify,none"]
            with (d/(name+".jsonl")).open() as f:
                pairs=[(r["doc_id"],r["math_verify"]) for r in map(json.loads,f) if r["filter"]=="none"]
            if len(dict(pairs))!=len(pairs):
                raise ValueError("Duplicate math scores")
            per=list(dict(pairs).values())
        if len(per)!=ref[name]["problems"] or not all(0<=v<=1 for v in per) or not math.isclose(sum(per)/len(per),value,abs_tol=1e-12):
            raise ValueError(f"Incomplete official scores for {name}")
        scores[name]=100*value
    return dict(status="COMPLETE",arm=arm,step=step,tier=tier,percent=scores,macro_percent=sum(scores.values())/len(scores),utc=utc())


def table(step,tier):
    filename="TIER1" if tier==1 else "SEVEN"
    rows=[read(BASE/eval_path(a,step)/(filename+".json")) for a in ARMS]
    names=TIER1 if tier==1 else TIER1+TIER2
    for a,r in zip(ARMS, rows):
        if (r["status"],r["arm"],r["step"],set(r["percent"]))!=("COMPLETE",a,step,set(names)):
            raise ValueError("Incomplete comparison")
    official=read(BASE/"eval/G2_official/G2_RECONCILIATION.json")
    g2={b:official["benchmarks"][b]["percent"] for b in names}
    dest=BASE/"tiered"/f"step_{step}"
    dest.mkdir(parents=True,exist_ok=True)
    labels=["组别",*names,"宏平均 %"]
    values=[[r["arm"],*(f"{r['percent'][b]:.2f}" for b in names),f"{r['macro_percent']:.2f}"] for r in rows]
    values.append(["G2 官方权重",*(f"{g2[b]:.2f}" for b in names),f"{sum(g2.values())/len(g2):.2f}"])
    lines=["| "+" | ".join(row)+" |" for row in [labels,["---"]*len(labels),*values]]
    lines.extend(["", "### EvalPlus Base 与 Plus 的 pass@1（%）", "",
                  "| 组别 | HumanEval Base | HumanEval Plus | MBPP Base | MBPP Plus |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    code_tests = {}
    primary = {row["arm"]: row["percent"] for row in rows}
    primary["G2_official"] = g2
    for arm in (*ARMS, "G2_official"):
        rel = Path("eval/G2_official") if arm == "G2_official" else eval_path(arm, step)
        code = read(BASE/rel/"CODE_SCORES.json")
        expected_step = None if arm == "G2_official" else step
        if ((code["status"], code["mode"], code["arm"], code.get("step"), code["official_revision"])
                != ("COMPLETE", "benchmark", arm, expected_step, PROTOCOL["evaluation"]["upstream_revision"])):
            raise ValueError(f"Code scores do not match the checkpoint for {arm}")
        code_tests[arm] = {b:{level:100*code["results"][b]["pass_at_1,"+level] for level in ("base","plus")}
                           for b in TIER1[1:]}
        if any(not math.isclose(code_tests[arm][b]["plus"], primary[arm][b], abs_tol=1e-10)
               for b in TIER1[1:]):
            raise ValueError(f"EvalPlus supplementary and primary results disagree for {arm}")
        cells = [f"{code_tests[arm][b][level]:.2f}" for b in TIER1[1:] for level in ("base","plus")]
        lines.append("| "+" | ".join([arm,*cells])+" |")
    (dest/(filename+".md")).write_text(f"# Qwen3-1.7B · step {step} · {filename}\n\n"+"\n".join(lines)+"\n",encoding="utf8")
    write(dest/(filename+".json"),dict(status="COMPLETE",step=step,tier=tier,groups=rows,G2_official=g2,
                                      code_pass_at_1_percent=code_tests,utc=utc()))
    print("\n".join(lines),flush=True)


def confirm():
    report=BASE/"tiered"/f"step_{FINAL}/TIER1.json"
    r=read(report)
    if (r["status"],r["tier"],r["step"],[a["arm"] for a in r["groups"]])!=("COMPLETE",1,FINAL,list(ARMS)):
        raise ValueError("The final-checkpoint Tier 1 comparison is incomplete")
    write(BASE/APPROVAL,dict(status="COMPLETE",step=FINAL,reviewed_report=str(report.relative_to(BASE)),utc=utc()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest="action",required=True)
    cp=subs.add_parser("checkpoint")
    cp.add_argument("arm",choices=ARMS)
    cp.add_argument("step",type=int,choices=[s for s in STEPS if s!=FINAL])
    cp.add_argument("training")
    for action in ("report","table"):
        sub=subs.add_parser(action)
        if action=="report":
            sub.add_argument("arm",choices=ARMS)
        sub.add_argument("step",type=int,choices=STEPS)
        sub.add_argument("tier",type=int,choices=(1,2))
    subs.add_parser("await-confirmation")
    retry = subs.add_parser("retry-tier1")
    retry.add_argument("--gpus", nargs="+", required=True, type=int)
    args=parser.parse_args()
    if args.action=="checkpoint":
        checkpoint(args.arm,args.step,args.training)
    elif args.action=="await-confirmation":
        while not (BASE/APPROVAL).is_file():
            time.sleep(20)
    elif args.action=="retry-tier1":
        install(args.gpus, retry_after_training=True)
    elif args.tier==2 and args.step!=FINAL:
        parser.error("Seven-task reports require the final checkpoint")
    elif args.action=="report":
        name="TIER1" if args.tier==1 else "SEVEN"
        write(BASE/eval_path(args.arm,args.step)/(name+".json"),results(args.arm,args.step,args.tier))
    else:
        table(args.step,args.tier)
