"""Exchange official EvalPlus archives and receipts through the existing private VS Code workspace."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

from scripts.common import read, write, utc
from .checkpoints import ARMS, FINAL, PROTOCOL, STEPS, eval_path, TIER1
from .main import OUT, ROOT

BASE=ROOT/OUT
EXCHANGE=ROOT/"tmp"/OUT.name/"TIER_EVALPLUS.json"
REV=PROTOCOL["evaluation"]["upstream_revision"]


def open_editor(path):
    try:
        result=subprocess.run(["code-server","--reuse-window",str(path)],timeout=30,check=False)
    except (subprocess.TimeoutExpired,OSError) as exc:
        print(f"Editor notification deferred: {exc}",flush=True)
        return
    if result.returncode:
        print(f"Editor open returned {result.returncode}: {path}",flush=True)


def save_scores(parent,arm,step,reply):
    scores=reply["scores"]
    items=reply["items"]
    manifest=read(parent/"CODE_EXPORT.json")
    if (manifest["arm"],manifest["step"],manifest["official_revision"],manifest["status"])!=(arm,step,REV,"COMPLETE"):
        raise ValueError("Wrong export for the returned scores")
    if (scores["arm"],scores["step"],scores["mode"],scores["status"],scores["official_revision"])!=(arm,step,"benchmark","COMPLETE",REV):
        raise ValueError("Wrong returned score identity")
    for bench in TIER1[1:]:
        count=manifest["benchmarks"][bench]
        s=scores["results"][bench]
        values=[item["plus"] for item in items[bench].values()]
        if (s["submitted_requests"],s["scored_problems"],len(values))!=(count["requests"],count["problems"],count["problems"]):
            raise ValueError(f"Wrong {bench} sample counts")
        if not all(0<=v<=1 for v in values) or abs(sum(values)/len(values)-s["pass_at_1,plus"])>1e-10:
            raise ValueError(f"Wrong {bench} per-question scores")
    write(parent/"CODE_ITEMS.json",items)
    write(parent/"CODE_SCORES.json",scores)


def relay():
    import fcntl
    EXCHANGE.parent.mkdir(parents=True,exist_ok=True)
    with EXCHANGE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=None
        displayed=set()
        last_open=0
        health=EXCHANGE.with_name("TIER_RELAY_READY.json")
        if not health.exists() and not EXCHANGE.exists():
            write(EXCHANGE,dict(action="PING",probe=utc()))
            open_editor(EXCHANGE)
        while True:
            if not health.exists() and EXCHANGE.is_file():
                try:
                    ping=read(EXCHANGE)
                except json.JSONDecodeError:
                    time.sleep(2)
                    continue
                if ping.get("action")=="PONG":
                    write(health,dict(status="COMPLETE",probe=ping["probe"],utc=utc()))
            if active is not None:
                arm,step=active
                parent=BASE/eval_path(arm,step)
                try:
                    response=read(EXCHANGE)
                except (FileNotFoundError,json.JSONDecodeError):
                    time.sleep(5)
                    continue
                if response.get("action")=="SCORED" and (response.get("arm"),response.get("step"))==active:
                    save_scores(parent,arm,step,response)
                    print(f"Imported {arm} step {step} official scores",flush=True)
                    active=None
                elif time.monotonic()-last_open>300:
                    open_editor(EXCHANGE)
                    last_open=time.monotonic()
            ready=[(a,s) for s in (FINAL,*[n for n in STEPS if n!=FINAL]) for a in ARMS
                   if (BASE/eval_path(a,s)/"CODE_EXPORT.json").is_file() and
                      not (BASE/eval_path(a,s)/"CODE_SCORES.json").is_file()]
            if active is None:
                rows=[read(p) for p in (BASE/"eval").glob("**/TIER1.json")]
                keys={(r["arm"],r["step"]) for r in rows}
                if keys-displayed:
                    md=BASE/"tiered/TIER1_PROGRESS.md"
                    md.parent.mkdir(parents=True,exist_ok=True)
                    lines=["# Vesta Tier 1", "", "| Step | Arm | MATH-500 % | HumanEval+ % | MBPP+ % |",
                           "| --- | --- | --- | --- | --- |"]
                    for r in sorted(rows,key=lambda r:(r["step"],r["arm"])):
                        lines.append("| "+" | ".join([str(r["step"]),r["arm"],*(f"{r['percent'][b]:.2f}" for b in TIER1)])+" |")
                    md.write_text("\n".join(lines)+"\n",encoding="utf8")
                    print(utc(),lines[-1],md,flush=True)
                    open_editor(md)
                    displayed=keys
                if len(displayed)==len(ARMS)*len(STEPS):
                    return
                if ready:
                    arm,step=active=ready[0]
                    parent=BASE/eval_path(arm,step)
                    previous=read(EXCHANGE) if EXCHANGE.exists() else {}
                    if (previous.get("action"),previous.get("arm"),previous.get("step"))==("SCORED",arm,step):
                        continue
                    payload=base64.b64encode((parent/"CODE_EXPORT.zip").read_bytes()).decode("ascii")
                    write(EXCHANGE,dict(action="SCORE",arm=arm,step=step,archive=payload))
                    open_editor(EXCHANGE)
                    last_open=time.monotonic()
            time.sleep(12)


def score(request,response,runtime):
    req=read(request)
    arm,step=req["arm"],req["step"]
    if req["action"]!="SCORE":
        raise ValueError("Expected an EvalPlus archive")
    parent=BASE/eval_path(arm,step)
    parent.mkdir(parents=True,exist_ok=True)
    scratch=parent/".CODE_EXPORT.zip.partial"
    scratch.write_bytes(base64.b64decode(req["archive"],validate=True))
    with ZipFile(scratch) as bundle:
        m=json.loads(bundle.read("CODE_EXPORT.json"))
        if bundle.testzip() is not None or (m["arm"],m["step"],m["official_revision"],m["status"])!=(arm,step,REV,"COMPLETE"):
            raise ValueError("Invalid scoring archive")
    archive=parent/"CODE_EXPORT.zip"
    if archive.exists() and archive.read_bytes()!=scratch.read_bytes():
        raise ValueError("Conflicting export for the same checkpoint")
    scratch.replace(archive)
    write(parent/"CODE_EXPORT.json",m)
    out=runtime/"scoring"/arm/f"step_{step}"
    if not (parent/"CODE_SCORES.json").exists():
        env=dict(os.environ,PATH=str(runtime/"tools/bin")+os.pathsep+os.environ["PATH"])
        subprocess.run([str(runtime/"score-env/bin/python"),"-u","-m","runs."+OUT.name+".score_codes",
            "--upstream",str(runtime/"upstream"),"--image",str(runtime/"evalplus-v0.3.1"),
            "--problems",str(runtime/"data/benchmarks"),"--out",str(out),"--archive",str(archive)],
            cwd=ROOT,env=env,check=True)
        save_scores(parent,arm,step,dict(scores=read(out/"CODE_SCORES.json"),items=read(out/"CODE_ITEMS.json")))
    write(response,dict(action="SCORED",arm=arm,step=step,scores=read(parent/"CODE_SCORES.json"),
                        items=read(parent/"CODE_ITEMS.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("relay")
    worker=sub.add_parser("score")
    worker.add_argument("request",type=Path)
    worker.add_argument("response",type=Path)
    worker.add_argument("--runtime",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="relay":
        relay()
    else:
        score(args.request,args.response,args.runtime)
