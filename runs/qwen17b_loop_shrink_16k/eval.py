"""Official G2 serving, generation and mathematics scoring; export code for offline EvalPlus."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "artifacts" / HERE.name
P = json.loads((HERE/"protocol.json").read_text())
E = P["evaluation"]
UP = ROOT/"tmp/loopres-tools/upstream"
MODEL = ROOT/"models/LoopRes-Qwen3-1.7B"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def length_diagnostics(prompt_length, ids, requested=None):
    requested = E["requested_max_new_tokens"] if requested is None else requested
    cap = min(requested, E["checkpoint_context_limit"] - prompt_length)
    if not ids or len(ids) > cap:
        raise ValueError(f"Invalid completed minisgl response: {len(ids)} tokens for budget {cap}")
    eos = ids[-1] in E["eos_token_ids"]
    # With repeat-check disabled the scheduler finishes only on EOS or exhaustion.
    # Its overlap loop advances device_len before delivering the previous batch's token.
    return dict(prompt_tokens=prompt_length, gen_tokens=len(ids), hit_eos=eos,
                requested_max_new_tokens=requested, effective_max_new_tokens=cap,
                hit_effective_cap=len(ids)==cap, hit_32k_trunc=not eos and len(ids)==32768,
                truncated=not eos, termination_reason="eos" if eos else "length",
                effective_cap_minus_returned=cap-len(ids))


@contextmanager
def serving(checkpoint=MODEL, custom=False, slot_limit=None):
    import torch
    if subprocess.check_output(["git","-C",str(UP),"rev-parse","HEAD"],text=True).strip() != E["upstream_revision"]:
        raise ValueError("Upstream checkout mismatch")
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    devices = subprocess.check_output(["nvidia-smi","--query-gpu=uuid,index","--format=csv,noheader"],text=True)
    mapping = dict(line.replace(" ", "").split(",") for line in devices.splitlines())
    gpus = [int(mapping.get(g, g)) for g in visible]
    # Separate queue workers have disjoint physical GPU allocations and port ranges.
    start = 30080 + 32 * min(gpus)
    urls = [f"http://127.0.0.1:{start+2*i}" for i in range(len(gpus))]
    for url in urls:
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", int(url.rsplit(":",1)[1])))
    if custom or slot_limit is not None:
        if len(gpus) != 1:
            raise ValueError("Each queue shard uses exactly one minisgl server")
        sampling = {k:E[k] for k in ("temperature","top_p","top_k")}
        sampling["max_tokens"] = E["requested_max_new_tokens"]
        command = [sys.executable,"-u","-m","runs."+HERE.name+".serving","--model-path",str(checkpoint),
                   "--port",str(start),"--sampling",json.dumps(sampling)]
        if slot_limit is not None:
            command += ["--max-running-requests",str(slot_limit)]
        proc = subprocess.Popen(command,cwd=ROOT,start_new_session=True)
    else:
        proc = subprocess.Popen([sys.executable,"-u","-m","scripts.serve","--checkpoint",str(checkpoint),
                                 "--gpus",*map(str,gpus),"--port",str(start)], cwd=UP, start_new_session=True)
    try:
        for url in urls:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Official server exited with code {proc.returncode}; see checkpoint server logs")
                try:
                    with urllib.request.urlopen(url+"/v1/models",timeout=3) as f:
                        model_path = Path(json.load(f)["data"][0]["root"]).resolve()
                    if model_path != checkpoint.resolve():
                        raise ValueError(f"Unexpected served checkpoint {model_path}")
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(2)
        print("Official servers ready", urls, "GPUs", gpus, torch.cuda.get_device_name(0), flush=True)
        yield urls
    finally:
        if custom or slot_limit is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        proc.wait()


def eos_smoke(url, tokenizer):
    messages = [{"role":"user", "content":"What is 1+1? Give a short answer."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=True, return_dict=False)
    body = json.dumps({"input_ids":prompt, "seed":E["seed"]}).encode()
    req = urllib.request.Request(url+"/generate_ids",body,{"Content-Type":"application/json"})
    with urllib.request.urlopen(req) as f:
        ids = json.load(f)["token_ids"]
    stops = E["eos_token_ids"]
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    if not ids or ids[-1] not in stops or "</think>" not in decoded:
        raise ValueError(f"Short official G2 generation did not close thinking and EOS; tail: {decoded[-160:]}")
    return dict(prompt_tokens=len(prompt), gen_tokens=len(ids), last_id=ids[-1], text=decoded)


def official_smoke():
    import loopres
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    model = AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16)
    if not isinstance(model, loopres.LoopResForCausalLM):
        raise TypeError(type(model))
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    stats = dict(model_type=type(model).__name__, tensors=len(model.state_dict()),
                 eos_ids=model.generation_config.eos_token_id, steps=model.config.steps,
                 loop_layers=model.config.loop_layers, blocks=model.config.attn_res_blocks,
                 window=model.config.previous_step)
    if (stats["eos_ids"], stats["steps"], stats["loop_layers"], stats["blocks"], stats["window"]) != (
        E["eos_token_ids"], 3, [7,21], 2, 1):
        raise ValueError(f"Unexpected official architecture or stopping IDs: {stats}")
    del model
    gc.collect()
    with serving() as urls:
        stats["short_generation"] = eos_smoke(urls[0], tokenizer)
    save(OUT/"smoke/G2_official/EOS.json", dict(status="COMPLETE", **stats))


def official_boundary_smoke():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompt = tokenizer.apply_chat_template([{"role":"user","content":"What is 1+1? Give a short answer."}],
            tokenize=True,add_generation_prompt=True,enable_thinking=True,return_dict=False)
    rows = []
    with serving() as urls:
        for requested in (2,3,4):
            body = json.dumps({"input_ids":prompt,"seed":E["seed"],"max_tokens":requested}).encode()
            request = urllib.request.Request(urls[0]+"/generate_ids",body,{"Content-Type":"application/json"})
            with urllib.request.urlopen(request) as response:
                ids = json.load(response)["token_ids"]
            rows.append(length_diagnostics(len(prompt), ids, requested))
    if not any(r["truncated"] for r in rows):
        raise RuntimeError("The diagnostic prompt did not exercise a length stop")
    save(OUT/"smoke/G2_official/LENGTH_STOP.json",dict(status="COMPLETE",trials=rows))


def generate(benchmark, arm="G2_official"):
    import yaml
    sys.path.insert(0, str(UP))
    from scripts import eval as official
    from minisgl.scheduler.repeat import ends_in_repeat
    os.chdir(UP)
    config = yaml.safe_load((UP/"configs/eval.yaml").read_text())
    checkpoint = MODEL
    slots = None
    if arm != "G2_official":
        checkpoint = OUT/"runs"/arm/"serving_12000"
        manifest = json.loads((checkpoint/"EXPORT.json").read_text())
        if (manifest["arm"],manifest["step"]) != (arm,P["training"]["main_eval_step"]):
            raise ValueError("Wrong full-training evaluation checkpoint")
        profiles = json.loads((OUT/"calibration/PROFILE.json").read_text())
        slots = profiles["inference"][arm]["selected_slots"][str(E["checkpoint_context_limit"])]
    target = OUT/"eval"/arm/benchmark
    target.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    checkout = subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    lock = threading.Lock()
    # Observe raw responses before the official scorer strips the stop token.
    def observed_open(request, *args, **kwargs):
        if not isinstance(request, urllib.request.Request) or not request.full_url.endswith("/generate_ids"):
            return urllib.request.urlopen(request, *args, **kwargs)
        try:
            return generate_response(request, *args, **kwargs)
        except Exception:
            # The upstream client returns its borrowed slot only after a successful read.
            url = urllib.parse.urlsplit(request.full_url)
            servers.free.put(f"{url.scheme}://{url.netloc}")
            raise

    def generate_response(request, *args, **kwargs):
        with urllib.request.urlopen(request, *args, **kwargs) as response:
            raw = response.read()
        sent = json.loads(request.data)
        ids = json.loads(raw)["token_ids"]
        prompt = sent["input_ids"]
        row = dict(prompt=hashlib.sha1(json.dumps(prompt).encode()).hexdigest(), seed=sent["seed"],
                   **length_diagnostics(len(prompt), ids), has_close_think=151668 in ids,
                   has_boxed="\\boxed" in servers.tokenizer.decode(ids),
                   tail_1024_ends_in_repeat=ends_in_repeat(servers.tokenizer.decode(ids[-1024:])))
        with lock, (target/"lengths.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        return io.BytesIO(raw)
    official.urllib = SimpleNamespace(request=SimpleNamespace(Request=urllib.request.Request, urlopen=observed_open))
    with serving(checkpoint,custom=arm not in ("G0","G2_official"),slot_limit=slots) as urls:
        servers = official.Servers.connect(urls, target/"replies.jsonl", E["seed"])
        entry = config["benchmarks"][benchmark]
        if "evalplus" in entry:
            problems = [json.loads(line) for line in Path(entry["problems"]).read_text().splitlines()]
            repeated = [p for p in problems for _ in range(entry["samples"])]
            records = official.evalplus_replies(servers.generate, servers.tokenizer, entry["evalplus"], repeated)
            if len(records) != len(repeated):
                raise RuntimeError("Incomplete code generations")
            tmp = target/(benchmark+".tmp")
            with tmp.open("w") as f:
                for row in records:
                    f.write(json.dumps(row)+"\n")
            tmp.replace(target/(benchmark+".jsonl"))
            result = dict(stage="solutions_exported", requests=len(records), problems=len(problems))
        else:
            scores = official.run(servers,config,[benchmark],target,E["seed"])
            result = dict(stage="scored", scores=scores[benchmark])
    save(target/"GENERATION_COMPLETE.json", dict(status="COMPLETE",benchmark=benchmark,
         seconds=time.monotonic()-started, official_revision=E["upstream_revision"],
         checkout=checkout,
         **result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["official-smoke","official-boundary-smoke","generate"])
    cli.add_argument("--benchmark", choices=E["samples"])
    cli.add_argument("--arm", choices=P["arms"], default="G2_official")
    args = cli.parse_args()
    if args.action == "official-smoke":
        official_smoke()
    elif args.action == "official-boundary-smoke":
        official_boundary_smoke()
    elif args.benchmark:
        generate(args.benchmark,args.arm)
    else:
        cli.error("--benchmark is required for generation")
