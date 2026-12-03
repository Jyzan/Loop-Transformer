"""Official G2 serving, generation and mathematics scoring; export code for offline EvalPlus."""

import argparse
from contextlib import contextmanager, ExitStack
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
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


def finish_interrupted_cache(path):
    """Recover an unterminated final append without changing completed reply records."""
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb") as source:
        source.seek(-1, os.SEEK_END)
        if source.read(1) == b"\n":
            return
        source.seek(0)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as out:
            for line in source:
                if line.endswith(b"\n"):
                    out.write(line)
                else:
                    try:
                        json.loads(line)
                    except ValueError:
                        print(f"Retrying the uncommitted last reply in {path}", flush=True)
                        break
                    out.write(line + b"\n")
    temporary.replace(path)


def restore_response_lengths(path, saved):
    """Keep diagnostics for replies already committed by the official client before a retry."""
    if not path.exists() and not saved:
        return
    retained = {}
    changed = False
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                changed = True
                continue
            key = (row["prompt"], row["seed"])
            if key not in saved:
                changed = True
                continue
            if len(saved[key]) + int(row["hit_eos"]) != row["gen_tokens"]:
                raise ValueError(f"Cached output and diagnostics disagree for {key}")
            if key in retained and row != retained[key]:
                raise ValueError(f"Conflicting cached diagnostics for {key}")
            changed |= key in retained or not line.endswith("\n")
            retained[key] = row
    if retained.keys() != saved.keys():
        raise ValueError("A cached generation has no verified length record")
    if changed:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as out:
            for row in retained.values():
                out.write(json.dumps(row) + "\n")
        temporary.replace(path)


def find_serving_port(count):
    # Upstream reserves the HTTP port and the immediately following worker port.
    for _ in range(32):
        with ExitStack() as sockets:
            first = sockets.enter_context(socket.socket())
            first.bind(("127.0.0.1", 0))
            base = first.getsockname()[1]
            if base + 2 * count > 65536:
                continue
            try:
                for port in range(base + 1, base + 2 * count):
                    probe = sockets.enter_context(socket.socket())
                    probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return base
    raise RuntimeError(f"No available range for {count} miniSGL servers")


@contextmanager
def serving_startup(count):
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".serving-startup.lock").open("a") as lock:
        # Keep queue workers from reselecting a port between probing and server readiness.
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield find_serving_port(count)


@contextmanager
def serving(checkpoint=MODEL, custom=False, slot_limit=None):
    import torch
    if subprocess.check_output(["git","-C",str(UP),"rev-parse","HEAD"],text=True).strip() != E["upstream_revision"]:
        raise ValueError("Upstream checkout mismatch")
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    devices = subprocess.check_output(["nvidia-smi","--query-gpu=uuid,index","--format=csv,noheader"],text=True)
    mapping = dict(line.replace(" ", "").split(",") for line in devices.splitlines())
    gpus = [int(mapping.get(g, g)) for g in visible]
    use_custom_launcher = custom or slot_limit is not None
    if use_custom_launcher and len(gpus) != 1:
        raise ValueError("Each queue shard uses exactly one minisgl server")

    proc = None
    try:
        with serving_startup(len(gpus)) as start:
            urls = [f"http://127.0.0.1:{start+2*i}" for i in range(len(gpus))]
            if use_custom_launcher:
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
        if proc is not None:
            if use_custom_launcher:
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


def bind_manifest(serving_client, rows):
    """Send the frozen token sequences through the official client's cache and sampler."""
    frozen = {tuple(row["prompt_token_ids"]): row["prompt_token_ids"] for row in rows}
    expected = {(row["prompt_hash"], seed) for row in rows for seed in row["sample_seeds"]}
    if len(expected) != sum(len(row["sample_seeds"]) for row in rows):
        raise ValueError("Duplicate prompt and seed in the benchmark manifest")
    if not serving_client.saved.keys() <= expected:
        raise ValueError("Cached reply does not belong to this benchmark manifest")
    generate = serving_client.generate

    def generate_frozen(prompts):
        try:
            inputs = [frozen[tuple(prompt)] for prompt in prompts]
        except KeyError:
            raise ValueError("The official benchmark requested a prompt outside the frozen manifest") from None
        return generate(inputs)

    serving_client.generate = generate_frozen
    return expected


def generate(benchmark, arm="G2_official", slots=None, step=None):
    from .checkpoints import FINAL, TIER2, check_benchmark, eval_path
    from .prompt_manifest import load_benchmark
    if arm != "G2_official" and step is None:
        step = FINAL
    check_benchmark(arm, step, benchmark)
    rows = load_benchmark(benchmark)
    if arm != "G2_official" and benchmark in TIER2:
        approval = json.loads((OUT/"tiered/TIER1_CONFIRMED.json").read_text())
        if (approval.get("status"),approval.get("step")) != ("COMPLETE",FINAL):
            raise ValueError("Tier 2 requires the confirmed final Tier 1 report")
    import yaml
    sys.path.insert(0, str(UP))
    from scripts import eval as official
    from minisgl.scheduler.repeat import ends_in_repeat
    os.chdir(UP)
    config = yaml.safe_load((UP/"configs/eval.yaml").read_text())
    checkpoint = MODEL
    if arm == "G2_official" and slots is not None:
        raise ValueError("The published G2 server uses its official concurrency settings")
    if arm != "G2_official":
        checkpoint = OUT/"runs"/arm/f"serving_{step}"
        manifest = json.loads((checkpoint/"EXPORT.json").read_text())
        if (manifest["arm"],manifest["step"]) != (arm,step):
            raise ValueError("Serving checkpoint arm or step mismatch")
        profiles = json.loads((OUT/"calibration/PROFILE.json").read_text())
        from .main import evaluation_batches
        measured = profiles["inference"][arm]
        context = E["checkpoint_context_limit"]
        if slots is None:
            slots = measured["selected_slots"][str(context)]
        if slots not in {b["batch_size"] for b in evaluation_batches(measured, context)}:
            raise ValueError(f"Uncalibrated serving concurrency {slots} for {arm}")
    parent = OUT/"eval"/arm if arm == "G2_official" else OUT/eval_path(arm, step)
    target = parent/benchmark
    target.mkdir(parents=True,exist_ok=True)
    incomplete_self_eval = arm != "G2_official" and not (target/"GENERATION_COMPLETE.json").exists()
    if incomplete_self_eval:
        finish_interrupted_cache(target/"replies.jsonl")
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
        sent = json.loads(request.data)
        prompt = sent["input_ids"]
        prompt_hash = hashlib.sha1(json.dumps(prompt).encode()).hexdigest()
        if (prompt_hash, sent["seed"]) not in expected:
            raise ValueError("Outgoing prompt and seed do not match the frozen manifest")
        with urllib.request.urlopen(request, *args, **kwargs) as response:
            raw = response.read()
        ids = json.loads(raw)["token_ids"]
        row = dict(prompt=prompt_hash, seed=sent["seed"],
                   **length_diagnostics(len(prompt), ids), has_close_think=151668 in ids,
                   has_boxed="\\boxed" in servers.tokenizer.decode(ids),
                   tail_1024_ends_in_repeat=ends_in_repeat(servers.tokenizer.decode(ids[-1024:])))
        with lock, (target/"lengths.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        return io.BytesIO(raw)
    official.urllib = SimpleNamespace(request=SimpleNamespace(Request=urllib.request.Request, urlopen=observed_open))
    with serving(checkpoint,custom=arm not in ("G0","G2_official"),slot_limit=slots) as urls:
        tokenizer = official.load_tokenizer(str(MODEL))
        servers = official.Servers(urls, tokenizer, target/"replies.jsonl", E["seed"])
        expected = bind_manifest(servers, rows)
        if incomplete_self_eval:
            restore_response_lengths(target/"lengths.jsonl", servers.saved)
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
        if set(servers.saved) != expected:
            raise ValueError("Generated prompt and seed identities differ from the frozen benchmark")
    save(target/"GENERATION_COMPLETE.json", dict(status="COMPLETE",benchmark=benchmark,
         prompt_manifest="prompt_manifest/manifest.jsonl", prompt_problems=len(rows),
         prompt_requests=len(expected), tokenizer_revision=P["data"]["tokenizer_revision"],
         seconds=time.monotonic()-started, official_revision=E["upstream_revision"],
         checkout=checkout, arm=arm, step=step, max_running_requests_override=slots,
         **result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["official-smoke","official-boundary-smoke","generate"])
    cli.add_argument("--benchmark", choices=E["samples"])
    cli.add_argument("--arm", choices=P["arms"], default="G2_official")
    cli.add_argument("--step", type=int, choices=P["training"]["full_checkpoints"])
    cli.add_argument("--slots", type=int, help="Measured per-GPU concurrency for a self-trained checkpoint")
    args = cli.parse_args()
    if args.action == "official-smoke":
        official_smoke()
    elif args.action == "official-boundary-smoke":
        official_boundary_smoke()
    elif args.benchmark:
        generate(args.benchmark,args.arm,args.slots,args.step)
    else:
        cli.error("--benchmark is required for generation")
