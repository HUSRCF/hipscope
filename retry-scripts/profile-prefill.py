#!/usr/bin/env python3
"""Profile native daemon prefill without the CLI's child shutdown path."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import time


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("daemon")
parser.add_argument("model")
parser.add_argument("run", type=Path)
parser.add_argument("--rows", type=lambda s: [int(n) for n in s.split(",")], default=[64, 256])
parser.add_argument("--plain", action="store_true")
parser.add_argument("--runtime-defaults", action="store_true",
                    help="leave speculation, engine and KV settings unset on load")
parser.add_argument("--text", type=Path, help="use real generate requests rather than synthetic prefill")
parser.add_argument("--input-chars", type=int, default=3800, help="excerpt size for real requests")
parser.add_argument("--output-tokens", type=int, default=1, help="output cap for real requests")
parser.add_argument("--include-prefill", action="store_true", help="run the prefill ladder before real requests")
parser.add_argument("--long-real", action="store_true", help="run one prompt that asks for a long answer")
parser.add_argument("--request-timeout", type=int, default=100, help="seconds per non-load request")
args = parser.parse_args()
out = args.run
argv = [args.daemon]
if not args.plain:
    argv[:0] = ["rocprofv3", "--kernel-trace", "-f", "csv", "-d", str(out / "rocprof"), "--"]


def timeout(*_):
    raise TimeoutError("Native request timed out")


signal.signal(signal.SIGALRM, timeout)

with (out / "wire.jsonl").open("w", encoding="utf-8") as wire:
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")

    def stamp():
        return {"mono": time.monotonic_ns(),
                "raw": time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)}

    def request(label, cmd, terminal):
        notice = {"label": label, "stage": "start", "command": cmd["type"]}
        print(json.dumps(notice), flush=True)
        start = stamp()
        limit_s = 150 if label == "load" else args.request_timeout
        first_ms = None
        signal.alarm(limit_s)
        try:
            proc.stdin.write(json.dumps(cmd) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                stop = stamp()
                event = json.loads(line)
                wire.write(json.dumps({"label": label, "start": start, "stop": stop,
                                       "event": event}) + "\n")
                wire.flush()
                if event["type"] == "error":
                    raise RuntimeError(f"{label}: {event}")
                if event["type"] == "token" and first_ms is None:
                    first_ms = (stop["mono"] - start["mono"]) / 1e6
                if event["type"] == "commit_ready":
                    proc.stdin.write(json.dumps({"type": "commit", "id": event["id"],
                                                 "attempt_id": event["attempt_id"]}) + "\n")
                    proc.stdin.flush()
                if event["type"] == terminal:
                    if first_ms is not None:
                        event = {**event, "client_ttft_ms": first_ms}
                    return event
        except TimeoutError as e:
            proc.terminate()
            raise TimeoutError(f"{label}: did not return {terminal} within {limit_s}s") from e
        finally:
            signal.alarm(0)
        raise RuntimeError(f"{label}: no {terminal}; daemon status {proc.poll()}")

    try:
        diag = request("diag", {"type": "diag"}, "diag")
        assert diag["arch"] == "gfx1030", diag
        load_params = {"max_seq": 8192}
        if not args.runtime_defaults:
            load_params.update(dflash_mode="off", mtp_mode="off", ngram_mode="off")
        loaded = request("load", {"type": "load", "model": args.model, "params": load_params}, "loaded")
        assert loaded.get("arch") == "qwen4", loaded
        if not args.runtime_defaults:
            assert loaded.get("kv_backend") == "legacy", loaded
        if not args.text or args.include_prefill:
            for name, pp in [("warm64", 64), *((f"pp{pp}", pp) for pp in args.rows)]:
                r = request(name, {"type": "bench_prefill", "tokens": pp}, "prefill_result")
                print(json.dumps({"label": name, "stage": "done", "profile_only": not args.plain,
                                  "receipt": r}), flush=True)
        if args.text:
            passage = args.text.read_text(encoding="utf-8")[:args.input_chars].rsplit(maxsplit=1)[0]
            prompts = {"warm-real": "What is the capital of France?"}
            if args.long_real:
                prompts["real-long"] = (
                    "Write at least ten paragraphs explaining the argument in the passage. "
                    "Start with the analysis and refer to specific examples.\n\n" + passage
                )
            else:
                prompts.update({
                    "real-a": "Summarize the following text in one sentence:\n\n" + passage,
                    "real-b": "Explain the central idea in the text below:\n\n" + passage,
                })
            (out / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
            for name, prompt in prompts.items():
                r = request(name, {"type": "generate", "id": name, "prompt": prompt,
                                   "max_tokens": 4 if args.long_real and name == "warm-real" else args.output_tokens,
                                   "temperature": 0, "top_p": 1, "seed": 42,
                                   "attempt_id": 1, "reasoning_effort": "none",
                                   "assistant_prefix": "closed_think", "max_think_tokens": 1}, "done")
                print(json.dumps({"label": name, "stage": "done", "receipt": r}), flush=True)
                if ("client_ttft_ms" not in r or r.get("cached_tokens", 0) > 32
                        or not r.get("prefill_tokens")):
                    raise RuntimeError(f"Invalid uncached TTFT receipt: {r}")
        request("unload", {"type": "unload"}, "unloaded")
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
