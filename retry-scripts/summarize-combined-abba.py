#!/usr/bin/env python3
"""Summarize the full, uninstrumented W6800 ABBA from its wire receipts."""

import argparse
import json
from pathlib import Path
from statistics import median


def json_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def trial(path):
    events = json_lines(path / "wire.jsonl")
    load = next(row["event"] for row in events if row["event"]["type"] == "loaded")
    assert load["arch"] == "qwen4" and load["kv_backend"] == "legacy", path
    timings = {}
    for size in (512, 1024, 2048):
        event = next(row["event"] for row in events if row["label"] == f"pp{size}")
        assert event["tokens"] == size and event["ms"] > 0, path
        timings[f"PP{size} (tok/s)"] = size * 1000 / event["ms"]
    real = [row for row in events if row["label"] == "real-long"]
    tokens = [row for row in real if row["event"]["type"] == "token"]
    done = next(row["event"] for row in real if row["event"]["type"] == "done")
    assert done["cached_tokens"] == 0 and len(tokens) > 1, path
    assert len(tokens) == done["tokens"], (path, len(tokens), done["tokens"])
    ttft = tokens[0]["stop"]["mono"] - tokens[0]["start"]["mono"]
    decode = tokens[-1]["stop"]["mono"] - tokens[0]["stop"]["mono"]
    timings.update({
        "Real prefill (tok/s)": done["prefill_tokens"] * 1000 / done["prefill_ms"],
        "Client TTFT (s)": ttft / 1e9,
        "Client decode (tok/s)": (len(tokens) - 1) * 1e9 / decode,
    })
    return timings, tuple(row["event"]["text"] for row in tokens), done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    paths = [args.run / f"{index}-{arm}" for index, arm in enumerate("ABBA", 1)]
    rows, fragments, done = zip(*(trial(path) for path in paths))
    assert len({row["prefill_tokens"] for row in done}) == 1, done
    print("| Metric | A1 | B1 | B2 | A2 | A median | B median | Speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in rows[0]:
        values = [row[key] for row in rows]
        a = median([values[0], values[3]])
        b = median(values[1:3])
        speedup = a / b if key.startswith("Client TTFT") else b / a
        samples = " | ".join(f"{value:.3f}" for value in values)
        print(f"| {key} | {samples} | {a:.3f} | {b:.3f} | {speedup:.3f}x |")
    print(f"\nReal prompt tokens: {done[0]['prefill_tokens']}.")
    print(f"Output token counts: {[row['tokens'] for row in done]}.")
    print(f"Finish reasons: {[row['finish_reason'] for row in done]}.")
    identical = len(set(fragments)) == 1 and len({row["finish_reason"] for row in done}) == 1
    print(f"Streamed fragments and finish reason match across all four arms: {identical}.")
    return 0 if identical else 2


if __name__ == "__main__":
    raise SystemExit(main())
