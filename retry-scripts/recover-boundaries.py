"""Reuse only completed inputs after a timeout. Never modify the original run."""
import csv
import json
import sys
from pathlib import Path


def check_status(prior):
    with (prior / "status.tsv").open() as src:
        rows = list(csv.reader(src, delimiter="\t"))
    expected = [["stage", "status"], ["qsa", "0"], ["q8", "0"]]
    if rows not in (expected + [["defaults", "124"]],
                    expected + [["defaults", "0"], ["off", "124"]]):
        raise SystemExit(f"Not an eligible boundary timeout: {rows!r}")
    return rows[-1][0]


def recover(prior, out):
    timed_out = check_status(prior)
    prompts = (prior / "prompts.jsonl").read_text().splitlines()
    if len(prompts) != 6:
        raise ValueError("expected six boundary inputs")
    prefix = "gfx1030-qsa-witness "
    for arm in ("defaults", "off"):
        output = prior / f"{arm}.ids.jsonl"
        lines = output.read_text().splitlines() if output.exists() else []
        if len(lines) > 6 or (arm == "defaults" and timed_out == "off" and len(lines) != 6):
            raise ValueError("unexpected number of completed inputs")
        if arm == "off" and timed_out == "defaults" and lines:
            raise ValueError("off arm unexpectedly present")
        log = prior / f"{arm}.log"
        raw = log.read_text().splitlines() if log.exists() else []
        # Each input has a distinct length. Never splice partial token streams.
        with (out / f"{arm}.ids.jsonl").open("x") as ids, (out / f"{arm}.log").open("x") as trace:
            for index, prompt in enumerate(prompts):
                record = json.loads(prompt)
                length = len(record["prompt_ids"])
                if index >= len(lines):
                    (out / f"{arm}-{length + 1}.prompt.jsonl").write_text(prompt + "\n")
                    continue
                result = json.loads(lines[index])
                if (result["id"] != record["id"] or result["prompt_tokens"] != length
                        or len(result["token_ids"]) != 65):
                    raise ValueError(f"unexpected receipt for {arm} input {index}")
                selected = [line for line in raw if line.startswith(prefix)
                            and json.loads(line[len(prefix):])["prompt_len"] == length]
                if len(selected) != 65:
                    raise ValueError(f"incomplete trace for {arm} input {index}")
                print(lines[index], file=ids)
                print(*selected, sep="\n", file=trace)
                print("retained", arm, record["id"], "from", prior)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    if len(sys.argv) == 2:
        check_status(source)
    else:
        recover(source, Path(sys.argv[2]))
