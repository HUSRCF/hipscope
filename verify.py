"""Offline checks for the PR #1357 W6800 receipts. No GPU or packages required."""
import json
import shlex
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
first = root / "qualification/boundaries"
retry = root / "recovery-20261217T144041Z/boundaries"
final = root / "recovery-20261218T065001Z"
last = final / "boundaries"
correctness = final / "correctness"
starts = [127, 128, 2048, 2049, 4096, 4097]


def records(path, prefix=""):
    return [json.loads(line[len(prefix):]) for line in path.read_text().splitlines()
            if line.startswith(prefix)]


if not __debug__:
    sys.exit("Run without -O: these checks require assertions")

assert "2 passed; 0 failed" in (first / "qsa.log").read_text()
assert "1 passed; 0 failed" in (first / "q8.log").read_text()
for stage in (first, retry, last):
    assert (stage / "git.txt").read_text().split() == [
        "1126a6bc9100518ab18f838fefa70c872bab242b", "ff76a7994fc61231ccfb6419d8f2fea1c82dab18"]
    assert (stage / "sha256.txt").read_text().splitlines()[:4] == (first / "sha256.txt").read_text().splitlines()[:4]
    assert (stage / "prompts.jsonl").read_bytes() == (first / "prompts.jsonl").read_bytes()
print("Oracle logs, source IDs, binary/model hash records and boundary fixtures agree.")

prompts = records(last / "prompts.jsonl")
assert [len(p["prompt_ids"]) + 1 for p in prompts] == starts
assert (last / "defaults.ids.jsonl").read_bytes() == (last / "off.ids.jsonl").read_bytes()
ids = records(last / "defaults.ids.jsonl")
assert len(ids) == len(starts)
for arm in ("defaults", "off"):
    combined = records(last / f"{arm}.log", "gfx1030-qsa-witness ")
    assert len(combined) == 390
    for i, start in enumerate(starts):
        # The first invocation completed five requests. Use only those five;
        # the retried 4097 and all off requests have separate raw logs.
        if arm == "defaults" and start != 4097:
            stage, name = first, "defaults"
        else:
            stage = last if arm == "off" and start >= 4096 else retry
            name = f"{arm}-{start}"
            assert records(stage / f"{name}.prompt.jsonl") == [prompts[i]]
        assert (stage / f"{arm}.flags.txt").read_bytes() == (last / f"{arm}.flags.txt").read_bytes()
        receipt = ids[i]
        assert receipt["id"] == prompts[i]["id"] == f"visible-{start}"
        assert receipt["prompt_tokens"] + 1 == start and len(receipt["token_ids"]) == 65
        assert receipt in records(stage / f"{name}.ids.jsonl")
        raw = [r for r in records(stage / f"{name}.log", "gfx1030-qsa-witness ")
               if r["prompt_len"] == start - 1]
        assert raw == combined[i * 65:(i + 1) * 65]
        for step, r in enumerate(raw):
            assert (r["step"], r["visible"], r["token_id"]) == (step, start + step, receipt["token_ids"][step])
            parallel = arm == "defaults" and 128 <= r["visible"] <= 4096
            for kind in ("select", "attention"):
                symbol = f"indexed_attention_{kind}_f32_batched"
                assert r["symbols"].count(symbol) == (10 if parallel else 0)
                assert r["symbols"].count(symbol + "_serial") == (0 if parallel else 10)
    print(f"{arm}: 390 IDs and QSA routes checked against original requests.")

native = json.loads((correctness / "native-summary.json").read_text())
assert native["settings_match"] and native["tokens_match"]
for arm in ("defaults", "off"):
    events = [r["event"] for r in records(correctness / f"native-{arm}/wire.jsonl") if r["label"] == "real-long"]
    fragments = [e["text"] for e in events if e["type"] == "token"]
    assert len(fragments) == 32 and fragments == native["arms"]["defaults"]["fragments"]
    assert events[-1]["type"] == "done" and events[-1]["finish_reason"] == "length"
print("Native smoke: 32 matching fragments and finish reason.")

prefill = json.loads((correctness / "prefill-summary.json").read_text())
assert [r["prompt_tokens"] for r in prefill["cases"]] == [343, 1691]
assert (correctness / "prefill-off/ids.jsonl").read_bytes() == (correctness / "prefill-on/ids.jsonl").read_bytes()
for i, case in enumerate(prefill["cases"]):
    name = f"prefill-{i:02}.f32le"
    x, y = [(correctness / f"prefill-{arm}" / name).read_bytes() for arm in ("off", "on")]
    assert x == y and len(x) == 4 * 248320 and case["expected_dispatch"]
    assert sha256(x).hexdigest() == case["off_sha256"] == case["on_sha256"]
print("Both final-row FP32 dumps match byte-for-byte.")

abba = final / "abba"
flags = {"HIPFIRE_GFX1030_" + name for name in (
    "QSA_AR_SELECT", "QSA_AR_ATTEND", "QSA_PREFILL_SELECT", "QSA_PREFILL_ATTEND", "Q8_PREFILL_LDS")}
assert not (last / "defaults.flags.txt").read_text().strip()
assert set((last / "off.flags.txt").read_text().splitlines()) == {f"{flag}=0" for flag in flags}
daemon = (root / "next/production.sha256").read_text().strip()
provenance = (abba / "provenance.sha256").read_text().splitlines()
assert daemon == provenance[0]
assert daemon == (correctness / "provenance.sha256").read_text().splitlines()[0]
# The manifest records the original host paths, not checkout paths.
profile = Path(provenance[2].split(maxsplit=1)[1])
for path in (profile, profile.with_name("gfx1030-qwen4-combined-abba.sh")):
    local = root / "manual-scripts" / path.name
    assert sha256(local.read_bytes()).hexdigest() + "  " + str(path) in provenance
for index, arm in enumerate("ABBA", 1):
    trial = abba / f"{index}-{arm}"
    actual = (trial / "flags.env").read_text().splitlines()
    assert sorted(actual) == sorted(f"{name}={int(arm == 'B')}" for name in flags)
    cmd = shlex.split((trial / "command.sh").read_text())
    assert cmd[2] == daemon.split(maxsplit=1)[1] and "--plain" in cmd and "--runtime-defaults" not in cmd
    assert Path(cmd[1]) == profile and Path(cmd[4]).name == trial.name
print("ABBA flag files, command paths, script hashes and recorded daemon identities agree.")
table = subprocess.check_output([sys.executable, root / "manual-scripts/summarize-combined-abba.py", abba])
assert table == (abba / "SUMMARY.md").read_bytes()
print(table.decode())
