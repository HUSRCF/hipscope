"""Offline check for the published e-* model runs. No device, network or writes."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def checked(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, str(path))
    return json.loads(data)


def verify(folder, family, comparator, validate_guard):
    prefix = f"e-{family}"
    report = json.loads((folder / f"{prefix}-verified.json").read_bytes())
    require(report["pass"] is True, prefix)
    arms = ["baseline", "identity", "bounded"]
    if family == "decode":
        arms.append("wrong-rope")
    results = {}
    for arm in arms:
        inputs = report["inputs"]
        record = inputs[arm]
        # Never open the host paths recorded in the report or run a saved command.
        local = folder / f"{prefix}-{arm}.json"
        results[arm] = checked(local, record["sha256"])
        guard = checked(folder / f"{prefix}-{arm}.guard.json",
                        inputs[arm + "_guard"]["sha256"])
        require(Path(record["path"]).name == local.name, arm)
        validate_guard(guard, arm, Path(record["path"]), results[arm], record["sha256"])
    comparator(results)
    print(folder.name, family, "PASS", len(arms), "arms")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -B verify.py /path/to/trusted/hipfire-at-04ac2e46b")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "scripts" / "tiered_kv"))
    import compare_tiered_kv_oracles as kv
    import compare_tiered_prefill_oracles as prefill

    for arch in ("gfx1100", "gfx1151"):
        folder = ROOT / arch
        verify(folder, "prefill", prefill.compare_oracles, kv.validate_guard)
        if arch == "gfx1151":
            verify(folder, "singleton", prefill.compare_oracles, kv.validate_guard)
            verify(folder, "decode", kv.compare_oracles, kv.validate_guard)
        guard = json.loads((folder / "e-storage-test.guard.json").read_bytes())
        storage = checked(folder / "e-storage-test.json", guard["oracle_sha256"])
        require(guard["counter_source"] == "sysfs" and guard["exit_code"] == 0
                and storage["pass"] is True and storage["arch"] == arch
                and storage["released_archive_bytes"] == storage["host_archive_bytes"]
                and storage["repeat_stage_bytes"] == 0
                and all(storage[key]["bytes_exact"] for key in ("prefix", "sparse", "restored")),
                arch + " synthetic storage")
        print(arch, "storage digest and byte controls PASS")
