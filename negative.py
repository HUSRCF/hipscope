"""Run reviewer-supplied negative cases in memory only. See verify.py for the positive gate."""
import copy
import json
from pathlib import Path
import sys

import verify


def rejected(check, label):
    try:
        check()
    except ValueError as exc:
        verify.require(label in str(exc), "unexpected rejection: " + str(exc))
        print("rejected:", exc)
    else:
        raise ValueError("accepted bad input: " + label)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -B negative.py /path/to/trusted/hipfire-at-8b5915914")
    scripts = Path(sys.argv[1]).resolve() / "scripts/tiered_kv"
    name = "compare_tiered_kv_oracles.py"
    verify.require(verify.sha(scripts / name) == verify.PROGRAMS[name], name)
    sys.path.insert(0, str(scripts))
    import compare_tiered_kv_oracles as kv

    folder = verify.ROOT / "gfx1151"
    report = json.loads((folder / "decode-verified.json").read_bytes())
    inps = report["inputs"]
    record = inps["bounded"]
    real = verify.checked(folder / "decode-bounded.json", record["sha256"])
    guard = verify.checked(folder / "decode-bounded.guard.json", inps["bounded_guard"]["sha256"])
    kv.validate_oracle(real, "bounded")

    def validate(g):
        return kv.validate_guard(g, "bounded", Path(record["path"]), real, record["sha256"])

    print("unmodified PASS, max gap (s):", validate(guard))
    for key in ("host_archive_bytes", "staged_history_verified_blocks_per_side",
                "staged_history_verified_tail_rows_per_side"):
        bad = copy.deepcopy(real)
        if key == "host_archive_bytes":
            bad["tiered"][key] = 1
        else:
            del bad["tiered"][key]
        rejected(lambda: kv.validate_oracle(bad, "bounded"), key)
    bad = copy.deepcopy(guard)
    bad["samples"][1]["elapsed_seconds"] = bad["samples"][0]["elapsed_seconds"]
    rejected(lambda: validate(bad), "strictly increase")
