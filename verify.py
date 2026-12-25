"""Offline, read-only cross-checks. Supply a trusted checkout of the indicated PR head."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HEAD = "8b5915914f860b1d576bca1967571962f772ec31"
MODEL = "3e38ccbae3776470eb5a89344d300e9279d6b9ab6c31fd40ca1758c4f7c6f8ae"
PROGRAMS = {name: digest for digest, name in (
    row.split() for row in (ROOT / "PROGRAMS.sha256").read_text().splitlines()
)}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, digest):
    require(sha(path) == digest, str(path))
    return json.loads(path.read_bytes())


def bound(receipt, program):
    require(receipt["build_commit"] == HEAD and receipt["pass"] is True, program)
    require(receipt["oracle_binary_sha256"] == PROGRAMS[program], program)


def sampled(guard):
    samples = guard["samples"]
    times = [s["elapsed_seconds"] for s in samples]
    gaps = [b - a for a, b in zip(times, times[1:])]
    require(min(gaps) > 0 and 0 <= times[0] <= times[-1] <= guard["elapsed_seconds"], "time")
    peak = max(s["vram_used_bytes"] + s["gtt_used_bytes"] for s in samples)
    require(peak == guard["peak_bytes"] <= guard["guard_limit_bytes"], "VRAM+GTT")
    return max(s["vram_used_bytes"] for s in samples), max(
        times[0], max(gaps), guard["elapsed_seconds"] - times[-1]
    )


def verify(folder, family, comparator, validate_guard):
    prefix = family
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
        result = results[arm]
        program = "qwen35_tiered_" + ("kv" if family == "decode" else "prefill") + "_oracle"
        bound(result, program)
        require(result["route"]["arch"] == folder.name and result["mode"] == arm, arm)
        require(result["model_sha256"] == MODEL and result["prompt_tokens"] == 6175, arm)
        require(result["requested_decode_tokens"] == result["generated_tokens"] == 1024, arm)
        if family != "decode":
            require(result["chunk_tokens"] == (257 if family == "prefill" else 343), arm)
        gap = validate_guard(guard, arm, Path(record["path"]), result, record["sha256"])
        peak, maximum = sampled(guard)
        require(maximum == gap == report["max_sample_gap_seconds"][arm], arm)
        print(folder.name, family, arm, "peak VRAM", peak, "peak VRAM+GTT", guard["peak_bytes"],
              "max gap (ms)", round(gap * 1000, 3))
    comparator(results)
    print(folder.name, family, "PASS", len(arms), "arms")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -B verify.py /path/to/trusted/hipfire-at-8b5915914")
    project = Path(sys.argv[1]).resolve()
    tool_dir = project / "scripts" / "tiered_kv"
    build = (ROOT / "build.log").read_text().splitlines()
    for line in ("head=" + HEAD, "HIPFIRE_BUILD_COMMIT_OVERRIDE=" + HEAD,
                 "git_status_before=clean", "git_status_after=clean",
                 sha(project / "Cargo.lock") + "  Cargo.lock"):
        require(line in build, "missing build record: " + line)
    for name, digest in PROGRAMS.items():
        if name.endswith(".py"):
            require(sha(tool_dir / name) == digest, name)
        elif name.endswith("_oracle"):
            require(digest + "  target/release/examples/" + name in build, name)
    require(sha(project / "scripts/gpu-lock.sh") == PROGRAMS["gpu-lock.sh"], "GPU lock")
    require(sha(project / "benchmarks/prompts/mq4v2_k5120_long_ar.txt")
            == PROGRAMS["mq4v2_k5120_long_ar.txt"], "fixture")
    require(sha(ROOT / "run.sh") == PROGRAMS["run.sh"], "driver")
    sys.path.insert(0, str(tool_dir))
    import compare_tiered_kv_oracles as kv
    import compare_tiered_prefill_oracles as prefill

    for arch in ("gfx1100", "gfx1151"):
        folder = ROOT / arch
        run = (folder / "run.log").read_text().splitlines()
        for line in ("arch=" + arch + " head=" + HEAD, "HIPFIRE_GFX11_FA2_PREFILL unset",
                     "COMPLETE"):
            require(line in run, arch + ": " + line)
        verify(folder, "prefill", prefill.compare_oracles, kv.validate_guard)
        if arch == "gfx1151":
            verify(folder, "singleton", prefill.compare_oracles, kv.validate_guard)
            verify(folder, "decode", kv.compare_oracles, kv.validate_guard)
        guard = json.loads((folder / "storage.guard.json").read_bytes())
        storage = checked(folder / "storage.json", guard["oracle_sha256"])
        bound(storage, "tiered_kv_storage_oracle")
        sampled(guard)
        require(guard["counter_source"] == "sysfs" and guard["exit_code"] == 0
                and guard["child_exit_code"] == 0 and guard["status"] == "completed"
                and guard["pci_bdf"] == storage["bdf"]
                and storage["same_layout_foreign_truncate_refused"] is True
                and storage["history_tokens"] == 262144 and storage["window_tokens"] == 8192
                and storage["synthetic_resident_reserve_bytes"] == 12884901888
                and storage["one_block_delta_bytes"] == 4456448
                and storage["host_archive_bytes"] == 9126805504
                and storage["device_kv_bytes"] == 570425344
                and storage["pass"] is True and storage["arch"] == arch
                and storage["released_archive_bytes"] == storage["host_archive_bytes"]
                and storage["repeat_stage_bytes"] == 0
                and all(storage[key]["bytes_exact"] for key in ("prefix", "sparse", "restored")),
                arch + " synthetic storage")
        print(arch, "storage digest and byte controls PASS")
