#!/usr/bin/env bash
# Separate from the ABBA timing runs: native defaults smoke and byte comparison.
set -euo pipefail
umask 077
repo="$(realpath "${1:?source snapshot}")"
model="$(realpath "${2:?model artifact}")"
daemon="$(realpath "${3:?production daemon}")"
witness="$(realpath "${4:?prefill witness binary}")"
out="$(realpath -m "${5:?new output directory}")"
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
prompt="$repo/benchmarks/prompts/deepseek4_mq2r_prose_ctx8192.txt"
pci=/sys/bus/pci/devices/0000:44:00.0
hwmon=("$pci"/hwmon/hwmon*)
sensor="${hwmon[0]}"
test "$(<"$sensor/temp1_label")" = edge
test "$(<"$sensor/temp2_label")" = junction
exec 9>"$HOME/.hipfire-gfx1030-qwen4-validation.lock"
flock -n 9
mkdir "$out"
cp "$repo/.source-head" "$out/source-head.txt"
cp "$0" "$scripts/profile-prefill.py" "$scripts/pr1357-prefill-bytes-witness.patch" "$out/"
sha256sum "$daemon" "$witness" "$prompt" "$out/"*.sh "$out/"*.py "$out/"*.patch > "$out/provenance.sha256"
sha256sum "$model" > "$out/model.sha256"
amd-smi > "$out/amd-smi-before.txt"
/opt/rocm/bin/hipconfig --version > "$out/hipconfig.txt"
for key in ${!HIPFIRE_@}; do unset "$key"; done
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
export PATH="/opt/rocm/bin:$PATH" HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0
export HSA_USERPTR_FOR_PAGED_MEM=0 GPU_PINNED_MIN_XFER_SIZE=100000
export HIPFIRE_MODELS_DIR="$(dirname "$model")"
printf 'stage\tstatus\n' > "$out/status.tsv"

stage() {
    local name="$1" limit="$2" pid edge junction rc=0 thermal=0
    shift 2
    local trial="$out/$name"
    mkdir -p "$trial/home"
    for _ in {1..30}; do
        if (( $(<"$pci/mem_info_vram_used") < 500 * 1024 * 1024 && $(<"$sensor/temp2_input") < 75000 )); then
            break
        fi
        sleep 3
    done
    (( $(<"$pci/mem_info_vram_used") < 500 * 1024 * 1024 && $(<"$sensor/temp2_input") < 75000 ))
    printf '%q ' env "HIPFIRE_HOME=$trial/home" "$@" > "$trial/command.sh"
    printf '\n' >> "$trial/command.sh"
    printf '%s starting %s\n' "$(date -Is)" "$name"
    printf 'edge_mC\tjunction_mC\n' > "$trial/thermal.tsv"
    HIPFIRE_HOME="$trial/home" timeout --signal=TERM --kill-after=20s "$limit" "$@" \
        > "$trial/stdout.jsonl" 2> "$trial/stderr.log" &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    while kill -0 "$pid" 2>/dev/null; do
        edge=$(<"$sensor/temp1_input")
        junction=$(<"$sensor/temp2_input")
        printf '%d\t%d\n' "$edge" "$junction" >> "$trial/thermal.tsv"
        if (( edge >= 95000 || junction >= 102000 )); then
            thermal=1
            kill -TERM "$pid" 2>/dev/null || true
            break
        fi
        sleep 3
    done
    wait "$pid" || rc=$?
    trap - EXIT
    if (( thermal )); then rc=3; fi
    printf '%s\t%d\n' "$name" "$rc" >> "$out/status.tsv"
    printf '%s finished %s (rc=%d)\n' "$(date -Is)" "$name" "$rc"
    return "$rc"
}

flags=(HIPFIRE_GFX1030_QSA_AR_SELECT HIPFIRE_GFX1030_QSA_AR_ATTEND
       HIPFIRE_GFX1030_QSA_PREFILL_SELECT HIPFIRE_GFX1030_QSA_PREFILL_ATTEND HIPFIRE_GFX1030_Q8_PREFILL_LDS)
off=()
for flag in "${flags[@]}"; do off+=("$flag=0"); done
for arm in defaults off; do
    overrides=()
    if [[ "$arm" == off ]]; then overrides=("${off[@]}"); fi
    stage "native-$arm" 10m env "${overrides[@]}" \
        python3 "$scripts/profile-prefill.py" "$daemon" "$model" "$out/native-$arm" \
        --plain --runtime-defaults --text "$prompt" --long-real --input-chars 1600 \
        --output-tokens 32 --request-timeout 180
done
python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
outputs = {}
for arm in ("defaults", "off"):
    trial = out / f"native-{arm}"
    rows = [json.loads(line) for line in (trial / "wire.jsonl").read_text().splitlines()]
    load = next(row["event"] for row in rows if row["event"]["type"] == "loaded")
    real = [row["event"] for row in rows if row["label"] == "real-long"]
    text = [event["text"] for event in real if event["type"] == "token"]
    done = next(event for event in real if event["type"] == "done")
    assert text and len(text) == done["tokens"], done
    settings = {"engine_loop": load["engine"]["loop"], "speculation": load["load_summary"]["spec"],
                "kv_mode": load["kv_mode"], "kv_backend": load["kv_backend"],
                "mtp_mode_effective": load.get("mtp_mode_effective")}
    assert settings["engine_loop"] == done["loop"], (settings, done)
    outputs[arm] = {"load": load, "resolved_settings": settings, "fragments": text, "done": done}
tokens_match = (outputs["defaults"]["fragments"] == outputs["off"]["fragments"]
                and outputs["defaults"]["done"]["finish_reason"] == outputs["off"]["done"]["finish_reason"])
settings_match = outputs["defaults"]["resolved_settings"] == outputs["off"]["resolved_settings"]
summary = {"tokens_match": tokens_match, "settings_match": settings_match, "arms": outputs}
(out / "native-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("native-defaults fragments match:", tokens_match, "resolved settings match:", settings_match)
if not tokens_match or not settings_match:
    sys.exit(2)
PY

python3 - "$prompt" <<'PY' > "$out/prefill-prompts.jsonl"
import json
from pathlib import Path
import sys

passage = Path(sys.argv[1]).read_text()
for name, n in [("prose-short", 1600), ("prose-multichunk", 9000)]:
    text = passage[:n].rsplit(maxsplit=1)[0]
    request = "Summarize the central argument and identify its key assumptions.\n\n" + text
    print(json.dumps({"id": name, "messages": [{"role": "user", "content": request}]}))
PY

for arm in off on; do
    value=0
    if [[ "$arm" == on ]]; then value=1; fi
    name="prefill-$arm"
    stage "$name" 25m env "PREFILL_WITNESS_DIR=$out/$name" \
        HIPFIRE_GFX1030_QSA_AR_SELECT=0 HIPFIRE_GFX1030_QSA_AR_ATTEND=0 \
        "HIPFIRE_GFX1030_QSA_PREFILL_SELECT=$value" "HIPFIRE_GFX1030_QSA_PREFILL_ATTEND=$value" \
        "HIPFIRE_GFX1030_Q8_PREFILL_LDS=$value" "$witness" --model "$model" \
        --input "$out/prefill-prompts.jsonl" --output "$out/$name/ids.jsonl" \
        --max-seq 8192 --max-new-tokens 1 --thinking off
done

python3 - "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack
import sys

out = Path(sys.argv[1])
off, on = out / "prefill-off", out / "prefill-on"
prefix = "gfx1030-prefill-witness "

def witnesses(path):
    return [json.loads(line.removeprefix(prefix)) for line in (path / "stderr.log").read_text().splitlines()
            if line.startswith(prefix)]

rows = []
a_witness, b_witness = witnesses(off), witnesses(on)
assert [r["ordinal"] for r in a_witness] == [0, 1] == [r["ordinal"] for r in b_witness]
assert any(1536 < r["prompt_tokens"] <= 4096 for r in a_witness), a_witness
fast = ("indexed_attention_select_f32_batched", "indexed_attention_attention_f32_batched",
        "gemm_q8_0_batched_lds_gfx1030")
legacy = ("indexed_attention_select_f32_batched_serial", "indexed_attention_attention_f32_batched_serial",
          "gemm_q8_0_batched")
for a, b in zip(a_witness, b_witness):
    assert a["prompt_tokens"] == b["prompt_tokens"] and 32 <= a["prompt_tokens"] <= 4096
    assert a["logits"] == b["logits"] and a["logits"] > 0
    file = f"prefill-{a['ordinal']:02}.f32le"
    x, y = (off / file).read_bytes(), (on / file).read_bytes()
    assert len(x) == len(y) == 4 * a["logits"]
    max_abs = max(abs(f - g) for (f,), (g,) in zip(iter_unpack("<f", x), iter_unpack("<f", y)))
    differs = sum(f != g for f, g in zip(iter_unpack("<I", x), iter_unpack("<I", y)))
    routes = (all(a["symbols"].get(k, 0) > 0 for k in legacy)
              and not any(a["symbols"].get(k, 0) for k in fast)
              and all(b["symbols"].get(k, 0) > 0 for k in fast)
              and not any(b["symbols"].get(k, 0) for k in legacy)
              and all(a["symbols"][ref] == b["symbols"][opt]
                      for ref, opt in zip(legacy[:2], fast[:2])))
    rows.append({"case": a["ordinal"], "prompt_tokens": a["prompt_tokens"], "logits": a["logits"],
                 "off_sha256": sha256(x).hexdigest(), "on_sha256": sha256(y).hexdigest(),
                 "different_fp32_words": differs, "max_abs": max_abs, "expected_dispatch": routes,
                 "off_kernels": a["symbols"], "on_kernels": b["symbols"]})
match = (off / "ids.jsonl").read_bytes() == (on / "ids.jsonl").read_bytes()
summary = {"greedy_ids_match": match, "cases": rows}
(out / "prefill-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
if not match or any(r["different_fp32_words"] or not r["expected_dispatch"] for r in rows):
    sys.exit(2)
PY
amd-smi > "$out/amd-smi-after.txt"
