#!/usr/bin/env bash
# W6800 correctness only. No profiled timing is used as performance evidence.
set -euo pipefail
umask 077

scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tree="$(realpath "${1:?clean hipfire checkout}")"
model="$(realpath "${2:?Qwen4-35B-A3B artifact}")"
out="$(realpath -m "${3:?new output directory}")"
tool="$(realpath "${4:?built qwen4_greedy_ids with witness}")"
qsa="$(realpath "${5:?built qsa_gfx1030_prefill_oracle test binary}")"
q8="$(realpath "${6:?built gemm_q8_0_batched_lds_gfx1030 test binary}")"
q8_test=gfx1030_q8_lds_prefill_matches_legacy_bytes
recovery_args=()
case "${7:-}" in
    "") visible_starts=(127 128 2048 2049 4096 4097) ;;
    --resume-timeout|--resume-paused)
        visible_starts=(127 128 2048 2049 4096 4097)
        prior="$(realpath "${8:?missing original receipts}")"
        if [[ "$7" == --resume-paused ]]; then recovery_args+=(--resume-paused); fi
        recovery_args+=("$prior")
        python3 "$scripts/recover-boundaries.py" "${recovery_args[@]}"
        ;;
    --4k-only) visible_starts=(4096 4097) ;;
    *) printf 'Unknown option: %s\n' "$7" >&2; exit 2 ;;
esac
if [[ -z "${7:-}" ]]; then
    if ! q8_tests="$("$q8" "$q8_test" --exact --ignored --list --format terse)" ||
        [[ "$q8_tests" != "$q8_test: test" ]]; then
        printf 'Missing %s in %s\n' "$q8_test" "$q8" >&2
        exit 2
    fi
fi
gpu=/sys/bus/pci/devices/0000:44:00.0
hwmon=("$gpu"/hwmon/hwmon*)
sensor="${hwmon[0]}"
test "$(<"$sensor/temp1_label")" = edge
test "$(<"$sensor/temp2_label")" = junction
exec 9>"$HOME/.hipfire-gfx1030-qwen4-validation.lock"
flock -n 9
mkdir "$out"
mkdir "$out/home"
if [[ -f "$tree/.source-head" ]]; then
    cp "$tree/.source-head" "$out/git.txt"
else
    git -C "$tree" log -1 --format='%H %T %s' > "$out/git.txt"
fi
amd-smi > "$out/amd-smi.txt"
amd-smi static -g 0 --asic --bus --vram --vbios > "$out/amd-static.txt"
grep -q 'TARGET_GRAPHICS_VERSION: gfx1030' "$out/amd-static.txt"
hostname > "$out/hostname.txt"
lscpu > "$out/cpu.txt"
uname -a > "$out/uname.txt"
rustc -Vv > "$out/rustc.txt"
hipcc --version > "$out/hipcc.txt" 2>&1
/opt/rocm/bin/hipconfig --version > "$out/hipconfig.txt"
printf '%s verifying artifact checksums\n' "$(date -Is)"
sha256sum "$tool" "$qsa" "$q8" "$model" "$0" > "$out/sha256.txt"
grep -q '^cbae21ee96e340e5736ea59ccc65ce9c17eea33247942a0d693c22b345cb7d3c ' "$out/sha256.txt"
for name in ${!HIPFIRE_@}; do unset "$name"; done
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
export ROCR_VISIBLE_DEVICES=0 HIPFIRE_HOME="$out/home" HIPFIRE_MODELS_DIR="$(dirname "$model")"
export HSA_USERPTR_FOR_PAGED_MEM=0 GPU_PINNED_MIN_XFER_SIZE=100000

flags=(HIPFIRE_GFX1030_QSA_AR_SELECT HIPFIRE_GFX1030_QSA_AR_ATTEND
       HIPFIRE_GFX1030_QSA_PREFILL_SELECT HIPFIRE_GFX1030_QSA_PREFILL_ATTEND
       HIPFIRE_GFX1030_Q8_PREFILL_LDS)
printf 'stage\tstatus\n' > "$out/status.tsv"
printf 'timestamp\tstage\tedge_mC\tjunction_mC\n' > "$out/thermal.tsv"

stage() {
    local label="$1" limit="$2" pid edge junction rc=0 sample=0
    shift 2
    for _ in {1..30}; do
        if (( $(<"$gpu/mem_info_vram_used") < 500 * 1024 * 1024 && $(<"$sensor/temp2_input") < 75000 )); then
            break
        fi
        sleep 3
    done
    (( $(<"$gpu/mem_info_vram_used") < 500 * 1024 * 1024 && $(<"$sensor/temp2_input") < 75000 ))
    printf '%s starting %s\n' "$(date -Is)" "$label"
    printf '%q ' timeout --signal=TERM --kill-after=20s "$limit" "$@" > "$out/$label.command"
    printf '\n' >> "$out/$label.command"
    amd-smi process -g 0 --json > "$out/$label.preflight.json"
    jq -e '.[0].process_list | all(.process_info == "No running processes detected")' "$out/$label.preflight.json"
    timeout --signal=TERM --kill-after=20s "$limit" "$@" > "$out/$label.log" 2>&1 &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    while kill -0 "$pid" 2>/dev/null; do
        edge=$(<"$sensor/temp1_input")
        junction=$(<"$sensor/temp2_input")
        printf '%s\t%s\t%d\t%d\n' "$(date -Is)" "$label" "$edge" "$junction" >> "$out/thermal.tsv"
        if (( edge >= 95000 || junction >= 102000 )); then
            printf '%s\t3\n' "$label" >> "$out/status.tsv"
            echo "Temperature limit at $label" >&2
            exit 3
        fi
        if (( sample % 5 == 0 )); then
            if ! timeout 5s amd-smi process -g 0 --json 2>> "$out/$label.sampler.log" |
                jq -ce --arg ts "$(date -Is)" 'select(.[0].gpu == 0 and (.[0].process_list | type == "array")) | {time:$ts,gpu:.[0]}' \
                    >> "$out/$label.processes.jsonl" 2>> "$out/$label.sampler.log"; then
                printf '%s\t%s\tmissing GPU process sample\n' "$(date -Is)" "$label" >> "$out/sampling-gaps.tsv"
            fi
        fi
        sample=$((sample + 1))
        sleep 3
    done
    wait "$pid" || rc=$?
    trap - EXIT
    printf '%s\t%d\n' "$label" "$rc" >> "$out/status.tsv"
    printf '%s finished %s (rc=%d)\n' "$(date -Is)" "$label" "$rc"
    return "$rc"
}

if [[ -z "${7:-}" ]]; then
    stage qsa 20m "$qsa" --ignored --test-threads=1 --nocapture
    stage q8 20m "$q8" "$q8_test" --exact --ignored --nocapture
fi

# Record a separate 65-step run starting at each visible length. The first
# greedy token comes from prefill, so 64 subsequent IDs exercise decode.
# Use explicit token IDs so tokenizer/template/date changes cannot shift a boundary.
python3 - "${visible_starts[@]}" <<'PY' > "$out/prompts.jsonl"
import json
import sys

for visible in map(int, sys.argv[1:]):
    prompt_len = visible - 1
    tokens = [151644, 872, 198] + [220, 16, 11, 220, 17, 11, 220, 18, 11] * visible
    tokens = tokens[:prompt_len - 5] + [151645, 198, 151644, 77091, 198]
    assert len(tokens) == prompt_len
    print(json.dumps({"id": f"visible-{visible}", "prompt_ids": tokens}))
PY
sha256sum "$out/prompts.jsonl" >> "$out/sha256.txt"

if (( ${#recovery_args[@]} )); then
    cmp "$prior/git.txt" "$out/git.txt"
    cmp "$prior/prompts.jsonl" "$out/prompts.jsonl"
    cmp <(head -4 "$prior/sha256.txt") <(head -4 "$out/sha256.txt")
    python3 "$scripts/recover-boundaries.py" "${recovery_args[@]}" "$out"
fi

off=()
for flag in "${flags[@]}"; do off+=("$flag=0"); done
for arm in defaults off; do
    overrides=()
    if [[ "$arm" == off ]]; then overrides=("${off[@]}"); fi
    printf '%s\n' "${overrides[@]}" > "$out/$arm.flags.txt"
    if (( ${#recovery_args[@]} )); then
        if [[ "$7" == --resume-paused ]]; then cmp "$prior/$arm.flags.txt" "$out/$arm.flags.txt"; fi
        for visible in "${visible_starts[@]}"; do
            label="$arm-$visible"
            input="$out/$label.prompt.jsonl"
            [[ -s "$input" ]] || continue
            stage "$label" 4h env "${overrides[@]}" "$tool" --model "$model" \
                --input "$input" --output "$out/$label.ids.jsonl" \
                --max-seq 8192 --max-new-tokens 65 --thinking off
            jq -es --arg id "visible-$visible" 'length == 1 and .[0].id == $id and (.[0].token_ids | length) == 65' "$out/$label.ids.jsonl"
            cat "$out/$label.ids.jsonl" >> "$out/$arm.ids.jsonl"
            cat "$out/$label.log" >> "$out/$arm.log"
        done
    else
        stage "$arm" 8h env "${overrides[@]}" "$tool" --model "$model" \
            --input "$out/prompts.jsonl" --output "$out/$arm.ids.jsonl" \
            --max-seq 8192 --max-new-tokens 65 --thinking off
    fi
done

verify_rc=0
diff -u "$out/off.ids.jsonl" "$out/defaults.ids.jsonl" || verify_rc=$?
if (( verify_rc == 0 )); then
python3 - "$out" "${visible_starts[@]}" <<'PY' || verify_rc=$?
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
starts = list(map(int, sys.argv[2:]))
ids = [json.loads(line) for line in (out / "defaults.ids.jsonl").read_text().splitlines()]
assert [r["prompt_tokens"] for r in ids] == [n - 1 for n in starts]
assert [r["id"] for r in ids] == [f"visible-{n}" for n in starts]
assert all(len(r["token_ids"]) == 65 for r in ids), "fewer than 64 post-prefill IDs"
expected = [(n - 1, step, n + step, token) for n, record in zip(starts, ids)
            for step, token in enumerate(record["token_ids"])]
for arm in ("defaults", "off"):
    rows = [json.loads(line.removeprefix("gfx1030-qsa-witness ")) for line in
            (out / f"{arm}.log").read_text().splitlines() if line.startswith("gfx1030-qsa-witness ")]
    assert [(r["prompt_len"], r["step"], r["visible"], r["token_id"]) for r in rows] == expected, arm
    for row in rows:
        suffix = "" if arm == "defaults" and 128 <= row["visible"] <= 4096 else "_serial"
        for kind in ("select", "attention"):
            kernel = f"indexed_attention_{kind}_f32_batched{suffix}"
            assert row["symbols"].count(kernel) == 10, (arm, row, kernel)
            other = f"indexed_attention_{kind}_f32_batched" + ("" if suffix else "_serial")
            assert other not in row["symbols"], (arm, row, other)
    print(arm, len(rows), "validated dispatches and IDs")
PY
fi
printf 'model-assertions\t%d\n' "$verify_rc" >> "$out/status.tsv"
exit "$verify_rc"
