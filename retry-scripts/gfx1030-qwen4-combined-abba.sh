#!/usr/bin/env bash
set -euo pipefail
umask 077

repo="$(realpath "${1:?usage: bash $0 <built-repo> <model> <new-output-dir>}")"
model="$(realpath "${2:?model is required}")"
out="$(realpath -m "${3:?output directory is required}")"
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
daemon="$(realpath "${4:-$repo/target/release/daemon}")"
prompt="$repo/benchmarks/prompts/deepseek4_mq2r_prose_ctx8192.txt"
test -x "$daemon"
test -r "$model"
test -r "$prompt"
exec 9>"$HOME/.hipfire-gfx1030-qwen4-validation.lock"
flock -n 9

mkdir "$out"
if [[ -f "$repo/.source-head" ]]; then
    cp "$repo/.source-head" "$out/commits.txt"
else
    test -z "$(git -C "$repo" status --porcelain --untracked-files=no)"
    git -C "$repo" log -4 --format='%H %s' > "$out/commits.txt"
    git -C "$repo" rev-parse 'HEAD^{tree}' >> "$out/commits.txt"
fi
sha256sum "$daemon" "$prompt" "$scripts/profile-prefill.py" "$0" > "$out/provenance.sha256"
sha256sum "$model" > "$out/model.sha256"
amd-smi > "$out/amd-smi-before.txt"
cp "$0" "$scripts/profile-prefill.py" "$out"

for key in ${!HIPFIRE_@}; do unset "$key"; done
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION
export PATH="/opt/rocm/bin:$PATH" ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
export HIPFIRE_HOME="$out/hipfire-home" ROCR_VISIBLE_DEVICES=0
export HSA_USERPTR_FOR_PAGED_MEM=0 GPU_PINNED_MIN_XFER_SIZE=100000
mkdir "$HIPFIRE_HOME"

pci=/sys/bus/pci/devices/0000:44:00.0
hwmon=("$pci"/hwmon/hwmon*)
sensor="${hwmon[0]}"
test "$(<"$sensor/temp1_label")" = edge
test "$(<"$sensor/temp2_label")" = junction

index=0
for arm in A B B A; do
    index=$((index + 1))
    on=0
    if [[ "$arm" == B ]]; then on=1; fi
    export HIPFIRE_GFX1030_QSA_PREFILL_SELECT="$on" HIPFIRE_GFX1030_QSA_PREFILL_ATTEND="$on"
    export HIPFIRE_GFX1030_Q8_PREFILL_LDS="$on"
    export HIPFIRE_GFX1030_QSA_AR_SELECT="$on" HIPFIRE_GFX1030_QSA_AR_ATTEND="$on"

    for _ in {1..30}; do
        (( $(<"$sensor/temp2_input") < 75000 )) && break
        sleep 3
    done
    (( $(<"$sensor/temp2_input") < 75000 ))
    used=$(<"$pci/mem_info_vram_used")
    if (( used >= 500 * 1024 * 1024 )); then
        printf 'W6800 is busy (%s VRAM bytes in use); refusing trial %s.\n' "$used" "$index" >&2
        exit 1
    fi

    trial="$out/$index-$arm"
    mkdir "$trial"
    env | LC_ALL=C sort | awk '/^HIPFIRE_GFX1030_/' > "$trial/flags.env"
    cmd=(python3 "$scripts/profile-prefill.py" "$daemon" "$model" "$trial"
         --plain --rows 512,1024,2048 --text "$prompt" --include-prefill
         --long-real --input-chars 1600 --output-tokens 64 --request-timeout 480)
    printf '%q ' "${cmd[@]}" > "$trial/command.sh"
    printf '\n' >> "$trial/command.sh"
    printf '%s trial %s: %s\n' "$(date -Is)" "$index" "$arm"
    timeout --signal=TERM --kill-after=15s 20m "${cmd[@]}" > "$trial/bench.json" 2> "$trial/bench.log" &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    printf 'timestamp\tedge_mC\tjunction_mC\n' > "$trial/thermal.tsv"
    thermal=0
    while kill -0 "$pid" 2>/dev/null; do
        edge=$(<"$sensor/temp1_input")
        junction=$(<"$sensor/temp2_input")
        printf '%s\t%d\t%d\n' "$(date -Is)" "$edge" "$junction" >> "$trial/thermal.tsv"
        if (( edge >= 95000 || junction >= 102000 )); then
            thermal=1
            printf 'Thermal guard stopped %s (%s/%s mC).\n' "$trial" "$edge" "$junction" >&2
            kill -TERM "$pid" 2>/dev/null || true
            break
        fi
        sleep 2
    done
    rc=0
    wait "$pid" || rc=$?
    trap - EXIT
    if (( thermal )); then exit 3; fi
    jq -c 'select(.stage == "done")' "$trial/bench.json"
    if (( rc != 0 )); then
        tail -n 20 "$trial/bench.log" >&2
        exit "$rc"
    fi
    sleep 15
done
amd-smi > "$out/amd-smi-after.txt"
