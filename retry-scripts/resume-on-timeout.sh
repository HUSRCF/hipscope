#!/usr/bin/env bash
# One-shot recovery for the two long boundary arms. Other failures need review.
set -euo pipefail
umask 077
root="$(realpath "${1:?run directory}")"
scripts="$(cd "$(dirname "$0")" && pwd)"
prior="$root/qualification/boundaries"
next="$root/next"
out="$root/recovery"
if [[ -e "$out" ]]; then
    out="$root/recovery-$(date -u +%Y%m%dT%H%M%SZ)"
fi
printf 'Recovery output: %s\n' "$out"
: "${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR to the original build target}"
model="$HOME/.hipfire/models/qwen4-35b-a3b.mq4-xts-rtn-sym"
export PATH="$HOME/.cargo/bin:/opt/rocm/bin:$PATH" HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm

while kill -0 "${2:?boundary PID}" 2>/dev/null; do sleep 20; done
if grep -qx $'model-assertions\t0' "$prior/status.tsv"; then
    echo "Original run passed; nothing to recover."
    exit 0
fi
python3 "$scripts/recover-boundaries.py" "$prior"
while kill -0 "${3:?follow-up PID}" 2>/dev/null; do sleep 10; done
grep -qx $'build-daemon\t0' "$next/followup/status.tsv"
grep -qx $'build-witness\t0' "$next/followup/status.tsv"
grep -qx $'prerequisites\t2' "$next/followup/status.tsv"
cmp "$root/src/.source-head" "$prior/git.txt"
sha256sum -c "$next/production.sha256"
mkdir "$out"
cp "$prior/status.tsv" "$out/original-status.tsv"
sha256sum "$scripts"/*.sh "$scripts"/*.py > "$out/scripts.sha256"
mapfile -t artifacts < <(head -3 "$prior/sha256.txt" | cut -c67-)
for file in "${artifacts[@]}"; do
    [[ "$file" == "$CARGO_TARGET_DIR/release/"* && -x "$file" ]]
done
printf '%s starting partial-input recovery\n' "$(date -Is)"
bash "$scripts/pr1357-review-boundaries.sh" "$root/src" "$model" "$out/boundaries" \
    "${artifacts[@]}" --resume-timeout "$prior"
grep -qx $'model-assertions\t0' "$out/boundaries/status.tsv"
printf '%s starting defaults and prefill checks\n' "$(date -Is)"
bash "$scripts/pr1357-prefill-and-defaults-w6800.sh" "$root/src" "$model" \
    "$next/bin/daemon" "$next/bin/qwen4_prefill_bytes_witness" "$out/correctness"
printf '%s starting stock ABBA\n' "$(date -Is)"
bash "$scripts/gfx1030-qwen4-combined-abba.sh" "$root/src" "$model" "$out/abba" "$next/bin/daemon"
python3 "$scripts/summarize-combined-abba.py" "$out/abba" | tee "$out/abba/SUMMARY.md"
printf '%s finished recovery and ABBA\n' "$(date -Is)"
