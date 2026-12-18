#!/usr/bin/env bash
set -euo pipefail
umask 077
repo="$(realpath "${1:?clean candidate archive}")"
model="$(realpath "${2:?model artifact}")"
work="$(realpath "${3:?production build directory}")"
previous="$(realpath "${4:?previous boundary qualification}")"
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out="$work/followup"
src="$work/witness-src"
mkdir "$out" "$src"
printf 'stage\tstatus\n' > "$out/status.tsv"
cmp "$repo/.source-head" "$previous/boundaries/git.txt"
cp "$repo/.source-head" "$work/source-head.txt"

export PATH="$HOME/.cargo/bin:/opt/rocm/bin:$PATH" HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm
export CARGO_NET_OFFLINE="${CARGO_NET_OFFLINE:-true}" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-12}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$work/target}"
tar -C "$repo" --exclude=./target --exclude='./*.log' -cf - . | tar -C "$src" -xf -
cd "$src"
example=crates/hipfire-arch-qwen4/examples
cp "$example/qwen4_greedy_ids.rs" "$example/qwen4_prefill_bytes_witness.rs"
git apply "$scripts/pr1357-prefill-bytes-witness.patch"

stage() {
    local name="$1" rc=0
    shift
    printf '%s starting %s\n' "$(date -Is)" "$name"
    "$@" || rc=$?
    printf '%s\t%d\n' "$name" "$rc" >> "$out/status.tsv"
    printf '%s finished %s (rc=%d)\n' "$(date -Is)" "$name" "$rc"
    return "$rc"
}

build_witness() {
    cargo build --release --locked -p hipfire-arch-qwen4 --features lab,rdna-compute/lab \
        --example qwen4_prefill_bytes_witness > "$out/witness.build.log" 2>&1 || return
    install -m 0700 "$CARGO_TARGET_DIR/release/examples/qwen4_prefill_bytes_witness" "$work/bin/"
}
build_production() {
    mkdir "$work/bin" || return
    (cd "$repo" && cargo build --release --locked -p hipfire-daemon --bin daemon) \
        > "$out/daemon.build.log" 2>&1 || return
    install -m 0700 "$CARGO_TARGET_DIR/release/daemon" "$work/bin/" || return
    sha256sum "$work/bin/daemon" > "$work/production.sha256"
}

wait_for_prerequisites() {
    local boundary_log="$previous/../qualification.launch.log"
    for _ in {1..2250}; do
        if awk 'NR>1 && $2!=0 {fail=1} END {exit !fail}' "$previous/boundaries/status.tsv"; then
            printf 'Boundary verification failed. See %s.\n' "$boundary_log" >&2
            return 2
        fi
        if awk '$2==0 {ok[$1]=1} END{exit !(ok["qsa"] && ok["q8"] && ok["defaults"] && ok["off"] && ok["model-assertions"])}' \
            "$previous/boundaries/status.tsv"; then
            cmp "$previous/boundaries/defaults.ids.jsonl" "$previous/boundaries/off.ids.jsonl" || return
            jq -es 'length == 6 and all(.[]; (.token_ids | length) == 65)' "$previous/boundaries/defaults.ids.jsonl" || return
            return 0
        fi
        if [[ -n "${BOUNDARY_PID:-}" ]] && ! kill -0 "$BOUNDARY_PID" 2>/dev/null; then
            echo 'Boundary process exited. Check the status file for incomplete validation.' >&2
            return 2
        fi
        sleep 10
    done
    printf 'Timed out waiting for the boundary check.\n' >&2
    return 124
}
stage build-daemon build_production
stage build-witness build_witness
stage prerequisites wait_for_prerequisites
sha256sum --check "$work/production.sha256"

stage correctness bash "$scripts/pr1357-prefill-and-defaults-w6800.sh" \
    "$repo" "$model" "$work/bin/daemon" "$work/bin/qwen4_prefill_bytes_witness" "$out/correctness"
stage abba bash "$scripts/gfx1030-qwen4-combined-abba.sh" \
    "$repo" "$model" "$out/abba" "$work/bin/daemon"
stage abba-summary python3 "$scripts/summarize-combined-abba.py" "$out/abba" | tee "$out/abba/SUMMARY.md"
