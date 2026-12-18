#!/usr/bin/env bash
# Build exact source artifacts, then run the supplemental W6800 qualification.
set -euo pipefail
umask 077

tree="$(realpath "${1:?source snapshot}")"
model="$(realpath "${2:?Qwen4-35B-A3B artifact}")"
out="$(realpath -m "${3:?new output directory}")"
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
witness="$scripts/pr1357-greedy-ids-witness.patch"
runner="$scripts/pr1357-review-boundaries.sh"
cd "$tree"
mkdir "$out"

export PATH="$HOME/.cargo/bin:/opt/rocm/bin:$PATH" HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$tree/target}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-12}"
export CARGO_NET_OFFLINE="${CARGO_NET_OFFLINE:-true}"
cp "$0" "$witness" "$runner" "$out/"
git apply --check "$witness"
git apply "$witness"

printf '%s building GPU oracles\n' "$(date -Is)"
cargo test --release --locked -p rdna-compute \
    --test qsa_gfx1030_prefill_oracle --test gemm_q8_0_batched_lds_gfx1030 \
    --no-run --message-format=json > "$out/oracles.artifacts.jsonl" 2> "$out/oracles.build.log"
test_binary() {
    jq -er --arg name "$1" \
        'select(.reason == "compiler-artifact" and .target.name == $name and .executable != null) | .executable' \
        "$out/oracles.artifacts.jsonl"
}
qsa="$(test_binary qsa_gfx1030_prefill_oracle)"
q8="$(test_binary gemm_q8_0_batched_lds_gfx1030)"

printf '%s building greedy ID and dispatch witness\n' "$(date -Is)"
cargo build --release --locked -p hipfire-arch-qwen4 --features lab,rdna-compute/lab \
    --example qwen4_greedy_ids > "$out/greedy-ids.build.log" 2>&1
exec bash "$runner" "$tree" "$model" "$out/boundaries" \
    "$CARGO_TARGET_DIR/release/examples/qwen4_greedy_ids" "$qsa" "$q8"
