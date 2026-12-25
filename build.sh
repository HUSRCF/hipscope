#!/usr/bin/env bash
set -euo pipefail
head=$(git rev-parse HEAD)
test "$head" = "$1"
test -z "$(git status --porcelain)"
echo "head=$head"
git show -s --format='tree=%T%nsubject=%s' HEAD
echo "git_status_before=clean"
rustc -V
cargo -V
sha256sum Cargo.lock benchmarks/prompts/mq4v2_k5120_long_ar.txt
export HIPFIRE_BUILD_COMMIT_OVERRIDE="$head"
echo "HIPFIRE_BUILD_COMMIT_OVERRIDE=$HIPFIRE_BUILD_COMMIT_OVERRIDE"
cargo build --locked --offline --release -p hipfire-arch-qwen35 -p hipfire-runtime --features lab \
  --example tiered_kv_storage_oracle --example qwen35_tiered_kv_oracle --example qwen35_tiered_prefill_oracle
test "$(git rev-parse HEAD)" = "$head"
test -z "$(git status --porcelain)"
echo "git_status_after=clean"
sha256sum target/release/examples/{qwen35_tiered_prefill_oracle,qwen35_tiered_kv_oracle,tiered_kv_storage_oracle}
sha256sum scripts/tiered_kv/{compare_tiered_prefill_oracles,compare_tiered_kv_oracles,tiered_kv_vram_guard}.py
