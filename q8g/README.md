# Tiled MTP prompt projections on gfx1151

[PR #1382](https://github.com/warpfront/hipfire/pull/1382) adds a row-batched MTP prompt fill. This follow-up compares [the initial PR](https://github.com/HUSRCF/hipscope/commit/e595d65ff705c4ece9539033b4ed84ec3cfb790a) (`fill`) with [the tiled projections](https://github.com/HUSRCF/hipscope/commit/1ec997eccfc78cdf1fd9b640b1fe0d8e2e955464) (`grid`). The tested source diff matches the committed diff under `crates/` and `kernels/` byte for byte (MD5 `4469e2e1d93eb0727c244be2dde0c5f3`). Only the changelog fragment was added after the GPU measurements. The records in the parent directory cover the earlier beta comparison.

## What moved

The target supplies the first token while the GPU can still be filling MTP state. The first draft depends on that state. The new kernel batches 64 or 256 activation rows of a 2048-square Q8G256 projection in one grid. Each wave computes four rows and two outputs using the existing dot product and reduction order.

| 256 generated tokens | Initial PR | Tiled |
|---|---:|---:|
| First text event, ms | 3017.85 | 3010.43 |
| First to second event, ms | 145.98 | 102.70 |
| Request to second event, ms | 3163.23 | 3113.02 |
| Second to final event, ms | 2311.90 | 2318.03 |
| Request to done, ms | 5498.90 | 5444.56 |
| Wall tok/s | 46.555 | 47.019 |
| Accepted drafts per cycle | 2.40 | 2.40 |

The three paired first gaps were 145.54 → 102.68, 146.20 → 102.70 and 145.98 → 103.09 ms. Each request committed 256 tokens over 255 text events, accepted 180 proposals in 75 cycles and produced identical text. The change saved time at the start of generation. Steady decoding after the second event showed no improvement.

For [32 generated tokens](timing), the median client wall time fell from 3471.66 to 3427.43 ms. Both arms hit power limits. One [tiled request](timing/grid-2.json) took 4053.58 ms, including 3633.7 ms to first token. Including this outlier, total tokens divided by total time across nine requests per arm gave 9.23 → 9.17 tok/s. The short-run mean does not establish a wall-throughput gain.

The [control](profiles/control-summary.json) and [candidate](profiles/summary.json) diagnostic `detail-1-1` runs use extra HIP events and a wait before the first token. MTP prompt work measured 131.76 → 81.43 ms, including 72.71 → 31.06 ms for the hidden projection and 18.33 → 8.59 ms for the embedding projection. The first target verify measured 25.97 → 26.12 ms. The uninstrumented timing table above uses separate builds.

## Verification

Run `python3 q8g/verify.py` from the evidence checkout. It checks file hashes, recomputes the [summary](summary.json) from the samples, checks 11 cold and five restored-prefix state cases against the initial PR, and compares all five [serve answers](battery.json) to the original battery. Home-directory paths in logs have been replaced by placeholders. The [Redline shadow harness](redline-check.log) rejects this RTN trunk at preflight because its projection type is 3 and the accepted types are 35 and 47. HIP/PM4 shadow parity is still open.

[Pre-commit checks](precommit-publish-results.txt) and [117 targeted tests](unit-results.txt) passed. [Workspace results](workspace-results.txt) cover the GPU-hidden release build. `cargo test --release --lib --workspace --locked --no-fail-fast` passed across 68 binaries with 14,056 passed, zero failed and 167 ignored. The [three debug-only cases](debug-only-results.txt) from the earlier debug run passed separately under `debug_assertions`.

## Reproduction

Strix Halo gfx1151, 96 GiB GPU allocation, ROCm 10.1, HIP 7.16, fully resident Qwen4-35B-A3B RTN, Q8 VMM, F32 GDN, greedy native MTP with n-gram enabled and zero n-gram windows. See [identities](timing/ids.json) for binary, prompt and model MD5s. Build both revisions with `cargo build --release --locked` in separate trees. Use a warm kernel cache and the same [4,420-token prompt](https://github.com/warpfront/hipfire/blob/00406f08207280a85f4c6de6eb4080470545dd07/benchmarks/prompts/glimmer_prefill_4096.txt). Each arm used three fresh processes with one warmup and three scored requests per process. Medians are computed per process, then across processes, independently by field.

For 256 tokens, set `MODEL`, `PROMPT`, `FILL` and `GRID` to the model file, prompt file, original PR build directory and tiled build directory. Run from this evidence checkout.

```sh
for i in 1 2 3
do
  python3 q8g/stream.py "$MODEL" "$PROMPT" "$FILL/daemon" "$GRID/daemon" "$i" ./replay
done
```

For 32 tokens, run the following with `BIN` set to each release directory. The first pair was repeated to exclude a concurrent diagnostic build. The retained pairs in chronological order were grid/fill, fill/grid and fill/grid.

```sh
HIPFIRE_NO_REGISTRY_FETCH=1 HIPFIRE_SESSION_CACHE_BYTES=0 HIPFIRE_DAEMON_BIN="$BIN/daemon" \
"$BIN/hipfire" bench "$MODEL" --runs 3 --warmups 1 --max-tokens 32 --max-seq 16384 \
  --backend noslots --workload stateless --prompt-file "$PROMPT" --kv-mode q8 --kv-backend vmm --spec mtp --json
```
