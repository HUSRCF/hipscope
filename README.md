# W6800 evidence for warpfront/hipfire#1357

Contributor-run results for [PR #1357](https://github.com/warpfront/hipfire/pull/1357) at [1126a6bc9100518ab18f838fefa70c872bab242b](https://github.com/warpfront/hipfire/commit/1126a6bc9100518ab18f838fefa70c872bab242b), Git tree `ff76a7994fc61231ccfb6419d8f2fea1c82dab18`. This is **not an approved-runner receipt**. [Runner qualification request #1373](https://github.com/warpfront/hipfire/issues/1373).

## Verify offline

From the root of this evidence checkout (no model, GPU or third-party Python packages needed):

```bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

[verify.py](verify.py) checks the completed boundary requests against the original logs, compares the two final-row logit dumps in each arm and reproduces the [ABBA table](recovery-20261218T065001Z/abba/SUMMARY.md) from daemon wire events. The SHA256SUMS manifest covers this bundle except itself. The original run manifests also record the binary and weight hashes; those binaries and weights are not redistributed.

## What ran

| Check | Comparison and result | Primary records |
|---|---|---|
| Kernel oracles | QSA AR and prefill 2/2; dedicated Q8 LDS 1/1 | [QSA](qualification/boundaries/qsa.log), [Q8](qualification/boundaries/q8.log), [commands](qualification/boundaries/) |
| Boundary trace | Shipped defaults vs all five off: six matching 65-ID sequences, 390 checked steps per arm | [Inputs](recovery-20261218T065001Z/boundaries/prompts.jsonl), [defaults](recovery-20261218T065001Z/boundaries/defaults.ids.jsonl), [off](recovery-20261218T065001Z/boundaries/off.ids.jsonl), [defaults log](recovery-20261218T065001Z/boundaries/defaults.log), [off log](recovery-20261218T065001Z/boundaries/off.log) |
| Stock daemon defaults | Only max_seq=8192 set at load. Both arms resolved to legacy engine, auto KV with legacy storage, auto speculation resolving to off (no paired DFlash draft or measured MTP AR floor). Same 32 fragments and finish reason. | [Settings and output](recovery-20261218T065001Z/correctness/native-summary.json), [defaults wire](recovery-20261218T065001Z/correctness/native-defaults/wire.jsonl), [off wire](recovery-20261218T065001Z/correctness/native-off/wire.jsonl) |
| Model prefill | Both AR flags off; only three prefill flags toggled. 343 and 1,691 tokens, 248,320 FP32 final-row logits each: zero differing words, max abs 0. Not an equality claim for every intermediate tensor. | [Dispatch counts and hashes](recovery-20261218T065001Z/correctness/prefill-summary.json), [off dumps](recovery-20261218T065001Z/correctness/prefill-off/), [on dumps](recovery-20261218T065001Z/correctness/prefill-on/) |

The [greedy example observer](qualification/pr1357-greedy-ids-witness.patch) records ordered indexed-attention launch names during each call to `forward_token_or_argmax`, not a GPU timing trace. Each independent request starts with one fewer prompt token than its initial visible length. Step 0 consumes the prefill argmax, followed by 64 subsequent greedy IDs. These deterministic synthetic inputs exercise boundaries on real weights, not task accuracy. The stock daemon test above is a **separate 353-token smoke**, not a second six-boundary daemon trace.

| Initial visible length | Defaults: QSA select and attention at step 0 | All five off |
|---|---|---|
| 127 / 128 | serial / parallel | serial / serial |
| 2048 / 2049 | parallel / parallel | serial / serial |
| 4096 / 4097 | parallel / serial | serial / serial |

All steps were checked, including transitions within a request. Each step has ten selectors and ten attention calls. Defaults use the parallel symbols for visible lengths 128 through 4096 inclusive; outside this range the serial path is expected. The all-off arm stays serial. Q8 LDS is an opt-in **projection** path, not a KV-cache setting.

## Separate performance run

Same uninstrumented release daemon, no speculation, fresh process per trial. A = [all five flags off](recovery-20261218T065001Z/abba/1-A/flags.env); B = [all five on](recovery-20261218T065001Z/abba/2-B/flags.env). **Not defaults vs beta.** The two samples per arm are descriptive, not a confidence interval. [A1](recovery-20261218T065001Z/abba/1-A/) / [B1](recovery-20261218T065001Z/abba/2-B/) / [B2](recovery-20261218T065001Z/abba/3-B/) / [A2](recovery-20261218T065001Z/abba/4-A/).

| Median | A | B | Ratio |
|---|---:|---:|---:|
| PP512 (tok/s) | 54.272 | 207.624 | 3.826x |
| PP1024 (tok/s) | 32.411 | 193.987 | 5.985x |
| PP2048 (tok/s) | 12.163 | 181.458 | 14.919x |
| Real prefill (tok/s) | 65.873 | 207.769 | 3.154x |
| Client TTFT (s) | 5.372 | 1.713 | 3.135x |
| Client decode (tok/s) | 1.295 | 48.041 | 37.099x |

The synthetic ladder excludes PP64 warmup. The [real request](recovery-20261218T065001Z/abba/1-A/prompts.json) follows a short warmup and has 353 prompt tokens, zero cache hits and 64 streamed tokens in every arm. All four outputs and finish reasons match. Client decode = 63 intervals divided by elapsed time from first to last token; TTFT uses client monotonic timestamps. These numbers do not measure long-context fallback, sustained long generation or an individual flag's effect.

## Run provenance

- Dell PowerEdge R720, dual Xeon E5-2697 v2, 384 GiB DDR3 RDIMM (24 x 16 GiB, configured 1333 MT/s, operator-reported). Single Radeon Pro W6800, gfx1030, 0000:44:00.0. [CPU](qualification/boundaries/cpu.txt), [GPU](qualification/boundaries/amd-static.txt), [driver / ROCm 10.1.0](qualification/boundaries/amd-smi.txt), [kernel](qualification/boundaries/uname.txt), [HIP 7.16.26385 and clang](qualification/boundaries/hipcc.txt), [Rust](qualification/boundaries/rustc.txt).
- [Placement log](recovery-20261218T065001Z/abba/1-A/bench.log): automatic expert placement, 16,728 MiB routed experts resident, 3,260 MiB non-expert weights in the admission estimate, embedded Q8_0 PLE rows, 1,536-row prefill chunks. This does not mean the entire model file resides in VRAM.
- User-local serialization lock, independent GPU preflight checks and thermal guards. Boundary process samples are periodic; timing runs have before/after GPU snapshots and thermal logs. These checks cannot establish continuous host-wide exclusivity.
- [Model, fixtures, oracle and greedy binary hashes](qualification/boundaries/sha256.txt), [daemon, witness and source prompt hashes](recovery-20261218T065001Z/correctness/provenance.sha256), [ABBA hashes](recovery-20261218T065001Z/abba/provenance.sha256). The historical `a4a3c354` path component names a reused Cargo target directory, not the tested source. See [source ID](qualification/boundaries/git.txt), [build output](qualification/) and [daemon and prefill builds](next/followup/).

The run spans three invocations. **Only complete requests were retained.** No partial token stream was appended to another.

1. [Original run](qualification.launch.log): both oracles passed. The defaults process reached the original three-hour timeout after five complete records. The queued follow-up stopped at its prerequisite check; [status](next/followup/status.tsv).
2. [First recovery](retry.launch.log): defaults-4097 was rerun from scratch, then four all-off requests completed. The operator stopped off-4096 for maintenance (143); the [partial log](recovery-20261217T144041Z/boundaries/off-4096.log) is excluded.
3. [Final recovery](manual.launch.log): off-4096 and off-4097 both ran from scratch. The [boundary checks](recovery-20261218T065001Z/boundaries/status.tsv) passed before the [correctness checks](recovery-20261218T065001Z/correctness/status.tsv) and ABBA. The same source, model, witness and prompt hashes were checked before reuse.

## Reproduction

The exact arguments are stored in each stage's `*.command` or `command.sh`; [build script](qualification/pr1357-build-and-run-w6800.sh), [daemon and prefill witness builds](next-scripts/pr1357-followup-queue.sh), [boundary driver](manual-scripts/pr1357-review-boundaries.sh), [native and prefill driver](manual-scripts/pr1357-prefill-and-defaults-w6800.sh), [timing driver](manual-scripts/gfx1030-qwen4-combined-abba.sh). For a fresh run, use a disposable snapshot for the greedy patch, a separate one for the [prefill observer](next-scripts/pr1357-prefill-bytes-witness.patch), and an unpatched tree for the daemon. Driver paths for the PCI sensor and CPU/GPU environment are host-specific. Use the final driver with no resume argument for a fresh run; its per-arm limit is 8h rather than the original 180m.

For example, from this evidence directory with the pinned checkout in `SRC`, the matching absolute model path in `MODEL`, and Cargo dependencies available:

```bash
set -euo pipefail
ev=$PWD
work=$(mktemp -d)
head=1126a6bc9100518ab18f838fefa70c872bab242b
export HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0
export PATH="$HOME/.cargo/bin:/opt/rocm/bin:$PATH" CARGO_TARGET_DIR="$work/target"
for tree in clean greedy prefill; do
    mkdir "$work/$tree"
    git -C "$SRC" archive "$head" | tar -C "$work/$tree" -xf -
    git -C "$SRC" log -1 --format='%H %T' "$head" > "$work/$tree/.source-head"
done
mkdir "$work/build"
cp qualification/pr1357-{build-and-run-w6800.sh,greedy-ids-witness.patch} "$work/build/"
cp manual-scripts/pr1357-review-boundaries.sh "$work/build/"
bash "$work/build/pr1357-build-and-run-w6800.sh" "$work/greedy" "$MODEL" "$work/oracles"
(cd "$work/clean" && cargo build --release --locked -p hipfire-daemon --bin daemon)
(
    cd "$work/prefill"
    examples=crates/hipfire-arch-qwen4/examples
    cp "$examples/qwen4_greedy_ids.rs" "$examples/qwen4_prefill_bytes_witness.rs"
    git apply "$ev/next-scripts/pr1357-prefill-bytes-witness.patch"
    cargo build --release --locked -p hipfire-arch-qwen4 --features lab,rdna-compute/lab --example qwen4_prefill_bytes_witness
)
bin="$CARGO_TARGET_DIR/release"
bash manual-scripts/pr1357-prefill-and-defaults-w6800.sh "$work/clean" "$MODEL" "$bin/daemon" "$bin/examples/qwen4_prefill_bytes_witness" "$work/correctness"
bash manual-scripts/gfx1030-qwen4-combined-abba.sh "$work/clean" "$MODEL" "$work/abba" "$bin/daemon"
python3 manual-scripts/summarize-combined-abba.py "$work/abba"
```
