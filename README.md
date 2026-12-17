# Qwen4-35B-A3B native MTP prompt fill on Strix Halo

Evidence for [the proposed change](https://github.com/HUSRCF/hipscope/commit/e595d65ff705c4ece9539033b4ed84ec3cfb790a) against [hipfire beta](https://github.com/warpfront/hipfire/commit/00406f08207280a85f4c6de6eb4080470545dd07). This branch holds local validation records only. Run `python3 verify.py` from this checkout to verify the [manifest](SHA256SUMS), compare states and responses, reproduce the medians and check the known failures. It uses the Python standard library.

## What changed

The 35B head on gfx1151 reuses its 13 Q8G256 decode copies for prompt rows in groups of up to 64. Flash-Next retains its staged DET path. Set `HIPFIRE_QWEN4_MTP_BATCHED_FILL=0` to restore per-row prompt fill.

[Build and fixture identities](builds.json) include both pairs of measured binaries. The hardware records and workspace tests use `9e29fb9f8bd9a5b277cedb79325c94c647f2ef33`. Adding an Agent trailer produced the published commit `e595d65ff705c4ece9539033b4ed84ec3cfb790a`. Both have Git tree `7beb5162bf386339833edfde57d37dc5e7832b79`. Local home and study paths in logs are shortened to `<home>` and `<study>`. Model weights and executables are excluded.

## Measurements on gfx1151

Qwen4-35B-A3B RTN, 96 GiB GPU allocation, ROCm 10.1 / HIP 7.16, fully resident experts, Q8 VMM, F32 GDN, 16,384 context limit. The [prompt](https://github.com/warpfront/hipfire/blob/00406f08207280a85f4c6de6eb4080470545dd07/benchmarks/prompts/glimmer_prefill_4096.txt) has 4,420 tokens, MD5 `243e2c64fa7db53686dc0a1d58099654`. Output limit 32 tokens.

| Measurement | beta (ref) | Proposed (fill) |
|---|---:|---:|
| [Bench](bench) time to first token, ms | 3486.2 | 2986.6 |
| Bench wall throughput, tok/s | 8.4 | 9.2 |
| Bench reported decode throughput, tok/s | 92.9 | 68.8 |
| Bench τ | 1.82 | 1.82 |
| [Daemon pipe](stream) first event, ms | 3486.2 | 2987.3 |
| First to second event, ms | 29.1 | 150.7 |
| Second to last token event, ms | 298.0 | 297.6 |
| Request to done, ms | 3828.0 | 3468.2 |

Each bench figure is the median of three fresh-process medians per arm. Order was AB, BA, AB, with one warmup and three measurements per launch, a warm kernel cache and session caching off. An initial pilot overlapped compilation and is excluded. All six logs have power-limit warnings. `--spec mtp` resolved to `mtp+ngram`. These are local short-output results.

The separate pipe diagnostic timestamps the arrival of token events without a GPU synchronization. Each arm uses one daemon and four requests, discarding the first. All six measured outputs match. Some prompt work can run after the first token. The first gap increased by 121.6 ms and median completion improved by 359.8 ms (9.4%). Each interval has its own median. The results do not establish a steady-state decode gain.

## Validation records

- [State digests](state) compare per-row and batched fill. The filenames encode restored prefix (0 or 1) followed by batched fill (0 or 1). All 11 cold and 5 restored cases match after removing the switch field. Restored prefix length is 8192.
- [Serve battery](serve) has both sets of five greedy answers, requests and logs. Matching response text, counts, cycles and τ. No cached tokens. The load log confirms VMM where the harness leaves the backend field null.
- [Workspace counts](validation/fill-workspace-results.json) and [full log](validation/fill-workspace-1.log) cover 68 library binaries. 14,059 passed, 167 ignored, 0 failed. [MTP module](validation/fill-unit.log) has 27 passing tests. [Pre-commit](validation/ci-tail.txt) and [release build](validation/release-tail.txt) passed.
- [The local no-GPU suite](validation/nogpu-venv-tail.txt) stopped at three Python failures. Two Qwen4 Redline shadow fixtures lack plan counts and the gfx12 census checksum differs. [Unchanged beta](validation/ref-ci-control.log) and [PR head](validation/fill-publish-ci-control.log) reproduced the same failures under Python 3.12.15 and pytest 9.2.0. The control logs differ only in elapsed time. The checks that follow pytest in the script passed when run separately.
- [Redline PM4 preflight](validation/fill-redline.log) rejects this RTN artifact (type 3, allowlist 35/47). No shadow parity claim. The Qwen3.5 MQ4 speed gate has no locked baseline for this fixture.

## Reproduction

Build each revision using `cargo build --release`. Use the matching CLI and daemon per arm. Set `MODEL` to an absolute path to the [pinned artifact](builds.json), `HIPFIRE_DAEMON_BIN` to the matching daemon and `HIPFIRE_HOME` to a private directory. Keep kernel caches warm and use the same device exclusively.

```sh
export HIPFIRE_NO_REGISTRY_FETCH=1 HIPFIRE_SESSION_CACHE_BYTES=0
target/release/hipfire bench "$MODEL" --runs 3 --warmups 1 \
  --backend noslots --workload stateless --max-tokens 32 --max-seq 16384 \
  --kv-mode q8 --kv-backend vmm --spec mtp --json \
  --prompt-file benchmarks/prompts/glimmer_prefill_4096.txt
```

For the [pipe diagnostic](reproduce/stream.py), run the script from a fresh comparison directory containing the base checkout as `ref/` and executables `daemon-ref` and `daemon-fill`. Set `MODEL` as above. This copy uses environment and working directory paths in place of the local paths used for measurement.

Run the state comparison on the proposed build, then the serve battery on both builds. Use different output directories or filenames for each arm.

```sh
cargo build --release -p hipfire-arch-qwen4 --features reference-parity --example qwen4_mtp_fill
for mode in 0 1
do
  export HIPFIRE_QWEN4_MTP_BATCHED_FILL=$mode
  target/release/examples/qwen4_mtp_fill "$MODEL" "cold-$mode.json" 16384 2,3,4,63,64,65,66,129,130,1025,4097 0
  target/release/examples/qwen4_mtp_fill "$MODEL" "warm-$mode.json" 16384 2,3,65,66,129 1
done
unset HIPFIRE_QWEN4_MTP_BATCHED_FILL

export HIPFIRE_SESSION_CACHE_BYTES=0 HIPFIRE_NO_REGISTRY_FETCH=1
python3 scripts/serve_harness.py --mode battery --model "$MODEL" --kv q8 \
  --max-seq 16384 --speculation mtp --sampling greedy --thinking off \
  --max-tokens 1024 --prompts-file benchmarks/prompts/hw-gate/serve-battery.json \
  --serve-log battery.log --out battery.json
```

To repeat the three Python controls in each checkout, run the following command.

```sh
python3 -m pytest -q --tb=short tests/test_redline_daemon_harness.py::Qwen4KvModeTests::test_packed_state_mismatch_cannot_hide_behind_null_float_diagnostics \
  tests/test_redline_daemon_harness.py::Qwen4KvModeTests::test_recovery_error_rejects_report_without_losing_original_cause_or_windows \
  scripts/test-pm-rdna-xml.py::CatalogIntegrity::test_census_rows_remain_byte_identical
```
