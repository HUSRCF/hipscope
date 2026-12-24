# Tiered KV lab | evidence for [hipfire #939](https://github.com/warpfront/hipfire/pull/939)

Code: [04ac2e46b](https://github.com/HUSRCF/hipscope/commit/04ac2e46bee39fb44aaebb88a244a1668c360baf) on beta [7c67a6081](https://github.com/warpfront/hipfire/commit/7c67a6081b1b2415978e1d8828d81a843714a04e). This branch holds evidence only. See the PR for the reproduction commands.

**Scope:** contributor hardware, not the project's approved isolated runner. No speed, quality-equivalence or serving-support claim. These are single observations, not a confidence interval. The e-series receipts use the final lab code. The only change from local 7c130510c to 04ac2e46b moved a Python test command in the local no-GPU script.

## Where to start

| Machine | 257-row prefill | 343-row prefill | Full prefill then decode | Synthetic storage |
|---|---|---|---|---|
| RX 7900 XTX | [3 arms](gfx1100/e-prefill-verified.json) | — | — | [262,144 rows](gfx1100/e-storage-test.json) |
| Radeon 8060S | [3 arms](gfx1151/e-prefill-verified.json) | [3 arms](gfx1151/e-singleton-verified.json) | [4 arms, FA2 off](gfx1151/e-decode-verified.json) | [262,144 rows](gfx1151/e-storage-test.json) |

For each listed group, the [gfx1100](gfx1100) and [gfx1151](gfx1151) folders include the raw oracle JSON, corresponding `.guard.json` counter samples, and `.log` output. Dashes indicate no final-build evidence in this bundle. Original paths are preserved for receipt hashes; no models or binaries are included.

- Model: `pin:model/qwen3.8-27b.mq4-xts`, SHA-256 `3e38ccbae3776470eb5a89344d300e9279d6b9ab6c31fd40ca1758c4f7c6f8ae`. Prompt: `benchmarks/prompts/mq4v2_k5120_long_ar.txt`, MD5 `9f64b7bc79c38aaa65cccc511b167390`. 288 prefix records, 6,175 input + 1,024 generated tokens, eight retained 128-row blocks, legacy Q8/Q8, Q8+EF recurrent state, eager HIP, graph off, 20 GiB managed device profile.
- Identity matches ordinary full-history controls. Both prefill shapes check the first FA layer's K/V for 48 complete blocks and the remaining 31 rows, including the last 7- or 1-row forward. Later sparse tokens need not be identical. The separate decode-only check does not bound initial prefill.
- Both synthetic runs used a 12 GiB resident allocation, the synthetic example's own 23.5 GiB device ledger, 8,192 selected + 8,192 reserve, 570,425,344 B fixed KV, 9,126,805,504 B archived and released, 0 B copied on unchanged restage. This is not a 262K model quality test.

## Memory (bytes, 257-row prefill)

| Metric | Baseline | Bounded | Reduction |
|---|---:|---:|---:|
| Fixed KV on either board | 258,439,168 | 75,724,800 | 70.70% |
| XTX sampled peak VRAM | [15,344,848,896](gfx1100/e-prefill-baseline.guard.json) | [15,179,169,792](gfx1100/e-prefill-bounded.guard.json) | 158.00 MiB (1.08%) |
| 8060S sampled peak VRAM | [16,826,732,544](gfx1151/e-prefill-baseline.guard.json) | [16,677,834,752](gfx1151/e-prefill-bounded.guard.json) | 142.00 MiB (0.88%) |

Use the maximum of `samples[].vram_used_bytes` for this table. The guard's top-level `peak_bytes` is VRAM **plus GTT**. The 50 ms device-wide samples can miss short spikes and do not establish hard upper bounds. The host-side archive grows with history.

## Hardware and build provenance

The release Rust examples were built on the development host and copied to both machines. Both GPU hosts compiled kernels with their own HIP toolchains and ran actual inference. The earlier warm-up logs show [gfx1100 JIT](gfx1100/c-prefill-baseline.log#L82) and [gfx1151 JIT](gfx1151/b-prefill-baseline.log#L81); later runs also reused each host's cache. The local W7900s are **not** the source of this revision's GPU measurements. Hardware and compiler versions checked at evidence collection.

| Role | CPU / logical CPUs | Linux / Ubuntu | Device | HIP compiler |
|---|---|---|---|---|
| Build & local tests | Threadripper PRO 5995WX / 128 | 7.0.0-44-generic / 24.04.4 | 2 × W7900 (one Dual Slot) | 7.15.26333, clang 23 |
| X570 | Ryzen 9 5900X / 24 | 6.17.0-35-generic / 24.04.5 | RX 7900 XTX 24 GiB, gfx1100, PCIe 4.0 ×4 via chipset | 7.17.26434, clang 24 |
| UMA | Ryzen AI MAX+ 395 / 32 | 7.0.0-44-generic / 24.04.5 | Radeon 8060S gfx1151, 96 GiB GPU carveout | 7.16.26385, clang 24 |

Rust and Cargo 1.97.1. On XTX, `HIPFIRE_EMU=rx7900xt` with `HIPFIRE_GFX1100_FA2_SPLIT_VERIFY=0` for legacy KV. On gfx1151, `HIPFIRE_EMU=strix-point HIPFIRE_EMU_HOST_BYTES=32212254720 HIPFIRE_EMU_GTT_BYTES=21474836480`. The special FA2 opt-out below was used for the four-arm decode check only, not either prefill comparison.

## gfx1151 diagnostic: why FA2 is off in the decode comparison

The following b/d runs predate the last hardening edits. They ran the ordinary baseline, **before** the optional window installation. They are diagnostic controls, not a clean-beta reproduction.

- [Default FA2 log](gfx1151/b-decode-baseline.log#L81) / [failure](gfx1151/b-decode-baseline.json): 512-row chunks, `gdn_stream_append: stream position 512 != start_pos 0`. The guard finished sampling but [child_exit_code is 1](gfx1151/b-decode-baseline.guard.json); this is not a passing receipt.
- [FA2 off log](gfx1151/d-decode-baseline.log#L81) / [output](gfx1151/d-decode-baseline.json): same setup, `HIPFIRE_GFX11_FA2_PREFILL=0`, 1,024 tokens. This switch changes more than one kernel. A matching binary digest cannot be independently read from the failed receipt.
- A likely explanation is the [gfx1151 pair loop](https://github.com/warpfront/hipfire/blob/7c67a6081b1b2415978e1d8828d81a843714a04e/crates/hipfire-arch-qwen35/src/qwen35/prefill.rs#L7277): two 512-row halves share the same GDN route, unlike [the per-bank rebasing elsewhere](https://github.com/warpfront/hipfire/blob/7c67a6081b1b2415978e1d8828d81a843714a04e/crates/hipfire-arch-qwen35/src/qwen35/prefill.rs#L7929). This is a hypothesis, not an isolated patch test. A clean-beta comparison changing only the second half's GDN start would discriminate it.

## Local CI vs GitHub Actions

- [Local no-GPU log](ci/ci4.log): [12 runtime](ci/ci4.log#L6914), [4 Qwen](ci/ci4.log#L8428) and [84 Python](ci/ci4.log#L8433) tiered tests passed. The following pytest suite had [1,049 passes and three failures](ci/ci4.log#L8583). A focused rerun produced the same 14 passes / 3 failures on [clean beta](ci/base-triage.log) and [candidate](ci/new-triage.log). [Negative allocation control](ci/capacity-refusal.json) refused as expected.
- [Workspace lib log](ci/unit3.log): 14,299 passed, 171 ignored, zero failed (68 targets). [Pre-commit gates](ci/gates4.log) passed. The larger files may require the Raw view or a local clone.
- **Remote coverage gap**: [no-gpu-ci.yml](https://api.github.com/repos/warpfront/hipfire/actions/workflows/no-gpu-ci.yml) reported `disabled_manually` when checked. The [active workflow run](https://github.com/warpfront/hipfire/actions/runs/51642677013) does not invoke the updated local script. Local success must not be read as remote lab coverage. For maintainers: a minimal change to an active unrun shard would be to include the two `cargo test --profile ci --locked --features lab --lib` commands for the corresponding packages/filters plus Python discovery from [the local runner](https://github.com/HUSRCF/hipscope/blob/04ac2e46bee39fb44aaebb88a244a1668c360baf/scripts/no-gpu-ci.sh#L40). No workflow changes are included here.

## Verify the archived outputs

From the root of this evidence branch, with a separate trusted checkout of hipfire at `04ac2e46b`:

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py /path/to/hipfire
```

The helper checks the model and guard bytes against the recorded comparison digests, runs the original comparison functions and validates the two synthetic storage digests and selected controls. Recorded absolute paths are metadata only. No GPU, model, or command replay is needed. This is a consistency check, not an independent hardware attestation.
