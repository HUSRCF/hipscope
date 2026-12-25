# PR #939: contributor hardware receipts for [8b5915914](https://github.com/warpfront/hipfire/pull/939)

This is an evidence-only branch, not a source branch or a proposed serving configuration. These checks do **not** replace the project's isolated gfx1151 runner, a maintainer decision, an answer-quality evaluation or a performance gate. No model weights or binaries are distributed here.

## Provenance and verification

- Source: [HUSRCF/hipscope at `8b5915914f860b1d576bca1967571962f772ec31`](https://github.com/HUSRCF/hipscope/tree/8b5915914f860b1d576bca1967571962f772ec31), based on [beta `299802d55`](https://github.com/warpfront/hipfire/commit/299802d55ae67663473b6d2f539d3c64a3250bb6) including [#1458](https://github.com/warpfront/hipfire/pull/1458).
- [Build driver](build.sh) / [clean build log](build.log) / [program hashes](PROGRAMS.sha256) / [runner](run.sh) / [CPU and build checks](ci/README.md). One clean detached checkout and fresh release target, Rust 1.97.1. All three examples were built together with `lab`. The driver checked HEAD and a clean tree both before and after compilation, setting `HIPFIRE_BUILD_COMMIT_OVERRIDE` from the checked HEAD. Both devices used copies of the same binaries and Python tools, checked by SHA-256 before execution. The embedded build label is a contributor assertion cross-checked against the log and binary hashes; it is not a signed attestation.
- Model `pin:model/qwen3.8-27b.mq4-xts`, SHA-256 `3e38ccbae3776470eb5a89344d300e9279d6b9ab6c31fd40ca1758c4f7c6f8ae`; prompt `benchmarks/prompts/mq4v2_k5120_long_ar.txt`, first 288 records. Each model run used a fresh process, 6,175 prompt tokens, 1,024 requested decode tokens, legacy Q8/Q8, Q8+EF, eight selected 128-row blocks, eager HIP, graph off. The FA2 prefill override was **unset** on both hosts. The decode-only comparison starts from a full prefill; it does not prove bounded initial allocation.

### Verify without a GPU

From this evidence checkout, with a separate **trusted** source checkout at the commit above:

```sh
sha256sum -c SHA256SUMS
python3 -B verify.py /path/to/hipfire
python3 -B negative.py /path/to/hipfire
```

[verify.py](verify.py) binds each result to the build log and manifest, verifies each receipt against the guard and comparison hashes, recomputes the guard maxima, and runs the two comparison modules from that checkout. It never executes a command in the JSON or opens a recorded host path. [negative.py](negative.py) modifies copies **in memory**: the real bounded receipt must pass first; a one-byte archive, missing per-side block or tail counts and a duplicate timestamp must each fail for the intended reason. [Negative results](negative.log) · [verification output](verify.log).

## Hardware and interpretation

Both runs are on **contributor** machines. The model cases use a 20 GiB managed device budget. Device-wide counters are sampled from sysfs at nominal 50 ms, not hard allocation limits. The sum is measured at each instant (not a sum of separate maxima). The guard does not measure the host archive. See the comparison JSON for maximum gaps in seconds, including the unobserved edges. One run per arm; no timing comparison.

- **gfx1151**: Ryzen AI Max+ 395 / Radeon 8060S UMA, PCI `0000:c6:00.0`, Ubuntu 24.04.5, Linux 7.0.0-44-generic, HIP 7.16.26385. `HIPFIRE_EMU=strix-point`, host budget 30 GiB, GTT budget 20 GiB. Not the halo runner. [Full run](gfx1151/run.log) · [FA2 kernel and baseline](gfx1151/decode-baseline.log#L95).
- **gfx1100**: RX 7900 XTX 24 GB on Ryzen 9 5900X, PCI `0000:07:00.0`, X570 chipset PCIe 4.0 x4, Ubuntu 24.04.5, Linux 6.17.0-35-generic, HIP 7.17.26434. `HIPFIRE_EMU=rx7900xt` and `HIPFIRE_GFX1100_FA2_SPLIT_VERIFY=0` for legacy KV. This is not a prefill FA2 override. [Full run](gfx1100/run.log). Memory/state only; not a bandwidth reference.

### Default-FA2 decode, gfx1151

[Four-arm comparison](gfx1151/decode-verified.json) passed. Identity reproduces the entire baseline trace, prefill/final state, first new FA K and text. Both shorter windows preserved the prefill and first token and verified the staged bytes across 32 K/V sides (8 blocks + 31 tail rows per side; 36,730,880 staged bytes). The first new FA K matched baseline at the correct absolute position and **differed** with deliberately wrong RoPE for the same window. These arms prefill the full prompt before installing the reduced window, so they are positional controls, not evidence of prefill savings.

### Bounded prefill

All three-arm comparisons passed. Baseline → bounded; identity has the full history. The 257- and 343-row cases end with 7 and 1 tokens respectively. The final partial 128-row archive block has 31 rows in both. First-layer full-attention K and V matched by absolute position for 48 complete blocks and all 31 tail rows. Full-history identity matched the entire prefill and decode traces. Sparse later tokens are not required to equal the reference.

| GPU / chunk | Fixed device KV (B) | Peak sampled VRAM (B) | Peak sampled VRAM + GTT (B) |
|---|---:|---:|---:|
| [gfx1151 / 257](gfx1151/prefill-verified.json) | 258,439,168 → 75,724,800 | 16,826,732,544 → 16,677,822,464 | 16,881,180,672 → 16,732,270,592 |
| [gfx1151 / 343](gfx1151/singleton-verified.json) | 258,439,168 → 75,724,800 | 16,891,748,352 → 16,742,838,272 | 16,946,196,480 → 16,797,286,400 |
| [gfx1100 / 257](gfx1100/prefill-verified.json) | 258,439,168 → 75,724,800 | 15,344,844,800 → 15,179,169,792 | 15,392,559,104 → 15,226,884,096 |

Physical KV capacity dropped from 7,423 to 2,175 rows (−70.7% in fixed KV bytes). The initial bounded window did not allocate the full prompt. Installation may hold two capped slabs transiently. The reduction in whole-device samples is much smaller: about 142 MiB on gfx1151 and 158 MiB on gfx1100. These are state checks, not quality or speed claims.

### Synthetic storage

[gfx1151](gfx1151/storage.json) and [gfx1100](gfx1100/storage.json): separate ledger (23.5 GiB limit, 12 GiB resident allocation), 262,144 history rows, 8,192 window + 8,192 reserve; 9,126,805,504 B archived and released, 570,425,344 B device KV. Repeating a selection transferred nothing, changing one block transferred 4,456,448 B. Both rejected foreign truncation with **equal layout** and checked prefix, sparse and restored bytes. This is not a 262K-token model prefill.

[Hosted lib-rest job](https://github.com/warpfront/hipfire/actions/runs/51765884105/job/160031598039) · [targeted lines from the job log, with original line numbers](ci/github-lib-rest-extract.log) · [full local checks including failures and controls](ci/README.md).
