# PR #1352 — current-head W7900 staging validation

- Review: [warpfront/hipfire#1352](https://github.com/warpfront/hipfire/pull/1352#issuecomment-7813990629).
- Source: clean PR head `60e1291bbb4ad51e26b5d632f30029d2a2b2fcbd`, tree `753282a01b73b081ed4790cd668762d7ece4721b`.
- Hardware: Radeon Pro W7900 GPU0, exact gfx1100, PCI `0000:53:00.0`, HIP 7.15.26333. These are local author runs, not Kaden's independent validation.
- Artifact: official `qwen4-35b-a3b.mq4-xts-rtn-sym`, SHA-256 `cbae21ee96e340e5736ea59ccc65ce9c17eea33247942a0d693c22b345cb7d3c`. Greedy AR, Q8 GDN, Q8 VMM QSA, resident packed experts, speculation off.
- SHA-256: oracle `e0364d0167c108c1a0b5d8f95718c3cf57a4cdba4c02eb37c4c53cfcf70f6ffc`; daemon `29a1a8e3f6cb4472e458f3d0e6d5773a10f75430d39a02c5bdb332f94e667b39`; CLI `6232bc0761e707489ac70d827e35b454f18a0df790d892b06512c9b08eb6df1d`.

## Exact-head oracle

All 15 cells passed (`k=1/2/4` at 512, 513, 576, 1024, and 1025 tokens, one process per context). Across 560 lane decode steps and 105 state checkpoints, IDs, logits, and compared state were byte-identical to singleton. Both deliberate faults fired exactly once and were detected, with a 768-row first tile in the early-seal arm.

Use the committed `benchmarks/prompts/qwen38_issue693_longcode_20676.txt` (MD5 `b4d0b63cddcac872648ddf3cdd92cac2`), one dedicated locked GPU, and a fresh config. Build with Cargo/rustc 1.97.1:

```bash
cargo build --locked --offline --release -p hipfire-arch-qwen4 --features lab --example fn_lane_oracle
cargo build --locked --offline --release -p hipfire-daemon -p hipfire-cli --features hipfire-arch-qwen4/lab
```

Set `HIPFIRE_KV_MODE=q8 HIPFIRE_STATE_QUANT=q8 HIPFIRE_REPLAY_BACKEND=hip HIPFIRE_QWEN4_GFX1100_AR_LANES=1 HIPFIRE_QWEN4_LANE_ROW_EXACT=greedy`. Run `fn_lane_oracle MODEL PROMPT OUT --spec ar --max-seq 8192 --ks 1,2,4 --contexts N --steps 16 --policy bound`. Add `--wy16-seal-control` at 513; add `--wy16-early-seal-control` and `HIPFIRE_PREFILL_CHUNK_ROWS=768` at 1025 only.

## Native tight-budget staging

Use fresh native daemon/CLI processes from this head. Keep the five short battery prompts unchanged; the large `max_seq` deliberately stresses the loader's future-VMM placement reserve, rather than generating a million-token prompt or occupying the card from another process.

- Positive control: `max_seq=1032192`, `HIPFIRE_PREFILL_CHUNK_ROWS=11520`, four requested lanes. The lab store staged with 675 MiB charged (2,048 committed rows per lane) and resident experts.
- Tight arm: same context and batch request, `HIPFIRE_PREFILL_CHUNK_ROWS=12288`. The singleton's census was approximately 45,675 MiB against 46,014 MiB free. Approximately 339 MiB remained, insufficient for the otherwise identical 675 MiB store.
- Tight-arm result: the loader kept packed experts fully resident, charged zero bytes for the lane store, and logged `qwen4 lanes refused: gfx1100 35B lab store could not be reserved with resident packed experts — fallback to sequential`. The matching C1 process had the same 45,675 MiB placement census. Neither tight-budget log contains a lane reservation or staged-store marker.
- HTTP result: all 25 tight-arm requests (5 at C1, 20 at C4) and all 5 fresh C1 baseline requests stopped normally. Across all five prompts, every tight-arm response matched its singleton in generated text, reasoning field, token count, and finish reason. No empty, runaway or attractor outputs; the five distinct decoded answers were manually checked for coherence. See `tight-budget-c1-parity.json`.

For the HTTP arms set `HIPFIRE_ENGINE_LOOP=engine HIPFIRE_SERVE_VMM_BATCH=1 HIPFIRE_SERVE_BATCH_SAMPLED=0` plus the Q8/HIP/lab/greedy settings above. Set `HIPFIRE_CONTINUOUS_BATCH_SIZE=4` for the tight arm and `=1` for the separate fresh-process C1 baseline. Use `scripts/serve_harness.py --model MODEL --mode battery --max-seq 1032192 --max-tokens 512 --sampling greedy --thinking off --kv q8 --speculation off` with `--concurrent-clients 1,4` for the tight arm and `1` for the singleton; use loopback and the daemon's own GPU lock. Compare per-prompt generated text and finish reasons.

## Evidence files

- Oracle JSON by context: [512](ctx512/summary.json), [513](ctx513/summary.json), [576](ctx576/summary.json), [1024](ctx1024/summary.json), [1025](ctx1025/summary.json). See also the [seal control log](oracle-controls.log).
- Native daemon logs: [four-lane positive control](pressure-1032192-11520.daemon.log), [tight four-slot request](pressure-1032192-12288.daemon.log), [fresh C1 baseline](singleton-1032192-12288.daemon.log).
- Native HTTP harness JSON: [tight C1/C4 requests](pressure-1032192-12288.serve.json), [fresh C1 baseline](singleton-1032192-12288.serve.json), [cross-arm comparison](tight-budget-c1-parity.json).
- [SHA256SUMS](SHA256SUMS) covers the published files; run `sha256sum -c SHA256SUMS` from the branch root. Host-local path prefixes and the device UUID were replaced for publication; model and binary identities, measured values, and generated outputs are unchanged.

This receipt does not close the maintainer-owned independent W7900 gate.
