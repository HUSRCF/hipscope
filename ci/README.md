# Local checks

These are separate from the hosted PR checks. The hardware build in [../build.log](../build.log) is pinned to the clean PR head. Targeted CPU checks also include runs made while preparing the same patch. No gate policy, waiver or ceiling was edited.

## Unit coverage

- [Default features](defcpu.log) and [explicit lab](labcpu.log): 13 runtime tiered tests, 4 Qwen tests, and one Linux test that invokes the 86 Python tests. That subprocess is counted once as a Rust test, not as 86 Rust tests. [Direct Python run](py2.log).
- In the existing Linux `lib-rest` job, `--lib --workspace --exclude peacemaker-isa` runs these via `cfg(test)`. The Python entry point is Linux-test-only. These tests do not enable the lab API in an ordinary production build. The standalone no-GPU workflow is not required for this coverage. This does not add an explicit `--features lab` turn to the hosted shards.
- [Local no-GPU runner](nogpu.log) explicitly ran the following too:

```sh
cargo test --locked -p hipfire-runtime --features lab --lib -- tiered_kv::
cargo test --locked -p hipfire-arch-qwen35 --features lab --lib -- tiered:: bounded_lab_
python3 -m unittest discover -s scripts/tiered_kv -p 'test_*.py'
```

The later repository-wide pytest stage returned **1,049 passed, 3 failed**. It did not complete the later stages. Running `python3 -m pytest -q tests/test_redline_daemon_harness.py scripts/test-pm-rdna-xml.py` separately in a [clean beta checkout](base-pytest.log) at `299802d55ae67663473b6d2f539d3c64a3250bb6` and the [PR checkout](head-pytest.log) gave 14 passes and the same three failures in both: two Qwen4 diagnostic expectations and the RDNA XML census byte check.

## Build and workspace checks

[Format / clippy / repository gates](gates.log) (`scripts/pre-commit-ci.sh origin/beta`), [release](release.log), [example checks](qc-examples.log), and [railgun-cert](rail.log). Compiler warnings are retained.

```sh
HIP_VISIBLE_DEVICES=-1 cargo test --profile ci --locked --offline --workspace --lib --no-fail-fast -- --test-threads=16
```

[First run](workspace.log): the restricted sandbox denied sockets for client and registry, and runtime exited with SIGSEGV (see the focused comparison below). The same target binaries were rerun outside those restrictions with two test threads: [client 79 passed](retry-client.log), [registry 115 passed](retry-registry.log), [runtime 2,249 passed, 23 ignored](retry-runtime.log).

[Second full run](workspace-local.log) outside the sandbox made it through runtime but was interrupted (exit 143) in peacemaker-isa; not counted as a pass. The workspace was then tested as the same two package selections used by the active [CI matrix](https://github.com/HUSRCF/hipscope/blob/8b5915914f860b1d576bca1967571962f772ec31/.github/workflows/ci.yml#L142):

```sh
cargo test --profile ci --locked --offline --lib -p peacemaker-isa -p rdna-compute -- --test-threads=16
cargo test --profile ci --locked --offline --lib --workspace --exclude peacemaker-isa -- --test-threads=16
```

- [lib-peacemaker-isa](lib-peacemaker-isa.log): 2,161 passed, 44 ignored. Includes rdna-compute, which is also in the other shard; do not sum these totals as unique tests.
- [lib-rest at 16 threads](lib-rest.log): another runtime SIGSEGV. [Stack when running the runtime test binary without tiered tests](runtime-diag.log). This happened before the wrapper for the tiered receipt tools.
- [lib-rest rerun](lib-rest-2.log), same command with `--test-threads=2`: 13,996 passed, 169 ignored (67 targets). Adding **only** peacemaker-isa's 333 passes / 2 ignores gives **14,329 passes / 171 ignored across 68 targets**. The workspace-feature rdna-compute result (1,858 passes) is used once, not the additional 1,828 passes in the smaller feature set. This is coverage across reruns, **not** a green single 16-thread workspace invocation.

## Focused comparison of the local runtime failure

Local Linux 7.0.0-44-generic, HIP 7.15.26333, Rust 1.97.1, GPU hidden via `HIP_VISIBLE_DEVICES=-1` alone. Same host for both builds. No model or accelerator workload is required here. No DFlash, HIP bridge or dispatch source was changed in the PR. Use the runtime test binary from the corresponding `--no-run` build in the workspace feature set (not the standalone lab example):

```sh
cargo test --profile ci --locked --offline --lib --workspace --exclude peacemaker-isa --no-run
# Run the hipfire_runtime-<hash> test executable identified by cargo:
HIP_VISIBLE_DEVICES=-1 "$test_binary" --test-threads=16 dflash::construction_tests:: --nocapture
HIP_VISIBLE_DEVICES=-1 "$test_binary" --test-threads=1 dflash::construction_tests:: --nocapture
```

The diagnostic runs use GDB to identify the signal site; the debugger's own exit code is not a test result. The serial controls use the test binary directly. A no-device soft skip is not a DFlash GPU pass.

The two binaries have the same Cargo target filename but [different SHA-256 hashes](runtime-binaries.sha256). Built in separate directories from [clean beta](beta-lib-build.log) and [the PR](workspace.log). Neither focused filter runs tiered tests.

| Local HIP, device hidden | DFlash construction tests, 16 threads | One test thread |
| --- | --- | --- |
| beta `299802d55` | [SIGSEGV](beta-dflash.log) | [2 soft skips reported as OK, 4 ignored](beta-serial.log) |
| PR `8b5915914` | [SIGSEGV](pr-dflash.log) | [2 soft skips reported as OK, 4 ignored](pr-serial.log) |

In both failing stacks, `dflash::construction_tests::leaf_upload_copy_failure_returns_pool_allocation` reached `Gpu::init_with_device` → `HipRuntime::load` → `hipInit` → libamdhip64 → `strlen`. The single named test, run alone with [HIP visibility](pr-hip-probe.log) or [ROCR visibility](pr-rocr-probe.log), reached its explicit no-GPU soft skip. This isolates a local, concurrency-sensitive failure reproducible without this PR; it does not identify the underlying bug or claim it fixed.
