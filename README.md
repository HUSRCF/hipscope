# PR #1261 · gfx1151 reference-build supplement

Both clean reference builds now match the [original gfx1151 A/B/A receipt](https://github.com/warpfront/hipfire/pull/1261#issuecomment-7798340427) byte for byte. This is a contributor rebuild on the same host. The binaries were compared as files. No GPU workload was run for this supplement.

I fetched `refs/pull/1261/head` into a fresh bare repository directly from `warpfront/hipfire` and checked `d30650ad2afa96d92a4f821fe0623fd565cb339f` (tree `4fb73e85677b7f7ac381c60605f840a254d31e28`). I built from its clean `git archive` export and built the base separately. Each job used an empty target directory and private HOME, read-only source and offline Cargo registry, with GPU access, normal home-directory access and Internet sockets denied. No previous build outputs were available to either job.

| Arm | Full ELF SHA-256, identical to the archived identity | Bytes | `cmp` exit |
|---|---|---:|---:|
| A1 / A2 `30d9d116c16017f1fca4a1f02a55bbab156f6a4b` | `7af50bcfd2ca687100e07a186b0f80b12627063c4c0aac36f3b6a7d90b3d77e4` | 7,962,416 | 0 |
| B `d30650ad2afa96d92a4f821fe0623fd565cb339f` | `aaebddaa519b578842972ca2f7f87e3ec5026bfef622dd6d62499301d589ea69` | 7,961,024 | 0 |

I checked the [attached ZIP](https://github.com/user-attachments/files/36484902/pr1261-gfx1151-no-dumps-aba.zip) again, SHA-256 `3eccaf1a2f544af46f8e94ccf01c51f1017913f788076def20aa20cdf9ee6e35`. The 12 recorded outputs still match across A1/B/A2 for both fixtures and both placements, with `--stages 0` and `HIPFIRE_VL_DUMP_DIR` unset. This is parity evidence only.

<details><summary>Toolchain and reproducibility</summary>

- Ubuntu 24.04.5 x86_64, kernel `7.0.0-44-generic`, Ryzen AI Max+ 395 / Radeon 8060S, gfx1151 (PCI 1002:1586), 96 GiB. ROCm 10.1.0, HIP 7.16.26385-0000000, HSA runtime 1.21.0, AMD clang 24.0.0git `d6f6cb691863e9258034ab48c1dfce21689d5606`.
- Host/target `x86_64-unknown-linux-gnu`. rustc 1.99.1 `58cf8f9c35b355199727627d07ae34a4e2846d67`, cargo 1.99.1 `5f94df4789f005f9a352888e8355ffc645b7ed0e`, LLVM and rust-lld 23.1.1. No RUSTFLAGS or target CPU overrides. Cargo release profile, locked, lab feature, 12 build jobs. The Cargo registry path was `/home/husrcf/.cargo/registry`. Rust embeds dependency source paths in this ELF.
- Git 2.43.0. B source tar SHA-256 `141c7003b98d1e7c7613ea68c7fdf10d860f5f8a8c7bab30c51a47ff8dcfb618`. Both Cargo.lock files have SHA-256 `869c11ddb56b2276fd18d258d27655469363aff33937aae612d05f247fc0c4a6`.
- GCC, cpp and libgcc-13-dev `13.3.0-6ubuntu2~24.04.1` from the [Ubuntu snapshot](https://snapshot.ubuntu.com/ubuntu/20261115T000000Z/dists/noble-updates/InRelease). The system updated GCC to the .2 package after the original parity run. That build differed at 20 GNU build-ID bytes and one GCC version byte in `.comment` in each arm. I verified the old packages against the signed index, extracted them privately and rebuilt both arms from scratch. The final comparison covers the entire unmodified executables, including both sections. Binutils and glibc changed from 2.42-4ubuntu2.11 and 2.39-0ubuntu8.12 at parity time to 2.42-4ubuntu2.12 and 2.39-0ubuntu8.13 at rebuild time.
- GNU build IDs are `3f572f29d06f3e7f8ce75c1b5112fa20cdfe24a6` (A) and `710d9ec87cf43ccba3f84ff37ff0411742b5c822` (B).

```sh
HIPFIRE_BUILD_COMMIT_OVERRIDE="$sha" CARGO_TARGET_DIR="$empty_target" \
  cargo build --offline --release --locked -p hipfire-arch-qwen35-vl \
  --features lab --example vl_tower_dump
sha256sum "$empty_target/release/examples/vl_tower_dump"
cmp "$empty_target/release/examples/vl_tower_dump" "$saved_binary"
```

</details>

## Evidence files

- [Build records](builds.json) include both ELF identities, exact source trees, command arguments, environment, file hashes, and the first toolchain diagnostic. [Base log](pinned-A.log) and [head log](pinned-B.log) start with the isolation checks and tool versions. Local study and scratch paths are abbreviated.
- [Toolchain manifest](toolchain.json) records version output, dated package transitions, CPU, GPU, driver and compiler/library SHA-256 values at rebuild time. [Ubuntu package verification](prepare_cc.log) includes the archive key and individual package hashes.
- [Original identity](identity.json) and [verified comparison](verification.json) link both new executables to the attachment. The original archive deduplicates final vectors, storing two SHA-addressed tensors and twelve run receipts. All twelve local raw output files were also rehashed.
- [SHA256SUMS](SHA256SUMS) covers the files in this supplement. No model weights, historical attachment, built executable or compiler package is redistributed.

## Recheck without GPU execution

Use the original attachment, a build of A and a build of B. Python 3.12 and GNU readelf are sufficient. The check validates the archived byte hashes, per-cell metadata and deduplicated raw tensors. It does not invoke the supplied executables.

```sh
sha256sum -c SHA256SUMS
python3 verify.py /path/to/pr1261-gfx1151-no-dumps-aba.zip \
  /path/to/base/vl_tower_dump /path/to/head/vl_tower_dump
```

## Repeat the reference builds

The local scripts target Linux x86_64 with Landlock ABI 6+, libseccomp, verified Rust 1.99.1 in rustup, the Ubuntu archive keyring, and a populated read-only Cargo registry. Use a credential-free isolated environment. Only the Ubuntu preparation and Git fetch need the network. The signed snapshot indexes are immutable inputs for the historical compiler. The package preparation script extracts files locally without installing them. The compiler jobs have their own network and filesystem restrictions. Use a fresh directory for each target. Registry paths matter for byte-for-byte comparison.

```sh
/usr/bin/python3 prepare_cc.py
git init -q --bare upstream.git
git -C upstream.git fetch --no-tags --depth=1 https://github.com/warpfront/hipfire.git refs/pull/1261/head:refs/heads/review
a=30d9d116c16017f1fca4a1f02a55bbab156f6a4b
b=d30650ad2afa96d92a4f821fe0623fd565cb339f
test "$(git -C upstream.git rev-parse review)" = "$b" || exit 1
git -C upstream.git fsck --no-reflogs --no-dangling review
git -C upstream.git archive --format=tar review > B-source.tar
# BASE_REPO is an existing Git object store containing the base commit.
git -C "$BASE_REPO" archive --format=tar "$a" > A-clean.tar
src=$(mktemp -d /tmp/hipfire-vl-reference-XXXXXXXX)
mkdir "$src/A" "$src/from-github"
tar -xf A-clean.tar -C "$src/A"
tar -xf B-source.tar -C "$src/from-github"
/usr/bin/python3 -u build_pinned.py "$src/from-github" pinned-B "$b"
/usr/bin/python3 -u build_pinned.py "$src/A" pinned-A "$a"
```

[build_pinned.py](build_pinned.py) imports the syscall definitions and socket restrictions from [isolate_vl.py](isolate_vl.py) in the original attachment. The new build launcher denies GPU access. This is a contributor reproducibility check. Maintainer acceptance remains a separate decision.
