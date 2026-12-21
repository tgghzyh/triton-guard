# Rebuild the proof toolchain from scratch

Use a fresh disposable x86-64 Linux environment with AVX2. Start at the
Triton Guard repository root. Install Git, GCC and the usual build tools,
Rustup, Python 3.10+, Bash and GNU coreutils. Install Bazelisk as `bazel`
or use Bazel 9.3.1 directly. Follow the [upstream resource requirements](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source).
Keep the source, generated files and Bazel output on the Linux filesystem.
Allow several hours. None of these commands requires a GPU.

## Start with an empty checkout and cache

Use a new shell. The following assumes Rustup is already on PATH.
Keep the repository root in `guard` and use a new working directory for
everything else.

```bash
set -euo pipefail
guard=$PWD
work=$(mktemp -d)
pin=3237c1496bb7566637d2bacf51c67d8c984d4e56
export CARGO_HOME="$work/cargo" RUSTUP_HOME="$work/rustup"
unset CARGO_TARGET_DIR RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER ANTT_CACHE_DIR
git clone --no-checkout https://github.com/anthropics/rattle.git "$work/upstream"
upstream="$work/upstream"
git -C "$upstream" checkout --detach "$pin"
test "$(git -C "$upstream" rev-parse HEAD)" = "$pin"
test -z "$(git -C "$upstream" status --porcelain)"
test ! -e "$upstream/rattle/build"
test ! -e "$upstream/antt/target"
test -d "$upstream/x86-model"
```

## Resolve all locked dependencies before going offline

The upstream lock includes both `mimalloc 0.1.52` and
`libmimalloc-sys 0.1.49`. The bootstrap substitutes its own allocator
for its musl build. A successful bootstrap alone does not show that the
ordinary GNU build has those registry sources. Exercise both paths.
A networked setup can use Cargo's standard fetch and vendor commands.

```bash
cd "$upstream/antt"
rustup toolchain install nightly-2026-08-15 --profile minimal --component clippy,rustfmt
rustup target add x86_64-unknown-linux-musl --toolchain nightly-2026-08-15
rustc -V
cargo -V
cargo fetch --locked
cargo vendor --locked --versioned-dirs "$work/vendor" > "$CARGO_HOME/config.toml"
export CARGO_NET_OFFLINE=true
cargo build --release --locked --offline -p antt
export ANTT_BIN="$upstream/antt/target/release/antt"
git diff --exit-code -- Cargo.lock
```

An air-gapped Cargo build can use a vendor directory produced from
the same lockfile on another host. Transfer its checksum files and set
the absolute directory in Cargo's source replacement configuration.
Use only source inputs. Do not copy a previous target directory,
compiler, proof cache or Bazel output root. If a crate is missing,
restore its exact locked version and verify its archive checksum.
The Rust toolchain, Bazel and its own external inputs need separate
provisioning. Cargo's offline setting applies only to Cargo.

## Bootstrap and check the application

```bash
cd "$upstream/rattle"
printf 'startup --output_user_root=%s\n' "$work/bazel" > user.bazelrc
bazel --version
bazel fetch --define checked=off //library/core:core //library/std:std
./bootstrap.sh 2>&1 | tee "$work/bootstrap.log"
diff -qr build/stage4 build/stage5
cmp build/stage5/rattle build/rattle
sha256sum build/rattle build/cargo/release/antt "$ANTT_BIN"

cd "$guard"
export RATTLE_BIN="$work/replay"
RATTLE_JOBS=1 TRITON_GUARD_REPLAY_OUT="$RATTLE_BIN" \
  bash ci/check_formal.sh "$upstream" 2>&1 | tee "$work/formal.log"
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

Pass no existing compiler to the bootstrap. The reference stage uses
upstream trust assumptions. Byte equality of stages 4 and 5 checks
reproducibility of those stages and does not verify the compiler.
For the application, `--define checked=off` disables reuse of upstream
prechecked archives. Both project targets set `proved = True`.
The [formal script](../ci/check_formal.sh) checks the original source,
requires each deliberate mutation to fail at the named return goal,
builds the replay executable and runs the theory and trace checks.
The output path must be new. Use the driver only after the whole script
has succeeded. Look for [these results](results/verification-2.md).
