# Building from source

IronRook needs only a Rust toolchain ([rustup.rs](https://rustup.rs)). The
engine has no dependencies, so a build needs no network access after the
toolchain is installed.

```sh
git clone https://github.com/ahutlet/IronRook
cd IronRook
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/ironrook bench
```

`target-cpu=native` lets the compiler use everything your processor has
(AVX-512, AVX2, BMI2 on x86; NEON on ARM), and the engine's hot loops pick
their fastest version from that at compile time. A build without it runs on
any x86-64 processor but is much slower, because the network's loops can't
use the wide vector instructions.

## The network

A plain build has no network inside. It falls back to a small hand-written
evaluation, much weaker, until it gets one with
`setoption name EvalFile value <file>`. To build the network in, as the
releases do, name it at build time:

```sh
IRONROOK_NET=nets/TF16-1024.nnue RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The networks are on the
[`nets` release](https://github.com/ahutlet/IronRook/releases/tag/nets). After
building, `ironrook bench` should print the node count listed for that
network in `bench.txt`.

## Builds for other computers

These are the settings the official releases use:

| Build | Target | CPU setting |
|---|---|---|
| Linux, AVX2 | `x86_64-unknown-linux-musl` | `x86-64-v3` |
| Linux, AVX-512 | `x86_64-unknown-linux-musl` | `x86-64-v4 -C target-feature=+avx512vnni` |
| Windows | `x86_64-pc-windows-msvc` | `x86-64-v3` |
| Linux, ARM | `aarch64-unknown-linux-musl` | `neoverse-n1` |
| macOS, Apple silicon | `aarch64-apple-darwin` | `apple-m1` |
| macOS, Intel | `x86_64-apple-darwin` | `x86-64-v3` |

```sh
rustup target add x86_64-unknown-linux-musl
IRONROOK_NET=nets/TF16-1024.nnue RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo build --release --target x86_64-unknown-linux-musl --bin ironrook
```

The musl target gives a fully static binary that runs on any Linux
distribution. `x86-64-v3` means AVX2, BMI2 and the instructions that come
with them: any Intel processor since Haswell (2013) or AMD since Zen (2017).

## The browser build

`web/` builds the engine as WebAssembly, the version that runs on
[ironrook.dev/play](https://ironrook.dev/play):

```sh
cd web
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip1
```

It searches on one thread and gets its network from the page at start-up.

## Checks

```sh
cargo test --release                                    # unit tests and perft
cargo test --release -- --ignored                       # the deep perft
cargo clippy --release --all-targets -- -D warnings     # as CI runs it
```

Two builds exist for checking rather than playing:

- `--features verify-acc` checks every incrementally updated accumulator of a
  threat network against a full rebuild, at every evaluation. It's slow;
  `ironrook bench` with it is how changes to the accumulator code are
  verified.
- `--features evalstats` counts the network evaluations and how the
  accumulators were brought up to date, and prints the totals when the engine
  quits. For measurements only.

## Continuous integration

Every push that touches the code runs, on GitHub:

- clippy with warnings treated as errors;
- the tests, on 64-bit Intel and on ARM (with and without the dot-product
  instructions);
- on both, `bench` with no network and with each of the networks listed in
  `bench.txt`, which must print exactly the node counts there;
- a 100-game match between the threat network and a plain one, in which any
  illegal move, crash or missing game fails the run;
- a `verify-acc` bench with the threat network.

Changes to the browser build, the GPU code, the trainer, the scripts and this
documentation have checks of their own: that they build, that the GPU code's
move generation is exact, and that the list of options here matches the
engine.

A tag `vX.Y.Z` starts the release workflow, which builds the binaries for
Linux, Windows and macOS with the current network inside, checks their bench,
and attaches them, with their checksums, to a draft release. The AVX-512 build
is checked only when GitHub's machine has AVX-512; the workflow says when it
was not.
