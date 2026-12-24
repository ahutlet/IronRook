# AGENTS.md

Guidance for coding agents working in this repository (Claude Code reads it
through CLAUDE.md).

IronRook is a UCI chess engine in Rust (no dependencies): bitboards,
alpha-beta search and an NNUE evaluation trained only on the engine's own
self-play. Nets are trained with a thin wrapper around the bullet trainer
(`bullet/`), exported by `train/from_bullet.py`, and every change is judged by
games played with our own runner, `ironrook-match`.

## Commands

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
IRONROOK_NET=nets/X.nnue RUSTFLAGS="-C target-cpu=native" cargo build --release   # net built in (build.rs)
cargo test --release                         # all tests (list below)
cargo test --profile checked                 # the same with debug_assert! and overflow checks on
cargo test --release perft_fast              # one test, by name filter
cargo test --release -- --ignored            # deep perft
cargo clippy --release --all-targets -- -D warnings   # as CI runs it
./target/release/ironrook bench [depth] [EvalFile=<net>]   # "<nodes> nodes <nps> nps"; see bench.txt
cargo build --release --features verify-acc  # checks every lazy threat-net accumulator against a full rebuild
```

Subcommands of the `ironrook` binary (src/main.rs): `bench`, `datagen`,
`unpack`, `unpackall`, `datastats`, `checknet`, `calibrate`, `xcheck`, `evalbench`,
`genbook`, `makebook`, `tbprobe`; anything else starts UCI.

Matches and SPRTs (src/bin/ironrook-match.rs; options per side as `a.<UciOption>=v`):

```sh
ironrook-match a=./new b=./old a.EvalFile=new.nnue b.EvalFile=old.nnue book=books/natural8.epd \
  tc=10+0.1 games=20000 concurrency=8 sprt=0,5 pgn=games.pgn     # or nodes=20000 instead of tc
```

Training and export:

```sh
cd bullet && cargo run --release --features metal -- data=../data/g1 hidden=1024 superbatches=150 out=../runs/X   # plain net
cd bullet && cargo run --release --features metal --bin threats -- data=... hidden=1024 x=threats,pairs,hm out=...  # threat net
# fine-tune: resume=<checkpoint dir> lr=... final_lr=...; 8-bit piece-square rows: ft8=1
python3 train/from_bullet.py <checkpoint dir> nets/X.nnue [--x threats,pairs,hm] [--ft8] --raw <bullet log>
ironrook checknet nets/X.nnue nets/X.nnue.check            # plain nets: engine == trainer, exactly
ironrook calibrate <checkpoint dir> nets/X.nnue <train records> nets/Xc.nnue   # threat nets: correct the steady rounding error
ironrook xcheck <checkpoint dir> nets/X.nnue <val records> # threat nets: engine vs float checkpoint
```

Checkpoint directories sort as text (`-100` before `-20`): find the last one
with `ls runs/X | sort -t- -k3 -n | tail -1`.

## Rules that are easy to break

- **The bench node count is the engine's behaviour signature.** It is the
  same on every machine and changes only when search or evaluation changes.
  `bench.txt` holds the expected counts with no net, the plain net and the
  threat net (`ironrook bench EvalFile=<net>`); CI checks them on every
  push. A speed-only change must leave all three unchanged; a change in play
  updates `bench.txt` in the same commit. Compare medians of several pinned
  runs for the speed itself.
- **New search ideas go in behind a switch in src/params.rs, default off**,
  and are turned on only after an SPRT win. Every parameter is a UCI option,
  so tests and SPSA (`tools/spsa.py`) use one binary.
- **Nets come only from IronRook's own self-play.** Data from other engines
  may be used for a clearly labelled diagnostic, never for a net that is
  shipped or used for data generation.
- **Other engines (Stockfish and others are GPL): ideas only.** The code here
  is our own; credit ideas taken.
- The engine's evaluation of an exported net must match the trainer: integer
  parts bit-exact (`checknet`), float parts summed in a fixed order without
  fused multiply-add. Changing the net format means changing
  `train/from_bullet.py` and `src/nnue.rs` together.

## Tests

- `tests/core/`: the parts below the search, against a second plain set of
  chess rules (`rules.rs`) or rules that always hold (board, exchanges, hash
  table, notation, training records, net files).
- `tests/common/search.rs`: what any search must do; `tests/search.rs` runs it
  and holds the node count at a small depth without a net: a change in how the
  engine searches updates it (and `bench.txt`) in the same commit. The search's
  own parts are tested in `src/search/tests.rs`.
- `tests/options.rs`: every setting in range, used, and right in the book.
- `tests/uci.rs`, `tests/programs.rs`: the engine, match runner, datagen,
  unpacking and books run as programs. `tests/perft.rs`: move counts.
- Settings belong to the whole process: a test that changes one needs its own
  test file. Per-ply data another node may have left behind gets a
  `debug_assert!` where it is read (as the threat map has).
- A bug fix comes with the test that would have caught it.

## CI and releases

- `.github/workflows/ci.yml` runs on pushes that touch code: clippy with
  warnings as errors, the tests (twice, once with the engine's own checks on), the bench signatures in `bench.txt`, a
  100-game smoke match between the threat and plain nets (any illegal move or
  crash fails it), and a `verify-acc` bench with the threat net. Nets come
  from the `nets` release; a new net is added there (and to `bench.txt`)
  before anything depends on it.
- Releases: push a tag `vX.Y.Z`. `.github/workflows/release.yml` builds Linux
  (static, AVX2 and AVX-512), macOS (Apple silicon) and Windows binaries with
  the current net built in (`NET` and `BENCH` in the workflow), checks their
  bench, and attaches them and the net to a draft release; write its notes
  (what changed, with Elo), then publish it.
- SPRTs and SPSA tunes run on GitHub's runners too (`sprt.yml`, `spsa.yml`,
  started with `gh workflow run`; see docs/TESTING.md): one SPRT batch and one
  tuning round at a time, 8 machines each (the account has 20; builds and
  checks need the rest); without a tune, `-f line=2` gives a second SPRT its
  machines. They are for testing the engine: no datagen or
  training there. Everything in them is public, the net included.

## Documentation

The documentation is a VitePress site in `book/` (pages in `book/src/`, the
sidebar in `book/.vitepress/config.mts`), published at ironrook.dev/docs by
the website's build; `cd book && npm ci && npx vitepress dev` previews it.
`book/src/reference/all-options.md` is generated: after adding or changing a
UCI option, run `python3 tools/book_options.py ./target/release/ironrook`.
`book/src/DATA.md`, `TRAINING.md`, `TESTING.md` and `CONTRIBUTING.md`
include the files of the same name, so those stay the single copy.

## Commits

- Subject `Area: what changed (measured effect)`, e.g. `Search: prefetch the
  hash entry when a move is picked (+2.9% nodes/s)`; a short body when the
  change needs more explaining.
- Put the evidence in the message: Elo with its error bars for a change in
  play, the new bench node count when it changes.
- No trailers (Co-authored-by, Signed-off-by, "generated with" notes): how
  the project uses tools, AI included, is described once, in the README.

## Architecture

**Board and moves.** `Position` (src/position.rs) is bitboards plus a mailbox
and is *copied* to make a move (`child = pos.clone(); child.make(m)`); there
is no unmake. Zobrist keys include separate pawn and non-pawn keys used by
correction history. Move generation (src/movegen.rs) is fully
legal, with pin and check masks. Sliders use magic bitboards, or pext tables
on BMI2 builds (src/attacks.rs).

**Search** (src/search.rs, src/search/) is one `Searcher` per thread sharing a
lock-free transposition table (src/tt.rs) and a stop flag (Lazy SMP).
src/search.rs has the `Searcher` and the loop over depths; `node.rs` one node
(`search`, `qsearch`), `ordering.rs` move ordering, `history.rs` the histories
and corrections, `accumulators.rs` what the net needs per ply, `time.rs` the
clock, `threads.rs` Lazy SMP, `repetition.rs`, `see.rs` and `score.rs` what they
say. A node follows the usual modern scheme (aspiration windows, PVS, RFP, null
move at cut nodes, ProbCut, IIR, singular extensions of up to three plies,
LMR in 1/1024 ply / LMP / futility / SEE pruning, main, low-ply, continuation,
pawn and capture histories, correction histories). The search it replaced on
2026-12-24 is at the tag `last-with-old-search`.
Each child is made as `clone` + `make`, then `push_move` does its bookkeeping
(accumulator work, continuation-history keys); the call sites prefetch the
child's hash and correction-history entries around it (with threat nets, as
soon as the move is picked). Parameters are read with `get(P::Name)`, relaxed atomic
loads of the values in src/params.rs.

**Evaluation** (src/nnue.rs, src/threats.rs). Net files have versions 1 to 5:
version 4 is the layered net (16 mirrored king buckets x 768 inputs -> H,
clipped pairwise products -> 16 -> 32 -> 1, 8 material output buckets);
version 5 adds extra input sets (threats, pawn pairs, fifty-move buckets),
with flag bits saying which. The two kinds take different accumulator paths:

- *Plain nets:* each ply's accumulator is updated eagerly in `push_move` from
  the parent's (`NnueStack::ensure`); a king move that changes bucket or
  mirror half rebuilds one side through a refresh cache ("Finny table").
- *Nets with extra inputs:* one combined accumulator per ply and perspective,
  computed lazily at evaluation. `push_move` only saves what the move needs
  (`Before`, the dirty piece list); `NnueStack::ensure_c` walks back to the
  nearest computed ancestor with the same orientation and brings it forward
  ply by ply. A move's threat changes are built from the saved board on first
  use (`Records::of_saved`), turned into row numbers per perspective
  (`c_rows`) and applied together with the piece-square rows in one pass
  (`combined_update`). `--features verify-acc` checks all of this.

Hot loops have AVX-512, AVX2 and NEON (aarch64) versions; nets of hidden
size 256 / 512 / 768 / 1024 each get their own monomorphised code. Every x86
build carries all the x86 versions of the net's code and picks the
processor's best when it runs (`isa` in src/nnue.rs), so a new kernel needs
its `#[target_feature]`, its line in the `kernel!` dispatcher and a place in
the test `every_instruction_set_agrees`.

**Data.** Self-play (src/datagen.rs) writes compact game files (`.games`: a
start position, then a move and a score per ply); `unpack` / `unpackall`
turn them into 32-byte training records (src/data.rs), dropping duplicate
games and optionally relabelling results from Syzygy tablebases (src/tb.rs,
our own WDL reader).
