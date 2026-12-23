<p align="center">
  <img src="docs/logo.png" alt="IronRook logo" width="140">
</p>

<h1 align="center">IronRook</h1>

<p align="center">Made by the Dalix team</p>

<p align="center">
  <a href="https://github.com/ahutlet/IronRook/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ahutlet/IronRook/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ahutlet/IronRook?style=for-the-badge" alt="Licence"></a>
  <br>
  <a href="https://github.com/ahutlet/IronRook/releases/latest"><img src="https://img.shields.io/github/v/release/ahutlet/IronRook?style=for-the-badge&label=release&color=blue" alt="Latest release"></a>
  <a href="https://github.com/ahutlet/IronRook/commits/main"><img src="https://img.shields.io/github/commits-since/ahutlet/IronRook/latest?style=for-the-badge&color=blue" alt="Commits since the latest release"></a>
  <br>
  <a href="https://ironrook.dev"><img src="https://img.shields.io/website?url=https%3A%2F%2Fironrook.dev&style=for-the-badge&label=website&up_message=online" alt="Website"></a>
  <a href="https://lichess.org/@/IronRook_Bot"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FIronRook_Bot&query=%24.perfs.blitz.rating&label=lichess%20blitz&logo=lichess&color=brightgreen&style=for-the-badge" alt="Lichess blitz rating"></a>
  <a href="https://huggingface.co/datasets/alexhutlet/ironrook-data"><img src="https://img.shields.io/badge/dataset-Hugging%20Face-yellow?logo=huggingface&style=for-the-badge" alt="Dataset on Hugging Face"></a>
</p>

A UCI chess engine in Rust: bitboards, alpha-beta search and an NNUE
evaluation trained only on its own self-play games. It plays on Lichess as
[IronRook_Bot](https://lichess.org/@/IronRook_Bot). Its website,
[ironrook.dev](https://ironrook.dev), shows its games live, lets you play it
in the browser and explains how it learned; the full documentation is at
[ironrook.dev/docs](https://ironrook.dev/docs) (sources in `book/`).

All of its self-play data, the games every net learns from (over 267
million games and 23.82 billion positions so far, growing with each
generation; made on many machines with
[IronFarm](https://github.com/ahutlet/ironfarm)), is published on Hugging Face:
[alexhutlet/ironrook-data](https://huggingface.co/datasets/alexhutlet/ironrook-data)
(CC BY 4.0; current counts on the dataset card, formats in
[docs/DATA.md](docs/DATA.md)).

No dependencies in the engine; nets are trained with
[bullet](https://github.com/jw1912/bullet) through a small wrapper in
`bullet/`.

## Building

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
IRONROOK_NET=path/to/net.nnue RUSTFLAGS="-C target-cpu=native" cargo build --release   # net built into the binary
./target/release/ironrook            # UCI
./target/release/ironrook bench      # "<nodes> nodes <nps> nps"
cargo test --release                   # perft, SEE, search, NNUE, data format
```

Prebuilt binaries for Linux, macOS and Windows, with the current net built in,
are on the [releases page](https://github.com/ahutlet/IronRook/releases); the
nets themselves are on the [`nets` release](https://github.com/ahutlet/IronRook/releases/tag/nets).

Without a built-in net the engine falls back to a small hand-written
evaluation until `setoption name EvalFile value <file>` loads one. Hot loops
have AVX-512, AVX2 and NEON versions. On x86 every build has all of them and
picks the processor's best when it runs; `target-cpu=native` tunes the rest of
the engine too (with BMI2, slider attacks use `pext`).

The bench node count is the engine's signature: identical on every machine,
it changes only when search or evaluation behaviour changes.

## UCI options

`Hash`, `Threads`, `Ponder`, `MultiPV`, `Move Overhead`, `EvalFile`,
`SyzygyPath` (WDL tablebases, our own reader), `BookFile` (a book made by
`ironrook makebook`), `UCI_ShowWDL`, `UCI_Opponent` with `OwnRating` /
`Contempt` (rating-aware contempt). Every search parameter is a UCI option
too (`src/params.rs`), so one binary serves for tests and tuning.

## Engine

- **Search** (`src/search.rs`): iterative deepening with aspiration windows,
  PVS, a lock-free shared hash table, Lazy SMP; reverse futility, null move,
  ProbCut, razoring, IIR, singular extensions with multi-cut, late-move
  reductions and pruning, futility and SEE pruning; quiet (threat-indexed),
  capture and continuation histories; pawn, non-pawn and continuation
  correction histories; quiescence with its own futility and move-count
  pruning; time management by best-move stability and node effort.
- **Evaluation** (`src/nnue.rs`, `src/threats.rs`): 16 mirrored king buckets x
  768 piece-square inputs, optionally with threat, pawn-pair and fifty-move
  inputs, into a 1024-wide feature layer per side; clipped pairwise products
  -> 16 -> 32 -> 1, eight material output buckets. Accumulators are updated
  incrementally (with a refresh cache for king moves); for nets with threat
  inputs, lazily, one combined accumulator per ply. The current net, TF16-1024,
  uses threat inputs.
- **Move generation** (`src/movegen.rs`): fully legal, with pin and check
  masks; copy-make positions.

## Data, training, testing

Self-play data generation, unpacking, training, export and the checks that
the engine evaluates a net exactly as the trainer does are in
[docs/TRAINING.md](docs/TRAINING.md). The self-play data itself, its formats
and how to read or convert it: [docs/DATA.md](docs/DATA.md). Matches, SPRTs, the bench signature and
SPSA tuning are in [docs/TESTING.md](docs/TESTING.md). The architecture in
more depth, and the rules the project works by, are in
[AGENTS.md](AGENTS.md).

## Tools

Scripts in `tools/` (Python 3; some need python-chess):

- `spsa.py`: SPSA tuning of the search parameters, through `ironrook-match`.
- `gauntlet.sh`: rough absolute strength against Stockfish's
  strength-limited levels.
- `ironrook_games.py`: reads the self-play games files (FEN, move, score, result).
- `merge_games.py`: joins games files, keeping only whole games.
- `net_to_v5.py`, `net_add_extra.py`: rewrite nets in the newer formats, for
  format and speed tests.
- `lichess_games.py`, `review.py`: a Lichess bot's recent results, and the
  moves where it lost the most in a game.

`web/` builds the engine for the browser (WebAssembly, one thread), as
[ironrook.dev/play](https://ironrook.dev/play) runs it:
`RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target
wasm32-wasip1` in `web/`.

## Lichess

`lichess/` runs the engine as a Lichess bot through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) (Docker or
directly): `lichess/make_config.py` writes its configuration,
`lichess/ironrook.sh` starts it. A bot account is a new Lichess account
upgraded to BOT (irreversible); its token stays outside the repository.

## How this was built

IronRook is written with AI coding agents: mostly Anthropic's Claude
(Claude Code), and OpenAI's Codex for some audits and experiments. I direct
the work: what to try, how to test it, which results count and what ships.
The agents write most of the code, tools and documentation and run the
experiments.

Because of that, everything else is kept strict:

- Every playing change is decided by games: an SPRT win for anything that
  changes how the engine plays, an unchanged bench node count for anything
  that only claims to be faster.
- Every network is trained only on IronRook's own self-play games. No
  other engine's games, evaluations or nets.
- Ideas come from many engines and their authors' write-ups; the code is
  this project's own. A few experimental switches (`RfpSf`, `NmpSf`,
  `CorrSf`, off by default) reproduce Stockfish's published pruning and
  correction-history formulas, with its constants, so the two can be compared
  inside one search.

## Credits

- [Stockfish](https://github.com/official-stockfish/Stockfish): the threat
  input set, the layered net shape and many search ideas.
- [bullet](https://github.com/jw1912/bullet) (MIT): the trainer under `bullet/`.
- Ronald de Man's Syzygy tablebases: `src/tb.rs` reads the published format.
- [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) and Lichess.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): how a change shows it is better (the
bench signature for speed, SPRTs for play), and the project's rules on data
and other engines' code.

## Licence

Copyright © 2026 Alexander Hutlet.

IronRook is free software under the GNU Affero General Public License v3.0
or later: see [LICENSE](LICENSE).
