# Contributing

Thanks for looking. IronRook is a chess engine that is judged by games, so
most of this is about how a change shows it is better.

## Before you start

- **Bugs:** open an issue with what you ran (engine version or commit, net,
  options), the position (FEN or a PGN) and what went wrong.
- **Larger ideas** (search features, net architecture, data): an issue first
  saves you testing something already tried; many experiments, failed ones
  included, are listed in the history and in `src/params.rs`.

## Build and check

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
cargo test --release
cargo clippy --release --all-targets -- -D warnings
./target/release/ironrook bench EvalFile=TG1-1024.nnue      # compare with bench.txt
```

Nets are on the [`nets` release](https://github.com/ahutlet/IronRook/releases/tag/nets).
CI runs all of this, plus a short match that fails on any illegal move or
crash; see [AGENTS.md](https://github.com/ahutlet/IronRook/blob/main/AGENTS.md) for the commands and the architecture.

## Two kinds of change

**Changes that do not change play** (speed, refactoring, tooling): the bench
node counts in `bench.txt` must stay exactly the same, with every net listed
there. For a speed claim, give nodes per second as the median of several runs
of each build, alternating them, pinned to one core
(`taskset -c 2 ./ironrook bench`), and say on which CPU.

**Changes in play** (search, evaluation, time management): put the change
behind a parameter in `src/params.rs`, off by default, so both versions are
one binary. Then test it with `ironrook-match` (see [docs/TESTING.md](https://github.com/ahutlet/IronRook/blob/main/docs/TESTING.md)):

```sh
ironrook-match a=./engine b=./engine a.MyFeature=1 a.EvalFile=net.nnue b.EvalFile=net.nnue \
  book=book.epd tc=10+0.1 games=20000 concurrency=8 sprt=0,5
```

A change is taken when it passes an SPRT with bounds `[0, 5]` at 10+0.1, and
again at 20+0.2 when it depends on time or depth. Put the results in the pull
request (games, Elo with error bars, the LLR), turn the parameter on by
default, and update `bench.txt` in the same commit.

## Nets and data

Every net IronRook ships is trained only on IronRook's own self-play
([the data](https://huggingface.co/datasets/alexhutlet/ironrook-data), CC BY
4.0). Nets trained on other engines' games or evaluations are fine as an
experiment, but are not merged or shipped. A new net goes through the checks
in [docs/TRAINING.md](https://github.com/ahutlet/IronRook/blob/main/docs/TRAINING.md) and the same match testing as a
search change, at fixed nodes and at a time control.

## Other engines' code

Ideas from other engines are welcome, with credit in the commit message;
their code is not copied in. Several are GPL-licensed, and keeping this code
the project's own keeps its licensing simple.

## Commits and pull requests

Follow the conventions in [AGENTS.md](https://github.com/ahutlet/IronRook/blob/main/AGENTS.md#commits): a subject like
`Search: prefetch the hash entry when a move is picked (+2.9% nodes/s)`, the
evidence in the message, no trailers. Smaller pull requests with one idea
each are easier to test and review.

AI-assisted contributions are welcome, as the project itself is built that
way (see the README). Say so in the pull request, and make sure you
understand and have tested what you submit.

## Licence

By contributing you agree that your contribution is licensed under the GNU
Affero General Public License v3.0 or later, like the rest of the project.
