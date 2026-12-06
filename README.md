# IronRook

A chess engine built for strength: bitboards, alpha-beta search, and an NNUE
evaluation trained only on its own self-play. The stronger sibling of
SuperDalix (`monorepo/games/chess/engine`), which plays like a person;
IronRook just tries to win. Rust, no dependencies; the trainer is PyTorch.

```sh
cargo test --release                              # perft, SEE, search, NNUE, data format
cargo test --release -- --ignored                 # deep perft (~600M leaves, seconds)
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/ironrook                       # UCI (options: Hash, Threads, Move Overhead, Ponder, EvalFile)
./target/release/ironrook bench                 # "<nodes> nodes <nps> nps"
IRONROOK_NET=nets/best.nnue cargo build --release                   # network built into the binary
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --target x86_64-unknown-linux-musl   # home server
```

The bench node count is the engine's signature: it is identical on every
machine and changes only when search or evaluation behaviour changes.

## The loop: generate, train, test

```sh
# 1. Self-play data: 32-byte records (src/data.rs), appended; touch <out>.stop to finish cleanly
ironrook datagen out=data/gen1.bin threads=10 nodes=5000 net=nets/netA.nnue positions=50000000
ironrook datastats data/gen1.bin

# 2. Train on the Mac's GPU (MPS; CUDA or CPU elsewhere), several files at once
python train/train.py data/gen0.bin data/gen1.bin --out runs/netB --hidden 256 --epochs 20
ironrook checknet runs/netB/final.nnue runs/netB/net-020.nnue.check   # engine == trainer, exactly

# 3. Test: paired games from our own opening book, SPRT
ironrook genbook out=books/random8.epd count=20000
ironrook-match a=./new b=./old a.EvalFile=netB.nnue b.EvalFile=netA.nnue book=books/random8.epd \
  tc=8+0.08 games=4000 concurrency=8 sprt=0,10 pgn=games.pgn
```

`ironrook-match` is our own runner: it checks every move with IronRook's move
generator, enforces clocks, adjudicates clear results and stops an SPRT as
soon as the log-likelihood ratio crosses ±2.94 (α = β = 0.05).

The data lives in a private Hugging Face dataset as well (a backup, and a fast
source for rented machines): `tools/hf_data.py push data/gen3.bin` compresses,
uploads and verifies a file; `tools/hf_data.py pull gen3.bin` brings it back
and checks its SHA-256. The token is read from `~/.hf.env`.

`tools/remote_datagen.sh` runs self-play on any Linux x86-64 machine reachable
by ssh (a rented many-core box, say): it builds a static binary with the
network built in, starts datagen there in the compact games format, and
`fetch` brings the file home size-checked (`ironrook unpack` turns it into
training records).

## Layout

- `src/types.rs`: squares, pieces, the 16-bit move.
- `src/attacks.rs`: leaper tables (compile time) and fancy magic bitboards (found at start-up).
- `src/position.rs`: the board, FEN, Zobrist keys (incl. a pawn key), copy-make, check and pin detection.
- `src/movegen.rs`: legal move generation with pin/check masks; perft.
- `src/nnue.rs`: (768 → 256)×2 → 1 SCReLU network, int16, incremental accumulators, file format.
- `src/eval.rs`: a plain hand-written evaluation, only to bootstrap the first self-play data.
- `src/search.rs`: iterative deepening, aspiration windows, PVS, lock-free TT, quiescence;
  reverse futility, null move, IIR, LMR, LMP, futility, history and SEE pruning; singular
  extensions with multi-cut; butterfly, continuation and capture histories; pawn-structure
  correction history; Lazy SMP; pondering; time use scaled by best-move stability.
- `src/datagen.rs`, `src/data.rs`: self-play generation, the record format, `genbook`, `checknet`.
- `src/bin/ironrook-match.rs`: the match / SPRT runner.
- `train/ironrook.py` (numpy only: records, features, export, bit-exact integer eval), `train/train.py` (PyTorch).
- `lichess/`: the Lichess bot (lichess-bot in Docker on the home server; see below).
- `tools/`: deploy, gauntlet, SPSA tuning, Lichess game lists and reviews, the Hugging Face data tool.

## Lichess

Needs a new Lichess account upgraded to BOT (irreversible), its token in
`~/.ironrook.env` on the home server (`LICHESS_BOT_TOKEN=...`, chmod 600), and
an engine binary with the network built in. Then on the server:

```sh
./lichess/ironrook.sh ~/lichess-bot ~/ironrook/ironrook 1 5   # 1 game at a time, 5 threads
```

The config (`lichess/make_config.py`) aims at bullet (1+0, 1+1, 2+1) and some
blitz, rated, uses Lichess's 7-piece tablebases in endgames (`--no-egtb` turns
that off), and finishes games in progress before quitting.

## Speed (bench, 1 December 2026)

| Machine | 1 thread | All cores |
|---|---|---|
| Laptop, i5-1135G7 | 2.4 M nps | (light work only) |
| Mac mini M4 | 3.8 M nps (P-core); ~20% less with NNUE-256 | 24 M nps (10 processes) |
| Home server, i5-8500T | 1.7 M nps | 9.1 M nps (6 processes) |

Self-play on the Mac: ~2,300 positions/s on 10 threads (~200M a day).
Training on its GPU: ~650,000 positions/s.

## License

Proprietary, all rights reserved: see [LICENSE](LICENSE).
