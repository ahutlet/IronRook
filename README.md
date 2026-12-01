# IronRook

A chess engine built for strength: bitboards, alpha-beta search, and (next)
an NNUE evaluation trained on its own self-play. The stronger sibling of
SuperDalix (`monorepo/games/chess/engine`), which plays like a person;
IronRook just tries to win. Rust, no dependencies.

```sh
cargo test --release                              # perft, SEE, search, eval symmetry
cargo test --release -- --ignored                 # deep perft (~600M leaves, seconds)
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/ironrook                       # UCI
./target/release/ironrook bench                 # "<nodes> nodes <nps> nps"
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --target x86_64-unknown-linux-musl   # home server
```

The bench node count is the engine's signature: it is identical on every
machine and changes only when search or evaluation behaviour changes.

## Layout

- `src/types.rs`: squares, pieces, the 16-bit move.
- `src/attacks.rs`: leaper tables (compile time) and fancy magic bitboards (found at start-up).
- `src/position.rs`: the board, FEN, Zobrist keys, copy-make, check and pin detection.
- `src/movegen.rs`: legal move generation with pin/check masks; perft.
- `src/eval.rs`: a plain hand-written evaluation, only to bootstrap the first self-play data.
- `src/search.rs`: iterative deepening, aspiration windows, PVS, TT, quiescence,
  reverse futility, null move, IIR, LMR, LMP, futility and SEE pruning, killers, history.
- `src/tt.rs`: lock-free transposition table (ready for Lazy SMP).
- `src/uci.rs`, `src/bench.rs`, `src/main.rs`: the UCI program.

## Speed (bench, 1 December 2026, hand-written eval)

| Machine | 1 thread | All cores |
|---|---|---|
| Laptop, i5-1135G7 | 2.4 M nps | (light work only) |
| Mac mini M4 | 3.8 M nps (P-core) | 24 M nps (10 processes) |
| Home server, i5-8500T | 1.7 M nps | 9.1 M nps (6 processes) |

## Plan

1. Test rig: fastchess, an opening book, SPRT for every change; a gauntlet
   against Stockfish's strength-limited levels for an absolute rating.
2. Self-play data generation (~5k nodes a move, random openings), on the
   Mac and the home server.
3. NNUE: (768 → N)×2 → 1, quantised, SIMD for AVX2 and NEON, trained on the
   Mac's GPU; then generate again with the new net and retrain.
4. Search: Lazy SMP, continuation and capture history, singular extensions,
   correction history, better time management.
5. Lichess bot on the home server, like SuperDalix.

## License

MIT, see [LICENSE](LICENSE).
