# Release history

Every release has the current network built in. Elo figures are from
IronRook's own test games (one version against the previous), with 95%
error margins and the time control used. The downloads are on the
[releases page](https://github.com/ahutlet/IronRook/releases).

## 1.3.0, 24 December 2026

Bench: `394532 nodes`. Stronger: +47.8 Elo [+40.2, +55.3] over 1.2.4 at 10+0.1
(1,596 games), measured before the last two search changes, which added about
4 and 6 more. At longer time controls the gain is smaller.

- **New search.** Rebuilt as one design whose parts were tuned together; it
  replaces the old one. It reaches the same depth with far fewer positions:
  +20.6 Elo [+11.8, +29.5] at 1+1 over the old search with the same network.
- **New network, TR2-1024**, trained from scratch on 20 billion positions of
  IronRook's own self-play: +54.1 [+48.7, +59.5] at 8,000 positions a move,
  +3.4 [-4.6, +11.5] at 1+1. The gain shrinks as thinking time grows, partly
  because more games are drawn.
- **Scores look 2.5 to 4.5 times smaller.** +1.00 now means about a 50% chance
  to win, as in Stockfish and other engines. Only the number shown changes;
  `NormalizeScore` off brings the old scale back. The win/draw/loss model is
  fitted on games of the new network.
- **AVX2 builds use AVX-512 where the processor has it** (+9% positions a
  second on a Zen 4). The accumulator code also skips threats that go and come
  back within one move.
- **UCI:** `go movetime` uses all of its time, and with `MultiPV` the lines
  always come best first.
- **First move:** the built-in network is unpacked before the first search;
  until now that took about 0.2 seconds of the first move's time.
- **Self-play tools:** `unpackall` uses every core and reads zstd-compressed
  games directly; `datagen` can let games go on after they are won
  (`play_on=`) and start new ones from the middle of them (`branch=`).
- **Search settings:** the old search's options are gone and some names mean
  something else now ([all options](./all-options.md)).
  The options players use are unchanged.

## 1.2.4, 21 December 2026

Bench: `804645 nodes`. Same network and same play as 1.2.0 to 1.2.3; this
release fixes faults found in a review of the whole code.

- **Impossible positions** (too many pieces, an en-passant square with no
  pawn to take) are refused with a message; some used to crash the engine.
- **UCI:** `go infinite` never sends `bestmove` before `stop`; `searchmoves`
  and `go mate` work; `go nodes` counts every thread; the hash table is
  cleared when `EvalFile` changes; a second `SyzygyPath` takes effect, and
  6-piece tables are no longer read whole into memory.
- **Several threads:** the helper threads use the main thread's contempt.
- **Match runner:** an engine that hangs or crashes loses that game and is
  restarted; a match that cannot start ends with an error; PGN files are in
  standard notation.
- **Self-play tools:** `unpack` and `unpackall` skip and count damaged games
  instead of stopping.
- **ARM:** nets with integer heads evaluate correctly (no released net has
  this shape).
- Every release now has a `SHA256SUMS` file.

## 1.2.3, 21 December 2026

Bench: `804645 nodes`. Plays exactly like 1.2.0 to 1.2.2.

- **New builds** for 64-bit ARM Linux (Neoverse-N1 and newer: Oracle
  Ampere, AWS Graviton 2 on, Raspberry Pi 5) and Intel Macs with AVX2.
- **Self-play:** `datagen` takes `shard=i/n`, which gives each machine its
  own slice of openings, so machines never play the same opening (with
  `unique_starts` alone, 9.4% of recent games were still exact copies, almost
  all of another machine's game).

## 1.2.2, 21 December 2026

Bench: `804645 nodes`. Plays exactly like 1.2.0 and 1.2.1.

- **Profile-guided builds:** the binaries are optimised with a profile of a
  bench run. The Linux AVX2 build searches about 3.6% faster than 1.2.1's
  (median of 8 paired `bench 16` runs on one core); the AVX-512 build, made
  with the AVX2 build's profile, is unchanged.
- **Self-play tools:** `unpackall shuffle=<GB>` writes one training file in
  random order.

## 1.2.1, 16 December 2026

Bench: `804645 nodes`. Plays exactly like 1.2.0 (same network and search).

- **A short option list:** the UCI handshake lists 19 options instead of
  307, the usual ones plus three time-management options for online play.
  The search's internal tuning values are still set by `setoption`;
  `IRONROOK_ALL_OPTIONS=1` lists them ([all options](./all-options.md)).
- **Self-play:** `datagen` takes `unique_starts=1`, which never plays the
  same start position twice in a run.
- The macOS build is made by the release workflow again.

## 1.2.0, 13 December 2026

Bench: `804645 nodes`.

- **New network, TF16-1024**, the same shape as TF14: TF14 trained further,
  twice, on about 1.8 billion positions from generations 14 to 16, at a low
  learning rate each time. About +20 Elo over 1.1.0's network at the bot's
  time controls: +13.1 [+5.3, +20.9] at 1+1 and +13.6 [+5.1, +22.2] at 1+0
  for the first step, then +7.2 [+1.1, +13.2] and +6.7 [+1.5, +11.9] for the
  second.
- **The engine in a browser:** `web/` builds IronRook as WebAssembly.
- **Tools:** `ironrook-shuffle` writes training records in random order.

The search is unchanged from 1.1.0.

## 1.1.0, 10 December 2026

Bench: `881040 nodes`.

- **New network, TF14-1024**, trained from scratch on 11.0 billion positions
  from generations 6 to 14, then trained further on the 192 million newest.
  About +80 Elo over 1.0.0's network, in two steps at 10+0.1: +52.1 [+33.8,
  +70.7] and +31.4 [+18.0, +44.8].
- **No more losses on time without an increment.** A single move can no
  longer take a large part of the clock, and the plan grows with the length
  of the game: +49.5 [+31.9, +67.4] at 1+0 and +19.2 [+8.9, +29.5] at 2+0.
- **Opening moves played faster**, the time saved for the middlegame:
  +16.1 [+6.7, +25.5] at 1+0.
- **Faster evaluation:** both sides' threat changes of a move are found in
  one pass, +1.9% nodes per second.
- **NormalizeScore and UCI_ShowWDL**: scores readable as winning chances, from
  a model fitted on the engine's own games.

## 1.0.0, 8 December 2026

Bench: `787997 nodes`.

The first release: the search described in [Search](../inside/search.md),
Syzygy WDL tablebases through IronRook's own reader, and the network TG1-1024,
the first with threat, pawn-pair and fifty-move inputs, trained with bullet on
5.06 billion positions from generations 5 to 8. Against the same network
without those inputs, trained on the same data: +116 Elo at 20,000 nodes a
move, and +18 at 10+0.1.
