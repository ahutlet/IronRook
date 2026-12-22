# Data

All of IronRook's training data is its own self-play: no human games, no
other engine's games or evaluations. The data lives in a Hugging Face dataset,
[alexhutlet/ironrook-data](https://huggingface.co/datasets/alexhutlet/ironrook-data),
one folder per generation, under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence (the engine's code is AGPL-3.0).

## Layout

```
manifest.json                    every file: generation, run, part, format, sizes, SHA-256, games, positions
gen0/gen0-r01.bin.zst            generations 0-4: position records
gen10/gen10-r03-p002.games.zst   generation 5 on: whole games
```

Each file is zstd-compressed. A generation was played by several runs (`r01`,
`r02`, ...: separate processes or machines with the same engine and net), and
a run's output was uploaded in parts (`p001`, `p002`, ...) as it grew. Since
21 December 2026 new games come from
[IronFarm](https://github.com/ahutlet/ironfarm), which names its runs `f01`,
`f02`, ... (one per machine) and uploads their parts every night. Every
part holds whole games, so each file can be read on its own; a run's parts in
order are its complete output. The dataset card lists, for every generation,
the engine, the net that played, the node budget and the opening and
adjudication rules.

```sh
huggingface-cli download alexhutlet/ironrook-data --repo-type dataset --include "gen10/*" --local-dir hf
zstd -d hf/gen10/*.zst
sha256sum hf/gen10/*.games          # compare with manifest.json (hashes of the decompressed files)
```

## Games format (`.games`)

A file is a sequence of games, each:

| bytes | field |
|---|---|
| 0..34 | the start position: a record (below) with byte 28 = the game's result, byte 29 = castling rights (1 white king side, 2 white queen side, 4 black king side, 8 black queen side), bytes 30..32 = the en-passant square (u16 LE; 64 or more = none), bytes 32..34 = the number of moves *n* (u16 LE) |
| then *n* x 4 | per ply: the move played (u16 LE, encoding below) and the search score (i16 LE, centipawns, white's point of view); the score is -32768 for positions that are not training positions (in check, the move a capture or promotion, or a mate score) |

About 6 bytes a position before compression. The fullmove number is not
stored.

## Records (`.bin`)

One position in 32 bytes, so a file is a flat array:

| bytes | field |
|---|---|
| 0..8 | occupancy, u64 LE (bit 0 = a1, bit 63 = h8) |
| 8..24 | a nibble per occupied square in occupancy order (a1 upward), low nibble first: piece type (0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king) \| colour << 3 (0 white, 1 black) |
| 24 | side to move (0 white, 1 black) |
| 25 | halfmove clock (saturating at 255) |
| 26..28 | search score, centipawns, white's point of view, i16 LE |
| 28 | game result, white's point of view: 0 loss, 1 draw, 2 win |
| 29 | how far into the game: the ply counted from the recorded start, plus 1, at most 254; 0 = not known (files unpacked before 2026-12-10), 255 = a sample from inside a search, not a game position |
| 30..32 | the move the search chose (u16 LE) |

Records carry no castling rights or en-passant square: they are training
positions (not in check, quiet best move), where those rarely matter.

## Moves

`from | to << 6 | flag << 12`, squares 0 = a1 .. 63 = h8. Flags: 0 quiet,
1 double pawn push, 2 king-side castling, 3 queen-side castling, 4 capture,
5 en-passant capture, 8 + p promotion and 12 + p promotion with capture
(p = 0 knight, 1 bishop, 2 rook, 3 queen). Castling moves the king two
squares (e1g1), as in UCI.

## Reading and converting

- **Python:** `tools/ironrook_games.py` (needs python-chess) yields every game's
  positions as FEN, move, score and result, and as a script prints one line
  per training position:
  `<fen> | <uci move> | <score, white's view> | <1-0, 1/2-1/2 or 0-1>`.
  That text is the easiest way into any other tool or format.
- **The engine:** `ironrook unpack <file>.games <file>.bin` expands games
  into records; `ironrook unpackall <dir> <validation games per million>
  [tb=<syzygy dirs>] <files...>` builds a training set from many files,
  compressed (`.games.zst`, with the `zstd` command installed) or not,
  dropping duplicate games and optionally relabelling results with Syzygy
  tablebases. Our trainer (`bullet/`) reads those records directly.
- **Other trainers' formats:** our records follow the same idea as the
  32-byte boards of marlinformat and bullet (occupancy, then a nibble per
  piece), and the games format the same idea as game-based formats such as
  viriformat (a start board, then a move and a score per ply). A converter
  maps the fields one by one; compare with the target format's specification,
  especially its piece codes, whose point of view the score and result take,
  and its move encoding. The text output above sidesteps all of that.
