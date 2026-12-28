# Opening book and tablebases

Neither is needed: IronRook plays well from the first move to the last on its
own. A book saves thinking time in the opening, and tablebases replace
judgement with certainty in endgames with few pieces.

## Syzygy tablebases

Syzygy tablebases hold the exact result, with perfect play, of every position
with up to a given number of pieces. IronRook reads the WDL files
(win/draw/loss, `.rtbw`) with its own reader of the published format.

The 3-, 4- and 5-piece WDL tables are about 400 MB and are a good choice;
they're free from [tablebase.lichess.ovh](https://tablebase.lichess.ovh/tables/standard/).
The 6-piece tables are much larger (about 70 GB) and help less. IronRook
doesn't use the DTZ files (`.rtbz`).

Put the files in a folder and set `SyzygyPath` to it. Several folders are
separated with `:` (`;` on Windows):

```text
setoption name SyzygyPath value /home/me/syzygy/3-4-5
```

How the search uses them: right after a capture or a pawn move, once few
enough pieces are left (and no castling rights), it looks the position up.
A draw is exact and ends the search of that line. A win or a loss is a bound,
since a quicker win is still better, so it ends the line only when the bound
settles it. Probing only right after captures and pawn moves is the usual
way to use WDL tables: their results assume the fifty-move count has just
been reset, which is only true at those moments, and it keeps the number of
lookups small.

`ironrook tbprobe <folders> [file]` prints the tablebase result for each FEN
in the file (or typed on standard input), which is a quick way to check the
tables are found:

```text
$ echo "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1" | ironrook tbprobe ~/syzygy/3-4-5
145 tables, up to 5 pieces
8/8/8/8/8/4k3/4P3/4K3 w - - 0 1 | 0
```

The first line confirms the tables were found (145 is the full 3-4-5 set).
The king and pawn ending above is a draw: Black's king stands in front of the
pawn.

The numbers are from the side to move's point of view: 2 win, 1 a win the
fifty-move rule spoils, 0 draw, −1 a loss the fifty-move rule saves, −2 loss.

## Opening book

IronRook has its own book format, and builds books only from its own
searches (no outside opening theory). `ironrook makebook` walks the tree from
the starting position, searching every position with several lines:

```sh
ironrook makebook out=book.txt plies=8 width=3 nodes=2000000 margin=30 expand=100 threads=8
```

| Setting | Meaning |
|---|---|
| `plies` | How many moves deep the book goes |
| `width` | Lines searched in each position (MultiPV) |
| `nodes` | Search effort per position |
| `margin` | Moves within this many centipawns of the best become book moves, weighted by score |
| `expand` | Moves within this many centipawns of the best are followed to build the next ply, so the opponent's reasonable replies are covered too |
| `threads` | Positions searched at the same time |
| `hash` | Hash memory per thread in MB (default 64) |
| `mine` | Nodes for each of our own positions: makes a book for playing (below) |
| `side` | With `mine`: `white` or `black` makes one half of the book only |
| `first` | With `mine`: White's first move, e.g. `e2e4`, instead of the one the search likes best |

With `mine=<nodes>` the book is made for the player: for each side it holds one
move per position, searched with that many nodes, and `nodes` and `width` only
find the replies to expect. Give it more nodes than the engine gets for a move in
the games it is for; a book that thought less than that makes the engine weaker:

```sh
ironrook makebook out=book.txt plies=10 width=5 nodes=2000000 mine=40000000 hash=256 threads=8
```

Each line of the file is one position:
`<position hash> <move>:<weight> … # <FEN>`. Load it with `BookFile`. While
the position is in the book, IronRook plays a book move at once, chosen at
random by weight. With pondering, it plays it as soon as the opponent's move
arrives.

The repository's `lichess/book.txt` is the book IronRook_Bot uses: a player's
book made this way with 40 million nodes a move, five to six moves deep. As White
it opens 1.e4 (`first=e2e4`): the search's own choice was 1.d4, which scored
about four points in a hundred games less in test games against varied replies.
An earlier book, made with 2 million nodes a move, gained about 11 Elo over
playing without one in self-play; choosing at random among the moves within 30
centipawns (`lichess/book-weighted.txt`) lost about 7.

## Test openings

For engine matches and data generation, `ironrook genbook` makes a list of
starting positions instead: random openings, kept only when a short search
finds them roughly balanced, without duplicates.

```sh
ironrook genbook out=openings.epd count=10000 plies=8 nodes=20000 max=80 seed=1
```

`books/natural8.epd` in the repository, 20,000 positions after eight
plausible moves, is the set the project's tests use.
