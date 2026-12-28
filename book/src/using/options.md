# Options

These are the options a player or a chess program normally touches. Besides
them, every value the search uses is also an option, for testing and tuning;
those are listed under [All UCI options](../reference/all-options.md) and are
best left alone.

## Strength and resources

### Threads

Default 1, up to 256. The number of search threads. IronRook uses Lazy SMP:
every thread searches the same position and they share what they find
through the hash table (see [Search](../inside/search.md)). More threads make
it stronger, with diminishing returns: in our tests, 16 threads beat 4 by
about 40 Elo at 1 minute + 1 second. Up to the number of hardware threads of
your processor is sensible.

### Hash

Default 64 MB, up to 65536. The size of the transposition table, where the
search remembers positions it has already seen. Bigger helps at long time
controls and in analysis; for quick games a few hundred MB is plenty. Don't
give it more memory than your computer has free.

### Move Overhead

Default 30 ms, up to 5000. Time kept back on every move for the delay
between the engine choosing a move and the clock stopping: the chess
program's own work, and the network when playing online. Raise it if the
engine ever loses on time. The time manager budgets this overhead for every
move it still expects to play, so it matters most without an increment. Our
Lichess bot uses 250 ms.

### Ponder

Default off. Tells the chess program that IronRook may think on the
opponent's time. The program then sends `go ponder` with the move it expects,
and `ponderhit` if that move is played; IronRook handles both. In a game this
is worth roughly the opponent's thinking time in extra search.

## Analysis

### MultiPV

Default 1, up to 256. The number of best lines to report. With more than one,
the search looks for the best move, then the best move other than that, and
so on, so each extra line costs time: keep it at 1 for playing.

### UCI_ShowWDL

Default off. Adds `wdl W D L` to each score: the engine's estimate, per
thousand, of winning, drawing and losing from this position. The estimate
comes from a model fitted on IronRook's own games, which takes into account
how much material is left (the same raw score wins less often in an endgame).

### NormalizeScore

Default on. Reports scores scaled so that +1.00 means about a 50% chance of
winning, using the same model, as Stockfish and many other engines do. It
only changes the number shown, never the move. Turn it off for the engine's
raw centipawns, which are 2.5 to 3.7 times larger. Raw centipawns drift with the amount of
material on the board; normalised scores read the same throughout a game.

## Draws and contempt

Contempt makes IronRook treat a draw as slightly bad (avoid it) or slightly
good (welcome it), in centipawns.

### Contempt

Default 0, from −100 to 100. A fixed contempt, used when the opponent's
rating is unknown. Positive avoids draws; negative accepts them.

### UCI_Opponent, OwnRating, UCI_RatingAdv

When the strength gap is known, contempt follows it instead of the fixed
value: against a much weaker opponent a draw is a small loss, against a much
stronger one a small gain.

- **UCI_Opponent** is sent by chess programs and lichess-bot: the opponent's
  title, rating and name, for example `BOT 2863 computer SomeBot`.
- **OwnRating** (default 0, meaning unknown) is IronRook's own rating. With
  both, the gap is OwnRating minus the opponent's rating.
- **UCI_RatingAdv** gives the gap directly, if your program sends it.

### ContemptScale and ContemptMax

Default 10 and 30. The contempt is ContemptScale centipawns per 100 rating
points of advantage, at most ContemptMax and never below −20. So with the
defaults, a 200-point advantage gives 20 centipawns of contempt, and 300 or
more gives 30. At the start of a game the engine prints the contempt it uses
(`info string contempt …`).

## Files

### EvalFile

Default `none`, meaning the network built into the binary. A path to a
network file (`.nnue`) to use instead, such as one from the
[`nets` release](https://github.com/ahutlet/IronRook/releases/tag/nets) or one
you trained yourself. Every build reads every version of the format; see
[Net file format](../reference/net-format.md).

### BookFile

Default empty. An opening book in IronRook's own format, built from its own
searches. When the position is in the book, the engine plays a book move at
once. See [Opening book and tablebases](book-and-tablebases.md).

### SyzygyPath

Default empty. One or more folders with Syzygy WDL tablebase files
(`.rtbw`), separated by `:` (`;` on Windows). The search then knows the exact
result of positions with few enough pieces. See
[Opening book and tablebases](book-and-tablebases.md).
