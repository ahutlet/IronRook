# Board and moves

The board code is the part of an engine that has to be right before anything
else matters, and fast because the search calls it billions of times a game.

## The position

A position (`src/position.rs`) is a set of 64-bit bitboards (one bit per
square, per piece type and per colour) plus a 64-square array saying which
piece stands where. The bitboards answer "where are all the white knights" in
one instruction; the array answers "what is on e4" in one lookup.

Making a move copies the position and changes the copy:
`child = pos.clone(); child.make(m)`. There is no "unmake": the parent is
still there, untouched, when the search returns. A position is small enough
that copying it costs about as much as undoing a move would, and the code is
much simpler.

Each position carries a Zobrist hash, a 64-bit key built by XORing a random
number for every piece on its square, the side to move, castling rights and
the en-passant file. The transposition table is indexed by it. Three more keys
cover only the pawns, only the minor pieces, and only the non-pawn pieces of
each side; the search uses them to learn how wrong the evaluation tends to be
for a given pawn structure or piece set (see [Search](search.md)).

## Move generation

`src/movegen.rs` generates only legal moves, so there's never a need to make
a move and then check that the king isn't left in check. Before generating,
it finds:

- the **check mask**: when in check, the squares a move must land on to deal
  with it (capture the checker or block the line); every square when not in
  check;
- the **pinned pieces** and, for each, the line it may still move along.

Every piece's moves are then masked with these, and king moves are tested
against the squares the opponent attacks. Double check leaves only king moves.
En passant gets a special check, because removing two pawns from one rank can
expose the king sideways.

Attacks of knights, kings and pawns come from tables built at compile time.
Rooks, bishops and queens use magic bitboards: the occupied squares on a
slider's lines are multiplied by a magic number and shifted, giving an index
into a table of precomputed attack sets. The magic numbers are found at start
up, with a fixed seed, in a few milliseconds. On processors with BMI2 the
`pext` instruction computes the same index directly, and the build uses that
instead.

## Checking it

Move generation is checked with perft: count every legal move sequence to a
fixed depth from known positions, and compare with counts everyone agrees on.
`cargo test --release` runs a quick set; `cargo test --release -- --ignored`
runs the deep one.

## Repetitions and the fifty-move rule

The search keeps the hashes of the game and of the line it is searching. A
position that repeats one from earlier in the search line counts as a draw at
once. A repeat of a position from before the search (played in the game)
counts only when it would be the third occurrence, as the rules say: otherwise
the opponent is free to play on.

The fifty-move counter is part of the position, and as it grows the
evaluation is scaled towards a draw (`FiftyFade`): by the time fifty moves
pass without a capture or a pawn move, an evaluation counts for half. An
advantage that makes no progress is worth less, which pushes the search to
look for progress while there's still time.
