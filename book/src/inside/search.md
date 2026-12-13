# Search

The search (`src/search.rs`) decides which move to play. It is an alpha-beta
search in the modern style: most of what it does is decide which moves
*don't* need a full look. This page describes the parts that are switched on
in the released engine. Every number it uses is a UCI option (listed under
[All UCI options](../reference/all-options.md)); most were set by automated
tuning and then confirmed in games.

## Iterative deepening

The search looks one move deep, then two, then three, and so on until its
time is up, keeping the best move of the deepest finished search. That sounds
wasteful, but each pass fills the transposition table and the move-ordering
tables that make the next pass much faster, and there's always a move ready
when time runs out.

From depth 5 on, each pass starts with a narrow window around the previous
score (an aspiration window). If the score falls outside it, the window widens
and that depth is searched again.

## Alpha-beta and principal variation search

Alpha-beta search skips moves that can't change the result: once one reply
refutes a move, the other replies don't matter. It works best when the best
move is searched first. Principal variation search builds on that: the first
move at each node gets a full search, and every other move a quick test with a
zero-width window that only answers "is it better than what we have?". Only
the rare move that passes the test is searched again properly.

## The transposition table

The same position is often reached by different move orders. The
transposition table remembers each searched position's score, depth, best move
and what kind of bound the score is. It's one large array of 64-byte buckets,
one cache line each, holding four 16-byte entries; a position's hash chooses
the bucket. A new entry replaces, in order of preference, the entry already
holding that position, an empty one, or the one with the least depth left,
counting entries from older searches as shallower.

Threads share the table without locks: each entry is stored as its key XORed
with its data, so an entry torn by two threads writing at once simply fails
to match and is ignored.

## Using several threads

IronRook uses Lazy SMP. Every thread searches the same position from the root,
with no division of work; they cooperate only through the shared
transposition table. Small differences in timing and depth make the threads
drift onto different parts of the tree, and each one profits from what the
others store. The main thread chooses the move. It looks wasteful, but it
scales better than schemes that split the tree explicitly, and nearly every
strong engine uses it.

## Move ordering

Good ordering makes alpha-beta cut off early. At each node the moves come in
stages:

1. the move from the transposition table, checked for legality and searched
   before any other move is even generated;
2. captures and promotions that don't lose material, ordered by the captured
   piece and by a history of how well that capture has worked;
3. quiet moves, ordered by learned statistics: a main history (indexed by
   whether the move's start and end squares are attacked), continuation
   histories (how well this move has worked after the opponent's last move,
   after our own move before it, and after the move four plies back), and
   killer moves (quiet moves that recently caused
   cutoffs at the same depth);
4. captures that lose material, last.

The histories are updated at every node: the move that caused a cutoff gets a
bonus, and the quiet moves tried before it a penalty.

## Before searching the moves

Some positions are pruned before any move is tried:

- **Reverse futility pruning.** At low depth, if the static evaluation is
  far enough above what's needed, return without searching.
- **Razoring.** At low depth, if the evaluation is far below what's needed,
  only a capture search decides.
- **Null move pruning.** Let the opponent move twice (pass the turn). If a
  reduced search still shows us winning, a real move would be even better, so
  the position is cut off. Skipped in check and in endgames with only pawns,
  where passing can be an advantage (zugzwang).
- **ProbCut.** If a shallow search of a good capture already beats the window
  by a margin, a full search very likely would too.
- **Internal iterative reductions.** With no move from the transposition
  table, search one ply shallower: without a known best move the search is
  less trustworthy anyway, and the next pass will have one.

## While searching the moves

- **Late move reductions.** Moves late in the order are searched less deeply,
  more so the later they come, the deeper the search, and the worse their
  history. A reduced move that turns out to be good is searched again at full
  depth.
- **Late move pruning.** At low depth, quiet moves past a count are skipped.
- **Futility pruning.** A quiet move is skipped if the evaluation plus a
  margin can't reach the window.
- **History pruning.** A quiet move with a bad enough history is skipped at
  low depth.
- **SEE pruning.** Static exchange evaluation works out the material result
  of the exchanges on a square. Moves that lose too much material that way are
  skipped at low depth.

## Extensions

- **Singular extensions.** When one move (the table move) is much better than
  every alternative, which a reduced search with that move excluded shows, it
  is searched a ply deeper, two plies if the gap is large. If even the
  alternatives beat the window, the node is cut off at once (multi-cut).
- **Check extension.** Moves that give check are searched a ply deeper.

## Correcting the evaluation

The network's static evaluation is good but has systematic errors in some
kinds of positions. Correction histories learn them during the search: after
a node is searched, the difference between its search result and its static
evaluation is stored in tables indexed by the pawn structure, by each side's
other pieces, and by the last two moves. Later static evaluations in similar
positions are adjusted by what those tables have learned. Pruning decisions
then rest on a better estimate.

## Quiescence search

At depth zero the search doesn't simply evaluate: it keeps playing captures
and promotions until the position is quiet, so a position in the middle of an
exchange isn't misjudged. The side to move may also "stand pat", keeping the
static evaluation instead of capturing. Captures that can't raise the score
enough (futility) or that lose material (SEE) are skipped, and only the first
few are tried.

## Tablebases

With `SyzygyPath` set, positions with few pieces reached right after a
capture or pawn move are looked up instead of searched; see
[Opening book and tablebases](../using/book-and-tablebases.md).

## Switches under test

Ideas that might help are added behind a switch, off by default, and turned on
only after they win a sequential test in games (see
[Testing changes](../TESTING.md)). The option list has a few dozen of these;
`Cuckoo` (detecting upcoming repetitions) and `PonderKeepTime` (see
[Time management](time.md)) are examples.

There is also a second complete search, `SearchV2`. The default search grew
one idea at a time, each tuned around the others; SearchV2 redesigns the whole
node as one piece to be tuned together. It builds a much smaller tree: on the
project's test positions it reaches depth 16 with about half the nodes of the
default search, close to Stockfish's count. So far it plays about as well as
the default search, not better, so it stays off. It's retested whenever the
network improves, since a better evaluation makes aggressive pruning safer.

## Tuning

The search's numbers were tuned with SPSA: all values are nudged at once in
random directions, the nudged versions play each other, and the values move
towards whichever side won. After more than a hundred thousand fast games the
values settle. A set of tuned values replaces the old one only after winning a test
in games against it, at more than one time control.
