# Time management

Given a clock, the engine has to decide how long to think about each move.
Think too long early and it ends the game in time trouble; too little and it
wastes the clock it has. IronRook's time manager (`set_time` in
`src/search/time.rs`) works in two steps: a plan before the search, and decisions
during it.

## The plan

Before each search it computes a **target time** and a **hard limit**.

The target is a share of the clock that grows as the game goes on:

> share = (TmShareBase + TmShareSlope / 10 × √(ply + 4)) / 1000, at most TmShareMax / 1000

With the defaults (10, 25 and 60) that's about 1.5% of the clock on the first
move, 2.6% around move 20, and 3.5% around move 50. Openings are easy, so
moves there are quick, and the time saved goes to the middlegame, where the
decisions are hardest. This was worth 16 Elo at 1+0 when it was introduced.

The share is taken of the clock left after setting aside:

- **the increment of the coming moves**, which it counts on (49 of them);
- **the per-move overhead** (`Move Overhead`) of 52 moves. The overhead is
  the time between choosing a move and the clock stopping, and it's paid on
  every move. Without an increment this is what keeps a long game from being
  lost on time: if each move really costs 0.3 seconds beyond thinking, a
  120-move game needs 36 seconds for that alone.

When the GUI says how many moves are left until the next time control
(`movestogo`), the plan divides the clock by that instead.

The **hard limit** is half the remaining clock (`TmHardClockPct`), and
without an increment at most four times the target (`TmSdHardPct`). The search
never runs past it.

## During the search

The plan is a starting point. After each completed depth the search decides
whether to go on, comparing the time used with the target scaled by how
settled things look:

- **Best move stability.** If the best move hasn't changed for several
  depths, stop earlier (`TmStab0` to `TmStab4`); if it keeps changing, think
  longer.
- **Score trend.** If the score falls from one depth to the next, or is lower
  than it was at the previous move, think longer; a falling score often means
  trouble that another depth might find a way out of.
- **Node effort.** If the best move took most of the search's nodes, the
  choice is clear; if the nodes were spread over several moves, it isn't, so
  think longer (`NodeTimeManagement`).
- **One legal move** is played after a short search, just to have a score to
  show.

## Thinking on the opponent's time

With pondering on, after playing its move the engine keeps searching the
position after the reply it expects (`go ponder`). If the opponent plays that
move, the GUI sends `ponderhit` and the search simply continues, now on the
engine's own clock. If not, the ponder search is stopped and a new one starts.

The time already spent pondering counts towards the move (`PonderKeepTime`,
as in Stockfish): after a long ponder the engine usually answers at once,
since it has already searched deeper than it would have in the time it had.
Before this, the clock started afresh at the ponder hit, and a deep iteration
begun while pondering could run on for a few hundred milliseconds. In
1-minute test games that cost 41 games on time out of 2,406, against none
with the change, which was worth 7.5 Elo [+1.8, +13.2] at 1+0.

Moves after a ponder hit come quickly this way, and the clock fills up: on
Lichess, IronRook_Bot had 84% of it left after 40 moves at 3+2, its opponents
33%. So in games with pondering and an increment the planned time is doubled
while at least half of the starting clock is left. The extra shrinks below
that and is gone when a quarter is left. It was worth 6.7 Elo [+2.4, +11.0] at
1+1 and 7.4 [+0.1, +14.6] at 3+2, with no game lost on time.

## Options for playing online

On a server such as Lichess each move costs time beyond the engine's own
thinking: the network both ways, the server, and the program connecting the
engine. `Move Overhead` should be set to that cost in milliseconds
(IronRook_Bot uses 250); the plan above then reserves it for the moves still
to come.

The project tests time management at the time controls the bot plays,
1+0 to 3+2, with a simulated network lag of 100 ms per move and with
pondering, because a change that helps at a leisurely 10 seconds + 0.1 can
lose games on time at 1+0.
