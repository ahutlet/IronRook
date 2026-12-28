# Testing

## Bench: the behaviour signature

```sh
ironrook bench          # e.g. "787997 nodes 1270962 nps"
```

A fixed search over fixed positions. The node count is the same on every
machine and changes only when the engine's behaviour changes; nodes per
second measure the machine. A change that claims only to be faster must keep
the node count exactly, with a plain net and with a threat net (they take
different accumulator paths). Speed itself is compared on medians of several
runs pinned to one core, alternating the two builds.

## Matches and SPRT

```sh
ironrook-match a=./new b=./old a.EvalFile=new.nnue b.EvalFile=old.nnue \
  book=books/natural8.epd tc=10+0.1 games=20000 concurrency=8 sprt=0,5 pgn=games.pgn
```

`ironrook-match` (`src/bin/ironrook-match.rs`) plays every opening twice with colours
swapped, checks every move with IronRook's own move generator, enforces
clocks (`lag=ms` adds a simulated network delay per move, `ponder=1` lets both
engines think on the opponent's time as on Lichess; the last lines say how much of
its clock each side used and whether it lost on time), adjudicates clear
results (`adjudicate=0` turns that off), and stops an SPRT as soon as the
log-likelihood ratio over game pairs crosses ±2.94 (alpha = beta = 0.05).
`nodes=N` plays at a fixed number of nodes a move instead of a clock: for
comparing evaluations without speed. Options for one side go as
`a.<UciOption>=v`, so one binary tests a switch on and off:

```sh
ironrook-match a=./engine b=./engine a.TtRules=1 b.TtRules=0 ...
```

Openings come from our own books (`ironrook genbook` for random plausible
positions, `ironrook makebook` for a book built from the engine's own
MultiPV searches). Usual practice: a quick screen with bounds `[-5, 5]` to
drop clear losers, then `[0, 5]` to confirm; time-sensitive changes (nets,
speed, time management) at 10+0.1 and again at 20+0.2.

### On GitHub's machines

```sh
gh workflow run sprt.yml -f title="futility margin" -f a=my-branch -f b=main
gh workflow run sprt.yml -f title="hash replacement rules" -f a_options="TtRules=1"
gh workflow run sprt.yml -f title="time with pondering" -f a_options="TmPonderPct=200" \
  -f limit="tc=15+0.25 lag=25 ponder=1 adjudicate=0"   # "Move Overhead" is written Move_Overhead
gh run list --workflow sprt.yml       # the newest run's page has the result so far
```

`.github/workflows/sprt.yml` builds two versions the same way, plays them on up
to 8 machines (4 games at once on each, every pair with an opening of its own),
adds the results up and starts the next batch itself until the SPRT decides. Nets
come from the `nets` release. The machines differ in speed from run to run;
both sides always share one. Tests wait in line; `-f line=2` plays one on the
tunes' machines (`spsa.yml`) when no tune needs them. The same split works by hand: `first=` and `minutes=`
for each part, `ironrook-match sum=<folder>` for the total.

## Tuning

```sh
python3 tools/spsa.py ./engine net.nnue 1500 16 8      # iterations, games per iteration, concurrency
```

SPSA over the search parameters in `src/params.rs` (every one is a UCI
option): each iteration perturbs all values at once, plays the plus and
minus versions against each other and steps along the result. State is saved
after every iteration; `touch logs/spsa.stop` stops it. Tuned values become
defaults only after an SPRT against the current ones.

`.github/workflows/spsa.yml` does the same on up to 8 of GitHub's machines, in
rounds: `gh workflow run spsa.yml -f title="futility" -f values=FutBase,FutMult`.
