# The command line

Run without arguments, `ironrook` speaks UCI on standard input and output,
which is what chess programs expect. With a first argument it runs one of the
tools below instead and exits. Most of them are for training and testing; the
first one is useful to everybody.

## bench

```text
ironrook bench [depth] [EvalFile=<net>] [Name=value ...]
```

Searches a fixed set of positions to a fixed depth (12 unless given) on one
thread and prints the total nodes and the speed:

```text
804645 nodes 580971 nps
```

The node count is the engine's fingerprint: it is the same on every machine
and changes only when the engine's behaviour or its network changes. The
speed measures your machine. `EvalFile=` benches another network, and any
search parameter can be set the same way (`RfpMargin=90`), which is how a
change in search behaviour shows up before any games are played.

The project's `bench.txt` lists the expected node counts with no network,
with a plain network and with the current threat network; CI checks them on
every change.

## Self-play data

| Command | What it does |
|---|---|
| `ironrook datagen key=value …` | Plays self-play games and writes training data. See [Data and training](../TRAINING.md) for the settings |
| `ironrook unpack <games file> <records file>` | Expands one games file into 32-byte training records |
| `ironrook unpackall <out dir> <validation games per million> [tb=<syzygy dirs>] [shuffle=<GB>] [seed=<n>] [threads=<n>] <games files…>` | Builds a training set from many games files (`.games` or `.games.zst`): drops duplicate games, sets aside a validation file, and optionally corrects results with tablebases (`tb=`) and writes the positions in random order (`shuffle=`, using about that much memory) |
| `ironrook datastats <file>` | Counts, results and a few sample positions of a records file |

The formats are described in [The self-play data](../DATA.md).

## Checking a network

| Command | What it does |
|---|---|
| `ironrook checknet <net> <check file>` | For plain networks: replays the positions the exporter checked and compares the engine's evaluation with the trainer's, which must agree exactly |
| `ironrook xcheck <checkpoint dir> <net> <validation records> [n]` | For networks with threat inputs: compares the engine's evaluation with the trainer's floating-point weights over `n` positions (2000 by default) |
| `ironrook evalbench <net> <check file>` | Times each stage of the evaluation, in nanoseconds per position |

Why these matter is explained in [Data and training](../TRAINING.md).

## Books and tablebases

| Command | What it does |
|---|---|
| `ironrook genbook key=value …` | Random balanced openings for tests and data generation, one FEN per line |
| `ironrook makebook key=value …` | An opening book built from IronRook's own searches, for `BookFile` |
| `ironrook tbprobe <syzygy dirs> [FEN file]` | The tablebase result of each FEN |

All three are described in [Opening book and tablebases](book-and-tablebases.md).

## The match runner

Next to the engine, the build produces `ironrook-match`, which plays two
engines (or one engine with different settings) against each other with
clocks, adjudication and a sequential test that stops once the result is
clear. It's how every change to IronRook is tested; see
[Testing changes](../TESTING.md).
