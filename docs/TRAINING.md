# Data and training

Every net IronRook plays with is trained only on its own self-play games.
A generation of data comes from the current best net; the next net trains on
it; the cycle repeats.

## 1. Self-play

```sh
ironrook datagen out=data/gen1.games format=games threads=16 nodes=5000 hard_nodes=100000 positions=200000000 net=nets/best.nnue
```

Each thread plays games from short plausible random openings, searching a
fixed number of nodes a move (`nodes` soft, `hard_nodes` hard), and records
every position with the search's score and the move played. Games are
adjudicated as wins or draws once the score stays decisive or near zero for
a few plies (`win_score win_plies draw_ply draw_score draw_plies`). The output
is a compact games file (`format=games`: a start position, then a move and a
score per ply, about 5x smaller than records; without it, datagen writes
training records directly), appended to; `touch data/gen1.games.stop` ends it
cleanly. The net comes from `net=` or is built into the binary
(`IRONROOK_NET` at build time).

Two options add positions that best play from an opening rarely gives, both off
by default. `play_on=10` lets 10% of the games play on after they are won (until
|score| >= 2000 for 4 plies, whatever `win_score` says): with an early
`win_score`, a side that is a queen ahead is almost only seen in the middle of a
trade. `branch=25` follows 25% of the games with one that starts from a random
point of them, 1 or 2 random moves later, so middlegames and endings are starts
too.

Openings repeat: `unique_starts=1` makes a run never play the same start
position twice (the starts already in its output file count too), and
`shard=i/n` gives machines disjoint sets of openings. The first two moves are
drawn uniformly at random, and with `shard=i/n` a machine plays only the
prefixes whose number (of the 400 possible) is i modulo n, so machines with
different shards of the same n never play the same opening. On gen17, after
`unique_starts`, 9.4% of games were still exact copies, 98% of them of
another machine's game; IronFarm sets the shard for each machine.

The project's self-play data is kept per generation on Hugging Face; its
layout and formats are in [DATA.md](DATA.md).

## 2. Training records

```sh
ironrook unpackall data/g1 200 tb=/path/to/syzygy data/*.games
```

`unpackall` turns many games files into one training set of 32-byte records
(`src/data.rs`). It reads zstd-compressed files (`.games.zst`, as on Hugging
Face) without unpacking them on disk first. Duplicate games across all files
are dropped, about 200 games per million go to `val.bin` (chosen by hash, so
whole games), and with `tb=` every position the Syzygy tables cover gets their
result instead of the played one. `ironrook datastats <file>` summarises a
record file.

For any long run, shuffle the records while unpacking:

```sh
ironrook unpackall data/n1 200 tb=/path/to/syzygy shuffle=40 data/*.games
```

Unpacked files keep each game's positions together, and the trainer's reader
only mixes runs of them within a 16M-position buffer (about 160k games), so
neighbouring samples come from the same few games. In a test on the same data
at 512 wide, the run on shuffled records won by 8.5 Elo, and the game-order
run's loss had stopped falling halfway through. With `shuffle=<GB>` every
training record goes to one of many bucket files as it is unpacked, the
buckets are then shuffled in memory (several at once, about that many GB
together) and written to one `train.bin`, and each bucket is removed: the
result is in uniformly random order, the disk holds little more than one copy
of the records, and `seed=` makes it reproducible (with the same games and the
same `shuffle=`). `val.bin` is the same with or without it. All of the
processor's threads are used; `threads=<n>` uses fewer, for the same files.
`ironrook-shuffle` does the same for record files that already exist, but
needs room for a second copy.

Nets of different generations give the same winning chances different scores.
`scale=gen6:1.09,gen7:1.14` multiplies the scores of the files named `gen6-...`
and `gen7-...` while unpacking, so that a mix of generations is on one scale (off by
default, not yet tested in games).

## 3. Training with bullet

```sh
cd bullet
cargo run --release --features metal -- data=../data/g1 hidden=1024 superbatches=150 out=../runs/N1           # plain net
cargo run --release --features metal --bin threats -- data=../data/g1 hidden=1024 superbatches=150 \
  x=threats,pairs,hm out=../runs/T1                                                                         # threat net
```

`--features cuda` or `rocm` on other GPUs. A superbatch is 100M positions
sampled at random from the record files. The loss is the squared error of the
sigmoid output against `(1 - wdl) * sigmoid(score / 400) + wdl * result`
(`wdl` 0.25). Fine-tuning resumes from a checkpoint: `resume=<dir> lr=...
final_lr=...`; `ft8=1` trains 8-bit piece-square weights. The threat trainer
computes its inputs with the engine's own code, so the two cannot disagree.

The threat trainer can also choose which positions train: `filter=1` turns on
the whole set (no positions in check or with a capture as the recorded move,
results that agree with the score, 1 in 3 kept at random, fewer opening
plies, fewer long-decided positions, piece counts balanced). **Leave it off
for shuffled records.** At 512 wide the full set gained 14 Elo on records in
game order, where the random skip also spreads a buffer over more games; on
shuffled records it lost 8.2 Elo [-13.9, -2.4] in games that start 8 plies in
and gained 7.5 [+2.1, +12.9] in games that start 24 to 34 plies in. The
agreement and long-decided filters alone (`agree=1 decided=1200,0.25`) lost
in both: 7.7 [-13.3, -2.1] and 7.6 [-13.0, -2.3]. Each result is 8,000
games. The opening and piece-count filters are still to be tested without
those two.

A GPU that trains 1.6M positions a second needs about 50 MB/s from the files.
Filters choose after reading, so they multiply that: with `filter=1 skip=0`,
our data keeps about 22% of the records read. Before a long run, measure it on the training machine with
the run's own options:

```sh
IRONROOK_BLOCK=65536 ./target/release/threats data=../data/n1/train.bin threads=12 read_test=60
```

If that is slower than the GPU trains, the GPU will wait. Raise `threads`
(reading and filtering) when the processor is the limit; on a disk that is
slow at small random reads (network disks above all), `IRONROOK_BLOCK=65536`
reads 2 MB at a time instead of 32 KB, which costs nothing on shuffled
records. Files that fit in memory look faster than the disk is.

Checkpoint directories sort as text (`N1-100` lists before `N1-20`): the last
one is `ls runs/N1 | sort -t- -k3 -n | tail -1`.

## 4. Export and checks

```sh
python3 train/from_bullet.py runs/N1/N1-150 nets/N1.nnue --raw logs/bullet-N1.log           # plain
python3 train/from_bullet.py runs/T1/T1-150 nets/T1.nnue --x threats,pairs,hm               # threat net
ironrook checknet nets/N1.nnue nets/N1.nnue.check            # plain: engine == trainer, bit-exact
ironrook calibrate runs/T1/T1-150 nets/T1.nnue sample.bin nets/T1c.nnue  # threat net: take the steady part of the rounding error off
ironrook xcheck runs/T1/T1-150 nets/T1c.nnue data/g1/val.bin  # threat net: engine vs float weights
```

The exporter quantises the float weights into the engine's format (version 4:
layered; version 5: 8-bit weights and extra inputs) and, for plain nets,
compares bullet's own outputs with its integer evaluation. `checknet` then
replays the same positions through the engine and must find 0 mismatches.
Exporting rounds the first layer's weights to 8 bits, which pushes its sums a
little high or low in every position. `calibrate` measures that on training
positions (a few million records of the shuffled file are plenty) and takes it
off the layer's biases. It matters more the longer a net trains: on a 1024-wide
net after 400 superbatches the engine's scores were 12.4 cp from the trainer's
in positions within 300 cp, and 5.8 cp after it.

For threat nets, `xcheck` compares the engine's evaluation with the float
net over validation records, and a build with `--features verify-acc`
checks every incrementally updated accumulator against a full rebuild during
a search (`ironrook bench`).

A new net is then tested against the current one: at fixed nodes first
(evaluation quality alone), then at a time control, since nets with more
inputs are slower per node. See [TESTING.md](TESTING.md).
