# How it learned

Every network IronRook has played with learned only from IronRook's own
games. This page tells how that went and what it taught us; the website's
[Learn page](https://ironrook.dev/learn) shows the same story with
interactive diagrams.

## The loop

1. **Play.** The current network plays games against itself. Each move comes
   from a short search, about 5,000 positions, so a fleet of computers plays
   many games quickly. Every quiet position is recorded with the search's
   score and, once the game ends, its result.
2. **Train.** A new network learns to predict a blend of those two: mostly
   the search's score, partly the game's result.
3. **Test.** The new network plays the old one. It replaces it only if it
   wins clearly.
4. **Repeat** with the better network, whose games are better data.

The batch of games played by one network is a *generation*. The first one,
generation 0, was played with a small hand-written evaluation. Its scores
were crude, but they were enough for a first network to beat it, and from
there each generation taught the next.

## The generations

| Gen | Dates (Dec 2026) | Played by | What was new |
|---|---|---|---|
| 0 | 1 | the hand-written evaluation | the first games, from random openings |
| 1–6 | 1–3 | networks A to F, 256 wide | output weights chosen by the material left; openings the engine finds plausible; a compact games format |
| 7 | 3–4 | G0, 512 wide, layered | the layered shape every later network builds on; search values tuned by SPSA |
| 8 | 4–6 | B512, 16 king buckets | separate first-layer weights for where each king stands |
| 9–12 | 6–8 | BG1, 512 then 1024 wide | the first networks trained with bullet; deeper searches tried; early adjudication of decided games |
| 13 | 8 | TG1 | the first network with threat, pawn-pair and fifty-move inputs |
| 14 | 9–11 | TG13 | TG1 trained further on its own newest games |
| 15 | 11 | TF14 | a full retrain from scratch on generations 6 to 14 |
| 16 | 11–13 | TF15b | trained further on generations 14 and 15 |
| 17 | 13–23 | TF16 | trained further on generations 15 and 16 |
| 18 | 23 on | TR2 | a full retrain from scratch on 20 billion positions of generations 6 to 17; the network it plays with today |

Each step up the ladder was measured in games against the network before it:
the material buckets were worth about 80 Elo, the layered shape 21, king
buckets with the bullet trainer 71, doubling the width 54, the threat inputs
18, and the retrains and further training since then between 7 and 52 each.
The full list, with error margins and time controls, is on the Learn page.

## What we learned

**Data matters most.** More and newer games gave the largest share of the
gains: early on, each new generation's network beat the one before by 25 to
90 Elo with the same shape, only better data. Changes to the network's shape
mattered too, but most of them pay off only with enough data behind them.

**The scores have to be good.** The network learns mostly from the search's
scores, so a stronger network produces better lessons. That's why each
generation is played by the best network of its time. Deeper searches give
better scores but fewer games; generation 11 tried four times deeper searches,
and the project has since played about 5,000 positions per move.

**Duplicates hurt.** Early openings repeated too often, so the same games
were played again and again: in one generation, 37% of games were exact
copies. Random but plausible openings, a few random first moves and a little
variation in search effort fixed that, and duplicate games are dropped when
the training set is built.

**Decided games waste time.** Once a game is clearly won or clearly drawn,
playing it out teaches little. Adjudicating early saved about 14% of the
positions, which then went into more games instead.

**Shuffle the data.** Positions from the same game are very alike. Training
reads its data in large blocks, and with games stored whole, each block was
dominated by a few games. Shuffling the training records on disk, so that
neighbours come from different games, gained about 8 Elo on a smaller
network trained the same way.

**Train further, gently.** Training a finished network a little more on only
the newest games, at a low learning rate, gained each time it was tried
(TG13, TF15b, TF16). At a higher learning rate it gained less: the weights
moved too far from what the network already knew.

## The rule

IronRook's networks learn only from IronRook's own games. Many strong engines
train on data from other engines (often Leela Chess Zero's), which is
legitimate and effective. Doing without it is slower, but it means every
improvement here was found by the engine itself, which is the point of the
project. Other engines' data has only ever been used for clearly labelled
experiments, never for a network that plays or generates data.

All the games are public: see [The self-play data](../DATA.md).
