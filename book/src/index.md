# Introduction

IronRook is a chess engine: a program that plays and analyses chess, and
talks to chess programs through UCI, the protocol nearly all of them use. It
is written in Rust, has no dependencies, and is free software under the GNU
AGPL-3.0.

Its evaluation is a neural network of the NNUE kind, trained only on
IronRook's own games. The first games were played with a small hand-written
evaluation; a network was trained on them, played more games, and the next
network learned from those. The data now spans eighteen generations of that
loop. No network has seen a human game, or any other engine's games,
evaluations or networks.

You can play it on Lichess as
[IronRook_Bot](https://lichess.org/@/IronRook_Bot), play it or analyse with it
in your browser at [ironrook.dev/play](https://ironrook.dev/play), or download
it from [GitHub](https://github.com/ahutlet/IronRook/releases/latest) for your
own chess program.

## What's in here

- **Using IronRook**: which file to download, setting it up in a chess
  program, what each option does, opening books and tablebases, the command
  line, and running it as a Lichess bot.
- **How it works**: the board and move generation, the search, time
  management, the network, and how it learned to play.
- **Training nets**: generating self-play data, its formats, training with
  bullet, and checking that the engine runs a new net exactly as trained.
- **Development**: building from source, how a change is shown to be better,
  and how to contribute.
- **Reference**: every UCI option, the net file format, the release history,
  and credits.

Every page has an *Edit this page on GitHub* link at the bottom. If
something is wrong, missing or unclear, an edit or an
[issue](https://github.com/ahutlet/IronRook/issues) is very welcome.
