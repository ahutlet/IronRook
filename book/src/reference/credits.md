# Credits and licence

## Licence

Copyright © 2026 Alexander Hutlet.

IronRook is free software under the
[GNU Affero General Public License, version 3 or later](https://github.com/ahutlet/IronRook/blob/main/LICENSE).
You may use, study, share and change it. If you distribute it, or run a
changed version as a service others use, you must make your source available
under the same licence.

The self-play data is published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): use it for anything,
commercial use included, as long as you credit it, for example "IronRook
self-play data (huggingface.co/datasets/alexhutlet/ironrook-data)".

## Credits

- [Stockfish](https://github.com/official-stockfish/Stockfish): the threat
  input set, the layered network shape and many search ideas. IronRook's code
  is its own; ideas from other engines are credited where they're used.
- [bullet](https://github.com/jw1912/bullet) by Jamie Whiting (MIT): the
  trainer under `bullet/`.
- Ronald de Man's Syzygy tablebases: `src/tb.rs` reads the published format.
- [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) and
  [Lichess](https://lichess.org), where IronRook_Bot plays.
- [VitePress](https://vitepress.dev), which builds these pages.

On the website, the chess pieces are the "cburnett" set by
[Colin M.L. Burnett](https://en.wikipedia.org/wiki/User:Cburnett), under the
GNU GPL, version 2 or later.

How the project was built, with AI coding tools and the rules that keep its
results honest, is described in the
[README](https://github.com/ahutlet/IronRook#how-this-was-built).

## Where the ideas come from

IronRook's code is written for this project; no other engine's code is
copied or translated.

- Long-established methods (alpha-beta with principal variation search,
  transposition tables, null-move pruning, late-move reductions, history
  heuristics, singular extensions) are common knowledge in computer chess.
- Stockfish: the threat and pawn-pair input sets (the numbering and code
  are IronRook's own), the layered network shape and many search ideas.
  The experimental switches `RfpSf`, `NmpSf` and `CorrSf` (off by default)
  reproduce its published formulas for comparison.
- bullet: the trainer, and the 16-bucket king layout from its examples.
- Every network is trained only on IronRook's own self-play games.

## Licence check (December 2026)

The network inputs and the king-bucket map were checked against Stockfish's
trainer and bullet: the encodings follow their published designs and the
code is IronRook's own. The engine uses no third-party libraries; the
trainer builds on bullet (MIT). Everything is compatible with the AGPL.
