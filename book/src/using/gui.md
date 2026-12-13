# In a chess program

IronRook speaks UCI, so any chess program that supports UCI engines can use
it. Here are the steps in the common free ones; in all of them you point the
program at the file you downloaded.

## En Croissant

Windows, macOS and Linux. *Engines → Add new → Local*, then choose the
IronRook file. It then appears in the analysis panel and as an opponent.

## Cute Chess

Windows, macOS and Linux. *Tools → Settings → Engines → +*. Set *Command* to
the IronRook file and *Protocol* to UCI. *Game → New* starts a game against
it; *Tools → New Tournament* runs engine matches.

## Arena

Windows and Linux. *Engines → Install New Engine…*, choose the file, and
answer UCI when Arena asks which protocol it uses.

## Banksia GUI

*Engines → +*, then choose the file. Banksia recognises UCI by itself.

## Settings worth changing

Two options matter; everything else is already tuned.

- **Threads**: how many processor threads it may use (default 1). For
  analysis, give it as many as you can spare. In engine-versus-engine games,
  give both engines the same.
- **Hash**: memory for the hash table, in MB (default 64). A few hundred MB
  is plenty for games; long analysis gains from more.

If your program offers pondering (thinking on the opponent's time), it is
safe to turn on: IronRook supports it fully.

## For analysis

- **MultiPV** shows several best lines instead of one. Each extra line costs
  search time, so leave it at 1 for playing.
- Scores are in centipawns: +1.00 is roughly a pawn's advantage. UCI sends
  them from the side to move's point of view; most programs turn them into
  White's.
- **NormalizeScore** rescales scores so that +1.00 means about a 50% chance
  of winning, which reads more consistently across positions.
  **UCI_ShowWDL** adds the engine's win, draw and loss estimate to each score,
  if your program shows it.

All of these are explained on the next page, [Options](options.md).
