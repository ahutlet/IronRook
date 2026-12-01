#!/usr/bin/env bash
# Rough absolute strength: IronRook against Stockfish's strength-limited
# levels (UCI_Elo, anchored to CCRL by Stockfish's authors). Run on the Mac:
#
#   tools/gauntlet.sh <engine> <net> [games per level] [concurrency] [levels...]
#   tools/gauntlet.sh ./bin/ironrook-dev3 nets/netB0.nnue 100 8 2400 2700 3000
#
# Each level's line ends with an Elo difference; our estimate is the level
# plus that difference (most trustworthy where the score is near 50%).
# Stockfish's calibration is at longer time controls than 8+0.08, so treat
# the result as approximate. Logs go to logs/gauntlet-<level>.log.
set -euo pipefail
ENGINE=${1:?engine}
NET=${2:?net}
GAMES=${3:-100}
CONC=${4:-8}
shift 4 || true
LEVELS=${*:-2400 2700 3000}
SF=${SF:-/opt/homebrew/bin/stockfish}
for L in $LEVELS; do
  ./bin/ironrook-match a="$ENGINE" a.EvalFile="$NET" name_a=ironrook \
    b="$SF" b.UCI_LimitStrength=true b.UCI_Elo="$L" name_b="sf$L" \
    book=books/random8.epd tc=8+0.08 games="$GAMES" concurrency="$CONC" \
    > "logs/gauntlet-$L.log" 2>&1
  echo "SF $L: $(grep '^final' "logs/gauntlet-$L.log" | sed 's/final: //')"
done
