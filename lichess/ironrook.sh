#!/usr/bin/env bash
# Build and (re)start IronRook as a Docker container (lichess-bot).
#
#   ./ironrook.sh ~/lichess-bot path/to/ironrook [games] [threads]
#
# The first argument is an existing lichess-bot checkout; IronRook gets its
# own clean clone of it at ~/ironrook/bot (never shared with SuperDalix).
# The second is the engine: a static binary with the network built in:
#   IRONROOK_NET=nets/best.nnue RUSTFLAGS="-C target-cpu=x86-64-v3" \
#     cargo build --release --target x86_64-unknown-linux-musl
# The token is read from ~/.ironrook.env (LICHESS_BOT_TOKEN=..., chmod 600)
# when the container starts and is never part of the image. CPUS (default 5)
# caps the container, leaving a core for the server's other services.
set -euo pipefail
SRC=${1:?lichess-bot checkout}
ENGINE=${2:?engine binary}
GAMES=${3:-1}
THREADS=${4:-5}
HERE=$(cd "$(dirname "$0")" && pwd)
BOT=~/ironrook/bot
NAME=ironrook-bot

[ -s ~/.ironrook.env ] || { echo "no token in ~/.ironrook.env"; exit 1; }
if [ ! -d "$BOT/.git" ]; then
  mkdir -p ~/ironrook
  git clone -q "$SRC" "$BOT"
fi
mkdir -p "$BOT/engines" "$BOT/game_records"
cp "$ENGINE" "$BOT/engines/ironrook.new" && chmod +x "$BOT/engines/ironrook.new" && mv "$BOT/engines/ironrook.new" "$BOT/engines/ironrook"
# Our opening book, if one is installed next to this directory (../book.txt).
if [ -s "$HERE/../book.txt" ]; then cp "$HERE/../book.txt" "$BOT/engines/book.txt"; fi
cp "$HERE/make_config.py" "$BOT/"
cp "$HERE/Dockerfile" "$BOT/Dockerfile"
# lichess-bot's matchmaking waits 10 minutes between bot games while one is
# running; one minute keeps it playing (as for SuperDalix and HumanDial).
sed -i -E 's/self\.max_wait_time = minutes\(10\) if/self.max_wait_time = minutes(1) if/' "$BOT/lib/matchmaking.py"

docker build -q -t "$NAME" --build-arg GAMES="$GAMES" --build-arg THREADS="$THREADS" "$BOT"
# Don't cut off a game in progress: wait (up to two hours) until it is between games.
if [ -z "${NOW:-}" ] && docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  n=1
  for _ in $(seq 480); do
    # The token goes in on standard input: on the command line `ps` would show it.
    n=$(sed -n 's/^LICHESS_BOT_TOKEN=\(.*\)$/header = "Authorization: Bearer \1"/p' ~/.ironrook.env | head -1 \
        | curl -s -K - https://lichess.org/api/account/playing \
        | python3 -c "import json,sys; print(len(json.load(sys.stdin)['nowPlaying']))" 2>/dev/null || echo unknown)
    [ "$n" = 0 ] && break
    echo "$(date -u +%H:%M) games in progress: $n; waiting"
    sleep 15
  done
  if [ "$n" != 0 ]; then
    echo "still not between games after two hours; the bot was left as it is (NOW=1 restarts it anyway)"
    exit 1
  fi
fi
docker rm -f "$NAME" > /dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped \
  --env-file ~/.ironrook.env \
  -v "$BOT/game_records:/bot/game_records" \
  --memory 1g --cpus "${CPUS:-5}" \
  "$NAME"
echo "started $NAME: up to $GAMES game(s) at once, $THREADS threads"
