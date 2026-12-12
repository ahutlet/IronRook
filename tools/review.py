"""Finds the moves where a bot lost the most in a Lichess game, using a
reference engine (diagnostics only: nothing here feeds training).

    python tools/review.py <game id> [engine path] [seconds per position] [bot name]

Needs python-chess. Prints every move by the bot that lost 50+ centipawns
(from the reference engine's view), the reference's choice, and a summary.
"""

import json
import sys
import urllib.request

import chess
import chess.engine

GAME = sys.argv[1]
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "stockfish"
SECS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
BOT = (sys.argv[4] if len(sys.argv) > 4 else "IronRook_Bot").lower()

req = urllib.request.Request(
    f"https://lichess.org/game/export/{GAME}?moves=true&clocks=true",
    headers={"Accept": "application/json", "User-Agent": "ironrook-tools"},
)
g = json.loads(urllib.request.urlopen(req, timeout=30).read())
white = g["players"]["white"].get("user", {}).get("name", "?")
black = g["players"]["black"].get("user", {}).get("name", "?")
bot_color = chess.WHITE if white.lower() == BOT else chess.BLACK
moves = g["moves"].split()
clocks = g.get("clocks") or []
print(f"{white} - {black}: {g['status']}, winner {g.get('winner')}, {len(moves)} plies")

eng = chess.engine.SimpleEngine.popen_uci(ENGINE)
eng.configure({"Threads": 1, "Hash": 64})
board = chess.Board()


def cp(info, color):
    return info["score"].pov(color).score(mate_score=10000)


losses = []
for i, san in enumerate(moves):
    mover = board.turn
    if mover == bot_color:
        before = eng.analyse(board, chess.engine.Limit(time=SECS))
        best = before.get("pv", [None])[0]
        best_cp = cp(before, mover)
        move = board.parse_san(san)
        board.push(move)
        after = eng.analyse(board, chess.engine.Limit(time=SECS))
        got = cp(after, mover)
        loss = best_cp - got
        clock = f"{clocks[i] / 100:.0f}s" if i < len(clocks) else ""
        if loss >= 50:
            losses.append(loss)
            print(
                f"  {i // 2 + 1}{'.' if mover == chess.WHITE else '...'}{san:7} lost {loss:5} cp "
                f"(eval {best_cp:+} -> {got:+}), best {best}  clock {clock}"
            )
    else:
        board.push_san(san)
eng.quit()
print(f"{len(losses)} moves lost 50+ cp; worst {max(losses) if losses else 0}; "
      f"{sum(1 for x in losses if x >= 200)} lost 200+")
