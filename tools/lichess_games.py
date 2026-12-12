"""Summarise a Lichess bot's recent games: results, ratings, endings, clock use.

    python3 tools/lichess_games.py IronRook_Bot 30

Public API only (no token). Prints one line per game, newest first, then
totals and the current ratings.
"""

import json
import sys
import urllib.request

USER = sys.argv[1] if len(sys.argv) > 1 else "IronRook_Bot"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
UA = {"User-Agent": "ironrook-tools"}


def get(url, accept="application/json"):
    req = urllib.request.Request(url, headers={**UA, "Accept": accept})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


games = [
    json.loads(line)
    for line in get(
        f"https://lichess.org/api/games/user/{USER}?max={N}&clocks=true&opening=true&moves=true",
        "application/x-ndjson",
    ).splitlines()
    if line.strip()
]
score = {"win": 0, "draw": 0, "loss": 0}
for g in games:
    me = "white" if g["players"]["white"].get("user", {}).get("name", "").lower() == USER.lower() else "black"
    opp = "black" if me == "white" else "white"
    o = g["players"][opp]
    winner = g.get("winner")
    res = "draw" if winner is None and g["status"] in ("draw", "stalemate", "outoftime", "timeout") and winner is None else None
    if winner == me:
        res = "win"
    elif winner == opp:
        res = "loss"
    elif g["status"] in ("started", "created"):
        res = "playing"
    else:
        res = "draw"
    if res in score:
        score[res] += 1
    clock = g.get("clock", {})
    tc = f"{clock.get('initial', 0) // 60}+{clock.get('increment', 0)}" if clock else "corr"
    plies = len(g.get("moves", "").split())
    diff = g["players"][me].get("ratingDiff")
    left = ""
    clocks = g.get("clocks") or []
    mine = clocks[0 if me == "white" else 1 :: 2]
    if mine:
        left = f"{mine[-1] / 100:.0f}s left"
    print(
        f"{g['id']}  {tc:>6} {me[0]}  {res:7} {g['status']:10} vs {o.get('user', {}).get('name', '?'):20} "
        f"{o.get('rating', '?'):>5}  {plies:3} plies  {('%+d' % diff) if diff is not None else '':>4}  {left:>9}  "
        f"{(g.get('opening') or {}).get('name', '')[:40]}"
    )
total = sum(score.values())
print(f"\n{total} finished: +{score['win']} ={score['draw']} -{score['loss']}")
u = json.loads(get(f"https://lichess.org/api/user/{USER}"))
perfs = u.get("perfs", {})
print("ratings:", ", ".join(
    f"{k} {v['rating']}{'?' if v.get('prov') else ''} ({v['games']}g)" for k, v in perfs.items() if v.get("games")
))
