"""Write lichess-bot's config.yml for IronRook, from its config.yml.default.

    python make_config.py                     # one game at a time, 5 threads
    python make_config.py --games 2           # plus one slot kept free for people
    python make_config.py --no-egtb           # no Lichess tablebase lookups

Run inside the lichess-bot checkout. The token is never written here: the bot
reads it from the LICHESS_BOT_TOKEN environment variable.
"""

import argparse

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=1, help="games at once (more than 1 keeps one for people)")
ap.add_argument("--threads", type=int, default=5)
ap.add_argument("--hash", type=int, default=512, help="transposition table, MB (the container has 1 GB)")
ap.add_argument("--no-egtb", action="store_true", help="don't ask Lichess's tablebase in endgames")
ap.add_argument("--no-ponder", action="store_true", help="don't think on the opponent's time")
ap.add_argument("--no-book", action="store_true", help="don't use our own opening book (engines/book.txt)")
ap.add_argument("--book-file", default="/bot/engines/book.txt", help="path of the book as the engine sees it")
ap.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                help="extra UCI option for the engine (repeatable), e.g. tuned search values")
args = ap.parse_args()

c = yaml.safe_load(open("config.yml.default"))
c["token"] = "set LICHESS_BOT_TOKEN instead"
c["engine"].update({
    "dir": "./engines/",
    "name": "ironrook",
    "protocol": "uci",
    # thinking on the opponent's time: tested through python-chess (lichess-bot's
    # engine layer) with no flags or illegal moves before it was switched on
    "ponder": not args.no_ponder,
    # Lichess costs ~250 ms a move beyond thinking (book moves took 180-260 ms
    # on 2026-12-07), paid on every move: budget it per move to go. At 1+0
    # with 250 ms lag, 60 ms charged once flagged 6 of 23 games; this setting
    # +153 [+110, +200] after 97 games, 0 flags (RESULTS.md, tmlag).
    "uci_options": {"Threads": args.threads, "Hash": args.hash, "Move Overhead": 250, "TimeLagPerMove": 1,
                    **{k: int(v) if v.lstrip("-").isdigit() else v for k, v in (o.split("=", 1) for o in args.option)}},
})
# Our own book (`ironrook makebook` with mine=, from IronRook's searches): one
# move for each position, +0.9 +- 1.2 points per 100 games against the book
# before it. That one gained 10.7 Elo [+3.4, +18.1] in self-play from book
# positions; a weighted choice among moves within 30 cp
# (lichess/book-weighted.txt) lost 7.
if not args.no_book:
    c["engine"]["uci_options"]["BookFile"] = args.book_file
# Endgames with up to 7 pieces are solved; Lichess serves the tables. This is
# endgame knowledge, not another engine's opinion, and most strong bots use it.
c["engine"]["online_moves"]["online_egtb"].update({
    "enabled": not args.no_egtb,
    # bullet endgames are usually played with 1-2 s left: 5 s meant never
    "min_time": 1,
    "max_pieces": 7,
    "source": "lichess",
    "move_quality": "best",
})
c["engine"]["draw_or_resign"].update({
    # No resigning on our own eval (it can misjudge, and bots blunder or
    # flag); a tablebase loss (7 pieces or fewer, exact) still resigns.
    "resign_enabled": False,
    "resign_for_egtb_minus_two": True,
    "resign_score": -1500,
    "resign_moves": 5,
    "offer_draw_enabled": True,
})
c["challenge"].update({
    "concurrency": args.games,
    "games_reserved_for_humans": 1 if args.games > 1 else 0,
    "accept_bot": True,
    "only_bot": False,
    "preference": "human",
    "max_simultaneous_games_per_user": 1,
    # bullet is where 3000+ is reachable for bots; blitz and rapid count too
    "min_base": 60,
    "max_base": 1800,
    "max_increment": 30,
    "min_days": 1,
    "max_days": float("inf"),
    "variants": ["standard"],
    "time_controls": ["bullet", "blitz", "rapid", "classical", "correspondence"],
    "modes": ["casual", "rated"],
})
c["greeting"].update({
    "hello": "Hi! I'm IronRook: a chess engine written from scratch in Rust, with a neural network trained only on its own games. Good luck!",
    "goodbye": "Good game!",
    "hello_spectators": "IronRook: alpha-beta search plus an NNUE trained purely on its own self-play.",
    "goodbye_spectators": "Thanks for watching!",
})
c["matchmaking"].update({
    "allow_matchmaking": True,
    "allow_during_games": args.games > 2,
    "challenge_timeout": 1,
    # bullet first: 1+0, 1+1, 2+1; a little blitz so that rating moves too
    "challenge_initial_time": [60, 60, 120, 180],
    "challenge_increment": [0, 1, 1, 2],
    "challenge_mode": "rated",
    "challenge_variant": "standard",
    # settled now: +-500 found mostly 3000+ Stockfish bots we score 5% against
    "opponent_rating_difference": 300,
    "opponent_min_rating": 600,
    "opponent_max_rating": 4000,
    "challenge_filter": "coarse",
    "challenge_decliner_file_name": "game_records/decliners.txt",
    "block_list": [f"maia3-79m_{r}" for r in range(600, 2800, 200)],
})
# Bullet clocks are tight: lichess-bot hides this much of the clock from the
# engine to cover network lag (its default of 2000 ms wastes a third of 1+0).
c["move_overhead"] = 400
# A restart must never abandon a game (SuperDalix's config did; see its history).
c["quit_after_all_games_finish"] = True
c["pgn_directory"] = "game_records"

yaml.safe_dump(c, open("config.yml", "w"), sort_keys=False)
print(f"config.yml written: IronRook, {args.games} game(s) at once, {args.threads} threads, "
      f"{args.hash} MB hash, tablebase {'off' if args.no_egtb else 'on'}, ponder {'off' if args.no_ponder else 'on'}, "
      f"book {'off' if args.no_book else 'on'}")
