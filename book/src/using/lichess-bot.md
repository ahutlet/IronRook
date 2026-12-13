# Running a Lichess bot

IronRook plays on Lichess through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), the standard
bridge between UCI engines and Lichess's bot API. The repository's `lichess/`
folder holds what IronRook_Bot runs with: a script that writes lichess-bot's
settings for IronRook, and one that runs it all in a Docker container. You
can run your own copy of IronRook this way.

## The account

A bot needs its own Lichess account, separate from your personal one:

1. Create a new account and don't play any games with it. Only accounts
   without games can become bots.
2. While logged in to it, create a personal API token with the
   *bot:play* permission.
3. Upgrade the account to a bot account, as described in lichess-bot's
   documentation. This can't be undone, and a bot account can no longer play
   through the website.

Keep the token private: anyone who has it can play as your bot.

## The engine

The bot runs a single static binary with the network built in. On Linux:

```sh
IRONROOK_NET=nets/TF16-1024.nnue RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo build --release --target x86_64-unknown-linux-musl
```

A release download works just as well.

## Running it with Docker

```sh
./lichess/ironrook.sh ~/lichess-bot path/to/ironrook [games] [threads]
```

The first argument is an existing checkout of lichess-bot; the script makes
its own clean copy of it for IronRook. The token is read from
`~/.ironrook.env` (a line `LICHESS_BOT_TOKEN=…`, readable only by you) when
the container starts, and is never part of the image. `CPUS` (default 5)
limits the container's processor use. If a game is in progress, the script
waits for it to finish before restarting the bot.

## Running it without Docker

Inside a lichess-bot checkout, `lichess/make_config.py` writes its
`config.yml` for IronRook:

```sh
python make_config.py                 # one game at a time, 5 threads
python make_config.py --games 2       # two at once, one of them kept for people
python make_config.py --no-egtb       # no Lichess tablebase lookups
```

Other switches: `--threads`, `--hash`, `--no-ponder`, `--no-book`,
`--book-file`, and `--option NAME=VALUE` for any engine option. The token is
never written to the file; lichess-bot reads it from the `LICHESS_BOT_TOKEN`
environment variable.

The settings it writes, and why:

- **Move Overhead 250 ms and TimeLagPerMove on.** Each move on Lichess costs
  time beyond the engine's own thinking: the network, the server and
  lichess-bot itself. The time manager reserves that for every move it still
  expects to play.
- **Pondering on.** Tested through lichess-bot with no lost or illegal games.
- **The opening book** from `lichess/book.txt`.
- **Online tablebases.** In endgames of up to seven pieces the bot asks
  Lichess's tablebase for the best move, even with only a second left. This
  is endgame knowledge, not another engine's opinion, and most strong bots
  use it.
- **Draws and resignation.** The bot offers draws in dead-level positions,
  and resigns only when the tablebase says the position is lost, never on its
  own evaluation.
- **Challenges** from 1 minute to 30 minutes of base time, from people and
  bots, one game per opponent at a time.

## Limits to know

Lichess allows a bot 100 games against other bots in any 24 hours. A bot
that challenges others around the clock reaches that in well under a day;
after that its challenges to bots are refused until older games pass the
24-hour mark. Games against people don't count.
