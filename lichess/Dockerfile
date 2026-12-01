# IronRook on Lichess, as a container. Built by ironrook.sh from a clean
# lichess-bot checkout with the engine (network built in) in engines/.
FROM python:3.12-slim

WORKDIR /bot
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ARG GAMES=1
ARG THREADS=5
RUN python make_config.py --games "$GAMES" --threads "$THREADS"
CMD ["python", "lichess-bot.py"]
