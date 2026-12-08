"""Reads IronRook games files (the self-play format, see docs/DATA.md).

As a module: `games(path)` yields `(result, plies)` per game, `result` from
white's view (0 loss, 1 draw, 2 win) and `plies` a list of
`(fen, uci_move, score)` with `score` in centipawns from white's view, or None
where the position is not a training position (checks, captures, random
opening moves).

As a script, one line per training position, for any other tool:

    python3 tools/ironrook_games.py gen10-r01-p001.games > positions.txt
    # <fen> | <move> | <score, white's view> | <result: 1-0, 1/2-1/2, 0-1>

Needs python-chess (`pip install chess`).
"""
import struct
import chess

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
SKIP = -32768  # a move whose position is not a training position


def board_from(head):
    """The start position from a game's 34-byte header."""
    occ = int.from_bytes(head[0:8], "little")
    board = chess.Board(None)
    i = 0
    for sq in range(64):
        if occ >> sq & 1:
            nib = head[8 + i // 2] >> (4 * (i % 2)) & 15
            board.set_piece_at(sq, chess.Piece(PIECES[nib & 7], not (nib >> 3)))
            i += 1
    board.turn = head[24] == 0
    board.halfmove_clock = head[25]
    rights = "".join(c for bit, c in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if head[29] & bit)
    board.set_castling_fen(rights or "-")
    ep = int.from_bytes(head[30:32], "little")
    board.ep_square = ep if ep < 64 else None
    return board


def games(path):
    data = open(path, "rb").read()
    i = 0
    while i + 34 <= len(data):
        head = data[i:i + 34]
        n = int.from_bytes(head[32:34], "little")
        result = head[28]  # white's view: 0 loss, 1 draw, 2 win
        board = board_from(head)
        plies = []
        for k in range(n):
            mv, score = struct.unpack_from("<Hh", data, i + 34 + 4 * k)
            flag = mv >> 12
            promo = PIECES[(flag & 3) + 1] if flag & 8 else None
            move = chess.Move(mv & 63, mv >> 6 & 63, promotion=promo)
            plies.append((board.fen(), move.uci(), None if score == SKIP else score))
            board.push(move)
        yield result, plies
        i += 34 + 4 * n


if __name__ == "__main__":
    import sys

    RESULTS = ("0-1", "1/2-1/2", "1-0")
    for path in sys.argv[1:]:
        for result, plies in games(path):
            for fen, move, score in plies:
                if score is not None:
                    print(f"{fen} | {move} | {score} | {RESULTS[result]}")
