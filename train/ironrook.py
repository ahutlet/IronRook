"""IronRook training data and network files, in numpy only (no torch).

- RECORD: the 32-byte position record written by `ironrook datagen` (src/data.rs).
- features(): a batch of records -> NNUE feature indices for both perspectives.
- export(): float weights -> the engine's quantised .nnue file (src/nnue.rs).
- int_eval(): the engine's integer evaluation, bit for bit, for parity checks.
"""

import os
import struct

import numpy as np

RECORD = np.dtype(
    [
        ("occ", "<u8"),
        ("pieces", "u1", (16,)),
        ("stm", "u1"),
        ("half", "u1"),
        ("score", "<i2"),
        ("result", "u1"),
        ("reserved", "u1"),
        ("move", "<u2"),
    ]
)
assert RECORD.itemsize == 32

INPUTS = 768
QA = 255
QB = 64
SCALE = 400
CLIP = 1.98  # |weight| limit so quantised values fit the engine's 16-bit maths
PIECE_CHARS = "PNBRQK"


def load(path):
    """Memory-maps a data file (a trailing partial record is ignored)."""
    n = os.path.getsize(path) // RECORD.itemsize
    return np.memmap(path, dtype=RECORD, mode="r", shape=(n,))


def decode(batch):
    """-> rows, squares, colours, piece types: one entry per piece, rows ascending."""
    occ = np.ascontiguousarray(batch["occ"]).astype("<u8")
    bits = np.unpackbits(occ.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").astype(bool)
    rows, sqs = np.nonzero(bits)
    counts = bits.sum(axis=1)
    k = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    nib = (batch["pieces"][rows, k // 2] >> (4 * (k % 2))) & 15
    return rows, sqs.astype(np.int64), (nib >> 3).astype(np.int64), (nib & 7).astype(np.int64)


def features(batch):
    """-> rows, side-to-move features, other-side features (matching nnue::feature)."""
    rows, sqs, colour, ptype = decode(batch)
    fw = (colour != 0) * 384 + ptype * 64 + sqs
    fb = (colour != 1) * 384 + ptype * 64 + (sqs ^ 56)
    black_to_move = batch["stm"][rows] == 1
    f_us = np.where(black_to_move, fb, fw)
    f_them = np.where(black_to_move, fw, fb)
    return rows, f_us, f_them


def buckets(batch, n_buckets):
    """Output bucket of each record (matches nnue::bucket)."""
    pieces = np.bitwise_count(np.asarray(batch["occ"], dtype=np.uint64)).astype(np.int64)
    return np.minimum((np.maximum(pieces - 2, 0) * n_buckets) // 31, n_buckets - 1)


def targets(batch, wdl):
    """Training target in [0, 1] from the side to move's view: a blend of the
    search score (squashed) and the game result, `wdl` being the result's share."""
    stm_sign = np.where(batch["stm"] == 0, 1.0, -1.0)
    score = batch["score"].astype(np.float64) * stm_sign
    result = batch["result"].astype(np.float64) / 2.0
    result = np.where(batch["stm"] == 0, result, 1.0 - result)
    return ((1.0 - wdl) / (1.0 + np.exp(-score / SCALE)) + wdl * result).astype(np.float32)


def fen(rec):
    """FEN of one record (castling and en passant are not stored)."""
    board = [None] * 64
    rows, sqs, colour, ptype = decode(rec.reshape(1))
    for sq, c, t in zip(sqs, colour, ptype):
        ch = PIECE_CHARS[t]
        board[sq] = ch if c == 0 else ch.lower()
    ranks = []
    for r in range(7, -1, -1):
        s, empty = "", 0
        for f in range(8):
            p = board[r * 8 + f]
            if p is None:
                empty += 1
            else:
                if empty:
                    s += str(empty)
                    empty = 0
                s += p
        if empty:
            s += str(empty)
        ranks.append(s)
    return f"{'/'.join(ranks)} {'w' if rec['stm'] == 0 else 'b'} - - {int(rec['half'])} 1"


def quantise(ft_w, ft_b, out_w, out_b):
    """Float weights (ft_w is [INPUTS][H]; out_w is [buckets][2H], side to move
    first; out_b is [buckets]) -> the engine's integers."""
    q = lambda a, s: np.clip(np.round(np.asarray(a, dtype=np.float64) * s), -32768, 32767).astype("<i2")
    out_w = np.asarray(out_w, dtype=np.float64)
    out_w = out_w.reshape(-1, out_w.shape[-1])
    out_b = np.asarray(out_b, dtype=np.float64).reshape(-1)
    return q(ft_w, QA), q(ft_b, QA), q(out_w, QB), q(out_b, QA * QB)


def export(path, ft_w, ft_b, out_w, out_b):
    qw, qb, qo, qob = quantise(ft_w, ft_b, out_w, out_b)
    hidden = qw.shape[1]
    with open(path + ".tmp", "wb") as f:
        f.write(b"HDXN" + struct.pack("<III", 2, hidden, len(qob)))
        for a in (qw, qb, qo, qob):
            f.write(np.ascontiguousarray(a).tobytes())
    os.replace(path + ".tmp", path)
    return qw, qb, qo, qob


def _tdiv(a, b):
    """Integer division truncating toward zero, like Rust's i32 `/`."""
    return np.where(a < 0, -((-a) // b), a // b)


def int_eval(q, batch):
    """The engine's evaluation (centipawns, side to move) for each record."""
    qw, qb, qo, qob = (np.asarray(x, dtype=np.int64) for x in q)
    hidden = qw.shape[1]
    n = len(batch)
    rows, f_us, f_them = features(batch)
    acc_us = np.tile(qb, (n, 1))
    acc_them = np.tile(qb, (n, 1))
    np.add.at(acc_us, rows, qw[f_us])
    np.add.at(acc_them, rows, qw[f_them])

    def screlu_dot(acc, w):
        c = np.clip(acc, 0, QA)
        cw = (c * w).astype(np.int16).astype(np.int64)  # the engine keeps c*w in 16 bits
        return (cw * c).sum(axis=1)

    b = buckets(batch, len(qob))
    total = screlu_dot(acc_us, qo[b, :hidden]) + screlu_dot(acc_them, qo[b, hidden:])
    return _tdiv((_tdiv(total, QA) + qob[b]) * SCALE, QA * QB)


def write_check(path, q, batch):
    """`fen;eval` lines for `ironrook checknet`."""
    evals = int_eval(q, batch)
    with open(path, "w") as f:
        for rec, e in zip(batch, evals):
            f.write(f"{fen(rec)};{int(e)}\n")
