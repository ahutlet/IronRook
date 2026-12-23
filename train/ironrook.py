"""IronRook training data and network files, in numpy only (no torch).

- RECORD: the 32-byte position record written by `ironrook datagen` (src/data.rs).
- features(): a batch of records -> NNUE feature indices for both perspectives
  (optionally mirrored and king-bucketed: see Inputs / INPUT_SETS).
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
L1, L2 = 16, 32  # layered nets (version 4): pairwise(H) -> L1 -> L2 -> 1 per output bucket (L1 16 or 32; 16 is the default)
QL1 = 64
L1_SCALE = np.float32(512.0 / (255.0 * 255.0 * QL1))  # pairwise products >> 9: 0..127
PIECE_CHARS = "PNBRQK"


class Inputs:
    """Input layout: optional left-right mirroring (own king on files e-h)
    and king buckets (a bucket per own-king square, relative to the
    perspective). Matches nnue::Network::orient. bands: that many copies of
    the king buckets, one per band of the opponent's non-pawn material
    (nnue::band; the rows themselves exist only in the engine)."""

    def __init__(self, name, mirror, layout, bands=1):
        self.name, self.mirror = name, mirror
        self.layout = np.asarray(layout, dtype=np.int64)
        self.k = int(self.layout.max()) + 1
        self.bands = bands
        self.k *= bands
        self.size = self.k * INPUTS
        if mirror:
            assert all(self.layout[sq] == self.layout[sq ^ 7] for sq in range(64))


def _kb4():
    """a1-b1, c1-d1, rank 2, ranks 3-8 (mirrored onto files a-d)."""
    out = []
    for sq in range(64):
        f, r = min(sq % 8, 7 - sq % 8), sq // 8
        out.append((1 if f >= 2 else 0) if r == 0 else (2 if r == 1 else 3))
    return out


def _kb16():
    """16 buckets, mirrored onto files a-d:
    one per square on the first two ranks, pairs of files on ranks 3-4,
    then 2x2 blocks up to rank 8."""
    by_rank = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 8, 9, 9],
        [10, 10, 11, 11],
        [12, 12, 13, 13],
        [12, 12, 13, 13],
        [14, 14, 15, 15],
        [14, 14, 15, 15],
    ]
    return [by_rank[sq // 8][min(sq % 8, 7 - sq % 8)] for sq in range(64)]


def _kb32():
    """32 buckets, mirrored onto files a-d: every square of that half its own."""
    return [(sq // 8) * 4 + min(sq % 8, 7 - sq % 8) for sq in range(64)]


INPUT_SETS = {
    "plain": Inputs("plain", False, [0] * 64),
    "mirror": Inputs("mirror", True, [0] * 64),
    "kb4": Inputs("kb4", True, _kb4()),
    "kb16": Inputs("kb16", True, _kb16()),
    "kb32": Inputs("kb32", True, _kb32()),
    "kb16b4": Inputs("kb16b4", True, _kb16(), bands=4),
}
PLAIN = INPUT_SETS["plain"]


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


def features(batch, inputs=PLAIN):
    """-> rows, side-to-move features, other-side features (matching nnue::feature)."""
    rows, sqs, colour, ptype = decode(batch)
    n = len(batch)
    king = ptype == 5
    wk, bk = np.zeros(n, np.int64), np.zeros(n, np.int64)
    wk[rows[king & (colour == 0)]] = sqs[king & (colour == 0)]
    bk[rows[king & (colour == 1)]] = sqs[king & (colour == 1)]
    kw, kb = wk[rows], bk[rows] ^ 56  # each perspective's own king, relative
    flip_w = np.where((kw % 8 >= 4) & inputs.mirror, 7, 0)
    flip_b = 56 ^ np.where((kb % 8 >= 4) & inputs.mirror, 7, 0)
    fw = inputs.layout[kw] * INPUTS + (colour != 0) * 384 + ptype * 64 + (sqs ^ flip_w)
    fb = inputs.layout[kb] * INPUTS + (colour != 1) * 384 + ptype * 64 + (sqs ^ flip_b)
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


def export(path, ft_w, ft_b, out_w, out_b, inputs=PLAIN):
    qw, qb, qo, qob = quantise(ft_w, ft_b, out_w, out_b)
    hidden = qw.shape[1]
    assert qw.shape[0] == inputs.size
    with open(path + ".tmp", "wb") as f:
        if inputs.k == 1 and not inputs.mirror:
            f.write(b"HDXN" + struct.pack("<III", 2, hidden, len(qob)))
        else:
            f.write(b"HDXN" + struct.pack("<IIIII", 3, hidden, len(qob), int(inputs.mirror), inputs.k))
            f.write(inputs.layout.astype(np.uint8).tobytes())
        for a in (qw, qb, qo, qob):
            f.write(np.ascontiguousarray(a).tobytes())
    os.replace(path + ".tmp", path)
    return qw, qb, qo, qob


# Version 5 flag bits (src/nnue.rs): 8-bit feature weights, then the extra
# input sets, whose 8-bit rows follow the feature bias in this order.
V5_FT8, V5_THREATS, V5_PAIRS, V5_HM, V5_L1S, V5_DUAL, V5_INT = 1, 2, 4, 8, 16, 32, 64
V5_MAT = 128  # material output: [768][B] i32, in 1/32 centipawns, ends the file
V5_DIRECT = 256
V5_BANDS = 512  # king buckets once per band of the opponent's material (inputs.bands)  # direct output: [B][L1] f32 after the output bias
# Integer dual heads (V5_INT): L1 outputs rescaled to K = 128 x 64 by a per-output
# multiplier M (>> 16); activations 0..128; L2 weights x 64 (i8), biases x K
# (i32); output weights x 1024 (i16), bias x 128 x 1024 (i32).
INT_K, INT_W2, INT_W3 = 128 * 64, 64, 1024
X_ROWS = {V5_THREATS: 59808, V5_PAIRS: 96 * 95 // 2, V5_HM: 10}


def x_flags_rows(flags):
    return sum(X_ROWS[f] for f in X_ROWS if flags & f)


def x_flags(sets):
    """'threats,pairs,hm' -> (version 5 flag bits, number of extra rows)."""
    names = {"threats": V5_THREATS, "pairs": V5_PAIRS, "hm": V5_HM}
    flags = sum(f for n, f in names.items() if n in sets.split(","))
    return flags, sum(X_ROWS[f] for f in X_ROWS if flags & f)


def export_layered(path, ft_w, ft_b, l1_w, l1_b, l2_w, l2_b, l3_w, l3_b, inputs=PLAIN, ft8=False, x_w=None, xflags=0, l1s=True, dual=False, int_heads=False, mat_w=None, direct_w=None):
    """Version 5 (see src/nnue.rs; version 4 with l1s=False and nothing
    else): optional 8-bit feature weights (ft8: train with them clipped to
    +-127/QA, bullet ft8=1), extra inputs (x_w [x rows][H], 8-bit, xflags:
    the sets) and a weight scale per L1 output (l1s: 127 / its largest
    weight; else 64 for all). Returns the quantised tuple (qw, qb, q1, l1_b,
    l2_w, l2_b, l3_w, l3_b, L1 multipliers) int_eval_layered takes. Shapes:
    ft_w [inputs.size][H], ft_b [H], l1_w [B][L1][H] (side to move's
    pairwise half first), l1_b [B][L1], l2_w [B][L2][L1], l2_b [B][L2],
    l3_w [B][L2], l3_b [B]. dual (V5_DUAL): l2_w [B][L2][2 L1] and l3_w
    [B][2 L1 + 2 L2] (squared and plain copies of each layer; the output reads
    both layers, plus the last L1 output unclipped). mat_w [768][B] (V5_MAT):
    each piece-square input's value straight to the score. direct_w [B][L1]
    (V5_DIRECT, plain heads): each unclipped L1 output's weight straight to it."""
    qi16 = lambda a, sc: np.clip(np.round(np.asarray(a, dtype=np.float64) * sc), -32768, 32767).astype("<i2")
    qw, qb = qi16(ft_w, QA), qi16(ft_b, QA)
    if ft8:
        over = int((np.abs(qw.astype(np.int32)) > 127).sum())
        if over:
            print(f"export: {over} feature weights outside +-127 clamped (train with ft8=1)")
        qw = np.clip(qw, -127, 127).astype("i1")
    w1 = np.asarray(l1_w, dtype=np.float64)
    if l1s:
        top = np.abs(w1).max(axis=2)
        sc = np.where(top > 0, 127 / np.maximum(top, 1e-30), QL1)  # [B][L1]
        q1 = np.clip(np.round(w1 * sc[:, :, None]), -127, 127).astype("i1")
        mult = (512.0 / (QA * QA * sc)).astype("<f4")
    else:
        q1 = np.clip(np.round(w1 * QL1), -128, 127).astype("i1")
        mult = np.full(q1.shape[:2], L1_SCALE, dtype="<f4")
    f = lambda a: np.ascontiguousarray(np.asarray(a, dtype="<f4"))
    q = (qw, qb, q1, f(l1_b), f(l2_w), f(l2_b), f(l3_w), f(l3_b), mult)
    hidden, buckets = qw.shape[1], q[7].shape[0]
    l1 = q1.shape[1]
    assert qw.shape[0] == inputs.size and q1.shape == (buckets, l1, hidden) and l1 in (16, 32)
    l2_in, l3_in = (2 * l1, 2 * l1 + 2 * L2) if dual else (l1, L2)
    assert q[4].shape == (buckets, L2, l2_in) and q[6].shape == (buckets, l3_in), (q[4].shape, q[6].shape)
    qx = None
    if xflags:
        qx = np.round(np.asarray(x_w, dtype=np.float64) * QA)
        over = int((np.abs(qx) > 127).sum())
        if over:
            print(f"export: {over} extra-input weights outside +-127 clamped")
        qx = np.clip(qx, -127, 127).astype("i1")
        assert qx.shape == (x_flags_rows(xflags), hidden), qx.shape
    assert not int_heads or (dual and l1s), "integer heads need dual heads and per-output L1 scales"
    flags = (V5_FT8 if ft8 else 0) | xflags | (V5_L1S if l1s else 0) | (V5_DUAL if dual else 0) | (V5_INT if int_heads else 0) | (V5_MAT if mat_w is not None else 0) | (V5_DIRECT if direct_w is not None else 0) | (V5_BANDS if inputs.bands > 1 else 0)
    with open(path + ".tmp", "wb") as fh:
        fh.write(b"HDXN" + struct.pack("<IIIII", 5 if flags else 4, hidden, buckets, int(inputs.mirror), inputs.k))
        fh.write(inputs.layout.astype(np.uint8).tobytes())
        fh.write(struct.pack("<II", l1, L2))
        if flags:
            fh.write(struct.pack("<II", flags, 0))
        if int_heads:
            # ft weights, ft bias, extra rows, L1 weights; then the integer heads.
            fh.write(np.ascontiguousarray(q[0]).tobytes())
            fh.write(np.ascontiguousarray(q[1]).tobytes())
            if qx is not None:
                fh.write(np.ascontiguousarray(qx).tobytes())
            fh.write(np.ascontiguousarray(q[2]).tobytes())
            m64 = np.asarray(mult, dtype=np.float64)
            r = lambda a: np.round(np.asarray(a, dtype=np.float64))
            fh.write(r(m64 * INT_K * 65536).astype("<i4").tobytes())                                  # M [B][L1]
            fh.write(r(np.asarray(l1_b, dtype=np.float64) * INT_K * 65536).astype("<i4").tobytes())   # C [B][L1]
            w2 = r(np.asarray(l2_w, dtype=np.float64) * INT_W2)
            w3 = r(np.asarray(l3_w, dtype=np.float64) * INT_W3)
            print(f"export: integer heads, {int((np.abs(w2) > 127).sum())} L2 weights and {int((np.abs(w3) > 32767).sum())} output weights clipped")
            fh.write(np.clip(w2, -127, 127).astype("i1").tobytes())                                     # [B][L2][2 L1]
            fh.write(r(np.asarray(l2_b, dtype=np.float64) * INT_K).astype("<i4").tobytes())           # [B][L2]
            fh.write(np.clip(w3, -32767, 32767).astype("<i2").tobytes())                                # [B][2 L1 + 2 L2]
            fh.write(r(np.asarray(l3_b, dtype=np.float64) * 128 * INT_W3).astype("<i4").tobytes())    # [B]
        else:
            for i, a in enumerate(q[:8]):
                fh.write(np.ascontiguousarray(a).tobytes())
                if i == 1 and qx is not None:
                    fh.write(np.ascontiguousarray(qx).tobytes())
                if i == 3 and l1s:
                    fh.write(np.ascontiguousarray(mult).tobytes())
        if direct_w is not None:
            assert not dual and np.shape(direct_w) == (buckets, l1), np.shape(direct_w)
            fh.write(f(direct_w).tobytes())
        if mat_w is not None:
            assert np.shape(mat_w) == (768, buckets), np.shape(mat_w)
            fh.write(np.ascontiguousarray(np.round(np.asarray(mat_w, dtype=np.float64) * SCALE * 32)).astype("<i4").tobytes())
    os.replace(path + ".tmp", path)
    return q


def load_layered(path):
    """A version 4 or 5 file -> (inputs, the quantised tuple export_layered returns)."""
    b = open(path, "rb").read()
    version = struct.unpack("<I", b[4:8])[0]
    assert b[:4] == b"HDXN" and version in (4, 5), "not a layered (version 4/5) net"
    hidden, buckets, flags, k = struct.unpack("<IIII", b[8:24])
    layout = np.frombuffer(b[24:88], dtype=np.uint8).astype(np.int64)
    mirror = bool(flags & 1)
    inputs = next((i for i in INPUT_SETS.values() if i.mirror == mirror and np.array_equal(i.layout, layout)), None) or Inputs("file", mirror, layout)
    at = 96
    ft8, xrows, l1s = False, 0, False
    if version == 5:
        flags = struct.unpack("<I", b[96:100])[0]
        assert flags & ~(V5_FT8 | V5_THREATS | V5_PAIRS | V5_HM | V5_L1S) == 0, f"unsupported flags {flags:#x}"
        ft8, xrows, l1s, at = bool(flags & V5_FT8), x_flags_rows(flags), bool(flags & V5_L1S), 104
    def take(dtype, n):
        nonlocal at
        a = np.frombuffer(b, dtype=dtype, count=n, offset=at)
        at += a.nbytes
        return a
    qw = take("i1" if ft8 else "<i2", inputs.size * hidden).reshape(inputs.size, hidden)
    qb = take("<i2", hidden)
    take("i1", xrows * hidden)  # extra inputs' rows (not evaluated here)
    l1 = struct.unpack("<I", b[88:92])[0]
    q1 = take("i1", buckets * l1 * hidden).reshape(buckets, l1, hidden)
    l1_b = take("<f4", buckets * l1).reshape(buckets, l1)
    mult = take("<f4", buckets * l1).reshape(buckets, l1) if l1s else np.full((buckets, l1), L1_SCALE, dtype="<f4")
    l2_w = take("<f4", buckets * L2 * l1).reshape(buckets, L2, l1)
    l2_b = take("<f4", buckets * L2).reshape(buckets, L2)
    l3_w = take("<f4", buckets * L2).reshape(buckets, L2)
    l3_b = take("<f4", buckets)
    assert at == len(b)
    return inputs, (qw, qb, q1, l1_b, l2_w, l2_b, l3_w, l3_b, mult)


def int_eval_layered(q, batch, inputs=PLAIN):
    """The engine's version 4/5 evaluation, bit for bit (f32, sums in the
    engine's order, no fused multiply-add). Changed 2026-12-03: the output
    sum is a tree; 2026-12-07: pairwise products rounded, L1 multipliers per
    output. Check files written before a change need rewriting
    (train/recheck.py)."""
    qw, qb = (np.asarray(x, dtype=np.int64) for x in q[:2])
    q1 = np.asarray(q[2], dtype=np.int64)
    l1_b, l2_w, l2_b, l3_w, l3_b = q[3:8]
    mult = q[8] if len(q) > 8 else np.full(l1_b.shape, L1_SCALE, dtype=np.float32)
    hidden, half, n = qw.shape[1], qw.shape[1] // 2, len(batch)
    rows, f_us, f_them = features(batch, inputs)
    acc_us, acc_them = np.tile(qb, (n, 1)), np.tile(qb, (n, 1))
    np.add.at(acc_us, rows, qw[f_us])
    np.add.at(acc_them, rows, qw[f_them])
    pair = lambda a: (np.clip(a[:, :half], 0, QA) * np.clip(a[:, half:], 0, QA) + 256) >> 9
    s = np.concatenate([pair(acc_us), pair(acc_them)], axis=1)  # [n][H]
    b = buckets(batch, len(l3_b))
    z1 = np.einsum("ni,nji->nj", s, q1[b])  # exact integers
    c1 = np.clip(z1.astype(np.float32) * mult[b] + l1_b[b], np.float32(0), np.float32(1))
    h1 = c1 * c1
    t = np.empty((n, L2), dtype=np.float32)
    for k in range(L2):
        z = l2_b[b, k].copy()
        for j in range(l2_w.shape[2]):
            z = z + h1[:, j] * l2_w[b, k, j]
        c = np.clip(z, np.float32(0), np.float32(1))
        t[:, k] = (c * c) * l3_w[b, k]
    w = L2 // 2  # summed as a tree, as the engine does (halves added lane by lane)
    while w >= 1:
        t = t[:, :w] + t[:, w : 2 * w]
        w //= 2
    out = l3_b[b] + t[:, 0]
    return np.trunc(out * np.float32(SCALE)).astype(np.int64)


def _tdiv(a, b):
    """Integer division truncating toward zero, like Rust's i32 `/`."""
    return np.where(a < 0, -((-a) // b), a // b)


def int_eval(q, batch, inputs=PLAIN):
    """The engine's evaluation (centipawns, side to move) for each record."""
    qw, qb, qo, qob = (np.asarray(x, dtype=np.int64) for x in q)
    hidden = qw.shape[1]
    n = len(batch)
    rows, f_us, f_them = features(batch, inputs)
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


def write_check(path, q, batch, inputs=PLAIN):
    """`fen;eval` lines for `ironrook checknet`."""
    evals = int_eval_layered(q, batch, inputs) if len(q) >= 8 else int_eval(q, batch, inputs)
    with open(path, "w") as f:
        for rec, e in zip(batch, evals):
            f.write(f"{fen(rec)};{int(e)}\n")
