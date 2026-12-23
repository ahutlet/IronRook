"""Turns a checkpoint of the bullet trainer (bullet/, f32 save format) into an
engine net (version 4, 16 mirrored king buckets) with our own exporter, and
checks it:

- the float loss on validation records (a wrong weight layout gives a loss
  several times our trainer's, ~0.008-0.009 on G1's val.bin);
- bullet's raw outputs for three FENs (`raw <fen> <value>` lines from its
  log, `--raw`) against the float net here;
- a .check file next to the net for `ironrook checknet` (engine vs
  this exporter, bit for bit).

    python train/from_bullet.py runs/BG1-512/BG1-512-70 nets/BG1-512.nnue --val data/g1/val.bin --raw logs/bullet-BG1-512.log
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ironrook  # noqa: E402

B = 8


def read_checkpoint(path, inputs, xrows=0, l1=ironrook.L1, dual=False):
    """(H, weights) of a checkpoint; with extra inputs (bullet's threats
    trainer) their rows [xrows][H] follow the feature bias and come last here,
    then the material output's values [768][B] and the direct output's
    weights [B][l1] (each None without mat=1, direct=1)."""
    raw = np.fromfile(os.path.join(path, "quantised.bin"), dtype="<f4")
    K = inputs.size
    l2_in, l3_in = (2 * l1, 2 * l1 + 2 * ironrook.L2) if dual else (l1, ironrook.L2)
    fixed = B * l1 + B * ironrook.L2 * l2_in + B * ironrook.L2 + B * l3_in + B
    H = (len(raw) - fixed) // (K + 1 + xrows + B * l1)
    used = K * H + H + xrows * H + B * l1 * H + fixed
    left = len(raw) - used if xrows else 0
    mat = left >= 768 * B
    direct = left - (768 * B if mat else 0) >= B * l1
    used += (768 * B if mat else 0) + (B * l1 if direct else 0)
    # quantised.bin is padded to a multiple of 64 bytes (with filler bytes, not zeros).
    assert 0 <= len(raw) - used < 16, f"unexpected size: {len(raw)} floats, H={H}"
    at = 0

    def take(*shape):
        nonlocal at
        n = int(np.prod(shape))
        a = raw[at : at + n].reshape(shape)
        at += n
        return a

    ft_w = take(K, H)
    ft_b = take(H)
    x_w = take(xrows, H) if xrows else None
    l1_w = take(B, l1, H)
    l1_b = take(B, l1)
    l2_w = take(B, ironrook.L2, l2_in)
    l2_b = take(B, ironrook.L2)
    l3_w = take(B, l3_in)
    l3_b = take(B)
    if xrows:
        return H, (ft_w, ft_b, l1_w, l1_b, l2_w, l2_b, l3_w, l3_b, x_w, take(768, B) if mat else None, take(B, l1) if direct else None)
    return H, (ft_w, ft_b, l1_w, l1_b, l2_w, l2_b, l3_w, l3_b)


def float_eval(w, batch, inputs, chunk=2048):
    """The net's raw output (x 400 = centipawns), side to move's view."""
    if len(batch) > chunk:
        return np.concatenate([float_eval(w, batch[i : i + chunk], inputs) for i in range(0, len(batch), chunk)])
    ft_w, ft_b, l1_w, l1_b, l2_w, l2_b, l3_w, l3_b = w
    H = ft_b.shape[0]
    h = H // 2
    batch = np.asarray(batch)
    rows, f_us, f_them = ironrook.features(batch, inputs)
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    acc_us = np.add.reduceat(ft_w[f_us], starts) + ft_b
    acc_them = np.add.reduceat(ft_w[f_them], starts) + ft_b
    a, b = np.clip(acc_us, 0, 1), np.clip(acc_them, 0, 1)
    x = np.concatenate([a[:, :h] * a[:, h:], b[:, :h] * b[:, h:]], axis=1)
    bk = ironrook.buckets(batch, B)
    out = np.zeros(len(batch))
    for k in np.unique(bk):
        i = bk == k
        y1 = np.clip(x[i] @ l1_w[k].T + l1_b[k], 0, 1) ** 2
        y2 = np.clip(y1 @ l2_w[k].T + l2_b[k], 0, 1) ** 2
        out[i] = y2 @ l3_w[k] + l3_b[k]
    return out


def record_from_fen(fen):
    rec = np.zeros(1, dtype=ironrook.RECORD)
    board, stm = fen.split()[:2]
    squares = {}
    for r, line in enumerate(board.split("/")):
        f = 0
        for ch in line:
            if ch.isdigit():
                f += int(ch)
            else:
                squares[(7 - r) * 8 + f] = (ironrook.PIECE_CHARS.index(ch.upper()), 0 if ch.isupper() else 1)
                f += 1
    occ = 0
    pieces = np.zeros(16, dtype=np.uint8)
    for i, sq in enumerate(sorted(squares)):
        occ |= 1 << sq
        t, c = squares[sq]
        pieces[i // 2] |= (t | (c << 3)) << (4 * (i % 2))
    rec["occ"], rec["pieces"][0], rec["stm"] = occ, pieces, 0 if stm == "w" else 1
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--val", default="data/g1/val.bin")
    ap.add_argument("--val-n", type=int, default=50_000)
    ap.add_argument("--wdl", type=float, default=0.25)
    ap.add_argument("--raw", help="bullet's log, for its `raw <fen> <value>` lines")
    ap.add_argument("--ft8", action="store_true", help="write version 5 with 8-bit feature weights (train with bullet ft8=1)")
    ap.add_argument("--x", default="", help="extra inputs of a bullet `threats` checkpoint, e.g. threats,pairs,hm")
    ap.add_argument("--kb", type=int, default=16, choices=(16, 32), help="king buckets the net was trained with (bullet kb=)")
    ap.add_argument("--bands", action="store_true", help="king buckets per band of the opponent's material (bullet bands=1)")
    ap.add_argument("--l1", type=int, default=16, choices=(16, 32), help="first hidden layer size (bullet l1=)")
    ap.add_argument("--heads", default="plain", choices=("plain", "dual"), help="hidden layers' heads (bullet heads=)")
    ap.add_argument("--int-heads", action="store_true", help="write the dual heads as integers (net flag 64)")
    args = ap.parse_args()
    inputs = ironrook.INPUT_SETS[f"kb{args.kb}" + ("b4" if args.bands else "")]
    assert args.x or not args.bands, "material bands need extra inputs"
    if args.x:
        # Extra inputs: their features exist only in the engine (src/threats.rs),
        # so the float checks here are skipped; compare the engine's `eval`
        # with the `raw <fen> <value>` lines (x 400) of bullet's log instead.
        xflags, xrows = ironrook.x_flags(args.x)
        H, w = read_checkpoint(args.checkpoint, inputs, xrows, args.l1, args.heads == "dual")
        print(f"hidden {H}, extra rows {xrows}, |ft| max {np.abs(w[0]).max():.3f}, |x| max {np.abs(w[8]).max():.3f}, |l1| max {np.abs(w[2]).max():.3f}")
        ironrook.export_layered(args.out, *w[:8], inputs, ft8=args.ft8, x_w=w[8], xflags=xflags, dual=args.heads == "dual", int_heads=args.int_heads, mat_w=w[9], direct_w=w[10])
        if w[9] is not None:
            # What a piece adds: its own side's value less what the other side's view gives it, over the squares.
            v = 200 * (w[9][:384] - w[9][384:]).reshape(6, 64, B)[:, 8:56].mean(axis=1)
            for p, row in zip("PNBRQ", v):
                print(f"material output {p}: " + " ".join(f"{x:5.0f}" for x in row) + "  (cp by output bucket, few pieces to many)")
        print(f"wrote {args.out}")
        return
    H, w = read_checkpoint(args.checkpoint, inputs, 0, args.l1)
    print(f"hidden {H}, |ft| max {np.abs(w[0]).max():.3f}, |l1| max {np.abs(w[2]).max():.3f}")

    if args.raw:
        for line in open(args.raw):
            if line.startswith("raw "):
                parts = line.split()
                fen, theirs = " ".join(parts[1:-1]), float(parts[-1])
                ours = float(float_eval(w, record_from_fen(fen), inputs)[0])
                print(f"  {fen}: bullet {theirs:+.5f}, here {ours:+.5f} ({'ok' if abs(ours - theirs) < 1e-3 else 'MISMATCH'})")

    val = ironrook.load(args.val)
    val = val[: min(args.val_n, len(val))]
    p = 1 / (1 + np.exp(-float_eval(w, val, inputs)))
    loss = float(np.mean((p - ironrook.targets(val, args.wdl)) ** 2))
    print(f"float val loss {loss:.6f} on {len(val)} records (wdl {args.wdl})")

    q = ironrook.export_layered(args.out, *w, inputs, ft8=args.ft8)
    ironrook.write_check(args.out + ".check", q, np.asarray(ironrook.load(args.val)[:2000]), inputs)
    print(f"wrote {args.out} and {args.out}.check (run: ironrook checknet {args.out} {args.out}.check)")


if __name__ == "__main__":
    main()
