#!/usr/bin/env python3
"""Give an 8-bit (version 5) net extra input rows, for speed and correctness
tests before a trained threat net exists.

    tools/net_add_extra.py in.nnue out.nnue threats,pairs,hm zero|random[:seed]

zero: the extra rows are all 0, so evaluations (and search trees) equal the
input net's, isolating the cost of the threat machinery. random: small
random rows (-8..8), so every row matters (for incremental-vs-scratch checks).
"""
import os
import struct
import sys

import numpy as np

THREAT_ROWS, PAIR_ROWS, HM_BUCKETS = 59808, 96 * 95 // 2, 10
BITS = {"threats": 2, "pairs": 4, "hm": 8}
HEADER_V5 = 16 + 8 + 64 + 8 + 8

def main(src, dst, blocks, fill):
    b = open(src, "rb").read()
    ver, hidden, buckets = struct.unpack("<III", b[4:16])
    flags = struct.unpack("<I", b[96:100])[0] if ver == 5 else 0
    if ver != 5 or flags != 1:
        sys.exit("expected a plain 8-bit version 5 net (tools/net_to_v5.py)")
    kb = struct.unpack("<I", b[20:24])[0]
    names = blocks.split(",")
    rows = sum({"threats": THREAT_ROWS, "pairs": PAIR_ROWS, "hm": HM_BUCKETS}[n] for n in names)
    for n in names:
        flags |= BITS[n]
    ft = kb * 768 * hidden + 2 * hidden
    if fill == "zero":
        extra = np.zeros(rows * hidden, dtype=np.int8)
    else:
        seed = int(fill.split(":")[1]) if ":" in fill else 1
        extra = np.random.default_rng(seed).integers(-8, 9, rows * hidden, dtype=np.int8)
    head = bytearray(b[:HEADER_V5])
    head[96:100] = struct.pack("<I", flags)
    with open(dst + ".part", "wb") as f:
        f.write(head)
        f.write(b[HEADER_V5:HEADER_V5 + ft])
        f.write(extra.tobytes())
        f.write(b[HEADER_V5 + ft:])
    os.replace(dst + ".part", dst)
    print(f"{dst}: flags {flags:#x}, {rows} extra rows ({fill})")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
