#!/usr/bin/env python3
"""Rewrite a version-4 IronRook net as version 5 with 8-bit feature weights.

Weights outside [-127, 127] are clamped, so the result only matches the
original when the net was trained with its feature weights clipped to
+-127/255 (bullet: ft_clip); otherwise use it for speed tests.

    tools/net_to_v5.py in.nnue out.nnue
"""
import struct
import sys

import numpy as np

HEADER_V4 = 16 + 8 + 64 + 8
V5_FT8 = 1

def main(src, dst):
    b = open(src, "rb").read()
    if b[:4] != b"HDXN":
        sys.exit("not an IronRook net")
    ver, hidden, buckets = struct.unpack("<III", b[4:16])
    if ver != 4:
        sys.exit(f"expected version 4, got {ver}")
    kb = struct.unpack("<I", b[20:24])[0]
    n = kb * 768 * hidden
    at = HEADER_V4
    w = np.frombuffer(b[at:at + 2 * n], dtype="<i2")
    bias = b[at + 2 * n:at + 2 * n + 2 * hidden]
    rest = b[at + 2 * n + 2 * hidden:]
    over = int((np.abs(w.astype(np.int32)) > 127).sum())
    w8 = np.clip(w, -127, 127).astype(np.int8)
    head = bytearray(b[:HEADER_V4])
    head[4:8] = struct.pack("<I", 5)
    head += struct.pack("<II", V5_FT8, 0)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(w8.tobytes())
        f.write(bias)
        f.write(rest)
    import os
    os.replace(tmp, dst)
    print(f"{dst}: version 5, 8-bit feature weights; {over} of {n} ({100 * over / n:.3f}%) clamped")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
