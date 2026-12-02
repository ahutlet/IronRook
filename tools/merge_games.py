"""Joins games files (ironrook datagen format=games) into one, keeping only
whole games from each: a file copied while it was being written (a cloud
chunk, a VM file mid-game) can end in a partial game, and a plain `cat`
would then misread everything after it.

    python3 tools/merge_games.py out.games a.games b.games ...

Then `ironrook unpack out.games out.bin`, which also drops exact
duplicate games across all the inputs.
"""

import os
import sys

HEAD = 34  # bytes before a game's moves; moves are 4 bytes each, count at [32:34]


def whole_prefix(b):
    i = 0
    while i + HEAD <= len(b):
        e = i + HEAD + 4 * int.from_bytes(b[i + 32 : i + 34], "little")
        if e > len(b):
            break
        i = e
    return i


def main():
    out, inputs = sys.argv[1], sys.argv[2:]
    total = 0
    with open(out + ".tmp", "wb") as f:
        for p in inputs:
            b = open(p, "rb").read()
            n = whole_prefix(b)
            f.write(b[:n])
            total += n
            print(f"{p}: {len(b)} bytes, {n} kept ({len(b) - n} cut)")
    assert os.path.getsize(out + ".tmp") == total
    os.replace(out + ".tmp", out)
    print(f"{out}: {total} bytes from {len(inputs)} files")


if __name__ == "__main__":
    main()
