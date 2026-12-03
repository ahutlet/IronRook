"""Rewrites a layered net's check file with the current reference model.

    python train/recheck.py <net.nnue> <data.bin used last in training> <out.check> [--val 200000]

The positions are the first 2000 of the trainer's validation set (the last
--val records of the last data file), as train.py writes them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ironrook  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("net")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--val", type=int, default=200_000)
args = ap.parse_args()
inputs, q = ironrook.load_layered(args.net)
d = ironrook.load(args.data)
val = d[len(d) - args.val : len(d)][:2000]
ironrook.write_check(args.out + ".tmp", q, val, inputs)
os.replace(args.out + ".tmp", args.out)
print(f"wrote {args.out}: {len(val)} positions")
