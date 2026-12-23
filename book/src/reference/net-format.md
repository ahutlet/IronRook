# Net file format

IronRook's network files (`.nnue`) are its own format; they are written by
`train/from_bullet.py` from the trainer's checkpoints and read by
`Network::from_bytes` in `src/nnue.rs`. Everything is little-endian. Every
build of the engine reads every version.

## Header

| Offset | Size | Field | Versions |
|---|---|---|---|
| 0 | 4 | `HDXN`, the magic | all |
| 4 | u32 | version: 1 to 5 | all |
| 8 | u32 | H, the width of the first layer per perspective: 256, 512, 768 or 1024 | all |
| 12 | u32 | output buckets (version 1: reserved, one bucket) | all |
| 16 | u32 | flags: bit 0 = mirror the board left-right when the perspective's king is on files e to h | 3+ |
| 20 | u32 | K, the number of king buckets (16 or 32) | 3+ |
| 24 | 64 bytes | the king bucket of each square, relative to the perspective | 3+ |
| 88 | u32 | L1, the first small layer (16 or 32) | 4+ |
| 92 | u32 | L2, the second small layer (32) | 4+ |
| 96 | u32 | version 5 flags (below) | 5 |
| 100 | u32 | reserved | 5 |

Versions 1 and 2 end the header at offset 16, version 3 at 88, version 4 at
96 and version 5 at 104.

## Version 5 flags

| Bit | Name | Meaning |
|---|---|---|
| 1 | FT8 | piece-square weights are 8-bit instead of 16-bit |
| 2 | THREATS | threat inputs (59,808 rows) |
| 4 | PAIRS | pawn-pair inputs (4,560 rows) |
| 8 | HM | fifty-move-counter inputs (10 rows) |
| 16 | L1S | each L1 output has its own weight scale |
| 32 | DUAL | dual heads: the later layers read both squared and plain copies of the earlier outputs |
| 64 | INT | the small layers in integers (needs DUAL and L1S) |
| 128 | MAT | a material output: each piece-square input has a value per output bucket that goes straight to the score |
| 256 | DIRECT | a direct output: each L1 output, unclipped, also goes straight to the score (not with DUAL) |
| 512 | BANDS | the king buckets come four times over, one set for each band of the opponent's non-pawn material (minor 3, rook 5, queen 9: below 6, below 14, below 25, and more); K counts all of them (needs extra inputs, not with MAT) |

TF16-1024 has THREATS, PAIRS, HM and L1S (flags = 30), with H = 1024, K = 16,
mirroring, L1 = 16, L2 = 32 and 8 output buckets.

## Versions 1 to 3: one output layer

After the header:

1. feature-transformer weights, `[K × 768][H]` i16;
2. feature-transformer biases, `[H]` i16;
3. output weights, `[buckets][2H]` i16, side to move's half first;
4. output biases, `[buckets]` i16.

The evaluation is `(Σ screlu(acc) · w / QA + bias) · SCALE / (QA · QB)`, with
screlu the square of the accumulator clipped to 0..QA.

## Versions 4 and 5: the layered network

After the header:

1. feature-transformer weights, `[K × 768][H]`: i16, or i8 with FT8;
2. feature-transformer biases, `[H]` i16;
3. version 5 with extra inputs: their rows, `[rows][H]` i8, threats first,
   then pawn pairs, then the fifty-move buckets;
4. L1 weights, `[buckets][L1][H]` i8.

Then, for the floating-point heads:

5. L1 biases, `[buckets][L1]` f32;
6. with L1S: L1 scales, `[buckets][L1]` f32;
7. L2 weights, `[buckets][L2][L2 inputs]` f32;
8. L2 biases, `[buckets][L2]` f32;
9. output weights, `[buckets][output inputs]` f32;
10. output biases, `[buckets]` f32.
11. with DIRECT: the direct output's weights, `[buckets][L1]` f32;
12. with MAT, last: the material output's values, `[768][buckets]` i32, in
    1/32 centipawns.

L2 reads L1 outputs (2 × L1 with DUAL); the output reads L2's 32 (with DUAL,
both layers' squared and plain copies, 2 × L1 + 2 × L2).

With INT the heads are integers instead: L1 multipliers and offsets
(`[buckets][L1]` i32 each), L2 weights i8 and biases i32, output weights i16
and biases i32.

## How an evaluation is computed

Each perspective's accumulator is clipped to 0..255 and its two halves are
multiplied element by element, `(a[i] · a[i + H/2] + 256) >> 9`, giving H/2
values of 0..127. The side to move's comes first. L1 sums those times its
8-bit weights in integers; from there the float heads compute in f32, adding
terms in a fixed order without fused multiply-add (so a numpy reimplementation
in the exporter reproduces it exactly), with an activation that clips to 0..1
and squares after L1 and L2. The output times a fixed scale is the evaluation
in centipawns.

The output bucket is `min((pieces − 2) × buckets / 31, buckets − 1)`, counting
both kings.
