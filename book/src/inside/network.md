# The network

IronRook evaluates a position with a neural network of the NNUE kind
("efficiently updatable neural network"). The idea, from computer shogi and
now used by every strong chess engine, is to keep the network's first and by
far largest layer up to date incrementally: a move changes only a few inputs,
so the search adjusts a running sum instead of recomputing the layer. The
rest of the network is small enough to compute in full for every position.

This page describes the current network, TR2-1024. The code is in
`src/nnue.rs` and `src/threats.rs`.

## Inputs

The network sees the position twice: once from White's point of view and once
from Black's (each called a perspective). From Black's side the board is
flipped vertically and the colours swapped, so each perspective sees "my
pieces" and "their pieces".

**Pieces on squares.** One input for each combination of piece colour
(relative to the perspective), piece type and square: 768 in all. The input
is 1 when that piece stands there.

**King buckets.** Where your own king stands changes what everything else
means, so the first layer has 16 separate sets of weights, chosen by that
king's square. When the king is on the right half of the board (files e to h)
the board is also mirrored left to right, so a king on g1 uses the same
weights as one on b1. Seen from the perspective's own side, the 16 buckets
cover the board like this:

<table class="board-grid">
<tr><th>8</th><td>14</td><td>14</td><td>15</td><td>15</td><td>15</td><td>15</td><td>14</td><td>14</td></tr>
<tr><th>7</th><td>14</td><td>14</td><td>15</td><td>15</td><td>15</td><td>15</td><td>14</td><td>14</td></tr>
<tr><th>6</th><td>12</td><td>12</td><td>13</td><td>13</td><td>13</td><td>13</td><td>12</td><td>12</td></tr>
<tr><th>5</th><td>12</td><td>12</td><td>13</td><td>13</td><td>13</td><td>13</td><td>12</td><td>12</td></tr>
<tr><th>4</th><td>10</td><td>10</td><td>11</td><td>11</td><td>11</td><td>11</td><td>10</td><td>10</td></tr>
<tr><th>3</th><td>8</td><td>8</td><td>9</td><td>9</td><td>9</td><td>9</td><td>8</td><td>8</td></tr>
<tr><th>2</th><td>4</td><td>5</td><td>6</td><td>7</td><td>7</td><td>6</td><td>5</td><td>4</td></tr>
<tr><th>1</th><td>0</td><td>1</td><td>2</td><td>3</td><td>3</td><td>2</td><td>1</td><td>0</td></tr>
<tr><th></th><th>a</th><th>b</th><th>c</th><th>d</th><th>e</th><th>f</th><th>g</th><th>h</th></tr>
</table>

The king spends most of the game on its first two ranks, so those squares
each get their own bucket; further up the board, squares share. The
[Learn page](https://ironrook.dev/learn) on the website has an interactive
version.

**Threats.** One input for each "piece A on square s attacks piece V on
square t", for these pairs: pawns attacking knights and rooks; knights and
queens attacking pawns, knights, bishops, rooks and queens; bishops and rooks
attacking pawns, knights, bishops and rooks. Sliding pieces see only the first
piece along each line. Kings are left out on both sides. That's 59,808
inputs. They tell the network directly what's hanging and what's defended,
which a network made only of piece-square inputs has to work out indirectly.
The choice of pairs is the same as in Stockfish's 2026 networks; the
numbering and the code are IronRook's own.

**Pawn pairs.** One input for each pair of pawns (of either colour) on the
same or neighbouring files: 4,560 inputs, which describe the pawn structure.

**The fifty-move counter.** Ten inputs, one per ten half-moves, so the network
can learn how a long run of moves without progress changes a position's
value.

## Layers

1. **The feature transformer.** Each active input adds its weight vector to
   a 1024-wide sum per perspective (the accumulator). The piece-square
   weights are 16-bit; the threat, pawn-pair and fifty-move rows are 8-bit
   and are added to the same sum.
2. **Pairwise products.** Each perspective's 1024 values are clipped to 0–255
   and multiplied in pairs, the first half by the second half, giving 512
   values between 0 and 127. Both perspectives together, side to move first,
   make 1024 bytes.
3. **16 neurons**, with 8-bit weights, computed in integers.
4. **32 neurons**, then **1 output**, in 32-bit floating point. The activation
   after each of these layers clips to 0–1 and squares the result.

Layers 3 and 4 have 8 separate sets of weights, chosen by how many pieces are
on the board, because what an advantage is worth changes as pieces come off.

The floating-point layers add their terms in a fixed order without fused
multiply-add, so the engine can reproduce the trainer's own calculation. For
networks with only piece-square inputs the two agree bit for bit; for threat
networks the engine is compared with the trainer's weights over thousands of
positions. No network is used before passing that check (see
[Data and training](../TRAINING.md)).

## Keeping the accumulators up to date

For networks with only piece-square inputs, each move updates both
perspectives' sums as it's made: remove the moved piece's weights from its old
square, add them on the new one, remove any captured piece. When a king moves
into another bucket, or across the middle of the board, that perspective's sum
is rebuilt; a cache of recent rebuilds per bucket (a "Finny table") makes that
cheaper.

With threat inputs a move can change many inputs: the moved piece's own
threats, the threats onto its old and new squares, and those of any slider
whose line it opens or blocks. Most positions the search creates are never
evaluated, so for these networks the work is lazy. Making a move only records
what changed. When a position is evaluated, the engine walks back to the
nearest ancestor whose sums are up to date and brings them forward one move
at a time, applying each move's piece and threat changes in a single pass. A
special build (`--features verify-acc`) checks every one of these updates
against a full rebuild.

## Speed

The hot loops have versions for AVX-512 (with VNNI), AVX2 and ARM NEON, and
each network width (256, 512, 768, 1024) gets its own compiled code. On a
single thread the engine evaluates at about 80–90% of Stockfish 19's speed
per node; that and the size of the search tree are what the project measures
against.

## Other shapes

The code and the trainer also support 32 king buckets, 32 neurons in the
first small layer, a "dual head" variant and an all-integer version of the
small layers. A network of that shape has been trained; it was a little
faster to a given depth but weaker than the network of the time (TF16), so it
isn't used. Larger shapes
need more data, and the project's data keeps growing.
