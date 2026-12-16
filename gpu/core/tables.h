// Read-only tables, built once on the host and handed to every thread
// (Metal: a constant buffer; CUDA: constant memory, under its 64 KB limit).
//
// Sliding attacks use obstruction differences (no magic tables): per square
// and line, the masks below it and above it on that line. A few integer
// operations instead of a lookup into an 800 KB table, which suits GPUs.
#pragma once
#include "defs.h"

struct LineMask {
    u64 lower, upper, line_ex;
};

struct Tables {
    u64 knight[64];
    u64 king[64];
    u64 pawn[2][64];
    LineMask lines[64][4];  // rank, file, diagonal, anti-diagonal
    u64 zobrist_piece[12][64];
    u64 zobrist_castle[16];
    u64 zobrist_ep[8];
    u64 zobrist_side;
    u8 castle_mask[64];
    // Threat inputs (src/threats.rs): see there for what each table means.
    u16 t_sq_base[16][64];
    u64 t_empty[16][64];
    u16 t_base[16][16][2];
    u16 t_tri[128];
    u8 t_pawn_sq[128];
    u64 t_pair_mask[64];
    u8 lmr[64][64];  // late-move reduction by depth and move number, in plies x 16
};

#define TB CSTC Tables &T

FN u64 line_attacks(TB, int sq, int dir, u64 occ) {
    CSTC LineMask &m = T.lines[sq][dir];
    u64 lower = m.lower & occ;
    u64 upper = m.upper & occ;
    u64 ms1b = ~(u64)0 << msb(lower | 1);
    u64 ls1b = upper & (~upper + 1);
    return m.line_ex & (2 * ls1b + ms1b);
}
FN u64 rook_attacks(TB, int sq, u64 occ) { return line_attacks(T, sq, 0, occ) | line_attacks(T, sq, 1, occ); }
FN u64 bishop_attacks(TB, int sq, u64 occ) { return line_attacks(T, sq, 2, occ) | line_attacks(T, sq, 3, occ); }
FN u64 queen_attacks(TB, int sq, u64 occ) { return rook_attacks(T, sq, occ) | bishop_attacks(T, sq, occ); }

// The whole line through two aligned squares, both included (0 if not aligned).
FN u64 line_through(TB, int a, int b) {
    if (rook_attacks(T, a, 0) & bit(b)) return (rook_attacks(T, a, 0) & rook_attacks(T, b, 0)) | bit(a) | bit(b);
    if (bishop_attacks(T, a, 0) & bit(b)) return (bishop_attacks(T, a, 0) & bishop_attacks(T, b, 0)) | bit(a) | bit(b);
    return 0;
}
// Squares strictly between two aligned squares (0 if not aligned).
FN u64 between(TB, int a, int b) {
    if (rook_attacks(T, a, 0) & bit(b)) return rook_attacks(T, a, bit(b)) & rook_attacks(T, b, bit(a));
    if (bishop_attacks(T, a, 0) & bit(b)) return bishop_attacks(T, a, bit(b)) & bishop_attacks(T, b, bit(a));
    return 0;
}

#if !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
// ---- host-side construction ----
#include <cmath>
#include <cstring>

static u64 tb_splitmix(u64 &s) {
    s += 0x9E3779B97F4A7C15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static u64 tb_slide(int sq, const int (*dirs)[2], int ndirs, u64 occ) {
    u64 a = 0;
    for (int d = 0; d < ndirs; d++) {
        int f = sq % 8, r = sq / 8;
        for (;;) {
            f += dirs[d][0];
            r += dirs[d][1];
            if (f < 0 || f > 7 || r < 0 || r > 7) break;
            a |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
        }
    }
    return a;
}

static void build_tables(Tables &T) {
    memset(&T, 0, sizeof T);
    for (int sq = 0; sq < 64; sq++) {
        int f = sq % 8, r = sq / 8;
        const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        const int kg[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
        for (int i = 0; i < 8; i++) {
            int nf = f + kn[i][0], nr = r + kn[i][1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) T.knight[sq] |= bit(nr * 8 + nf);
            nf = f + kg[i][0];
            nr = r + kg[i][1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) T.king[sq] |= bit(nr * 8 + nf);
        }
        if (r < 7) {
            if (f > 0) T.pawn[WHITE][sq] |= bit(sq + 7);
            if (f < 7) T.pawn[WHITE][sq] |= bit(sq + 9);
        }
        if (r > 0) {
            if (f > 0) T.pawn[BLACK][sq] |= bit(sq - 9);
            if (f < 7) T.pawn[BLACK][sq] |= bit(sq - 7);
        }
        // Lines: rank, file, diagonal (a1-h8), anti-diagonal (h1-a8).
        const int ld[4][2] = {{1, 0}, {0, 1}, {1, 1}, {-1, 1}};
        for (int d = 0; d < 4; d++) {
            u64 line = 0;
            for (int s = -1; s <= 1; s += 2) {
                int nf = f, nr = r;
                for (;;) {
                    nf += s * ld[d][0];
                    nr += s * ld[d][1];
                    if (nf < 0 || nf > 7 || nr < 0 || nr > 7) break;
                    line |= bit(nr * 8 + nf);
                }
            }
            T.lines[sq][d].line_ex = line;
            T.lines[sq][d].lower = line & (bit(sq) - 1);
            T.lines[sq][d].upper = line & ~(bit(sq) - 1) & ~bit(sq);
        }
    }
    // Zobrist keys exactly as src/position.rs makes them.
    u64 s = 0x4859504552444C58ull;
    for (int p = 0; p < 12; p++)
        for (int sq = 0; sq < 64; sq++) T.zobrist_piece[p][sq] = tb_splitmix(s);
    u64 rights[4];
    for (int i = 0; i < 4; i++) rights[i] = tb_splitmix(s);
    for (int c = 0; c < 16; c++)
        for (int i = 0; i < 4; i++)
            if (c & (1 << i)) T.zobrist_castle[c] ^= rights[i];
    for (int f = 0; f < 8; f++) T.zobrist_ep[f] = tb_splitmix(s);
    T.zobrist_side = tb_splitmix(s);
    // Castling rights kept when a move touches each square (WK 1, WQ 2, BK 4, BQ 8).
    for (int sq = 0; sq < 64; sq++) T.castle_mask[sq] = 15;
    T.castle_mask[0] = 15 & ~2;
    T.castle_mask[4] = 15 & ~3;
    T.castle_mask[7] = 15 & ~1;
    T.castle_mask[56] = 15 & ~8;
    T.castle_mask[60] = 15 & ~12;
    T.castle_mask[63] = 15 & ~4;

    // Threat inputs, as src/threats.rs `build`.
    const int rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const int classes[6] = {2, 5, 4, 4, 5, 0};
    auto cls = [](int a, int v) -> int {  // victim class, -1 if none
        if (a == PAWN) return v == KNIGHT ? 0 : v == ROOK ? 1 : -1;
        if ((a == KNIGHT || a == QUEEN) && v <= QUEEN) return v;
        if ((a == BISHOP || a == ROOK) && v <= ROOK) return v;
        return -1;
    };
    for (int a = 0; a < 16; a++)
        for (int v = 0; v < 16; v++) T.t_base[a][v][0] = T.t_base[a][v][1] = 0xFFFF;
    unsigned total = 0;
    for (int a = 0; a < 12; a++) {
        unsigned count = 0;
        for (int sq = 0; sq < 64; sq++) {
            T.t_sq_base[a][sq] = (u16)count;
            int pt = piece_type(a);
            if (pt == PAWN && !(sq >= 8 && sq < 56)) continue;
            u64 e = 0;
            if (pt == PAWN) e = T.pawn[piece_color(a)][sq];
            else if (pt == KNIGHT) e = T.knight[sq];
            else if (pt == BISHOP) e = tb_slide(sq, bd, 4, 0);
            else if (pt == ROOK) e = tb_slide(sq, rd, 4, 0);
            else if (pt == QUEEN) e = tb_slide(sq, bd, 4, 0) | tb_slide(sq, rd, 4, 0);
            T.t_empty[a][sq] = e;
            count += (unsigned)__builtin_popcountll(e);
        }
        int kinds = classes[piece_type(a)];
        for (int v = 0; v < 12; v++) {
            int k = cls(piece_type(a), piece_type(v));
            if (k < 0) continue;
            u16 row = (u16)(total + (unsigned)(k + piece_color(v) * kinds) * count);
            T.t_base[a][v][0] = row;
            T.t_base[a][v][1] = piece_type(a) == piece_type(v) ? 0xFFFF : row;
        }
        total += 2 * kinds * count;
    }
    for (int sq = 0; sq < 64; sq++) {
        int f = sq % 8;
        u64 files = 0;
        for (int ff = f - 1; ff <= f + 1; ff++)
            if (ff >= 0 && ff < 8)
                for (int r = 1; r < 7; r++) files |= bit(r * 8 + ff);
        T.t_pair_mask[sq] = files & ~bit(sq);
    }
    for (int h = 0; h < 128; h++) T.t_tri[h] = (u16)(h * (h > 0 ? h - 1 : 0) / 2);
    for (int i = 0; i < 128; i++) T.t_pawn_sq[i] = (u8)(((48 * (i >> 6) + (i & 63)) - 8) & 127);
    (void)total;
    // Late-move reductions: 1.03 + ln(depth) ln(moves) / 2.43 (the engine's LmrBase / LmrDiv), x16.
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++) {
            double r = (d && m) ? 1.03 + std::log((double)d) * std::log((double)m) / 2.43 : 0.0;
            T.lmr[d][m] = (u8)(r * 16 > 255 ? 255 : r * 16);
        }
}
#endif
