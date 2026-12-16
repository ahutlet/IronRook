// The network, for TF16-shaped nets (version 5: hidden 1024, mirrored king
// buckets, threat + pawn-pair + fifty-move inputs, L1 16 with per-output
// scales, float L2 32 and output, 8 output buckets): the same arithmetic as
// src/nnue.rs and src/threats.rs, so scores are bit-exact.
//
// Work on the 1024 hidden lanes is split over `lanes` cooperating threads
// (`lane` is this thread's index): a GPU SIMD-group shares one game, each
// thread taking every lanes-th block of the accumulator. On the CPU, lanes = 1.
#pragma once
#include "board.h"

#define NN_H 1024
#define NN_HALF 512
#define NN_L1 16
#define NN_L2 32
#define NN_OB 8
#define NN_INPUTS 768
#define X_THREAT_ROWS 59808
#define X_PAIR_ROWS 4560
#define X_HM 10
#define X_NONE 0xFFFFu
#ifndef MAX_RECORDS
#define MAX_RECORDS 256
#endif

// Network constants (small; constant memory on GPUs).
struct NetConst {
    u8 layout[64];  // king bucket of each square, from the perspective's side
    u32 mirror;
    u32 rows;  // extra-input rows in all
    u32 pair_base, hm_base;
    u32 threats, pairs, hm;
    float l1_b[NN_OB][NN_L1];
    float l1_s[NN_OB][NN_L1];
    float l2_w[NN_OB][NN_L2][NN_L1];
    float l2_b[NN_OB][NN_L2];
    float l3_w[NN_OB][NN_L2];
    float l3_b[NN_OB];
};

// The large weight tables (device memory).
struct NetW {
    DEVC i16 *ft_w;  // [16 * 768][1024]
    DEVC i16 *ft_b;  // [1024]
    DEVC i8 *x_w;    // [rows][1024]
    DEVC i8 *l1_w;   // [8][16][1024]
};

#define NC CSTC NetConst &N

// Float steps exactly as written (no fused multiply-add anywhere).
#if defined(__CUDA_ARCH__)
FN float fmul(float a, float b) { return __fmul_rn(a, b); }
FN float fadd(float a, float b) { return __fadd_rn(a, b); }
#else
// Metal: `#pragma METAL fp contract(off)` in the kernel prelude; C++: -ffp-contract=off.
FN float fmul(float a, float b) { return a * b; }
FN float fadd(float a, float b) { return a + b; }
#endif

struct Orient {
    u32 base;  // the king bucket's first feature
    u32 flip;  // square xor: 56 for black's view, ^7 when mirrored
};

FN Orient orient_of(NC, int king_sq, int persp) {
    int vflip = persp == BLACK ? 56 : 0;
    int k = king_sq ^ vflip;
    bool mirrored = N.mirror && file_of(k) >= 4;
    Orient o;
    o.base = (u32)N.layout[k] * NN_INPUTS;
    o.flip = (u32)(vflip ^ (mirrored ? 7 : 0));
    return o;
}

FN u32 psq_feature(Orient o, int persp, int pc, int sq) {
    return o.base + (u32)(piece_color(pc) != persp) * 384 + (u32)piece_type(pc) * 64 + (u32)(sq ^ (int)o.flip);
}

FN int out_bucket(u64 occ) {
    int b = (popc(occ) - 2) * NN_OB / 31;
    return b < NN_OB - 1 ? b : NN_OB - 1;
}

FN int hm_bucket(int halfmove) { return halfmove / 10 < X_HM - 1 ? halfmove / 10 : X_HM - 1; }

// ---- extra inputs (src/threats.rs) ----
// A record: bits 0-5 from, 6-9 attacker piece, 10-15 to, 16-19 victim piece,
// 20 ADD, 21 PAIR. Seen from black, both colours swap (xor of each piece's
// bit 0); squares xor the orientation's flip.
#define REC_ADD (1u << 20)
#define REC_PAIR (1u << 21)

FN u32 rec_make(int a, int s, int to, int v, bool add, bool pair) {
    return (u32)s | ((u32)a << 6) | ((u32)to << 10) | ((u32)v << 16) | (add ? REC_ADD : 0u) | (pair ? REC_PAIR : 0u);
}

// The row of a record from `persp` with square flip `flip`, or X_NONE.
FN u32 rec_row(TB, NC, u32 rec, int persp, u32 flip) {
    int s = (int)((rec & 63) ^ flip);
    int to = (int)(((rec >> 10) & 63) ^ flip);
    int a = (int)((rec >> 6) & 15) ^ persp;
    int v = (int)((rec >> 16) & 15) ^ persp;
    if (rec & REC_PAIR) {
        if (!N.pairs) return X_NONE;
        int ia = 48 * (a & 1) + s - 8;
        int ib = 48 * (v & 1) + to - 8;
        int hi = ia > ib ? ia : ib, lo = ia > ib ? ib : ia;
        return N.pair_base + (u32)(hi * (hi - 1) / 2 + lo);
    }
    if (!N.threats) return X_NONE;
    u32 b = T.t_base[a][v][s < to ? 1 : 0];
    if (b == X_NONE) return X_NONE;
    return b + T.t_sq_base[a][s] + (u32)popc(T.t_empty[a][s] & (bit(to) - 1));
}

FN u64 victims_of(THR const u64 *pieces, int a) {
    if (a == PAWN) return pieces[KNIGHT] | pieces[ROOK];
    if (a == KNIGHT || a == QUEEN) return pieces[PAWN] | pieces[KNIGHT] | pieces[BISHOP] | pieces[ROOK] | pieces[QUEEN];
    if (a == BISHOP || a == ROOK) return pieces[PAWN] | pieces[KNIGHT] | pieces[BISHOP] | pieces[ROOK];
    return 0;
}

FN bool slider_threatens(int slider, int v) { return v < KING && (v != QUEEN || slider == QUEEN); }

FN u64 piece_attacks(TB, int pc, int s, u64 occ) {
    int pt = piece_type(pc);
    if (pt == PAWN) return T.pawn[piece_color(pc)][s];
    if (pt == KNIGHT) return T.knight[s];
    if (pt == BISHOP) return bishop_attacks(T, s, occ);
    if (pt == ROOK) return rook_attacks(T, s, occ);
    if (pt == QUEEN) return queen_attacks(T, s, occ);
    return 0;
}

// Every active extra-input row of `p` from `persp` (flip `flip`), the
// fifty-move row included. Returns the count.
FN int x_active(TB, NC, THR const Position &p, int persp, u32 flip, THR u16 *out) {
    int n = 0;
    u64 occ = occ_of(p);
    if (N.threats) {
        u64 b = occ & ~p.pieces[KING];
        while (b) {
            int s = pop_lsb(b);
            int pc = p.board[s];
            u64 targets = piece_attacks(T, pc, s, occ) & victims_of(p.pieces, piece_type(pc));
            while (targets) {
                int to = pop_lsb(targets);
                u32 r = rec_row(T, N, rec_make(pc, s, to, p.board[to], true, false), persp, flip);
                if (r != X_NONE) out[n++] = (u16)r;
            }
        }
    }
    if (N.pairs) {
        u64 pawns = p.pieces[PAWN];
        u64 b = pawns;
        while (b) {
            int s = pop_lsb(b);
            u64 partners = T.t_pair_mask[s] & pawns & ~((bit(s) << 1) - 1);
            while (partners) {
                int to = pop_lsb(partners);
                u32 r = rec_row(T, N, rec_make(p.board[s], s, to, p.board[to], true, true), persp, flip);
                if (r != X_NONE) out[n++] = (u16)r;
            }
        }
    }
    if (N.hm) out[n++] = (u16)(N.hm_base + (u32)hm_bucket(p.halfmove));
    return n;
}

// The board while a move is replayed piece by piece (Records::of_saved).
struct Scratch {
    u64 pieces[6];
    u64 colors[2];
    u8 board[64];
};

FN void sc_emit(TB, NC, THR const Scratch &b, int pc, int s, bool add, THR u32 *recs, THR int &n) {
    u64 occ = b.colors[0] | b.colors[1];
    int pt = piece_type(pc);
    if (N.pairs && pt == PAWN) {
        u64 partners = T.t_pair_mask[s] & b.pieces[PAWN];
        while (partners) {
            int to = pop_lsb(partners);
            if (n < MAX_RECORDS) recs[n++] = rec_make(pc, s, to, b.board[to], add, true);
        }
    }
    if (!N.threats) return;
    u64 diag = bishop_attacks(T, s, occ);
    u64 orth = rook_attacks(T, s, occ);
    u64 kings = b.pieces[KING];
    u64 sliders = (diag & (b.pieces[BISHOP] | b.pieces[QUEEN])) | (orth & (b.pieces[ROOK] | b.pieces[QUEEN]));
    while (sliders) {
        int x = pop_lsb(sliders);
        int sp = b.board[x];
        int st = piece_type(sp);
        u64 beyond = line_through(T, x, s) & ((bit(x) & diag) ? diag : orth) & occ & ~kings & ~bit(x);
        if (beyond) {
            int y = lsb(beyond);
            if (slider_threatens(st, piece_type(b.board[y])) && n < MAX_RECORDS) recs[n++] = rec_make(sp, x, y, b.board[y], !add, false);
        }
        if (slider_threatens(st, pt) && n < MAX_RECORDS) recs[n++] = rec_make(sp, x, s, pc, add, false);
    }
    if (pt == KING) return;
    u64 own = pt == PAWN ? T.pawn[piece_color(pc)][s] : pt == KNIGHT ? T.knight[s] : pt == BISHOP ? diag : pt == ROOK ? orth : (diag | orth);
    u64 targets = own & victims_of(b.pieces, pt);
    while (targets) {
        int to = pop_lsb(targets);
        if (n < MAX_RECORDS) recs[n++] = rec_make(pc, s, to, b.board[to], add, false);
    }
    u64 incoming = T.knight[s] & b.pieces[KNIGHT];
    if (pt == KNIGHT || pt == ROOK)
        incoming |= (T.pawn[BLACK][s] & b.pieces[PAWN] & b.colors[WHITE]) | (T.pawn[WHITE][s] & b.pieces[PAWN] & b.colors[BLACK]);
    while (incoming) {
        int x = pop_lsb(incoming);
        if (n < MAX_RECORDS) recs[n++] = rec_make(b.board[x], x, s, pc, add, false);
    }
}

FN int sc_remove(TB, NC, THR Scratch &b, int s, THR u32 *recs, THR int &n) {
    int pc = b.board[s];
    sc_emit(T, N, b, pc, s, false, recs, n);
    b.pieces[piece_type(pc)] ^= bit(s);
    b.colors[piece_color(pc)] ^= bit(s);
    b.board[s] = NO_PIECE;
    return pc;
}

FN void sc_put(TB, NC, THR Scratch &b, int s, int pc, THR u32 *recs, THR int &n) {
    b.pieces[piece_type(pc)] |= bit(s);
    b.colors[piece_color(pc)] |= bit(s);
    b.board[s] = (u8)pc;
    sc_emit(T, N, b, pc, s, true, recs, n);
}

// What move `m` (legal in `p`) changes in the extra inputs, as records.
FN int x_move_records(TB, NC, THR const Position &p, Move m, THR u32 *recs) {
    int n = 0;
    if (m == MOVE_NULL || !(N.threats || N.pairs)) return 0;
    Scratch b;
    for (int i = 0; i < 6; i++) b.pieces[i] = p.pieces[i];
    b.colors[0] = p.colors[0];
    b.colors[1] = p.colors[1];
    for (int i = 0; i < 64; i++) b.board[i] = p.board[i];
    int from = m_from(m), to = m_to(m), flag = m_flag(m);
    int pc = p.board[from];
    if (m_capture(m)) sc_remove(T, N, b, flag == F_EP ? to ^ 8 : to, recs, n);
    sc_remove(T, N, b, from, recs, n);
    sc_put(T, N, b, to, m_promo(m) ? make_piece(p.stm, m_promo_piece(m)) : pc, recs, n);
    if (flag == F_KCASTLE) {
        int r = sc_remove(T, N, b, to + 1, recs, n);
        sc_put(T, N, b, to - 1, r, recs, n);
    } else if (flag == F_QCASTLE) {
        int r = sc_remove(T, N, b, to - 2, recs, n);
        sc_put(T, N, b, to + 1, r, recs, n);
    }
    return n;
}

// ---- accumulators ----
// Accumulator memory is wherever the includer keeps it (ACC: default device).
#ifndef ACC
#define ACC DEV
#endif

// One perspective from scratch: bias + every piece-square row + every active
// extra row. `rows` is scratch room for the active rows.
FN void acc_refresh(TB, NC, NetW W, THR const Position &p, int persp, ACC i16 *acc, THR u16 *rows, int lane, int lanes) {
    Orient o = orient_of(N, king_sq(p, persp), persp);
    int nrows = x_active(T, N, p, persp, o.flip, rows);
    u64 occ = occ_of(p);
    for (int i = lane; i < NN_H; i += lanes) {
        i16 v = W.ft_b[i];
        u64 b = occ;
        while (b) {
            int sq = pop_lsb(b);
            v = (i16)(v + W.ft_w[(size_t)psq_feature(o, persp, p.board[sq], sq) * NN_H + i]);
        }
        for (int r = 0; r < nrows; r++) v = (i16)(v + (i16)W.x_w[(size_t)rows[r] * NN_H + i]);
        acc[i] = v;
    }
}

// dst = src + added rows - removed rows (piece-square rows 16-bit, extra rows 8-bit).
FN void acc_update(NetW W, ACC const i16 *src, ACC i16 *dst, THR const u32 *psq_add, int npa, THR const u32 *psq_sub, int nps,
                   THR const u16 *x_add, int nxa, THR const u16 *x_sub, int nxs, int lane, int lanes) {
#ifdef PROF_NO_ACC
    return;
#endif
    for (int i = lane; i < NN_H; i += lanes) {
        i16 v = src[i];
        for (int k = 0; k < npa; k++) v = (i16)(v + W.ft_w[(size_t)psq_add[k] * NN_H + i]);
        for (int k = 0; k < nps; k++) v = (i16)(v - W.ft_w[(size_t)psq_sub[k] * NN_H + i]);
        for (int k = 0; k < nxa; k++) v = (i16)(v + (i16)W.x_w[(size_t)x_add[k] * NN_H + i]);
        for (int k = 0; k < nxs; k++) v = (i16)(v - (i16)W.x_w[(size_t)x_sub[k] * NN_H + i]);
        dst[i] = v;
    }
}

// ---- the output layers ----
// L1's 16 integer sums over this thread's lanes (sum them over all lanes).
FN void l1_partial(NetW W, ACC const i16 *us, ACC const i16 *them, int b, THR i32 *z, int lane, int lanes) {
    for (int j = 0; j < NN_L1; j++) z[j] = 0;
    for (int i = lane; i < NN_HALF; i += lanes) {
        for (int k = 0; k < 2; k++) {
            ACC const i16 *v = k == 0 ? us : them;
            int x = v[i] < 0 ? 0 : v[i] > 255 ? 255 : v[i];
            int y = v[i + NN_HALF] < 0 ? 0 : v[i + NN_HALF] > 255 ? 255 : v[i + NN_HALF];
            int s = (x * y + 256) >> 9;
            if (!s) continue;
            int col = k * NN_HALF + i;
            for (int j = 0; j < NN_L1; j++) z[j] += s * (int)W.l1_w[((size_t)b * NN_L1 + j) * NN_H + col];
        }
    }
}

// L1's activation, L2 and the output from the full L1 sums: floats in the
// Rust engine's exact order.
FN int nn_tail(NC, int b, THR const i32 *z) {
    float h1[NN_L1];
    for (int j = 0; j < NN_L1; j++) {
        float c = fadd(fmul((float)z[j], N.l1_s[b][j]), N.l1_b[b][j]);
        c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
        h1[j] = fmul(c, c);
    }
    float t[NN_L2];
    for (int k = 0; k < NN_L2; k++) {
        float z2 = N.l2_b[b][k];
        for (int j = 0; j < NN_L1; j++) z2 = fadd(z2, fmul(h1[j], N.l2_w[b][k][j]));
        float c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
        t[k] = fmul(fmul(c, c), N.l3_w[b][k]);
    }
    for (int w = NN_L2 / 2; w >= 1; w /= 2)
        for (int k = 0; k < w; k++) t[k] = fadd(t[k], t[k + w]);
    return (int)fmul(fadd(N.l3_b[b], t[0]), 400.0f);
}

// ---- what a move changes ----
// Whether `m` moves the mover's king into another bucket or mirror half
// (that perspective must then be rebuilt from scratch).
FN bool needs_refresh(NC, THR const Position &p, Move m) {
    int from = m_from(m);
    if (piece_type(p.board[from]) != KING) return false;
    Orient a = orient_of(N, from, p.stm), b = orient_of(N, m_to(m), p.stm);
    return a.base != b.base || a.flip != b.flip;
}

// The piece-square rows `m` adds and removes for a perspective seen with `o`.
FN void move_psq_rows(Orient o, int persp, THR const Position &p, Move m, THR u32 *add, THR int &na, THR u32 *sub, THR int &ns) {
    int from = m_from(m), to = m_to(m), flag = m_flag(m);
    int pc = p.board[from];
    na = ns = 0;
    if (m_capture(m)) {
        int cs = flag == F_EP ? to ^ 8 : to;
        sub[ns++] = psq_feature(o, persp, p.board[cs], cs);
    }
    sub[ns++] = psq_feature(o, persp, pc, from);
    add[na++] = psq_feature(o, persp, m_promo(m) ? make_piece(p.stm, m_promo_piece(m)) : pc, to);
    if (flag == F_KCASTLE) {
        int r = p.board[to + 1];
        sub[ns++] = psq_feature(o, persp, r, to + 1);
        add[na++] = psq_feature(o, persp, r, to - 1);
    } else if (flag == F_QCASTLE) {
        int r = p.board[to - 2];
        sub[ns++] = psq_feature(o, persp, r, to - 2);
        add[na++] = psq_feature(o, persp, r, to + 1);
    }
}

// The extra rows a move's records add and remove for a perspective, plus
// the fifty-move row when its bucket changes (halfmove before and after).
FN void move_x_rows(TB, NC, THR const u32 *recs, int nrec, int persp, u32 flip, int hm_before, int hm_after, THR u16 *add,
                    THR int &na, THR u16 *sub, THR int &ns) {
    na = ns = 0;
    for (int i = 0; i < nrec; i++) {
        u32 r = rec_row(T, N, recs[i], persp, flip);
        if (r == X_NONE) continue;
        if (recs[i] & REC_ADD) add[na++] = (u16)r;
        else sub[ns++] = (u16)r;
    }
    if (N.hm && hm_bucket(hm_before) != hm_bucket(hm_after)) {
        sub[ns++] = (u16)(N.hm_base + (u32)hm_bucket(hm_before));
        add[na++] = (u16)(N.hm_base + (u32)hm_bucket(hm_after));
    }
}
