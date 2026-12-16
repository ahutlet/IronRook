// Alpha-beta search without recursion, resumable at any node: every node is
// a frame in the game's own memory (`Game`), so a GPU kernel can run each
// game for a fixed number of nodes, return, and continue in the next launch.
//
// The search never touches the network itself: it posts a request (a
// child's accumulators, a rebuild, a copy, a score) and stops there. The
// caller then runs `nn_exec`, which does the vector work, and calls
// `search_step` again. On a GPU each thread of a SIMD-group runs its own
// game's search, and the group works through all its games' requests
// together, so the scalar search runs 32 games per instruction stream and the
// network work stays shared and coalesced.
//
// A principal-variation search with aspiration windows, a transposition
// table, reverse futility pruning, null-move pruning, internal iterative
// reduction, late-move reductions and pruning, futility and exchange
// (SEE) pruning, a check extension, killer and history move ordering, and a
// quiescence search of captures and promotions. Parameters follow the Rust
// engine's defaults (src/params.rs) where it has the same idea.
#pragma once
#include "nnue.h"

#ifndef MAX_PLY
#define MAX_PLY 48
#endif
// Feature switches for testing (all features on by default).
#ifndef NO_TTCUT
#define NO_TTCUT 0
#endif
#ifndef NO_RFP
#define NO_RFP 0
#endif
#ifndef NO_NMP
#define NO_NMP 0
#endif
#ifndef NO_PRUNE
#define NO_PRUNE 0
#endif
#ifndef NO_LMR
#define NO_LMR 0
#endif
#ifndef NO_QSPRUNE
#define NO_QSPRUNE 0
#endif
#ifndef NO_TTEVAL
#define NO_TTEVAL 0
#endif
#ifndef NO_SE
#define NO_SE 0
#endif
// Razoring and ProbCut measured no gain here (-60 / -63 alone vs -57 without both, 400 games each): off.
#ifndef NO_RAZOR
#define NO_RAZOR 1
#endif
#ifndef NO_PROBCUT
#define NO_PROBCUT 1
#endif
#define INF 32000
#define MATE 31000
#define MATE_BOUND 30000
#define NO_EVAL (-32001)
#ifndef TT_BITS
#define TT_BITS 13
#endif
#define TT_SIZE (1 << TT_BITS)
#define HIST_KEYS 640
#define CORR_SIZE 16384
#define CORR_GRAIN 256
#define CORR_MAX (CORR_GRAIN * 96)
#define PIECE_SQ 768
#define NO_KEY 0xFFFFu
#define HIST_MAX 16384

#define B_UPPER 1
#define B_LOWER 2
#define B_EXACT 3

struct TTEntry {
    u32 key;
    u16 move;
    i16 score;
    i16 eval;
    u8 depth;
    u8 bound;
};

// Node states.
#define S_ENTER 0
#define S_AFTER_NULL 1
#define S_MOVES 2
#define S_AFTER_CHILD 3
#define S_Q_ENTER 4
#define S_Q_MOVES 5
#define S_Q_AFTER 6
#define S_EVAL 7      // main search: the network's score has arrived
#define S_Q_EVAL 8    // quiescence: the network's score has arrived
#define S_AFTER_SE 9  // the singular-extension check of the hash move is back
#define S_MAKE 10     // play the current move (f.cur_move, extension f.se_ext)
#define S_AFTER_RAZOR 11  // razoring's quiescence check is back
#define S_NMP 12          // null-move pruning, if it applies
#define S_PC_MOVES 13     // ProbCut: the next capture
#define S_PC_AFTER_Q 14   // ProbCut: its quiescence search is back
#define S_PC_AFTER_N 15   // ProbCut: its reduced search is back
#define S_GEN 16          // generate and order the moves
// How the current child is being searched.
#define C_RED 0   // reduced, null window
#define C_NW 1    // full depth, null window
#define C_FULL 2  // full depth, full window (PV)

struct Frame {
    i32 alpha, beta, depth, eval, raw_eval, best, orig_alpha, ret, new_depth, red_depth, tt_score;
    u8 tt_bound, tt_depth, tt_pad0, tt_pad1;
    u16 best_move, tt_move, cur_move, n_moves, idx, searched, quiets_n, excl;  // excl: the move a singular check leaves out
    i32 se_beta, se_ext, red;  // red: the reduction of the current move's first search
    i32 pc_beta;
    u8 state, pv, in_check, ckind, skip_quiets, improving, caps_n, cut;  // cut: a cutoff is expected here
    i32 static_eval;  // the corrected network score (NO_EVAL in check)
    u16 quiets[48];
    u16 caps[16];
};

// Tables shared by the games of a SIMD-group on GPUs (one set on the CPU):
// continuation history (one table for the moves 1, 2 and 4 plies back, as
// the engine) and the pawn and non-pawn correction histories.
struct SharedHist {
    i16 cont[PIECE_SQ * PIECE_SQ];
    i16 corr_pawn[2 * CORR_SIZE];
    i16 corr_np[4 * CORR_SIZE];
    i16 corr_cont[PIECE_SQ * PIECE_SQ];  // by the last two moves' keys
};
#define SH DEV SharedHist &h

struct SearchState {
    u32 nodes, soft, hard;
    i32 depth, asp_alpha, asp_beta, asp_delta, asp_depth;
    i32 best_score;
    u16 best_move;
    u8 done, pad;
};

// A network request: one accumulator operation for one perspective.
#define OP_NONE 0
#define OP_UPDATE 1   // acc[dst] = acc[src] + rows - rows
#define OP_REFRESH 2  // acc[dst] = bias + rows
#define OP_COPY 3     // acc[dst] = acc[src]
#define X_LIST (MAX_RECORDS + 8)
struct NnOp {
    u8 kind, persp, src, dst;
    u8 pad_kind0, pad_kind1, pad2, pad3;  // benchmark use: kinds to restore
    u16 n16a, n16s, n8a, n8s;
    u32 r16a[34];
    u32 r16s[4];
    u16 r8a[X_LIST];
    u16 r8s[X_LIST];
};

struct Game {
    SearchState s;
    NnOp ops[2];
    u32 pending;     // requests waiting for nn_exec
    u32 eval_req, eval_ply, eval_stm, eval_bucket;
    i32 eval_result;  // the network's raw score (side to move)
    u32 eval_valid;   // eval_result belongs to the position with key eval_hash
    u64 eval_hash;
    i32 ply;
    i32 hist_n;              // game positions before the root (hist_keys)
    u64 hist_keys[HIST_KEYS];
    Frame f[MAX_PLY + 1];
    Position pos[MAX_PLY + 1];
    Move ml[MAX_PLY][MAX_MOVES];
    i32 ms[MAX_PLY][MAX_MOVES];
    Move killers[MAX_PLY + 1][2];
    i16 hist[2][2][2][4096];  // [stm][from attacked][to attacked][from * 64 + to]
    i16 capt[12][64][6];       // [piece][to][captured type]
    u16 cont_key[MAX_PLY + 1];  // piece * 64 + to of the move into each ply
    u64 threat_bb[MAX_PLY + 1]; // squares the side not to move attacks
    TTEntry tt[TT_SIZE];
    i16 acc[MAX_PLY + 1][2][NN_H];
};

#define GM DEV Game &g

// ---- exchange evaluation ----
FN int see_value(int pt) {
    return pt == PAWN ? 100 : pt == KNIGHT ? 320 : pt == BISHOP ? 330 : pt == ROOK ? 500 : pt == QUEEN ? 900 : 20000;
}

// Whether the exchange that `m` starts on its square wins at least `threshold`.
FN bool see_ge(TB, THR const Position &p, Move m, int threshold) {
    int flag = m_flag(m);
    if (flag == F_KCASTLE || flag == F_QCASTLE || flag == F_EP || m_promo(m)) return 0 >= threshold;
    int from = m_from(m), to = m_to(m);
    int swap = (p.board[to] == NO_PIECE ? 0 : see_value(piece_type(p.board[to]))) - threshold;
    if (swap < 0) return false;
    swap = see_value(piece_type(p.board[from])) - swap;
    if (swap <= 0) return true;
    u64 occ = occ_of(p) ^ bit(from) ^ bit(to);
    int stm = piece_color(p.board[from]);
    u64 attackers = attackers_to(T, p, to, occ);
    u64 diag = p.pieces[BISHOP] | p.pieces[QUEEN], orth = p.pieces[ROOK] | p.pieces[QUEEN];
    int res = 1;
    for (;;) {
        stm ^= 1;
        attackers &= occ;
        u64 mine = attackers & p.colors[stm];
        if (!mine) break;
        res ^= 1;
        u64 b;
        if ((b = mine & p.pieces[PAWN])) {
            if ((swap = see_value(PAWN) - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= bishop_attacks(T, to, occ) & diag;
        } else if ((b = mine & p.pieces[KNIGHT])) {
            if ((swap = see_value(KNIGHT) - swap) < res) break;
            occ ^= b & (~b + 1);
        } else if ((b = mine & p.pieces[BISHOP])) {
            if ((swap = see_value(BISHOP) - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= bishop_attacks(T, to, occ) & diag;
        } else if ((b = mine & p.pieces[ROOK])) {
            if ((swap = see_value(ROOK) - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= rook_attacks(T, to, occ) & orth;
        } else if ((b = mine & p.pieces[QUEEN])) {
            if ((swap = see_value(QUEEN) - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= (bishop_attacks(T, to, occ) & diag) | (rook_attacks(T, to, occ) & orth);
        } else {
            // The king: it may take only if the other side has nothing left.
            return (attackers & ~p.colors[stm]) ? (res ^ 1) != 0 : res != 0;
        }
    }
    return res != 0;
}

// ---- transposition table ----
FN int score_to_tt(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
FN int score_from_tt(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }

FN void tt_store(GM, u64 key, int depth, int bound, Move m, int score, int eval, int ply) {
    DEV TTEntry &e = g.tt[key & (TT_SIZE - 1)];
    u32 k = (u32)(key >> 32);
    if (e.key == k && m == MOVE_NULL) m = e.move;
    if (e.key != k || bound == B_EXACT || depth + 2 >= (int)e.depth) {
        e.key = k;
        e.move = m;
        e.score = (i16)score_to_tt(score, ply);
        e.eval = (i16)eval;
        e.depth = (u8)(depth < 0 ? 0 : depth);
        e.bound = (u8)bound;
    }
}

// ---- history ----
FN void gravity(DEV i16 &h, int bonus) {
    int v = h;
    int a = bonus < 0 ? -bonus : bonus;
    v += bonus - v * a / HIST_MAX;
    h = (i16)(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
}
FN int stat_bonus(int depth) { int b = 179 * depth - 119; return b < 0 ? 0 : b > 1533 ? 1533 : b; }
FN int stat_malus(int depth) { int b = 170 * depth - 73; return b < 0 ? 0 : b > 1957 ? 1957 : b; }

// Every square the side not to move attacks.
FN u64 attacked_by_them(TB, THR const Position &p) {
    int them = p.stm ^ 1;
    u64 occ = occ_of(p), a = 0, b;
    b = pieces_of(p, them, PAWN);
    while (b) a |= T.pawn[them][pop_lsb(b)];
    b = pieces_of(p, them, KNIGHT);
    while (b) a |= T.knight[pop_lsb(b)];
    b = pieces_of(p, them, BISHOP) | pieces_of(p, them, QUEEN);
    while (b) a |= bishop_attacks(T, pop_lsb(b), occ);
    b = pieces_of(p, them, ROOK) | pieces_of(p, them, QUEEN);
    while (b) a |= rook_attacks(T, pop_lsb(b), occ);
    a |= T.king[king_sq(p, them)];
    return a;
}

FN int piece_key(THR const Position &p, Move m) { return (int)p.board[m_from(m)] * 64 + m_to(m); }

// The engine's quiet-move score: threat-aware history plus the continuation
// histories of the moves 1, 2 and 4 plies back.
FN int quiet_score(GM, SH, int ply, THR const Position &p, Move m) {
    u64 tb = g.threat_bb[ply];
    int fi = (int)((tb >> m_from(m)) & 1), ti = (int)((tb >> m_to(m)) & 1);
    int s = g.hist[p.stm][fi][ti][m & 4095];
    int key = piece_key(p, m);
    if (g.cont_key[ply] != NO_KEY) s += h.cont[(int)g.cont_key[ply] * PIECE_SQ + key];
    if (ply >= 1 && g.cont_key[ply - 1] != NO_KEY) s += h.cont[(int)g.cont_key[ply - 1] * PIECE_SQ + key];
    if (ply >= 3 && g.cont_key[ply - 3] != NO_KEY) s += h.cont[(int)g.cont_key[ply - 3] * PIECE_SQ + key];
    return s;
}

FN void update_quiet(GM, SH, int ply, THR const Position &p, Move m, int bonus) {
    u64 tb = g.threat_bb[ply];
    int fi = (int)((tb >> m_from(m)) & 1), ti = (int)((tb >> m_to(m)) & 1);
    gravity(g.hist[p.stm][fi][ti][m & 4095], bonus);
    // Each continuation table moves toward the bonus by how far their sum is
    // from saturation (the engine's ContSum).
    int key = piece_key(p, m);
    int idx[3], b[3], n = 0, sum = 0;
    if (g.cont_key[ply] != NO_KEY) idx[n] = (int)g.cont_key[ply] * PIECE_SQ + key, b[n++] = bonus;
    if (ply >= 1 && g.cont_key[ply - 1] != NO_KEY) idx[n] = (int)g.cont_key[ply - 1] * PIECE_SQ + key, b[n++] = bonus;
    if (ply >= 3 && g.cont_key[ply - 3] != NO_KEY) idx[n] = (int)g.cont_key[ply - 3] * PIECE_SQ + key, b[n++] = bonus / 2;
    for (int i = 0; i < n; i++) sum += h.cont[idx[i]];
    for (int i = 0; i < n; i++) {
        int a = b[i] < 0 ? -b[i] : b[i];
        int x = h.cont[idx[i]] + b[i] - sum * a / HIST_MAX;
        h.cont[idx[i]] = (i16)(x > 32767 ? 32767 : x < -32767 ? -32767 : x);
    }
}

FN void update_capture(GM, THR const Position &p, Move m, int bonus) {
    if (!m_capture(m)) return;
    int v = m_flag(m) == F_EP ? PAWN : piece_type(p.board[m_to(m)]);
    gravity(g.capt[p.board[m_from(m)]][m_to(m)][v], bonus);
}

// Threats against the mover's pieces: escaping a cheaper attacker is good,
// stepping into one is bad (the engine's ThreatOrdering).
FN int threat_bonus(TB, THR const Position &p, Move m) {
    int pt = piece_type(p.board[m_from(m)]);
    if (pt != QUEEN && pt != ROOK && pt != KNIGHT && pt != BISHOP) return 0;
    int them = p.stm ^ 1;
    u64 occ = occ_of(p), by_pawns = 0, b;
    b = pieces_of(p, them, PAWN);
    while (b) by_pawns |= T.pawn[them][pop_lsb(b)];
    u64 danger = by_pawns;
    int value = 6000;
    if (pt == ROOK || pt == QUEEN) {
        u64 by_minors = by_pawns;
        b = pieces_of(p, them, KNIGHT);
        while (b) by_minors |= T.knight[pop_lsb(b)];
        b = pieces_of(p, them, BISHOP);
        while (b) by_minors |= bishop_attacks(T, pop_lsb(b), occ);
        danger = by_minors;
        value = 8000;
        if (pt == QUEEN) {
            b = pieces_of(p, them, ROOK);
            while (b) danger |= rook_attacks(T, pop_lsb(b), occ);
            value = 12000;
        }
    }
    bool fa = (danger & bit(m_from(m))) != 0, ta = (danger & bit(m_to(m))) != 0;
    return fa && !ta ? value : !fa && ta ? -value : 0;
}

// ---- correction history (pawn and non-pawn, as the engine) ----
FN int cont_corr_index(GM, int ply) {
    if (ply < 2 || g.cont_key[ply - 1] == NO_KEY || g.cont_key[ply] == NO_KEY) return -1;
    return (int)g.cont_key[ply - 1] * PIECE_SQ + (int)g.cont_key[ply];
}

FN int correction(GM, SH, int ply, THR const Position &p) {
    int pawn = h.corr_pawn[p.stm * CORR_SIZE + (int)(p.pawn_hash & (CORR_SIZE - 1))];
    int np = (h.corr_np[(p.stm * 2 + WHITE) * CORR_SIZE + (int)(p.np_hash[WHITE] & (CORR_SIZE - 1))] +
              h.corr_np[(p.stm * 2 + BLACK) * CORR_SIZE + (int)(p.np_hash[BLACK] & (CORR_SIZE - 1))]) / 2;
    int ci = cont_corr_index(g, ply);
    int cont = ci >= 0 ? h.corr_cont[ci] : 0;
    return (124 * pawn + 154 * np + 63 * cont) / (256 * CORR_GRAIN);
}

FN void corr_blend(DEV i16 &c, int diff, int w) {
    int v = ((int)c * (256 - w) + diff * CORR_GRAIN * w) / 256;
    c = (i16)(v > CORR_MAX ? CORR_MAX : v < -CORR_MAX ? -CORR_MAX : v);
}

FN void update_correction(GM, SH, int ply, THR const Position &p, int diff, int depth) {
    int w = depth + 1 < 14 ? depth + 1 : 14;
    int ci = cont_corr_index(g, ply);
    if (ci >= 0) corr_blend(h.corr_cont[ci], diff, w);
    corr_blend(h.corr_pawn[p.stm * CORR_SIZE + (int)(p.pawn_hash & (CORR_SIZE - 1))], diff, w);
    corr_blend(h.corr_np[(p.stm * 2 + WHITE) * CORR_SIZE + (int)(p.np_hash[WHITE] & (CORR_SIZE - 1))], diff, w);
    corr_blend(h.corr_np[(p.stm * 2 + BLACK) * CORR_SIZE + (int)(p.np_hash[BLACK] & (CORR_SIZE - 1))], diff, w);
}

// ---- network requests ----
// The scalar side lists rows; nn_exec (below) does the vector work.

FN void request_refresh(TB, NC, GM, int slot, int dst, THR const Position &p, int persp) {
    DEV NnOp &o = g.ops[slot];
    Orient ori = orient_of(N, king_sq(p, persp), persp);
    u64 b = occ_of(p);
    int n = 0;
    while (b) {
        int sq = pop_lsb(b);
        o.r16a[n++] = psq_feature(ori, persp, p.board[sq], sq);
    }
    o.n16a = (u16)n;
    o.n16s = 0;
    u16 rows[X_LIST];
    int nr = x_active(T, N, p, persp, ori.flip, rows);
    for (int i = 0; i < nr; i++) o.r8a[i] = rows[i];
    o.n8a = (u16)nr;
    o.n8s = 0;
    o.kind = OP_REFRESH;
    o.persp = (u8)persp;
    o.dst = (u8)dst;
    o.src = 0;
    g.pending = 1;
}

FN void request_both_refresh(TB, NC, GM, int dst, THR const Position &p) {
    request_refresh(T, N, g, 0, dst, p, WHITE);
    request_refresh(T, N, g, 1, dst, p, BLACK);
}

FN void request_eval(GM, int ply, THR const Position &p) {
    g.eval_req = 1;
    g.eval_valid = 0;
    g.eval_hash = p.hash;
    g.eval_ply = (u32)ply;
    g.eval_stm = p.stm;
    g.eval_bucket = (u32)out_bucket(occ_of(p));
    g.pending = 1;
}

// The child of `ply` after `m` (its board now, its accumulators requested).
FN void make_child(TB, NC, GM, int ply, THR const Position &p, Move m, THR Position &c) {
    c = p;
    make_move(T, c, m);
    u32 recs[MAX_RECORDS];
    int nrec = x_move_records(T, N, p, m, recs);
    for (int persp = 0; persp < 2; persp++) {
        if (persp == p.stm && needs_refresh(N, p, m)) {
            request_refresh(T, N, g, persp, ply + 1, c, persp);
            continue;
        }
        DEV NnOp &o = g.ops[persp];
        Orient ori = orient_of(N, king_sq(c, persp), persp);
        u32 pa[4], ps[4];
        u16 xa[X_LIST], xs[X_LIST];
        int na, ns, nxa, nxs;
        move_psq_rows(ori, persp, p, m, pa, na, ps, ns);
        move_x_rows(T, N, recs, nrec, persp, ori.flip, p.halfmove, c.halfmove, xa, nxa, xs, nxs);
        for (int i = 0; i < na; i++) o.r16a[i] = pa[i];
        for (int i = 0; i < ns; i++) o.r16s[i] = ps[i];
        for (int i = 0; i < nxa; i++) o.r8a[i] = xa[i];
        for (int i = 0; i < nxs; i++) o.r8s[i] = xs[i];
        o.n16a = (u16)na;
        o.n16s = (u16)ns;
        o.n8a = (u16)nxa;
        o.n8s = (u16)nxs;
        o.kind = OP_UPDATE;
        o.persp = (u8)persp;
        o.src = (u8)ply;
        o.dst = (u8)(ply + 1);
    }
    g.pos[ply + 1] = c;
    g.cont_key[ply + 1] = (u16)piece_key(p, m);
    // The child's score too, from the update's registers (nearly free); the
    // child takes it if it needs one.
    if (!in_check(c)) request_eval(g, ply + 1, c);
    g.pending = 1;
}

FN void null_child(TB, GM, int ply, THR const Position &p) {
    Position c = p;
    make_null(T, c);
    for (int persp = 0; persp < 2; persp++) {
        g.ops[persp].kind = OP_COPY;
        g.ops[persp].persp = (u8)persp;
        g.ops[persp].src = (u8)ply;
        g.ops[persp].dst = (u8)(ply + 1);
    }
    g.pos[ply + 1] = c;
    g.cont_key[ply + 1] = (u16)NO_KEY;
    g.pending = 1;
}

// The vector side: every request of game `g`. The 1024 lanes go in groups
// of 4 ("quads", 256 of them): thread `lane` of `lanes` owns quads lane,
// lane + lanes, ... With 32 threads, each load of the group reads one
// contiguous block (32 quads), and a quad's pairwise partner (512 lanes on,
// 128 quads) belongs to the same thread. Sums wrap in 16 bits, exactly as
// the Rust engine; the order of integer additions does not matter.
#if defined(__METAL_VERSION__)
#define QV short4
#define QV_LOAD16(p) (*(DEV const short4 *)(p))
#define QV_LOAD8(p) short4(*(DEV const char4 *)(p))
#define QV_STORE(p, v) (*(DEV short4 *)(p) = (v))
#else
struct QV {
    i16 v[4];
};
FN QV QV_LOAD16(DEV const i16 *p) { QV q; for (int j = 0; j < 4; j++) q.v[j] = p[j]; return q; }
FN QV QV_LOAD8(DEV const i8 *p) { QV q; for (int j = 0; j < 4; j++) q.v[j] = (i16)p[j]; return q; }
FN void QV_STORE(DEV i16 *p, QV q) { for (int j = 0; j < 4; j++) p[j] = q.v[j]; }
FN QV operator+(QV a, QV b) { QV q; for (int j = 0; j < 4; j++) q.v[j] = (i16)(a.v[j] + b.v[j]); return q; }
FN QV operator-(QV a, QV b) { QV q; for (int j = 0; j < 4; j++) q.v[j] = (i16)(a.v[j] - b.v[j]); return q; }
#endif

#if defined(DEBUG_SEARCH) && !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern const Tables *DEBUG_T;
// Debug builds: every accumulator a search request produced, and every score,
// must equal a full rebuild of that position.
static long debug_checked = 0;
static void nn_debug_check(NC, NetW W, GM) {
    static i16 full[2][NN_H];
    static u16 rows[X_LIST];
    for (int k = 0; k < 2; k++) {
        if (g.ops[k].kind == OP_NONE) continue;
        int dst = g.ops[k].dst, persp = g.ops[k].persp;
        if (dst == 1 && g.ply == 0 && g.ops[k].kind == OP_REFRESH && dst != g.ops[k].src + 1) continue;  // opening scratch
        acc_refresh(*DEBUG_T, N, W, g.pos[dst], persp, full[0], rows, 0, 1);
        if (memcmp(full[0], g.acc[dst][persp], sizeof full[0])) {
            fprintf(stderr, "accumulator mismatch: op %d kind %d ply %d persp %d %s\n", k, g.ops[k].kind, dst, persp, to_fen(g.pos[dst]).c_str());
            abort();
        }
        debug_checked++;
    }
    if (g.eval_req) {
        const Position &p = g.pos[g.eval_ply];
        for (int persp = 0; persp < 2; persp++) acc_refresh(*DEBUG_T, N, W, p, persp, full[persp], rows, 0, 1);
        i32 z[NN_L1];
        l1_partial(W, full[p.stm], full[p.stm ^ 1], out_bucket(occ_of(p)), z, 0, 1);
        int want = nn_tail(N, out_bucket(occ_of(p)), z);
        if (want != g.eval_result) {
            fprintf(stderr, "score mismatch: %d vs %d at %s\n", g.eval_result, want, to_fen(p).c_str());
            abort();
        }
        debug_checked++;
    }
}
#endif

FN void nn_exec(NC, NetW W, GM, int lane, int lanes) {
    if (!g.pending) return;
    // A score of the ply the updates produce is taken from the registers as
    // each perspective is finished (no second read of the accumulators).
    i32 z[NN_L1];
    for (int j = 0; j < NN_L1; j++) z[j] = 0;
    int fused = 0;  // perspectives scored on the way
    int ebucket = (int)g.eval_bucket, estm = (int)g.eval_stm;
    (void)ebucket;
    (void)estm;
    for (int k = 0; k < 2; k++) {
        DEV NnOp &o = g.ops[k];
        int kind = o.kind;
        if (kind == OP_NONE) continue;
#ifdef PROF_NO_ACC
        continue;
#endif
        int persp = o.persp;
        DEV i16 *dst = g.acc[o.dst][persp];
        DEV const i16 *src = kind == OP_REFRESH ? W.ft_b : g.acc[o.src][persp];
        int n16a = o.n16a, n16s = o.n16s, n8a = o.n8a, n8s = o.n8s;
        // Up to 8 quads per thread at a time, kept in registers over all rows.
        for (int q0 = lane; q0 < 256; q0 += 8 * lanes) {
            QV v[8];
            int nq = 0;
            for (int t = 0; t < 8; t++) {
                int q = q0 + t * lanes;
                if (q < 256) v[nq++] = QV_LOAD16(src + 4 * q);
            }
            if (kind != OP_COPY) {
                for (int r = 0; r < n16a; r++) {
                    DEV const i16 *row = W.ft_w + (size_t)o.r16a[r] * NN_H;
                    for (int t = 0; t < nq; t++) v[t] = v[t] + QV_LOAD16(row + 4 * (q0 + t * lanes));
                }
                for (int r = 0; r < n16s; r++) {
                    DEV const i16 *row = W.ft_w + (size_t)o.r16s[r] * NN_H;
                    for (int t = 0; t < nq; t++) v[t] = v[t] - QV_LOAD16(row + 4 * (q0 + t * lanes));
                }
                for (int r = 0; r < n8a; r++) {
                    DEV const i8 *row = W.x_w + (size_t)o.r8a[r] * NN_H;
                    for (int t = 0; t < nq; t++) v[t] = v[t] + QV_LOAD8(row + 4 * (q0 + t * lanes));
                }
                for (int r = 0; r < n8s; r++) {
                    DEV const i8 *row = W.x_w + (size_t)o.r8s[r] * NN_H;
                    for (int t = 0; t < nq; t++) v[t] = v[t] - QV_LOAD8(row + 4 * (q0 + t * lanes));
                }
            }
            for (int t = 0; t < nq; t++) QV_STORE(dst + 4 * (q0 + t * lanes), v[t]);
#if defined(__METAL_VERSION__)
            // lanes == 32: this thread's quads are q0 + 32t, t = 0..7; quads
            // t < 4 are first-half lanes, t + 4 their pairwise partners.
            if (g.eval_req && (int)g.eval_ply == (int)o.dst && lanes == 32) {
                int side = persp == estm ? 0 : 1;
                DEV const i8 *w = W.l1_w + (size_t)ebucket * NN_L1 * NN_H + side * NN_HALF;
                for (int t = 0; t < 4; t++) {
                    int q = q0 + t * lanes;
                    int4 xv = clamp(int4(v[t]), 0, 255), yv = clamp(int4(v[t + 4]), 0, 255);
                    int4 sv = (xv * yv + 256) >> 9;
                    for (int j = 0; j < NN_L1; j++) {
                        int4 tt = sv * int4(*(DEV const char4 *)(w + (size_t)j * NN_H + 4 * q));
                        z[j] += tt.x + tt.y + tt.z + tt.w;
                    }
                }
                if (q0 == lane) fused |= 1 << persp;
            }
#endif
        }
    }
#ifdef PROF_NO_EVAL
    if (g.eval_req) g.eval_result = 0;
    else
#endif
    if (g.eval_req) {
        int ply = (int)g.eval_ply, stm = (int)g.eval_stm, b = (int)g.eval_bucket;
        for (int side = 0; side < 2; side++) {
            if (fused & (1 << (side == 0 ? stm : stm ^ 1))) continue;  // done from registers
            DEV const i16 *acc = g.acc[ply][side == 0 ? stm : stm ^ 1];
            DEV const i8 *w = W.l1_w + (size_t)b * NN_L1 * NN_H + side * NN_HALF;
            // First-half quads of this thread; partners 128 quads on.
            for (int q = lane; q < 128; q += lanes) {
#if defined(__METAL_VERSION__)
                int4 xv = clamp(int4(QV_LOAD16(acc + 4 * q)), 0, 255);
                int4 yv = clamp(int4(QV_LOAD16(acc + NN_HALF + 4 * q)), 0, 255);
                int4 sv = (xv * yv + 256) >> 9;
                for (int j = 0; j < NN_L1; j++) {
                    int4 t = sv * int4(*(DEV const char4 *)(w + (size_t)j * NN_H + 4 * q));
                    z[j] += t.x + t.y + t.z + t.w;
                }
#else
                for (int e = 0; e < 4; e++) {
                    int i = 4 * q + e;
                    int xv = acc[i] < 0 ? 0 : acc[i] > 255 ? 255 : acc[i];
                    int yv = acc[i + NN_HALF] < 0 ? 0 : acc[i + NN_HALF] > 255 ? 255 : acc[i + NN_HALF];
                    int sv = (xv * yv + 256) >> 9;
                    if (!sv) continue;
                    for (int j = 0; j < NN_L1; j++) z[j] += sv * (int)w[(size_t)j * NN_H + i];
                }
#endif
            }
        }
        for (int j = 0; j < NN_L1; j++) z[j] = lanes_sum(z[j]);
#if defined(__METAL_VERSION__)
        // The float tail split over the SIMD-group: thread k computes L2
        // output k (its sum in the engine's order), then the output's tree
        // sum pairs lanes exactly as the engine pairs array halves.
        if (lanes == 32) {
            float h1[NN_L1];
            for (int j = 0; j < NN_L1; j++) {
                float c = fadd(fmul((float)z[j], N.l1_s[b][j]), N.l1_b[b][j]);
                c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
                h1[j] = fmul(c, c);
            }
            int k = lane;
            float z2 = N.l2_b[b][k];
            for (int j = 0; j < NN_L1; j++) z2 = fadd(z2, fmul(h1[j], N.l2_w[b][k][j]));
            float c = z2 < 0.0f ? 0.0f : z2 > 1.0f ? 1.0f : z2;
            float t = fmul(fmul(c, c), N.l3_w[b][k]);
            for (ushort w = NN_L2 / 2; w >= 1; w /= 2) t = fadd(t, simd_shuffle_down(t, w));
            float out = simd_broadcast(t, 0);
            g.eval_result = (int)fmul(fadd(N.l3_b[b], out), 400.0f);
        } else
#endif
        g.eval_result = nn_tail(N, b, z);
        g.eval_valid = 1;
    }
#if defined(DEBUG_SEARCH) && !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
    nn_debug_check(N, W, g);
#endif
    g.ops[0].kind = OP_NONE;
    g.ops[1].kind = OP_NONE;
    g.eval_req = 0;
    g.pending = 0;
}

// The network's score as the search uses it: corrected, faded towards a
// draw as the fifty-move counter runs, kept clear of mate scores.
FN int corrected_eval(GM, SH, int ply, THR const Position &p, int raw) {
    int hm = p.halfmove < 100 ? (int)p.halfmove : 100;
    int e = (raw + correction(g, h, ply, p)) * (200 - hm) / 200;
    return e > MATE_BOUND - 1 ? MATE_BOUND - 1 : e < -MATE_BOUND + 1 ? -MATE_BOUND + 1 : e;
}

// A repeat inside the search is a draw; of a game position before the search
// (the root included), only the third occurrence is (the real rule).
FN bool repeated(GM, int ply, THR const Position &p) {
    int count = 0;
    for (int d = 2; d <= (int)p.halfmove; d += 2) {
        int q = ply - d;
        if (q > 0) {
            if (g.pos[q].hash == p.hash) return true;
        } else {
            u64 k;
            if (q == 0) k = g.pos[0].hash;
            else if (g.hist_n + q >= 0) k = g.hist_keys[g.hist_n + q];
            else break;
            if (k == p.hash && ++count >= 2) return true;
        }
    }
    return false;
}

// ---- move ordering ----
#define ORD_TT (1 << 30)
#define ORD_GOOD (1 << 28)
#define ORD_KILLER (1 << 26)
#define ORD_TAKEN (-(1 << 30) - 1)

FN int captured_type(THR const Position &p, Move m) {
    if (m_flag(m) == F_EP) return PAWN;
    return p.board[m_to(m)] == NO_PIECE ? -1 : piece_type(p.board[m_to(m)]);
}

// Move ordering as the engine's: the hash move, good captures (SEE) by
// victim and capture history, killers, quiets by history and threats, bad
// captures, under-promotions last. Quiescence orders by victim, then attacker.
FN void order_moves(TB, GM, SH, int ply, THR const Position &p, THR const Move *list, int n, Move tt_move, bool qs) {
    if (!qs) g.threat_bb[ply] = attacked_by_them(T, p);
    for (int i = 0; i < n; i++) {
        Move m = list[i];
        int s;
        if (m == tt_move) {
            s = ORD_TT;
        } else if (m_noisy(m)) {
            int v = captured_type(p, m);
            int victim = v < 0 ? 0 : see_value(v);
            if (qs) {
                s = 16 * victim - piece_type(p.board[m_from(m)]) + (m_promo(m) ? 8000 : 0);
            } else if (m_promo(m) && m_promo_piece(m) != QUEEN) {
                s = -200000000;
            } else {
                int promo = m_promo(m) ? 800 : 0;
                int cap = m_capture(m) ? g.capt[p.board[m_from(m)]][m_to(m)][v] : 0;
                s = (see_ge(T, p, m, 0) ? 100000000 : -100000000) + 16 * (victim + promo) + cap / 16;
            }
        } else if (qs) {
            s = -100000;
        } else if (m == g.killers[ply][0]) {
            s = 90000000;
        } else if (m == g.killers[ply][1]) {
            s = 89000000;
        } else {
            s = quiet_score(g, h, ply, p, m) + threat_bonus(T, p, m);
        }
        g.ml[ply][i] = m;
        g.ms[ply][i] = s;
    }
}

// The best remaining move of `ply` (selection), or MOVE_NULL.
FN Move pick_next(GM, int ply) {
    DEV Frame &f = g.f[ply];
    if (f.idx >= f.n_moves) return MOVE_NULL;
    int best = f.idx;
    for (int i = f.idx + 1; i < f.n_moves; i++)
        if (g.ms[ply][i] > g.ms[ply][best]) best = i;
    Move m = g.ml[ply][best];
    int s = g.ms[ply][best];
    g.ml[ply][best] = g.ml[ply][f.idx];
    g.ms[ply][best] = g.ms[ply][f.idx];
    g.ml[ply][f.idx] = m;
    g.ms[ply][f.idx] = s;
    f.idx++;
    return m;
}

// ---- the search driver ----
FN void push_child(GM, int ply, int depth, int alpha, int beta, int pv, int cut) {
    DEV Frame &c = g.f[ply + 1];
    c.cut = (u8)cut;
    c.alpha = alpha;
    c.beta = beta;
    c.depth = depth;
    c.pv = (u8)pv;
    c.state = depth <= 0 ? S_Q_ENTER : S_ENTER;
    c.skip_quiets = 0;
    c.cur_move = MOVE_NULL;
    c.excl = MOVE_NULL;
    g.ply = ply + 1;
}

// Razoring's check: a quiescence search of the same node one frame down
// (same side to move); its score comes back unnegated.
FN void push_same_qs(GM, int ply, int alpha, int beta) {
    g.pos[ply + 1] = g.pos[ply];
    for (int persp = 0; persp < 2; persp++) {
        g.ops[persp].kind = OP_COPY;
        g.ops[persp].persp = (u8)persp;
        g.ops[persp].src = (u8)ply;
        g.ops[persp].dst = (u8)(ply + 1);
    }
    g.pending = 1;
    g.cont_key[ply + 1] = g.cont_key[ply];
    push_child(g, ply, 0, alpha, beta, 0, 0);
}

// The singular check: the same node one frame down (same side to move, its
// accumulators copied), with `excl` left out, no hash cutoffs or stores; its
// score comes back to S_AFTER_SE unnegated.
FN void push_singular(GM, int ply, int depth, int alpha, int beta, Move excl) {
    g.pos[ply + 1] = g.pos[ply];
    for (int persp = 0; persp < 2; persp++) {
        g.ops[persp].kind = OP_COPY;
        g.ops[persp].persp = (u8)persp;
        g.ops[persp].src = (u8)ply;
        g.ops[persp].dst = (u8)(ply + 1);
    }
    g.pending = 1;
    g.cont_key[ply + 1] = g.cont_key[ply];
    push_child(g, ply, depth, alpha, beta, 0, g.f[ply].cut);
    g.f[ply + 1].excl = excl;
}

FN void start_root(GM, int depth, int alpha, int beta, int search_depth) {
    DEV Frame &r = g.f[0];
    r.alpha = alpha;
    r.beta = beta;
    r.depth = search_depth;
    r.pv = 1;
    r.state = S_ENTER;
    r.skip_quiets = 0;
    r.cur_move = MOVE_NULL;
    r.excl = MOVE_NULL;
    r.cut = 0;
    g.ply = 0;
    g.s.depth = depth;
    g.s.asp_depth = search_depth;
    g.s.asp_alpha = alpha;
    g.s.asp_beta = beta;
}

// A root search finished with `score`: widen the aspiration window, or take
// the iteration and go deeper (or stop at the soft node limit).
FN void root_done(GM, int score) {
    int d = g.s.asp_delta;
    if (score <= g.s.asp_alpha && g.s.asp_alpha > -INF) {
        g.s.asp_delta = d + d * 58 / 100;
        start_root(g, g.s.depth, score - d > -INF ? score - d : -INF, g.s.asp_beta, g.s.depth);
        return;
    }
    if (score >= g.s.asp_beta && g.s.asp_beta < INF) {
        g.s.asp_delta = d + d * 58 / 100;
        int sd = g.s.asp_depth - 1;
        if (sd < g.s.depth - 3) sd = g.s.depth - 3;
        if (sd < 1) sd = 1;
        start_root(g, g.s.depth, g.s.asp_alpha, score + d < INF ? score + d : INF, sd);
        return;
    }
    g.s.best_move = g.f[0].best_move;
    g.s.best_score = score;
    if (g.s.nodes >= g.s.soft || g.s.depth >= MAX_PLY - 4) {
        g.s.done = 1;
        return;
    }
    int nd = g.s.depth + 1;
    g.s.asp_delta = 16;
    if (nd >= 4 && score > -MATE_BOUND && score < MATE_BOUND) start_root(g, nd, score - 16, score + 16, nd);
    else start_root(g, nd, -INF, INF, nd);
}

// Hands `score` to the parent frame (or ends the root search).
FN void ret(GM, int score) {
    if (g.ply == 0) {
        root_done(g, score);
        return;
    }
    g.f[g.ply - 1].ret = score;
    g.ply--;
}

// Starts a search of `root` (game positions before it in hist_keys); its
// accumulators are requested, so run nn_exec before the first search_step.
FN void search_start(TB, NC, GM, THR const Position &root, u32 soft, u32 hard) {
    g.pos[0] = root;
    request_both_refresh(T, N, g, 0, root);
    g.s.nodes = 0;
    g.s.soft = soft;
    g.s.hard = hard;
    g.s.done = 0;
    g.s.best_move = MOVE_NULL;
    g.s.best_score = 0;
    g.s.asp_delta = 16;
    for (int i = 0; i <= MAX_PLY; i++) g.killers[i][0] = g.killers[i][1] = MOVE_NULL;
    g.cont_key[0] = (u16)NO_KEY;
    start_root(g, 1, -INF, INF, 1);
}

FN void clear_game_tables(GM) {
    for (int i = 0; i < TT_SIZE; i++) {
        g.tt[i].key = 0;
        g.tt[i].bound = 0;
        g.tt[i].move = 0;
        g.tt[i].depth = 0;
    }
    for (int c = 0; c < 2; c++)
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int i = 0; i < 4096; i++) g.hist[c][a][b][i] = 0;
    for (int pc = 0; pc < 12; pc++)
        for (int sq = 0; sq < 64; sq++)
            for (int v = 0; v < 6; v++) g.capt[pc][sq][v] = 0;
}

// Runs the search's scalar side until it posts a network request, is done,
// or has spent `budget` more nodes. Returns the nodes spent.
FN u32 search_step(TB, NC, GM, SH, u32 budget) {
    u32 start = g.s.nodes;
    while (!g.s.done && !g.pending && g.s.nodes - start < budget) {
        int ply = g.ply;
        DEV Frame &f = g.f[ply];
        int state = f.state;

        if (state == S_ENTER || state == S_Q_ENTER) {
            g.s.nodes++;
            if (g.s.nodes >= g.s.hard && g.s.best_move != MOVE_NULL) {
                g.s.done = 1;
                break;
            }
            Position p = g.pos[ply];
            bool qs = state == S_Q_ENTER;
            f.in_check = in_check(p) ? 1 : 0;
            if (ply > 0 && (p.halfmove >= 100 || insufficient_material(p) || (!qs && repeated(g, ply, p)))) {
                ret(g, 0);
                continue;
            }
            if (ply >= MAX_PLY - 1) {
                ret(g, 0);
                continue;
            }
            int alpha = f.alpha, beta = f.beta;
            if (ply > 0) {
                // Mate distance pruning.
                if (alpha < -MATE + ply) alpha = -MATE + ply;
                if (beta > MATE - ply - 1) beta = MATE - ply - 1;
                if (alpha >= beta) {
                    ret(g, alpha);
                    continue;
                }
            }
            f.alpha = alpha;
            f.beta = beta;
            // Transposition table.
            DEV TTEntry &e = g.tt[p.hash & (TT_SIZE - 1)];
            bool hit = e.key == (u32)(p.hash >> 32) && e.bound != 0;
            int tts = hit ? score_from_tt(e.score, ply) : 0;
            f.tt_move = hit ? e.move : MOVE_NULL;
            f.tt_bound = hit ? e.bound : 0;
            f.tt_depth = hit ? e.depth : 0;
            f.tt_score = tts;
            int dep = qs ? 0 : f.depth;
            if (!NO_TTCUT && hit && !f.pv && f.excl == MOVE_NULL && (int)e.depth >= dep &&
                (e.bound == B_EXACT || (e.bound == B_LOWER && tts >= beta) || (e.bound == B_UPPER && tts <= alpha))) {
                if (!qs && tts >= beta && e.move != MOVE_NULL && !m_noisy(e.move)) {
                    g.threat_bb[ply] = attacked_by_them(T, p);
                    update_quiet(g, h, ply, p, e.move, stat_bonus(f.depth) * 96 / 128);
                }
                ret(g, tts);
                continue;
            }
            f.raw_eval = NO_EVAL;
            if (!f.in_check) {
                if (hit && e.eval != NO_EVAL) {
                    f.raw_eval = e.eval;
                } else if (g.eval_valid && (int)g.eval_ply == ply && g.eval_hash == p.hash) {
                    f.raw_eval = g.eval_result;
                } else {
                    request_eval(g, ply, p);
                    f.state = qs ? S_Q_EVAL : S_EVAL;
                    continue;
                }
            }
            state = qs ? S_Q_EVAL : S_EVAL;
            f.state = (u8)state;
            // (the score is known: carry on below without waiting)
        } else if (state == S_EVAL || state == S_Q_EVAL) {
            f.raw_eval = g.eval_result;
        }

        if (state == S_EVAL || state == S_Q_EVAL) {
            Position p = g.pos[ply];
            bool qs = state == S_Q_EVAL;
            int alpha = f.alpha, beta = f.beta;
            f.static_eval = f.in_check ? NO_EVAL : corrected_eval(g, h, ply, p, f.raw_eval);
            int eval = f.static_eval;
            if (!NO_TTEVAL && !f.in_check && f.tt_bound &&
                ((f.tt_bound == B_LOWER && f.tt_score > eval) || (f.tt_bound == B_UPPER && f.tt_score < eval) || f.tt_bound == B_EXACT) &&
                f.tt_score > -MATE_BOUND && f.tt_score < MATE_BOUND)
                eval = f.tt_score;
            f.eval = f.in_check ? NO_EVAL : eval;

            if (qs) {
                f.best = -INF;
                if (!f.in_check) {
                    if (eval >= beta) {
                        ret(g, eval > -MATE_BOUND && eval < MATE_BOUND ? (eval + beta) / 2 : eval);
                        continue;
                    }
                    if (eval > alpha) f.alpha = alpha = eval;
                    f.best = eval;
                }
                Move list[MAX_MOVES];
                int n = generate(T, p, list, !f.in_check);
                if (f.in_check && n == 0) {
                    ret(g, -MATE + ply);
                    continue;
                }
                order_moves(T, g, h, ply, p, list, n, f.tt_move, true);
                f.n_moves = (u16)n;
                f.idx = 0;
                f.searched = 0;
                f.best_move = MOVE_NULL;
                f.orig_alpha = alpha;
                f.state = S_Q_MOVES;
                continue;
            }

            // Hindsight extension: reduced a lot to get here, yet neither side
            // stands well: search this node one deeper.
            if (!f.in_check && f.excl == MOVE_NULL && ply >= 1 && g.f[ply - 1].ckind == C_RED && g.f[ply - 1].red >= 3 &&
                g.f[ply - 1].static_eval != NO_EVAL && f.static_eval + g.f[ply - 1].static_eval <= 0)
                f.depth++;
            if (f.in_check || ply < 2) f.improving = 0;
            else if (g.f[ply - 2].static_eval == NO_EVAL)  // two plies back was in check: compare with four back
                f.improving = (ply < 4 || g.f[ply - 4].static_eval == NO_EVAL || f.static_eval > g.f[ply - 4].static_eval) ? 1 : 0;
            else f.improving = f.static_eval > g.f[ply - 2].static_eval ? 1 : 0;
            if (!f.pv && !f.in_check && ply > 0) {
                // Reverse futility pruning.
                if (!NO_RFP && f.depth <= 2 && eval - 118 * (f.depth - f.improving) >= beta && eval < MATE_BOUND && eval > -MATE_BOUND) {
                    ret(g, (eval + beta) / 2);
                    continue;
                }
                // Razoring: hopelessly below alpha at low depth, so let quiescence decide.
                if (!NO_RAZOR && f.excl == MOVE_NULL && f.depth <= 4 && eval + 400 + 300 * f.depth * f.depth <= alpha) {
                    f.state = S_AFTER_RAZOR;
                    push_same_qs(g, ply, alpha, alpha + 1);
                    continue;
                }
            }
            state = S_NMP;
        }

        if (state == S_AFTER_RAZOR) {
            if (f.ret <= f.alpha) {
                ret(g, f.ret);
                continue;
            }
            state = S_NMP;
        }

        if (state == S_NMP) {
            Position p = g.pos[ply];
            int beta = f.beta, eval = f.eval;
            if (!f.pv && !f.in_check && ply > 0) {
                // Null move.
                if (!NO_NMP && f.excl == MOVE_NULL && f.depth >= 2 && eval >= beta && f.static_eval >= beta && has_non_pawn_material(p, p.stm) &&
                    g.f[ply - 1].cur_move != MOVE_NULL) {
                    int r = 4 + f.depth * 100 / 269 + ((eval - beta) / 223 < 3 ? (eval - beta) / 223 : 3);
                    null_child(T, g, ply, p);
                    f.cur_move = MOVE_NULL;
                    f.state = S_AFTER_NULL;
                    push_child(g, ply, f.depth - r, -beta, -beta + 1, 0, !f.cut);
                    continue;
                }
            }
            state = S_AFTER_NULL;
            f.ret = INF;  // as if a null search had failed low (-ret < beta)
        }

        if (state == S_AFTER_NULL) {
            if (-f.ret >= f.beta) {
                int sc = -f.ret;
                ret(g, sc >= MATE_BOUND ? f.beta : sc);
                continue;
            }
            // ProbCut: a capture that beats beta by a margin in a shallow
            // search almost certainly beats beta at full depth.
            f.pc_beta = f.beta + 200;
            if (!NO_PROBCUT && !f.pv && !f.in_check && ply > 0 && f.excl == MOVE_NULL && f.depth >= 5 && f.beta < MATE_BOUND &&
                f.beta > -MATE_BOUND && !(f.tt_bound && (int)f.tt_depth >= f.depth - 3 && f.tt_score < f.pc_beta)) {
                Position p = g.pos[ply];
                Move list[MAX_MOVES];
                int n = generate(T, p, list, true);
                order_moves(T, g, h, ply, p, list, n, MOVE_NULL, true);
                f.n_moves = (u16)n;
                f.idx = 0;
                f.state = S_PC_MOVES;
                continue;
            }
            state = S_GEN;
        }

        if (state == S_PC_MOVES) {
            Move m = pick_next(g, ply);
            if (m == MOVE_NULL) {
                state = S_GEN;
            } else {
                Position p = g.pos[ply];
                if ((m_promo(m) && m_promo_piece(m) != QUEEN) || !see_ge(T, p, m, f.pc_beta - f.static_eval)) continue;
                Position c;
                make_child(T, N, g, ply, p, m, c);
                f.cur_move = m;
                f.state = S_PC_AFTER_Q;
                push_child(g, ply, 0, -f.pc_beta, -f.pc_beta + 1, 0, 0);
                continue;
            }
        }

        if (state == S_PC_AFTER_Q) {
            if (-f.ret >= f.pc_beta) {
                f.state = S_PC_AFTER_N;
                push_child(g, ply, f.depth - 4, -f.pc_beta, -f.pc_beta + 1, 0, !f.cut);
            } else {
                f.state = S_PC_MOVES;
            }
            continue;
        }

        if (state == S_PC_AFTER_N) {
            int v = -f.ret;
            if (v >= f.pc_beta) {
                tt_store(g, g.pos[ply].hash, f.depth - 3, B_LOWER, f.cur_move, v, f.raw_eval, ply);
                ret(g, v);
                continue;
            }
            f.state = S_PC_MOVES;
            continue;
        }

        if (state == S_GEN) {
            Position p = g.pos[ply];
            // Internal iterative reduction: no stored move to start from.
            if (f.depth >= 6 && f.tt_move == MOVE_NULL && f.excl == MOVE_NULL) {
                f.depth--;
                if (f.cut && f.depth >= 7) f.depth--;
            }
            Move list[MAX_MOVES];
            int n = generate(T, p, list, false);
            if (n == 0) {
                ret(g, f.in_check ? -MATE + ply : 0);
                continue;
            }
            order_moves(T, g, h, ply, p, list, n, f.tt_move, false);
            f.n_moves = (u16)n;
            f.idx = 0;
            f.searched = 0;
            f.quiets_n = 0;
            f.caps_n = 0;
            f.best = -INF;
            f.best_move = MOVE_NULL;
            f.orig_alpha = f.alpha;
            f.skip_quiets = 0;
            f.state = S_MOVES;
            continue;
        }

        if (state == S_MOVES) {
            Move m = pick_next(g, ply);
            if (m == MOVE_NULL) {
                Position p = g.pos[ply];
                int bound = f.best >= f.beta ? B_LOWER : (f.pv && f.best_move != MOVE_NULL) ? B_EXACT : B_UPPER;
                if (f.excl == MOVE_NULL) tt_store(g, p.hash, f.depth, bound, f.best_move, f.best, f.raw_eval, ply);
                if (f.excl == MOVE_NULL && !f.in_check && (f.best_move == MOVE_NULL || !m_noisy(f.best_move)) && f.best < MATE_BOUND && f.best > -MATE_BOUND &&
                    !(bound == B_UPPER && f.best >= f.static_eval))
                    update_correction(g, h, ply, p, f.best - f.static_eval, f.depth);
                ret(g, f.best);
                continue;
            }
            if (m == f.excl) continue;
            Position p = g.pos[ply];
            bool quiet = !m_noisy(m);
            int depth = f.depth;
            if (!NO_PRUNE && ply > 0 && f.best > -MATE_BOUND) {
                if (quiet) {
                    int sr = f.searched < 63 ? f.searched : 63;
                    int pd = depth - (int)T.lmr[depth < 63 ? depth : 63][sr < 1 ? 1 : sr] / 16;
                    if (pd < 0) pd = 0;
                    int hist = quiet_score(g, h, ply, p, m);
                    if (!f.skip_quiets && depth <= 8 &&
                        ((int)f.searched >= (4 + depth * depth) / (2 - f.improving) ||
                         (!f.in_check && f.static_eval + 65 + 64 * pd <= f.alpha)))
                        f.skip_quiets = 1;
                    bool pruned = f.skip_quiets || (depth <= 5 && hist < -2202 * pd) || (depth <= 8 && !see_ge(T, p, m, -44 * pd));
                    if (pruned) {
                        Position cc = p;
                        make_move(T, cc, m);
                        if (!in_check(cc) || (depth <= 5 && !see_ge(T, p, m, -80 * depth))) continue;
                    }
                } else if (depth <= 5 && !see_ge(T, p, m, -80 * depth)) {
                    continue;
                }
            }
            f.cur_move = m;
            f.se_ext = 0;
            // Singular extension: if every other move falls short of the
            // table's score, the hash move is the only one here: look deeper.
            if (!NO_SE && ply > 0 && m == f.tt_move && f.excl == MOVE_NULL && depth >= 6 && ply < 2 * g.s.depth &&
                (int)f.tt_depth >= depth - 3 && f.tt_bound != B_UPPER && f.tt_bound != 0 && f.tt_score < MATE_BOUND &&
                f.tt_score > -MATE_BOUND) {
                f.se_beta = f.tt_score - 23 * depth / 10;
                f.state = S_AFTER_SE;
                push_singular(g, ply, (depth - 1) / 2, f.se_beta - 1, f.se_beta, m);
                continue;
            }
            state = S_MAKE;
        }

        if (state == S_AFTER_SE) {
            int v = f.ret;  // the same side's view
            if (v < f.se_beta) {
                f.se_ext = (!f.pv && v < f.se_beta - 19) ? 2 : 1;
            } else if (f.se_beta >= f.beta) {
                ret(g, f.se_beta);  // multi-cut: several moves beat beta
                continue;
            } else {
                f.se_ext = f.tt_score >= f.beta ? -1 : 0;
            }
            state = S_MAKE;
        }

        if (state == S_MAKE) {
            Move m = f.cur_move;
            Position p = g.pos[ply];
            bool quiet = !m_noisy(m);
            int depth = f.depth;
            Position c;
            make_child(T, N, g, ply, p, m, c);
            bool gives_check = in_check(c);
            int ext = f.se_ext;
            if (ext == 0 && gives_check && ply < MAX_PLY / 2) ext = 1;
            if (ply >= MAX_PLY / 2 && ext > 0) ext = 0;
            int new_depth = depth - 1 + ext;
            f.new_depth = new_depth;
            if (quiet && f.quiets_n < 48) f.quiets[f.quiets_n++] = m;
            if (m_capture(m) && f.caps_n < 16) f.caps[f.caps_n++] = m;
            f.state = S_AFTER_CHILD;
            f.red = 0;
            bool bad_capture = !quiet && g.ms[ply][f.idx - 1] < 0;
            if (f.searched == 0) {
                f.ckind = C_FULL;
                push_child(g, ply, new_depth, -f.beta, -f.alpha, f.pv, !f.pv && !f.cut);
            } else if (!NO_LMR && f.searched > (f.pv ? 1u : 0u) && depth >= 3 && (quiet || bad_capture)) {
                int r = (int)T.lmr[depth < 63 ? depth : 63][f.searched < 63 ? f.searched : 63] / 16;
                int frac = (f.pv ? 0 : 1215) - (f.improving ? 1165 : 0) - (gives_check ? 949 : 0) - (f.in_check ? 1070 : 0);
                if (quiet && (m == g.killers[ply][0] || m == g.killers[ply][1])) frac -= 1126;
                if (!f.in_check) {
                    int ca = correction(g, h, ply, p);
                    frac -= (ca < 0 ? -ca : ca) * 6;
                }
                r += frac / 1024;
                r += f.cut ? 1 : 0;
                if (quiet) {
                    r += (f.tt_move != MOVE_NULL && m_noisy(f.tt_move)) ? 1 : 0;
                    r -= quiet_score(g, h, ply, p, m) / 5628;
                }
                int lim = new_depth - 1 > 0 ? new_depth - 1 : 0;
                r = r < 0 ? 0 : r > lim ? lim : r;
                f.red = r;
                f.red_depth = new_depth - r;
                f.ckind = C_RED;
                push_child(g, ply, new_depth - r, -f.alpha - 1, -f.alpha, 0, 1);
            } else {
                f.ckind = C_NW;
                f.red_depth = new_depth;
                push_child(g, ply, new_depth, -f.alpha - 1, -f.alpha, 0, !f.cut);
            }
            continue;
        }

        if (state == S_AFTER_CHILD) {
            int score = -f.ret;
            // Re-searches reuse the child's board and accumulators. A reduced
            // search that beat alpha goes one deeper when it did so by a lot,
            // one shallower when only just (the engine's LmrDeeper).
            if (f.ckind == C_RED && score > f.alpha && f.red > 0) {
                int full = f.new_depth + (score > f.best + 55 + 12 * f.red ? 1 : 0) - (score < f.best + f.new_depth ? 1 : 0);
                f.new_depth = full;
                f.ckind = C_NW;
                if (full > f.red_depth) {
                    f.state = S_AFTER_CHILD;
                    push_child(g, ply, full, -f.alpha - 1, -f.alpha, 0, !f.cut);
                    continue;
                }
            }
            if (f.ckind != C_FULL && f.pv && score > f.alpha && score < f.beta) {
                f.ckind = C_FULL;
                f.state = S_AFTER_CHILD;
                push_child(g, ply, f.new_depth, -f.beta, -f.alpha, 1, 0);
                continue;
            }
            f.searched++;
            Move m = f.cur_move;
            if (score > f.best) {
                f.best = score;
                if (score > f.alpha) {
                    f.best_move = m;
                    f.alpha = score;
                    if (score >= f.beta) {
                        Position p = g.pos[ply];
                        int bonus = stat_bonus(f.depth), malus = stat_malus(f.depth);
                        // A fail high is only a lower bound: pull it toward beta,
                        // less so the deeper the search that found it.
                        if (ply > 0 && score < MATE_BOUND && score > -MATE_BOUND && f.beta < MATE_BOUND && f.beta > -MATE_BOUND)
                            score = (score * f.depth + f.beta) / (f.depth + 1);
                        if (!m_noisy(m)) {
                            if (g.killers[ply][0] != m) {
                                g.killers[ply][1] = g.killers[ply][0];
                                g.killers[ply][0] = m;
                            }
                            update_quiet(g, h, ply, p, m, bonus);
                            for (int i = 0; i < f.quiets_n; i++)
                                if (f.quiets[i] != m) update_quiet(g, h, ply, p, f.quiets[i], -malus);
                        } else {
                            update_capture(g, p, m, bonus);
                        }
                        for (int i = 0; i < f.caps_n; i++)
                            if (f.caps[i] != m) update_capture(g, p, f.caps[i], -malus);
                        if (f.excl == MOVE_NULL) tt_store(g, p.hash, f.depth, B_LOWER, m, score, f.raw_eval, ply);
                        if (f.excl == MOVE_NULL && !f.in_check && !m_noisy(m) && score < MATE_BOUND && score > -MATE_BOUND && score > f.static_eval)
                            update_correction(g, h, ply, p, score - f.static_eval, f.depth);
                        ret(g, score);
                        continue;
                    }
                }
            }
            f.state = S_MOVES;
            continue;
        }

        if (state == S_Q_MOVES) {
            Move m = pick_next(g, ply);
            if (m == MOVE_NULL) {
                Position p = g.pos[ply];
                tt_store(g, p.hash, 0, f.best_move != MOVE_NULL ? B_EXACT : B_UPPER, f.best_move, f.best, f.raw_eval, ply);
                ret(g, f.best);
                continue;
            }
            Position p = g.pos[ply];
            if (!NO_QSPRUNE && !f.in_check) {
                if (f.searched >= 3 && f.best > -MATE_BOUND) {
                    f.idx = f.n_moves;  // the best few captures settle it
                    continue;
                }
                if (m_promo(m) && m_promo_piece(m) != QUEEN) continue;
                int v = captured_type(p, m);
                if (!m_promo(m) && f.static_eval + (v < 0 ? 0 : see_value(v)) + 498 <= f.alpha) continue;
                if (!m_promo(m) && f.static_eval + 52 <= f.alpha && !see_ge(T, p, m, 1)) {
                    if (f.static_eval + 52 > f.best) f.best = f.static_eval + 52;
                    continue;
                }
                if (!see_ge(T, p, m, 0)) continue;
            }
            f.searched++;
            Position c;
            make_child(T, N, g, ply, p, m, c);
            f.cur_move = m;
            f.state = S_Q_AFTER;
            push_child(g, ply, f.depth > 0 ? 0 : f.depth - 1, -f.beta, -f.alpha, f.pv, 0);
            g.f[ply + 1].state = S_Q_ENTER;
            continue;
        }

        if (state == S_Q_AFTER) {
            int score = -f.ret;
            if (score > f.best) {
                f.best = score;
                if (score > f.alpha) {
                    f.alpha = score;
                    f.best_move = f.cur_move;
                    if (score >= f.beta) {
                        tt_store(g, g.pos[ply].hash, 0, B_LOWER, f.cur_move, score, f.raw_eval, ply);
                        ret(g, score);
                        continue;
                    }
                }
            }
            f.state = S_Q_MOVES;
            continue;
        }
    }
    return g.s.nodes - start;
}

// A whole search on one thread (the CPU): scalar steps and network requests in turn.
FN void search_run_sync(TB, NC, NetW W, GM, SH) {
    while (!g.s.done) {
        nn_exec(N, W, g, 0, 1);
        search_step(T, N, g, h, 1u << 30);
    }
}
