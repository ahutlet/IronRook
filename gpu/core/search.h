// Alpha-beta search without recursion, resumable at any node: every node is
// a frame in the game's own memory (`Game`), so a GPU kernel can run each
// game for a fixed number of nodes, return, and continue in the next launch.
//
// The threads sharing a game run the same scalar code on the same values
// (board, move lists, search frames) and split only the network work
// (accumulator updates and the output layers) by lane.
//
// A principal-variation search with aspiration windows, a transposition
// table, reverse futility pruning, null-move pruning, internal iterative
// reduction, late-move reductions and pruning, futility and exchange
// (SEE) pruning, a check extension, killer and history move ordering, and a
// quiescence search of captures and promotions. Parameters follow the Rust
// engine's defaults (src/params.rs) where it has the same idea.
#pragma once
#include "nnue.h"

#define MAX_PLY 64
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
#define INF 32000
#define MATE 31000
#define MATE_BOUND 30000
#define NO_EVAL (-32001)
#define TT_BITS 14
#define TT_SIZE (1 << TT_BITS)
#define HIST_KEYS 640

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
// How the current child is being searched.
#define C_RED 0   // reduced, null window
#define C_NW 1    // full depth, null window
#define C_FULL 2  // full depth, full window (PV)

struct Frame {
    i32 alpha, beta, depth, eval, raw_eval, best, orig_alpha, ret, new_depth, red_depth;
    u16 best_move, tt_move, cur_move, n_moves, idx, searched, quiets_n, pad;
    u8 state, pv, in_check, ckind, skip_quiets, improving, pad1, pad2;
    u16 quiets[48];
};

struct SearchState {
    u32 nodes, soft, hard;
    i32 depth, asp_alpha, asp_beta, asp_delta;
    i32 best_score;
    u16 best_move;
    u8 done, pad;
};

struct Game {
    SearchState s;
    i32 ply;
    i32 hist_n;              // game positions before the root (hist_keys)
    u64 hist_keys[HIST_KEYS];
    Frame f[MAX_PLY + 1];
    Position pos[MAX_PLY + 1];
    Move ml[MAX_PLY][MAX_MOVES];
    i32 ms[MAX_PLY][MAX_MOVES];
    Move killers[MAX_PLY + 1][2];
    i16 history[2][4096];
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
FN void hist_add(DEV i16 &h, int bonus) {
    int v = h;
    int a = bonus < 0 ? -bonus : bonus;
    v += bonus - v * a / 16384;
    h = (i16)(v > 16000 ? 16000 : v < -16000 ? -16000 : v);
}

// ---- the network at a node ----
#if defined(DEBUG_SEARCH) && !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
// Debug builds: every evaluated accumulator must equal a full rebuild.
static void debug_check_acc(TB, NC, NetW W, GM, int ply, const Position &p) {
    static i16 full[NN_H];
    static u16 rows[512];
    for (int persp = 0; persp < 2; persp++) {
        acc_refresh(T, N, W, p, persp, full, rows, 0, 1);
        if (memcmp(full, g.acc[ply][persp], sizeof full)) {
            fprintf(stderr, "accumulator mismatch at ply %d persp %d: %s\n", ply, persp, to_fen(p).c_str());
            for (int q = 1; q <= ply; q++) fprintf(stderr, "  ply %d: %s (move %s)\n", q, to_fen(g.pos[q]).c_str(), move_uci(g.f[q - 1].cur_move).c_str());
            abort();
        }
    }
}
#endif
FN int node_eval(TB, NC, NetW W, GM, int ply, THR const Position &p, int lane, int lanes) {
#if defined(DEBUG_SEARCH) && !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
    debug_check_acc(T, N, W, g, ply, p);
#endif
    int b = out_bucket(occ_of(p));
    i32 z[NN_L1];
    l1_partial(W, g.acc[ply][p.stm], g.acc[ply][p.stm ^ 1], b, z, lane, lanes);
    for (int j = 0; j < NN_L1; j++) z[j] = lanes_sum(z[j]);
    int e = nn_tail(N, b, z);
    // Fade towards a draw as the fifty-move counter runs.
    e = e * (200 - (int)p.halfmove) / 200;
    return e > MATE_BOUND - 1 ? MATE_BOUND - 1 : e < -MATE_BOUND + 1 ? -MATE_BOUND + 1 : e;
}

// The root's accumulators from scratch.
FN void root_refresh(TB, NC, NetW W, GM, THR const Position &p, int lane, int lanes) {
    u16 rows[512];
    for (int persp = 0; persp < 2; persp++) acc_refresh(T, N, W, p, persp, g.acc[0][persp], rows, lane, lanes);
}

// The child of `ply` after `m`: its board and accumulators.
FN void make_child(TB, NC, NetW W, GM, int ply, THR const Position &p, Move m, THR Position &c, int lane, int lanes) {
    c = p;
    make_move(T, c, m);
    u32 recs[MAX_RECORDS];
    int nrec = x_move_records(T, N, p, m, recs);
    for (int persp = 0; persp < 2; persp++) {
        if (persp == p.stm && needs_refresh(N, p, m)) {
            u16 rows[512];
            acc_refresh(T, N, W, c, persp, g.acc[ply + 1][persp], rows, lane, lanes);
            continue;
        }
        Orient o = orient_of(N, king_sq(c, persp), persp);
        u32 pa[4], ps[4];
        u16 xa[MAX_RECORDS + 2], xs[MAX_RECORDS + 2];
        int na, ns, nxa, nxs;
        move_psq_rows(o, persp, p, m, pa, na, ps, ns);
        move_x_rows(T, N, recs, nrec, persp, o.flip, p.halfmove, c.halfmove, xa, nxa, xs, nxs);
        acc_update(W, g.acc[ply][persp], g.acc[ply + 1][persp], pa, na, ps, ns, xa, nxa, xs, nxs, lane, lanes);
    }
    g.pos[ply + 1] = c;
}

FN void null_child(TB, GM, int ply, THR const Position &p, int lane, int lanes) {
    Position c = p;
    make_null(T, c);
    for (int persp = 0; persp < 2; persp++)
        for (int i = lane; i < NN_H; i += lanes) g.acc[ply + 1][persp][i] = g.acc[ply][persp][i];
    g.pos[ply + 1] = c;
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

FN int captured_type(THR const Position &p, Move m) {
    if (m_flag(m) == F_EP) return PAWN;
    return p.board[m_to(m)] == NO_PIECE ? -1 : piece_type(p.board[m_to(m)]);
}

FN void order_moves(TB, GM, int ply, THR const Position &p, THR const Move *list, int n, Move tt_move, bool qs) {
    for (int i = 0; i < n; i++) {
        Move m = list[i];
        int s;
        if (m == tt_move) {
            s = ORD_TT;
        } else if (m_noisy(m)) {
            int v = captured_type(p, m);
            int val = (v < 0 ? 0 : see_value(v)) + (m_promo(m) ? see_value(m_promo_piece(m)) : 0);
            bool good = qs || see_ge(T, p, m, 0);
            s = (good ? ORD_GOOD : -ORD_GOOD) + val * 16 - piece_type(p.board[m_from(m)]);
        } else if (m == g.killers[ply][0]) {
            s = ORD_KILLER;
        } else if (m == g.killers[ply][1]) {
            s = ORD_KILLER - 1;
        } else {
            s = g.history[p.stm][m & 4095];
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
FN void push_child(GM, int ply, int depth, int alpha, int beta, int pv) {
    DEV Frame &c = g.f[ply + 1];
    c.alpha = alpha;
    c.beta = beta;
    c.depth = depth;
    c.pv = (u8)pv;
    c.state = depth <= 0 ? S_Q_ENTER : S_ENTER;
    c.skip_quiets = 0;
    c.cur_move = MOVE_NULL;
    g.ply = ply + 1;
}

FN void start_root(GM, int depth, int alpha, int beta) {
    DEV Frame &r = g.f[0];
    r.alpha = alpha;
    r.beta = beta;
    r.depth = depth;
    r.pv = 1;
    r.state = S_ENTER;
    r.skip_quiets = 0;
    r.cur_move = MOVE_NULL;
    g.ply = 0;
    g.s.depth = depth;
    g.s.asp_alpha = alpha;
    g.s.asp_beta = beta;
}

// A root search finished with `score`: widen the aspiration window, or take
// the iteration and go deeper (or stop at the soft node limit).
FN void root_done(GM, int score) {
    int d = g.s.asp_delta;
    if (score <= g.s.asp_alpha && g.s.asp_alpha > -INF) {
        g.s.asp_delta = d + d * 58 / 100;
        start_root(g, g.s.depth, score - d > -INF ? score - d : -INF, g.s.asp_beta);
        return;
    }
    if (score >= g.s.asp_beta && g.s.asp_beta < INF) {
        g.s.asp_delta = d + d * 58 / 100;
        start_root(g, g.s.depth, g.s.asp_alpha, score + d < INF ? score + d : INF);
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
    if (nd >= 4 && score > -MATE_BOUND && score < MATE_BOUND) start_root(g, nd, score - 16, score + 16);
    else start_root(g, nd, -INF, INF);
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

// Starts a search of `root` (game positions before it in hist_keys).
FN void search_start(TB, NC, NetW W, GM, THR const Position &root, u32 soft, u32 hard, int lane, int lanes) {
    g.pos[0] = root;
    root_refresh(T, N, W, g, root, lane, lanes);
    g.s.nodes = 0;
    g.s.soft = soft;
    g.s.hard = hard;
    g.s.done = 0;
    g.s.best_move = MOVE_NULL;
    g.s.best_score = 0;
    g.s.asp_delta = 16;
    for (int i = 0; i <= MAX_PLY; i++) g.killers[i][0] = g.killers[i][1] = MOVE_NULL;
    start_root(g, 1, -INF, INF);
}

FN void clear_game_tables(GM) {
    for (int i = 0; i < TT_SIZE; i++) {
        g.tt[i].key = 0;
        g.tt[i].bound = 0;
        g.tt[i].move = 0;
        g.tt[i].depth = 0;
    }
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 4096; i++) g.history[c][i] = 0;
}

// Runs the search for up to `budget` more nodes (or until it is done).
FN void search_run(TB, NC, NetW W, GM, u32 budget, int lane, int lanes) {
    u32 stop = g.s.nodes + budget;
    while (!g.s.done && g.s.nodes < stop) {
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
                ret(g, f.in_check ? 0 : node_eval(T, N, W, g, ply, p, lane, lanes));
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
            int dep = qs ? 0 : f.depth;
            if (!NO_TTCUT && hit && !f.pv && (int)e.depth >= dep &&
                (e.bound == B_EXACT || (e.bound == B_LOWER && tts >= beta) || (e.bound == B_UPPER && tts <= alpha))) {
                ret(g, tts);
                continue;
            }
            // Static evaluation.
            int eval = NO_EVAL;
            f.raw_eval = NO_EVAL;
            if (!f.in_check) {
                eval = (hit && e.eval != NO_EVAL) ? e.eval : node_eval(T, N, W, g, ply, p, lane, lanes);
                f.raw_eval = eval;
                if (!NO_TTEVAL && hit && ((e.bound == B_LOWER && tts > eval) || (e.bound == B_UPPER && tts < eval) || e.bound == B_EXACT) &&
                    tts > -MATE_BOUND && tts < MATE_BOUND)
                    eval = tts;
            }
            f.eval = eval;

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
                order_moves(T, g, ply, p, list, n, f.tt_move, true);
                f.n_moves = (u16)n;
                f.idx = 0;
                f.searched = 0;
                f.best_move = MOVE_NULL;
                f.orig_alpha = alpha;
                f.state = S_Q_MOVES;
                continue;
            }

            f.improving = (ply >= 2 && !f.in_check && g.f[ply - 2].eval != NO_EVAL && eval > g.f[ply - 2].eval) ? 1 : 0;
            if (!f.pv && !f.in_check && ply > 0) {
                // Reverse futility pruning.
                if (!NO_RFP && f.depth <= 2 && eval - 118 * (f.depth - f.improving) >= beta && eval < MATE_BOUND && eval > -MATE_BOUND) {
                    ret(g, (eval + beta) / 2);
                    continue;
                }
                // Null move.
                if (!NO_NMP && f.depth >= 2 && eval >= beta && f.raw_eval >= beta && has_non_pawn_material(p, p.stm) &&
                    g.f[ply - 1].cur_move != MOVE_NULL) {
                    int r = 4 + f.depth * 100 / 269 + ((eval - beta) / 223 < 3 ? (eval - beta) / 223 : 3);
                    null_child(T, g, ply, p, lane, lanes);
                    f.cur_move = MOVE_NULL;
                    f.state = S_AFTER_NULL;
                    push_child(g, ply, f.depth - r, -beta, -beta + 1, 0);
                    continue;
                }
            }
            state = S_AFTER_NULL;  // fall through to move generation (no null search)
            f.ret = INF;           // as if a null search had failed low (-ret < beta)
        }

        if (state == S_AFTER_NULL) {
            if (-f.ret >= f.beta) {
                int s = -f.ret;
                ret(g, s >= MATE_BOUND ? f.beta : s);
                continue;
            }
            Position p = g.pos[ply];
            // Internal iterative reduction: no stored move to start from.
            if (f.depth >= 6 && f.tt_move == MOVE_NULL) f.depth--;
            Move list[MAX_MOVES];
            int n = generate(T, p, list, false);
            if (n == 0) {
                ret(g, f.in_check ? -MATE + ply : 0);
                continue;
            }
            order_moves(T, g, ply, p, list, n, f.tt_move, false);
            f.n_moves = (u16)n;
            f.idx = 0;
            f.searched = 0;
            f.quiets_n = 0;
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
                tt_store(g, p.hash, f.depth, bound, f.best_move, f.best, f.raw_eval, ply);
                ret(g, f.best);
                continue;
            }
            Position p = g.pos[ply];
            bool quiet = !m_noisy(m);
            int depth = f.depth;
            if (!NO_PRUNE && ply > 0 && f.best > -MATE_BOUND) {
                if (quiet) {
                    int sr = f.searched < 63 ? f.searched : 63;
                    int pd = depth - (int)T.lmr[depth < 63 ? depth : 63][sr < 1 ? 1 : sr] / 16;
                    if (pd < 0) pd = 0;
                    int hist = g.history[p.stm][m & 4095];
                    if (!f.skip_quiets && depth <= 8 &&
                        ((int)f.searched >= (4 + depth * depth) / (2 - f.improving) ||
                         (!f.in_check && f.raw_eval + 65 + 64 * pd <= f.alpha)))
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
            Position c;
            make_child(T, N, W, g, ply, p, m, c, lane, lanes);
            bool gives_check = in_check(c);
            int ext = (gives_check && ply < MAX_PLY / 2) ? 1 : 0;
            int new_depth = depth - 1 + ext;
            f.cur_move = m;
            f.new_depth = new_depth;
            if (quiet && f.quiets_n < 48) f.quiets[f.quiets_n++] = m;
            f.state = S_AFTER_CHILD;
            if (!NO_LMR && f.searched >= (f.pv ? 2u : 1u) && depth >= 3 && quiet) {
                int r = (int)T.lmr[depth < 63 ? depth : 63][f.searched + 1 < 63 ? f.searched + 1 : 63] * 64;
                r += (f.pv ? 0 : 1215) - (f.improving ? 1165 : 0) - (gives_check ? 949 : 0) - (f.in_check ? 1070 : 0);
                if (m == g.killers[ply][0] || m == g.killers[ply][1]) r -= 1126;
                r -= g.history[p.stm][m & 4095] * 1024 / 5628;
                int red = new_depth - r / 1024;
                if (red > new_depth) red = new_depth;
                if (red < 1) red = 1;
                f.red_depth = red;
                f.ckind = C_RED;
                push_child(g, ply, red, -f.alpha - 1, -f.alpha, 0);
            } else if (!f.pv || f.searched > 0) {
                f.ckind = C_NW;
                push_child(g, ply, new_depth, -f.alpha - 1, -f.alpha, 0);
            } else {
                f.ckind = C_FULL;
                push_child(g, ply, new_depth, -f.beta, -f.alpha, 1);
            }
            continue;
        }

        if (state == S_AFTER_CHILD) {
            int score = -f.ret;
            // Re-searches: a reduced move that beats alpha at full depth, then
            // (in PV nodes) a null-window score inside the window with it.
            if (f.ckind == C_RED && score > f.alpha && f.red_depth < f.new_depth) {
                f.ckind = C_NW;
                f.state = S_AFTER_CHILD;
                push_child(g, ply, f.new_depth, -f.alpha - 1, -f.alpha, 0);
                continue;
            }
            if (f.ckind != C_FULL && f.pv && score > f.alpha && score < f.beta) {
                f.ckind = C_FULL;
                f.state = S_AFTER_CHILD;
                push_child(g, ply, f.new_depth, -f.beta, -f.alpha, 1);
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
                        int stm = g.pos[ply].stm;
                        if (!m_noisy(m)) {
                            if (g.killers[ply][0] != m) {
                                g.killers[ply][1] = g.killers[ply][0];
                                g.killers[ply][0] = m;
                            }
                            int bonus = 179 * f.depth - 119;
                            bonus = bonus > 1533 ? 1533 : bonus < 0 ? 0 : bonus;
                            int malus = 170 * f.depth - 73;
                            malus = malus > 1957 ? 1957 : malus < 0 ? 0 : malus;
                            for (int i = 0; i < f.quiets_n; i++) {
                                Move q = f.quiets[i];
                                hist_add(g.history[stm][q & 4095], q == m ? bonus : -malus);
                            }
                        }
                        tt_store(g, g.pos[ply].hash, f.depth, B_LOWER, m, score, f.raw_eval, ply);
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
                if (!m_promo(m) && f.raw_eval + (v < 0 ? 0 : see_value(v)) + 498 <= f.alpha) continue;
                if (!m_promo(m) && f.raw_eval + 52 <= f.alpha && !see_ge(T, p, m, 1)) {
                    if (f.raw_eval + 52 > f.best) f.best = f.raw_eval + 52;
                    continue;
                }
                if (!see_ge(T, p, m, 0)) continue;
            }
            f.searched++;
            Position c;
            make_child(T, N, W, g, ply, p, m, c, lane, lanes);
            f.cur_move = m;
            f.state = S_Q_AFTER;
            push_child(g, ply, f.depth > 0 ? 0 : f.depth - 1, -f.beta, -f.alpha, f.pv);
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
}
