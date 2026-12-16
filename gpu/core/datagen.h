// Self-play games for training data, as `ironrook datagen` plays them
// (src/datagen.rs `play_game`): random or plausible openings, a search of a
// few thousand nodes a move, win and draw adjudication, and every move
// recorded with its score (white's view), or SKIP when the position is not
// a training position (in check, a capture or promotion chosen, a mate score).
//
// A game is a state machine in its own memory (`DataGame` beside `Game`),
// advanced a budget of nodes at a time, so GPU launches can stop anywhere.
#pragma once
#include "search.h"

#define DG_MAX_MOVES 600
#define SKIP_SCORE (-32768)

struct DgConfig {
    u32 soft_nodes, jitter_pct, hard_nodes;
    u32 random_plies, plausible_pct, plausible_extra, plausible_random_first;
    i32 plausible_margin;
    i32 win_score, win_plies, draw_ply, draw_score, draw_plies;
};

#define DG_NEW 0
#define DG_OPENING 1
#define DG_FIRST 2   // the opening's check search is running
#define DG_MOVE 3    // the next move's search is about to start
#define DG_SEARCH 4  // the move's search is running
#define DG_OVER 5    // the game is finished, waiting to be written

struct DataGame {
    u64 rng;
    u32 state, opening_plies, opening_done, plausible;
    u32 soft;
    i32 win_run, draw_run, ply;
    u32 n;
    u32 result;  // white's view: 0 loss, 1 draw, 2 win
    u32 games_done, rejected;
    Position cur;
    Position start;
    Move moves[DG_MAX_MOVES];
    i16 scores[DG_MAX_MOVES];
};

#define DG DEV DataGame &d

FN u64 dg_rand(DG) {
    d.rng += C64(0x9E3779B97F4A7C15);
    u64 z = d.rng;
    z = (z ^ (z >> 30)) * C64(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * C64(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

FN u32 dg_below(DG, u32 n) { return (u32)(dg_rand(d) % (u64)n); }

// A game-ending repetition: the third occurrence (positions in hist_keys).
FN bool dg_repeated(GM, THR const Position &p) {
    int n = g.hist_n;
    int limit = (int)p.halfmove < n ? (int)p.halfmove : n;
    int count = 0;
    for (int k = 4; k <= limit; k += 2)
        if (g.hist_keys[n - k] == p.hash) count++;
    return count >= 2;
}

FN void dg_push_key(GM, u64 key) {
    if (g.hist_n < HIST_KEYS) g.hist_keys[g.hist_n++] = key;
}

// A random move among the reasonable ones: no material given away (SEE), and
// the network's score afterwards within the margin of the best. Uses
// acc[1] as scratch.
FN Move plausible_move(TB, NC, NetW W, GM, DG, CSTC DgConfig &cfg, THR const Position &p, THR const Move *list, int n, int lane,
                       int lanes) {
    int best = -INF;
    int k = 0;
    u16 rows[512];
    for (int i = 0; i < n; i++) {
        if (!see_ge(T, p, list[i], 0)) continue;
        Position c = p;
        make_move(T, c, list[i]);
        for (int persp = 0; persp < 2; persp++) acc_refresh(T, N, W, c, persp, g.acc[1][persp], rows, lane, lanes);
        int b = out_bucket(occ_of(c));
        i32 z[NN_L1];
        l1_partial(W, g.acc[1][c.stm], g.acc[1][c.stm ^ 1], b, z, lane, lanes);
        for (int j = 0; j < NN_L1; j++) z[j] = lanes_sum(z[j]);
        int e = -nn_tail(N, b, z);
        g.ml[0][k] = list[i];
        g.ms[0][k] = e;
        k++;
        if (e > best) best = e;
    }
    if (k == 0) return list[dg_below(d, (u32)n)];
    int good = 0;
    for (int i = 0; i < k; i++)
        if (g.ms[0][i] >= best - cfg.plausible_margin) good++;
    int pick = (int)dg_below(d, (u32)good);
    for (int i = 0; i < k; i++)
        if (g.ms[0][i] >= best - cfg.plausible_margin && pick-- == 0) return g.ml[0][i];
    return g.ml[0][0];
}

FN void dg_start_search(TB, NC, NetW W, GM, DG, CSTC DgConfig &cfg, int lane, int lanes) {
    Position p = d.cur;
    search_start(T, N, W, g, p, d.soft, cfg.hard_nodes, lane, lanes);
}

// Advances the game by up to `budget` nodes, or until it is over (DG_OVER).
FN void dg_step(TB, NC, NetW W, GM, DG, CSTC DgConfig &cfg, u32 budget, int lane, int lanes) {
    u32 used = 0;
    while (used < budget && d.state != DG_OVER) {
        if (d.state == DG_NEW) {
            {
                Position p;
                // The standard start position, built from the tables.
                for (int i = 0; i < 6; i++) p.pieces[i] = 0;
                p.colors[0] = p.colors[1] = 0;
                p.hash = 0;
                for (int i = 0; i < 64; i++) p.board[i] = NO_PIECE;
                const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
                for (int f = 0; f < 8; f++) {
                    pos_put(T, p, f, make_piece(WHITE, back[f]));
                    pos_put(T, p, 8 + f, make_piece(WHITE, PAWN));
                    pos_put(T, p, 48 + f, make_piece(BLACK, PAWN));
                    pos_put(T, p, 56 + f, make_piece(BLACK, back[f]));
                }
                p.stm = WHITE;
                p.castling = 15;
                p.hash ^= T.zobrist_castle[15];
                p.ep = NO_SQ;
                p.halfmove = 0;
                p.fullmove = 1;
                p.pad = 0;
                update_check_info(T, p);
                d.cur = p;
            }
            g.hist_n = 0;
            d.plausible = dg_below(d, 100) < cfg.plausible_pct ? 1 : 0;
            d.opening_plies = cfg.random_plies + dg_below(d, 2) + (d.plausible ? cfg.plausible_extra : 0);
            d.opening_done = 0;
            d.state = DG_OPENING;
            continue;
        }
        if (d.state == DG_OPENING) {
            Position p = d.cur;
            if (d.opening_done < d.opening_plies) {
                Move list[MAX_MOVES];
                int n = generate(T, p, list, false);
                if (n == 0) {
                    d.rejected++;
                    d.state = DG_NEW;
                    continue;
                }
                Move m = (d.plausible && d.opening_done >= cfg.plausible_random_first)
                             ? plausible_move(T, N, W, g, d, cfg, p, list, n, lane, lanes)
                             : list[dg_below(d, (u32)n)];
                dg_push_key(g, p.hash);
                make_move(T, p, m);
                d.cur = p;
                d.opening_done++;
                used += 64;
                continue;
            }
            // Reject openings that are already decided (a search must agree).
            Move list[MAX_MOVES];
            if (generate(T, p, list, false) == 0) {
                d.rejected++;
                d.state = DG_NEW;
                continue;
            }
            clear_game_tables(g);
            u32 j = cfg.soft_nodes * cfg.jitter_pct / 100;
            d.soft = cfg.soft_nodes - j + dg_below(d, 2 * j + 1);
            dg_start_search(T, N, W, g, d, cfg, lane, lanes);
            d.state = DG_FIRST;
            continue;
        }
        if (d.state == DG_FIRST || d.state == DG_SEARCH) {
            u32 before = g.s.nodes;
            search_run(T, N, W, g, budget - used, lane, lanes);
            used += g.s.nodes - before + 1;
            if (!g.s.done) continue;
            int score = g.s.best_score;
            if (d.state == DG_FIRST) {
                if (score > 1000 || score < -1000) {
                    d.rejected++;
                    d.state = DG_NEW;
                    continue;
                }
                d.start = d.cur;
                d.n = 0;
                d.win_run = 0;
                d.draw_run = 0;
                d.ply = (i32)d.opening_plies;
                d.state = DG_MOVE;
                continue;
            }
            Position p = d.cur;
            int white = p.stm == WHITE ? score : -score;
            if (white >= cfg.win_score) d.win_run = (d.win_run > 0 ? d.win_run : 0) + 1;
            else if (white <= -cfg.win_score) d.win_run = (d.win_run < 0 ? d.win_run : 0) - 1;
            else d.win_run = 0;
            if (d.win_run >= cfg.win_plies || d.win_run <= -cfg.win_plies) {
                d.result = d.win_run > 0 ? 2 : 0;
                d.state = DG_OVER;
                continue;
            }
            if (d.ply >= cfg.draw_ply && white <= cfg.draw_score && white >= -cfg.draw_score) {
                if (++d.draw_run >= cfg.draw_plies) {
                    d.result = 1;
                    d.state = DG_OVER;
                    continue;
                }
            } else {
                d.draw_run = 0;
            }
            Move m = g.s.best_move;
            bool trainable = !in_check(p) && !m_noisy(m) && score < MATE_BOUND && score > -MATE_BOUND;
            if (d.n < DG_MAX_MOVES) {
                d.moves[d.n] = m;
                d.scores[d.n] = trainable ? (i16)white : (i16)SKIP_SCORE;
                d.n++;
            }
            dg_push_key(g, p.hash);
            make_move(T, p, m);
            d.cur = p;
            d.ply++;
            d.state = DG_MOVE;
            continue;
        }
        if (d.state == DG_MOVE) {
            Position p = d.cur;
            Move list[MAX_MOVES];
            int n = generate(T, p, list, false);
            if (n == 0) {
                d.result = in_check(p) ? (p.stm == WHITE ? 0u : 2u) : 1u;
                d.state = DG_OVER;
                continue;
            }
            if (p.halfmove >= 100 || insufficient_material(p) || dg_repeated(g, p) || d.ply >= 500 || d.n >= DG_MAX_MOVES - 1) {
                d.result = 1;
                d.state = DG_OVER;
                continue;
            }
            dg_start_search(T, N, W, g, d, cfg, lane, lanes);
            d.state = DG_SEARCH;
            continue;
        }
    }
}

#if !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
#include <vector>
// The `.games` layout of src/datagen.rs (`GameData::compact`): a 34-byte
// header (the start position as a training record, [28] result, [29]
// castling rights, [30..32] en-passant square or 64), the move count, then
// per move the move and its score (white's view, or SKIP).
static void append_compact(const DataGame &d, std::vector<u8> &out) {
    u8 h[34] = {0};
    const Position &p = d.start;
    u64 occ = p.colors[0] | p.colors[1];
    for (int i = 0; i < 8; i++) h[i] = (u8)(occ >> (8 * i));
    u64 b = occ;
    int i = 0;
    while (b) {
        int sq = __builtin_ctzll(b);
        b &= b - 1;
        int pc = p.board[sq];
        u8 nib = (u8)(piece_type(pc) | (piece_color(pc) << 3));
        h[8 + i / 2] |= (u8)(nib << (4 * (i % 2)));
        i++;
    }
    h[24] = p.stm;
    h[25] = (u8)(p.halfmove > 255 ? 255 : p.halfmove);
    h[28] = (u8)d.result;
    h[29] = p.castling;
    u16 ep = p.ep;
    h[30] = (u8)ep;
    h[31] = (u8)(ep >> 8);
    h[32] = (u8)d.n;
    h[33] = (u8)(d.n >> 8);
    out.insert(out.end(), h, h + 34);
    for (u32 k = 0; k < d.n; k++) {
        u16 m = d.moves[k];
        i16 s = d.scores[k];
        u8 r[4] = {(u8)m, (u8)(m >> 8), (u8)(u16)s, (u8)((u16)s >> 8)};
        out.insert(out.end(), r, r + 4);
    }
}

static DgConfig gen17_config(u32 soft_nodes) {
    DgConfig c;
    c.soft_nodes = soft_nodes;
    c.jitter_pct = 20;
    c.hard_nodes = 100000;
    c.random_plies = 8;
    c.plausible_pct = 50;
    c.plausible_extra = 4;
    c.plausible_random_first = 2;
    c.plausible_margin = 30;
    c.win_score = 1000;
    c.win_plies = 6;
    c.draw_ply = 60;
    c.draw_score = 20;
    c.draw_plies = 8;
    return c;
}
#endif
