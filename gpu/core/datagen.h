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
#define DG_PLAUSIBLE 6  // scoring the candidates of a plausible opening move

struct DataGame {
    u64 rng;
    u32 state, opening_plies, opening_done, plausible;
    u32 soft;
    i32 win_run, draw_run, ply;
    u32 n;
    u32 result;  // white's view: 0 loss, 1 draw, 2 win
    u32 games_done, rejected;
    u32 pl_k, pl_n;  // plausible-move scoring: next candidate, candidates
    i32 pl_best;
    u32 searches;      // statistics: searches finished,
    u32 search_nodes;  // their nodes (wraps; read as a rate),
    u32 made;          // training positions recorded so far (all games of this slot)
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

// Plausible opening moves: a random move among the reasonable ones (no
// material given away by SEE, the network's score afterwards within the
// margin of the best). The candidates are scored one network request at a
// time (into accumulator slot 1); g.ml[0] / g.ms[0] hold them.
FN void dg_plausible_begin(TB, GM, DG, THR const Position &p) {
    Move list[MAX_MOVES];
    int n = generate(T, p, list, false);
    int k = 0;
    for (int i = 0; i < n; i++)
        if (see_ge(T, p, list[i], 0)) g.ml[0][k++] = list[i];
    d.pl_n = (u32)k;
    d.pl_k = 0;
    d.pl_best = -INF;
}

FN void dg_start_search(TB, NC, GM, DG, CSTC DgConfig &cfg) {
    Position p = d.cur;
    search_start(T, N, g, p, d.soft, cfg.hard_nodes);
}

FN void dg_play_opening_move(TB, GM, DG, Move m) {
    Position p = d.cur;
    dg_push_key(g, p.hash);
    make_move(T, p, m);
    d.cur = p;
    d.opening_done++;
    d.state = DG_OPENING;
}

// Advances the game's scalar side until it posts a network request, is over
// (DG_OVER), or has spent `budget` nodes. Run nn_exec between calls.
FN u32 dg_step(TB, NC, GM, SH, DG, CSTC DgConfig &cfg, u32 budget) {
    u32 used = 0;
    while (used < budget && d.state != DG_OVER && !g.pending) {
        if (d.state == DG_NEW) {
            Position p;
            for (int i = 0; i < 6; i++) p.pieces[i] = 0;
            p.colors[0] = p.colors[1] = 0;
            p.hash = 0;
            p.pawn_hash = 0;
            p.np_hash[0] = p.np_hash[1] = 0;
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
                if (d.plausible && d.opening_done >= cfg.plausible_random_first) {
                    dg_plausible_begin(T, g, d, p);
                    if (d.pl_n == 0) {
                        dg_play_opening_move(T, g, d, list[dg_below(d, (u32)n)]);
                    } else {
                        d.state = DG_PLAUSIBLE;
                    }
                } else {
                    dg_play_opening_move(T, g, d, list[dg_below(d, (u32)n)]);
                }
                used += 16;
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
            dg_start_search(T, N, g, d, cfg);
            d.state = DG_FIRST;
            continue;
        }
        if (d.state == DG_PLAUSIBLE) {
            // The candidate before pl_k has just been scored (if any).
            if (d.pl_k > 0) {
                int e = -g.eval_result;
                g.ms[0][d.pl_k - 1] = e;
                if (e > d.pl_best) d.pl_best = e;
            }
            if (d.pl_k < d.pl_n) {
                Position c = d.cur;
                make_move(T, c, g.ml[0][d.pl_k]);
                request_both_refresh(T, N, g, 1, c);
                request_eval(g, 1, c);
                d.pl_k++;
                used += 16;
                continue;
            }
            int good = 0;
            for (u32 i = 0; i < d.pl_n; i++)
                if (g.ms[0][i] >= d.pl_best - cfg.plausible_margin) good++;
            int pick = (int)dg_below(d, (u32)good);
            Move m = g.ml[0][0];
            for (u32 i = 0; i < d.pl_n; i++)
                if (g.ms[0][i] >= d.pl_best - cfg.plausible_margin && pick-- == 0) {
                    m = g.ml[0][i];
                    break;
                }
            dg_play_opening_move(T, g, d, m);
            continue;
        }
        if (d.state == DG_FIRST || d.state == DG_SEARCH) {
            used += search_step(T, N, g, h, budget - used);
            if (!g.s.done) continue;
            d.searches++;
            d.search_nodes += g.s.nodes;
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
                d.made += trainable ? 1u : 0u;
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
            dg_start_search(T, N, g, d, cfg);
            d.state = DG_SEARCH;
            continue;
        }
    }
    return used;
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
