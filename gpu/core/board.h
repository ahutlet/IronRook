// The board, made by copy (`make` on a copy, no unmake), and fully legal
// move generation: the same rules, hash keys and en-passant convention as
// src/position.rs, so games written here read back in the Rust tools.
#pragma once
#include "tables.h"

#define WK 1
#define WQ 2
#define BK 4
#define BQ 8
#ifndef MAX_MOVES
#define MAX_MOVES 256
#endif

struct Position {
    u64 pieces[6];
    u64 colors[2];
    u64 hash;
    u64 pawn_hash;   // the pawns alone (pawn correction history)
    u64 np_hash[2];  // each side's pieces other than pawns (non-pawn correction)
    u64 checkers;  // enemy pieces giving check to the side to move
    u64 pinned;    // the side to move's pieces pinned to its own king
    u16 halfmove;
    u16 fullmove;
    u8 board[64];
    u8 stm;
    u8 castling;
    u8 ep;  // set only when a legal en-passant capture exists (as in Rust)
    u8 pad;
};

FN u64 occ_of(THR const Position &p) { return p.colors[0] | p.colors[1]; }
FN u64 pieces_of(THR const Position &p, int c, int pt) { return p.pieces[pt] & p.colors[c]; }
FN int king_sq(THR const Position &p, int c) { return lsb(pieces_of(p, c, KING)); }
FN bool in_check(THR const Position &p) { return p.checkers != 0; }

FN void pos_put(TB, THR Position &p, int sq, int pc) {
    u64 b = bit(sq);
    p.pieces[piece_type(pc)] |= b;
    p.colors[piece_color(pc)] |= b;
    p.board[sq] = (u8)pc;
    p.hash ^= T.zobrist_piece[pc][sq];
    if (piece_type(pc) == PAWN) p.pawn_hash ^= T.zobrist_piece[pc][sq];
    else p.np_hash[piece_color(pc)] ^= T.zobrist_piece[pc][sq];
}

FN int pos_remove(TB, THR Position &p, int sq) {
    int pc = p.board[sq];
    u64 b = bit(sq);
    p.pieces[piece_type(pc)] ^= b;
    p.colors[piece_color(pc)] ^= b;
    p.board[sq] = NO_PIECE;
    p.hash ^= T.zobrist_piece[pc][sq];
    if (piece_type(pc) == PAWN) p.pawn_hash ^= T.zobrist_piece[pc][sq];
    else p.np_hash[piece_color(pc)] ^= T.zobrist_piece[pc][sq];
    return pc;
}

FN u64 attackers_to(TB, THR const Position &p, int sq, u64 occ) {
    return (T.pawn[WHITE][sq] & pieces_of(p, BLACK, PAWN)) | (T.pawn[BLACK][sq] & pieces_of(p, WHITE, PAWN)) |
           (T.knight[sq] & p.pieces[KNIGHT]) | (T.king[sq] & p.pieces[KING]) |
           (bishop_attacks(T, sq, occ) & (p.pieces[BISHOP] | p.pieces[QUEEN])) |
           (rook_attacks(T, sq, occ) & (p.pieces[ROOK] | p.pieces[QUEEN]));
}

FN bool attacked_by(TB, THR const Position &p, int sq, int by, u64 occ) {
    u64 them = p.colors[by];
    return (T.knight[sq] & p.pieces[KNIGHT] & them) || (T.pawn[by ^ 1][sq] & p.pieces[PAWN] & them) ||
           (T.king[sq] & p.pieces[KING] & them) ||
           (bishop_attacks(T, sq, occ) & (p.pieces[BISHOP] | p.pieces[QUEEN]) & them) ||
           (rook_attacks(T, sq, occ) & (p.pieces[ROOK] | p.pieces[QUEEN]) & them);
}

FN void update_check_info(TB, THR Position &p) {
    int us = p.stm, them = us ^ 1;
    int k = king_sq(p, us);
    u64 occ = occ_of(p);
    p.checkers = attackers_to(T, p, k, occ) & p.colors[them];
    u64 pinned = 0;
    u64 snipers = ((rook_attacks(T, k, 0) & (p.pieces[ROOK] | p.pieces[QUEEN])) |
                   (bishop_attacks(T, k, 0) & (p.pieces[BISHOP] | p.pieces[QUEEN]))) &
                  p.colors[them];
    while (snipers) {
        int s = pop_lsb(snipers);
        u64 b = between(T, k, s) & occ;
        if (popc(b) == 1) pinned |= b & p.colors[us];
    }
    p.pinned = pinned;
}

// Whether the side to move has a legal en-passant capture onto `ep`.
FN bool ep_capture_legal(TB, THR const Position &p, int ep) {
    int us = p.stm, them = us ^ 1;
    int cap = ep ^ 8;
    int k = king_sq(p, us);
    u64 froms = T.pawn[them][ep] & pieces_of(p, us, PAWN);
    while (froms) {
        int from = pop_lsb(froms);
        u64 occ = (occ_of(p) ^ bit(from) ^ bit(cap)) | bit(ep);
        if (!(attackers_to(T, p, k, occ) & p.colors[them] & ~bit(cap))) return true;
    }
    return false;
}

FN void make_move(TB, THR Position &p, Move m) {
    int from = m_from(m), to = m_to(m), flag = m_flag(m);
    int us = p.stm, them = us ^ 1;
    int pc = p.board[from];
    int ep_candidate = NO_SQ;
    p.hash ^= T.zobrist_side;
    if (p.ep != NO_SQ) {
        p.hash ^= T.zobrist_ep[file_of(p.ep)];
        p.ep = NO_SQ;
    }
    p.halfmove++;
    if (m_capture(m)) {
        pos_remove(T, p, flag == F_EP ? to ^ 8 : to);
        p.halfmove = 0;
    }
    pos_remove(T, p, from);
    pos_put(T, p, to, m_promo(m) ? make_piece(us, m_promo_piece(m)) : pc);
    if (piece_type(pc) == PAWN) {
        p.halfmove = 0;
        if (flag == F_DOUBLE) {
            int ep = (from + to) / 2;
            if (T.pawn[us][ep] & pieces_of(p, them, PAWN)) ep_candidate = ep;
        }
    } else if (flag == F_KCASTLE) {
        pos_put(T, p, to - 1, pos_remove(T, p, to + 1));
    } else if (flag == F_QCASTLE) {
        pos_put(T, p, to + 1, pos_remove(T, p, to - 2));
    }
    u8 c = p.castling & T.castle_mask[from] & T.castle_mask[to];
    if (c != p.castling) {
        p.hash ^= T.zobrist_castle[p.castling] ^ T.zobrist_castle[c];
        p.castling = c;
    }
    if (us == BLACK) p.fullmove++;
    p.stm = (u8)them;
    if (ep_candidate != NO_SQ && ep_capture_legal(T, p, ep_candidate)) {
        p.ep = (u8)ep_candidate;
        p.hash ^= T.zobrist_ep[file_of(ep_candidate)];
    }
    update_check_info(T, p);
}

// A pass, for null-move pruning (never while in check); the fifty-move clock stays.
FN void make_null(TB, THR Position &p) {
    p.hash ^= T.zobrist_side;
    if (p.ep != NO_SQ) {
        p.hash ^= T.zobrist_ep[file_of(p.ep)];
        p.ep = NO_SQ;
    }
    p.stm ^= 1;
    update_check_info(T, p);
}

FN bool insufficient_material(THR const Position &p) {
    if (p.pieces[PAWN] | p.pieces[ROOK] | p.pieces[QUEEN]) return false;
    return popc(p.pieces[KNIGHT] | p.pieces[BISHOP]) <= 1;
}

FN bool has_non_pawn_material(THR const Position &p, int us) {
    return (p.colors[us] & ~(p.pieces[PAWN] | p.pieces[KING])) != 0;
}

// ---- legal move generation ----

FN void add_promos(THR Move *list, THR int &n, int from, int to, bool cap) {
    int base = cap ? F_PROMO_CAP : F_PROMO;
    // Queen first: the order search tries them in when nothing else ranks them.
    list[n++] = mk_move(from, to, base + 3);
    list[n++] = mk_move(from, to, base + 0);
    list[n++] = mk_move(from, to, base + 2);
    list[n++] = mk_move(from, to, base + 1);
}

// Every legal move (noisy_only: captures and promotions only). Returns the count.
FN int generate(TB, THR const Position &p, THR Move *list, bool noisy_only) {
    int n = 0;
    int us = p.stm, them = us ^ 1;
    u64 own = p.colors[us], enemy = p.colors[them], occ = own | enemy;
    int k = king_sq(p, us);

    // King moves: squares not attacked once the king has left its square.
    {
        u64 targets = T.king[k] & ~own;
        if (noisy_only) targets &= enemy;
        u64 occ_nk = occ ^ bit(k);
        while (targets) {
            int to = pop_lsb(targets);
            if (!attacked_by(T, p, to, them, occ_nk)) list[n++] = mk_move(k, to, (enemy & bit(to)) ? F_CAPTURE : F_QUIET);
        }
    }
    int nchk = popc(p.checkers);
    if (nchk > 1) return n;

    u64 target = ~own;
    if (nchk == 1) {
        int c = lsb(p.checkers);
        target = between(T, k, c) | p.checkers;
    }
    u64 pinned = p.pinned;

    // Pawns.
    {
        u64 pawns = pieces_of(p, us, PAWN);
        int up = us == WHITE ? 8 : -8;
        u64 rank7 = us == WHITE ? C64(0x00FF000000000000) : C64(0x000000000000FF00);
        u64 rank3 = us == WHITE ? C64(0x0000000000FF0000) : C64(0x0000FF0000000000);
        while (pawns) {
            int from = pop_lsb(pawns);
            u64 allow = (pinned & bit(from)) ? line_through(T, k, from) : ~(u64)0;
            bool promo = (bit(from) & rank7) != 0;
            // Captures.
            u64 caps = T.pawn[us][from] & enemy & target & allow;
            while (caps) {
                int to = pop_lsb(caps);
                if (promo) add_promos(list, n, from, to, true);
                else list[n++] = mk_move(from, to, F_CAPTURE);
            }
            // En passant (checked by playing it out: covers pins and discovered checks).
            if (p.ep != NO_SQ && (T.pawn[us][from] & bit(p.ep))) {
                int cap = p.ep ^ 8;
                u64 o2 = (occ ^ bit(from) ^ bit(cap)) | bit(p.ep);
                if (!(attackers_to(T, p, k, o2) & enemy & ~bit(cap))) list[n++] = mk_move(from, p.ep, F_EP);
            }
            // Pushes.
            int to = from + up;
            if (!(occ & bit(to))) {
                if ((bit(to) & target & allow) && (promo || !noisy_only)) {
                    if (promo) add_promos(list, n, from, to, false);
                    else list[n++] = mk_move(from, to, F_QUIET);
                }
                int to2 = to + up;
                if (!noisy_only && (bit(to) & rank3) && !(occ & bit(to2)) && (bit(to2) & target & allow))
                    list[n++] = mk_move(from, to2, F_DOUBLE);
            }
        }
    }
    // Knights (a pinned knight never moves), bishops, rooks, queens.
    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        u64 b = pieces_of(p, us, pt);
        if (pt == KNIGHT) b &= ~pinned;
        while (b) {
            int from = pop_lsb(b);
            u64 a = pt == KNIGHT ? T.knight[from]
                    : pt == BISHOP ? bishop_attacks(T, from, occ)
                    : pt == ROOK ? rook_attacks(T, from, occ)
                                 : queen_attacks(T, from, occ);
            a &= target;
            if (pinned & bit(from)) a &= line_through(T, k, from);
            if (noisy_only) a &= enemy;
            while (a) {
                int to = pop_lsb(a);
                list[n++] = mk_move(from, to, (enemy & bit(to)) ? F_CAPTURE : F_QUIET);
            }
        }
    }
    // Castling (never noisy, never out of check).
    if (!noisy_only && nchk == 0) {
        if (us == WHITE) {
            if ((p.castling & WK) && !(occ & C64(0x60)) && !attacked_by(T, p, 5, them, occ) && !attacked_by(T, p, 6, them, occ))
                list[n++] = mk_move(4, 6, F_KCASTLE);
            if ((p.castling & WQ) && !(occ & C64(0x0E)) && !attacked_by(T, p, 3, them, occ) && !attacked_by(T, p, 2, them, occ))
                list[n++] = mk_move(4, 2, F_QCASTLE);
        } else {
            if ((p.castling & BK) && !(occ & C64(0x6000000000000000)) && !attacked_by(T, p, 61, them, occ) &&
                !attacked_by(T, p, 62, them, occ))
                list[n++] = mk_move(60, 62, F_KCASTLE);
            if ((p.castling & BQ) && !(occ & C64(0x0E00000000000000)) && !attacked_by(T, p, 59, them, occ) &&
                !attacked_by(T, p, 58, them, occ))
                list[n++] = mk_move(60, 58, F_QCASTLE);
        }
    }
    return n;
}

// Perft without recursion (GPU kernels may not recurse): an explicit stack.
#define PERFT_MAX_DEPTH 8
FN u64 perft(TB, THR const Position &root, int depth) {
    if (depth <= 0) return 1;
    Position stack[PERFT_MAX_DEPTH];
    Move moves[PERFT_MAX_DEPTH][MAX_MOVES];
    int count[PERFT_MAX_DEPTH], idx[PERFT_MAX_DEPTH];
    u64 nodes = 0;
    stack[0] = root;
    count[0] = generate(T, stack[0], moves[0], false);
    idx[0] = 0;
    if (depth == 1) return (u64)count[0];
    int ply = 0;
    while (ply >= 0) {
        if (idx[ply] >= count[ply]) {
            ply--;
            continue;
        }
        stack[ply + 1] = stack[ply];
        make_move(T, stack[ply + 1], moves[ply][idx[ply]++]);
        if (ply + 2 == depth) {
            nodes += (u64)generate(T, stack[ply + 1], moves[ply + 1], false);
        } else {
            ply++;
            count[ply] = generate(T, stack[ply], moves[ply], false);
            idx[ply] = 0;
        }
    }
    return nodes;
}

#if !defined(__METAL_VERSION__) && !defined(__CUDA_ARCH__)
// ---- host-side helpers ----
#include <string>
#include <sstream>

static bool from_fen(const Tables &T, const std::string &fen, Position &p) {
    p = Position{};
    for (int i = 0; i < 64; i++) p.board[i] = NO_PIECE;
    p.ep = NO_SQ;
    std::istringstream in(fen);
    std::string placement, side, castle = "-", ep = "-";
    int hm = 0, fm = 1;
    in >> placement >> side >> castle >> ep >> hm >> fm;
    int sq = 56;
    for (char c : placement) {
        if (c == '/') {
            sq -= 16;
        } else if (c >= '1' && c <= '8') {
            sq += c - '0';
        } else {
            const char *chars = "PpNnBbRrQqKk";
            const char *f = std::char_traits<char>::find(chars, 12, c);
            if (!f || sq < 0 || sq > 63) return false;
            pos_put(T, p, sq++, (int)(f - chars));
        }
    }
    p.stm = side == "b" ? BLACK : WHITE;
    if (p.stm == BLACK) p.hash ^= T.zobrist_side;
    for (char c : castle) p.castling |= c == 'K' ? WK : c == 'Q' ? WQ : c == 'k' ? BK : c == 'q' ? BQ : 0;
    p.hash ^= T.zobrist_castle[p.castling];
    p.halfmove = (u16)hm;
    p.fullmove = (u16)(fm < 1 ? 1 : fm);
    if (ep.size() == 2) {
        int e = (ep[1] - '1') * 8 + (ep[0] - 'a');
        if (e >= 0 && e < 64 && ep_capture_legal(T, p, e)) {
            p.ep = (u8)e;
            p.hash ^= T.zobrist_ep[file_of(e)];
        }
    }
    update_check_info(T, p);
    return true;
}

static std::string to_fen(const Position &p) {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int pc = p.board[r * 8 + f];
            if (pc == NO_PIECE) {
                empty++;
                continue;
            }
            if (empty) s += (char)('0' + empty), empty = 0;
            s += "PpNnBbRrQqKk"[pc];
        }
        if (empty) s += (char)('0' + empty);
        if (r) s += '/';
    }
    s += p.stm == WHITE ? " w " : " b ";
    std::string c;
    if (p.castling & WK) c += 'K';
    if (p.castling & WQ) c += 'Q';
    if (p.castling & BK) c += 'k';
    if (p.castling & BQ) c += 'q';
    s += c.empty() ? "-" : c;
    s += " ";
    if (p.ep != NO_SQ) {
        s += (char)('a' + file_of(p.ep));
        s += (char)('1' + rank_of(p.ep));
    } else {
        s += "-";
    }
    s += " " + std::to_string(p.halfmove) + " " + std::to_string(p.fullmove);
    return s;
}

static std::string move_uci(Move m) {
    if (m == MOVE_NULL) return "0000";
    std::string s;
    s += (char)('a' + file_of(m_from(m)));
    s += (char)('1' + rank_of(m_from(m)));
    s += (char)('a' + file_of(m_to(m)));
    s += (char)('1' + rank_of(m_to(m)));
    if (m_promo(m)) s += "nbrq"[m_promo_piece(m) - KNIGHT];
    return s;
}
#endif
