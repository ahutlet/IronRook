//! Legal move generation with pin and check masks (no make/test/unmake).

use crate::attacks::*;
use crate::position::*;
use crate::types::*;

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NULL; MAX_MOVES], len: 0 }
    }

    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        // SAFETY: no chess position has more than 218 legal moves.
        unsafe { *self.moves.get_unchecked_mut(self.len) = m };
        self.len += 1;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> Move {
        self.moves[i]
    }

    #[inline(always)]
    pub fn swap(&mut self, a: usize, b: usize) {
        self.moves.swap(a, b);
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, m: Move) {
        self.moves[i] = m;
    }

    /// Keeps only the first `n` moves.
    #[inline(always)]
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }

    pub fn iter(&self) -> impl Iterator<Item = Move> + '_ {
        self.as_slice().iter().copied()
    }
}

/// Every legal move.
pub fn generate_all(pos: &Position, list: &mut MoveList) {
    generate::<true, true>(pos, list);
}

/// Legal captures and promotions.
pub fn generate_noisy(pos: &Position, list: &mut MoveList) {
    generate::<true, false>(pos, list);
}

/// Legal quiet moves (no captures, no promotions), castling included.
pub fn generate_quiet(pos: &Position, list: &mut MoveList) {
    generate::<false, true>(pos, list);
}

#[inline(always)]
fn push_targets(list: &mut MoveList, from: usize, mut targets: u64, theirs: u64) {
    while targets != 0 {
        let to = pop_lsb(&mut targets);
        let flag = if theirs & bb(to) != 0 { Move::CAPTURE } else { Move::QUIET };
        list.push(Move::new(from, to, flag));
    }
}

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, base: u16) {
    // Queen first: helps move ordering when lists are scanned in order.
    for pt in [QUEEN, KNIGHT, ROOK, BISHOP] {
        list.push(Move::new(from, to, base + (pt - KNIGHT) as u16));
    }
}

fn generate<const NOISY: bool, const QUIET: bool>(pos: &Position, list: &mut MoveList) {
    let us = pos.stm;
    let them = us ^ 1;
    let ours = pos.colors[us];
    let theirs = pos.colors[them];
    let occ = ours | theirs;
    let ksq = pos.king_sq(us);

    let kind_mask = match (NOISY, QUIET) {
        (true, true) => !ours,
        (true, false) => theirs,
        _ => !occ,
    };

    // King moves: the king itself must not shield the square it walks to.
    let occ_no_king = occ ^ bb(ksq);
    let mut kt = KING_ATTACKS[ksq] & kind_mask;
    while kt != 0 {
        let to = pop_lsb(&mut kt);
        if !pos.attacked_by(to, them, occ_no_king) {
            let flag = if theirs & bb(to) != 0 { Move::CAPTURE } else { Move::QUIET };
            list.push(Move::new(ksq, to, flag));
        }
    }

    let checkers = pos.checkers;
    if checkers & checkers.wrapping_sub(1) != 0 {
        return; // double check: only the king moves
    }
    let check_mask = if checkers != 0 { between(ksq, lsb(checkers)) | checkers } else { !0 };

    if QUIET && checkers == 0 {
        let (k_right, q_right, base) = if us == WHITE { (WK, WQ, 0) } else { (BK, BQ, 56) };
        if pos.castling & k_right != 0
            && occ & (bb(base + 5) | bb(base + 6)) == 0
            && !pos.attacked_by(base + 5, them, occ)
            && !pos.attacked_by(base + 6, them, occ)
        {
            list.push(Move::new(base + 4, base + 6, Move::KING_CASTLE));
        }
        if pos.castling & q_right != 0
            && occ & (bb(base + 1) | bb(base + 2) | bb(base + 3)) == 0
            && !pos.attacked_by(base + 3, them, occ)
            && !pos.attacked_by(base + 2, them, occ)
        {
            list.push(Move::new(base + 4, base + 2, Move::QUEEN_CASTLE));
        }
    }

    let pinned = pos.pinned;

    // Pawns
    let pawns = pos.pieces_of(us, PAWN);
    let (up, start_rank, last_rank): (isize, usize, usize) = if us == WHITE { (8, 1, 7) } else { (-8, 6, 0) };
    let mut ps = pawns;
    while ps != 0 {
        let from = pop_lsb(&mut ps);
        let pin_mask = if pinned & bb(from) != 0 { line(ksq, from) } else { !0 };
        let to = (from as isize + up) as usize;
        let promo = rank_of(to) == last_rank;
        if occ & bb(to) == 0 {
            if bb(to) & check_mask & pin_mask != 0 {
                if promo {
                    if NOISY {
                        push_promos(list, from, to, Move::PROMO);
                    }
                } else if QUIET {
                    list.push(Move::new(from, to, Move::QUIET));
                }
            }
            if QUIET && rank_of(from) == start_rank {
                let to2 = (to as isize + up) as usize;
                if occ & bb(to2) == 0 && bb(to2) & check_mask & pin_mask != 0 {
                    list.push(Move::new(from, to2, Move::DOUBLE_PUSH));
                }
            }
        }
        if NOISY {
            let mut caps = PAWN_ATTACKS[us][from] & theirs & check_mask & pin_mask;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                if promo {
                    push_promos(list, from, to, Move::PROMO_CAPTURE);
                } else {
                    list.push(Move::new(from, to, Move::CAPTURE));
                }
            }
        }
    }

    // En passant: test by playing it out on the bitboards (catches the
    // horizontal pin through both pawns, and checks it does or does not answer).
    if NOISY && pos.ep != NO_SQ {
        let ep = pos.ep as usize;
        let cap_sq = ep ^ 8;
        let mut cands = PAWN_ATTACKS[them][ep] & pawns;
        let their_rq = (pos.pieces[ROOK] | pos.pieces[QUEEN]) & theirs;
        let their_bq = (pos.pieces[BISHOP] | pos.pieces[QUEEN]) & theirs;
        while cands != 0 {
            let from = pop_lsb(&mut cands);
            let occ2 = occ ^ bb(from) ^ bb(cap_sq) ^ bb(ep);
            let attacked = (rook_attacks(ksq, occ2) & their_rq)
                | (bishop_attacks(ksq, occ2) & their_bq)
                | (KNIGHT_ATTACKS[ksq] & pos.pieces[KNIGHT] & theirs)
                | (PAWN_ATTACKS[us][ksq] & pos.pieces[PAWN] & theirs & !bb(cap_sq));
            if attacked == 0 {
                list.push(Move::new(from, ep, Move::EP));
            }
        }
    }

    let targets = kind_mask & check_mask;

    let mut knights = pos.pieces_of(us, KNIGHT) & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        push_targets(list, from, KNIGHT_ATTACKS[from] & targets, theirs);
    }

    let mut diag = (pos.pieces[BISHOP] | pos.pieces[QUEEN]) & ours;
    while diag != 0 {
        let from = pop_lsb(&mut diag);
        let mut t = bishop_attacks(from, occ) & targets;
        if pinned & bb(from) != 0 {
            t &= line(ksq, from);
        }
        push_targets(list, from, t, theirs);
    }

    let mut orth = (pos.pieces[ROOK] | pos.pieces[QUEEN]) & ours;
    while orth != 0 {
        let from = pop_lsb(&mut orth);
        let mut t = rook_attacks(from, occ) & targets;
        if pinned & bb(from) != 0 {
            t &= line(ksq, from);
        }
        push_targets(list, from, t, theirs);
    }
}

/// Whether `m` is one of `generate_all`'s moves in `pos`, flags included,
/// without building the list: for a move from the hash table, which may come
/// from another position. Mirrors `generate` case by case; the perft test
/// `is_legal_matches_the_generator` compares every 16-bit code.
pub fn is_legal(pos: &Position, m: Move) -> bool {
    let us = pos.stm;
    let them = us ^ 1;
    let ours = pos.colors[us];
    let theirs = pos.colors[them];
    let occ = ours | theirs;
    let (from, to, flag) = (m.from(), m.to(), m.flag());
    if ours & bb(from) == 0 || ours & bb(to) != 0 || flag == 6 || flag == 7 {
        return false;
    }
    let ksq = pos.king_sq(us);
    let pt = piece_type(pos.board[from]);
    let plain = if theirs & bb(to) != 0 { Move::CAPTURE } else { Move::QUIET };

    if pt == KING {
        if flag == Move::KING_CASTLE || flag == Move::QUEEN_CASTLE {
            if pos.checkers != 0 {
                return false;
            }
            let (k_right, q_right, base) = if us == WHITE { (WK, WQ, 0) } else { (BK, BQ, 56) };
            return from == base + 4
                && if flag == Move::KING_CASTLE {
                    to == base + 6
                        && pos.castling & k_right != 0
                        && occ & (bb(base + 5) | bb(base + 6)) == 0
                        && !pos.attacked_by(base + 5, them, occ)
                        && !pos.attacked_by(base + 6, them, occ)
                } else {
                    to == base + 2
                        && pos.castling & q_right != 0
                        && occ & (bb(base + 1) | bb(base + 2) | bb(base + 3)) == 0
                        && !pos.attacked_by(base + 3, them, occ)
                        && !pos.attacked_by(base + 2, them, occ)
                };
        }
        return flag == plain && KING_ATTACKS[from] & bb(to) != 0 && !pos.attacked_by(to, them, occ ^ bb(ksq));
    }

    let checkers = pos.checkers;
    if checkers & checkers.wrapping_sub(1) != 0 {
        return false; // double check: only the king moves
    }
    let check_mask = if checkers != 0 { between(ksq, lsb(checkers)) | checkers } else { !0 };
    let pin_mask = if pos.pinned & bb(from) != 0 { line(ksq, from) } else { !0 };

    if pt == PAWN {
        let (up, start_rank, last_rank): (isize, usize, usize) = if us == WHITE { (8, 1, 7) } else { (-8, 6, 0) };
        if flag == Move::EP {
            if pos.ep == NO_SQ || to != pos.ep as usize || PAWN_ATTACKS[us][from] & bb(to) == 0 {
                return false;
            }
            let cap_sq = to ^ 8;
            let occ2 = occ ^ bb(from) ^ bb(cap_sq) ^ bb(to);
            let attacked = (rook_attacks(ksq, occ2) & (pos.pieces[ROOK] | pos.pieces[QUEEN]) & theirs)
                | (bishop_attacks(ksq, occ2) & (pos.pieces[BISHOP] | pos.pieces[QUEEN]) & theirs)
                | (KNIGHT_ATTACKS[ksq] & pos.pieces[KNIGHT] & theirs)
                | (PAWN_ATTACKS[us][ksq] & pos.pieces[PAWN] & theirs & !bb(cap_sq));
            return attacked == 0;
        }
        if bb(to) & check_mask & pin_mask == 0 {
            return false;
        }
        let promo = rank_of(to) == last_rank;
        if m.is_promo() != promo {
            return false;
        }
        let one = (from as isize + up) as usize;
        if theirs & bb(to) != 0 {
            return m.is_capture() && flag != Move::EP && PAWN_ATTACKS[us][from] & bb(to) != 0;
        }
        if m.is_capture() {
            return false;
        }
        if to == one {
            return promo || flag == Move::QUIET; // a promotion's flag was checked above
        }
        return flag == Move::DOUBLE_PUSH
            && rank_of(from) == start_rank
            && to as isize == from as isize + 2 * up
            && occ & bb(one) == 0;
    }

    if flag != plain || bb(to) & check_mask & pin_mask == 0 {
        return false;
    }
    let attacks = match pt {
        KNIGHT => KNIGHT_ATTACKS[from], // pinned: the pin line holds no knight move
        BISHOP => bishop_attacks(from, occ),
        ROOK => rook_attacks(from, occ),
        _ => bishop_attacks(from, occ) | rook_attacks(from, occ),
    };
    attacks & bb(to) != 0
}

pub fn perft(pos: &Position, depth: u32) -> u64 {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    if depth <= 1 {
        return if depth == 0 { 1 } else { list.len() as u64 };
    }
    let mut n = 0;
    for m in list.iter() {
        let mut child = pos.clone();
        child.make(m);
        n += perft(&child, depth - 1);
    }
    n
}

/// Per-move counts at the root, for chasing perft bugs.
pub fn divide(pos: &Position, depth: u32) -> Vec<(Move, u64)> {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    list.iter()
        .map(|m| {
            let mut child = pos.clone();
            child.make(m);
            (m, perft(&child, depth.saturating_sub(1)))
        })
        .collect()
}
