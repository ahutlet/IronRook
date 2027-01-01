//! The order moves are tried in: the hash move, captures by history and
//! victim ("good" when the exchange clears a bar their history moves), quiet
//! moves by their histories, checks and threats, then the bad ones.

use super::*;

/// Every square `color`'s pieces attack.
fn attacked_by(pos: &Position, color: usize) -> u64 {
    let occ = pos.occ();
    let mut a = 0u64;
    let mut b = pos.pieces_of(color, PAWN);
    while b != 0 {
        a |= PAWN_ATTACKS[color][pop_lsb(&mut b)];
    }
    let mut b = pos.pieces_of(color, KNIGHT);
    while b != 0 {
        a |= KNIGHT_ATTACKS[pop_lsb(&mut b)];
    }
    let mut b = pos.pieces_of(color, BISHOP) | pos.pieces_of(color, QUEEN);
    while b != 0 {
        a |= bishop_attacks(pop_lsb(&mut b), occ);
    }
    let mut b = pos.pieces_of(color, ROOK) | pos.pieces_of(color, QUEEN);
    while b != 0 {
        a |= rook_attacks(pop_lsb(&mut b), occ);
    }
    a | KING_ATTACKS[pos.king_sq(color)]
}

/// The best-scored move of `list[i..]`, swapped to `i`: the highest score,
/// the earliest on ties (as a left-to-right scan keeping the first maximum).
/// The maximum is one branch-free pass the compiler vectorises, then its
/// first position; the scan with a compare-and-branch per move was 4-6% of
/// all instructions (2026-12-07).
#[inline(always)]
pub(super) fn pick(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], i: usize) -> Move {
    let rest = &scores[i..list.len()];
    let m = rest.iter().copied().fold(i32::MIN, i32::max);
    let best = i + rest.iter().position(|&s| s == m).unwrap_or(0);
    list.swap(i, best);
    scores.swap(i, best);
    list.get(i)
}

/// Drops the quiet moves that don't give check from `list[start..]`, keeping
/// the rest and their scores in order: once move-count or futility pruning
/// applies at a node, it applies to every later quiet move but checks.
pub(super) fn drop_quiets(pos: &Position, list: &mut MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
    let ci = pos.check_info();
    let mut n = start;
    for j in start..list.len() {
        let m = list.get(j);
        if m.is_noisy() || pos.gives_check_fast(m, &ci) {
            list.set(n, m);
            scores[n] = scores[j];
            n += 1;
        }
    }
    list.truncate(n);
}

/// Squares the opponent attacks with pawns, with minor pieces (or pawns), and
/// with rooks (or anything cheaper): a piece standing on one of these to a
/// cheaper attacker is in danger.
#[derive(Clone, Copy)]
struct Threats {
    by_pawns: u64,
    by_minors: u64,
    by_rooks: u64,
}

impl Threats {
    pub(super) fn of(pos: &Position) -> Threats {
        let them = pos.stm ^ 1;
        let occ = pos.occ();
        let mut by_pawns = 0u64;
        let mut b = pos.pieces_of(them, PAWN);
        while b != 0 {
            by_pawns |= PAWN_ATTACKS[them][pop_lsb(&mut b)];
        }
        let mut by_minors = by_pawns;
        let mut b = pos.pieces_of(them, KNIGHT);
        while b != 0 {
            by_minors |= KNIGHT_ATTACKS[pop_lsb(&mut b)];
        }
        let mut b = pos.pieces_of(them, BISHOP);
        while b != 0 {
            by_minors |= bishop_attacks(pop_lsb(&mut b), occ);
        }
        let mut by_rooks = by_minors;
        let mut b = pos.pieces_of(them, ROOK);
        while b != 0 {
            by_rooks |= rook_attacks(pop_lsb(&mut b), occ);
        }
        Threats { by_pawns, by_minors, by_rooks }
    }

    /// Ordering bonus for a quiet move: escaping a cheaper attacker is good,
    /// stepping into one is bad.
    #[inline]
    fn quiet_bonus(&self, pos: &Position, m: Move) -> i32 {
        let (danger, value) = match piece_type(pos.board[m.from()]) {
            QUEEN => (self.by_rooks, 12_000),
            ROOK => (self.by_minors, 8_000),
            KNIGHT | BISHOP => (self.by_pawns, 6_000),
            _ => return 0,
        };
        let from_attacked = danger & bb(m.from()) != 0;
        let to_attacked = danger & bb(m.to()) != 0;
        match (from_attacked, to_attacked) {
            (true, false) => value,
            (false, true) => -value,
            _ => 0,
        }
    }
}

/// Order bands: hash move, good noisy moves, good quiets, bad noisy moves,
/// bad quiets, under-promotions. Quiets wait as `PENDING` until no good
/// noisy move is left (a cutoff before then never pays for scoring them).
pub(super) const GOOD_NOISY: i32 = 1_000_000_000;
pub(super) const PENDING: i32 = 600_000_000;
const BAD_NOISY: i32 = -500_000_000;
const BAD_QUIET: i32 = -1_000_000_000;
const UNDER_PROMO: i32 = -1_500_000_000;

/// What a noisy move gains at once, in centipawns: the piece it takes, a new queen.
#[inline(always)]
pub(super) fn victim_value(pos: &Position, m: Move) -> i32 {
    let v = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
    v + if m.is_promo() && m.promo_piece() == QUEEN { SEE_VALUE[QUEEN] - SEE_VALUE[PAWN] } else { 0 }
}

impl Searcher {
    pub(super) fn set_threats(&mut self, pos: &Position, ply: usize) {
        self.threat_bb[ply] = if get(P::ThreatHist) != 0 { attacked_by(pos, pos.stm ^ 1) } else { 0 };
        self.threat_ok[ply] = true;
    }

    /// Noisy moves get their band and value; quiets wait as `PENDING`.
    pub(super) fn score_noisy(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
        for (i, m) in list.iter().enumerate().skip(start) {
            scores[i] = if !m.is_noisy() {
                PENDING
            } else if m.is_promo() && m.promo_piece() != QUEEN {
                UNDER_PROMO
            } else {
                let value = self.capt_hist(pos, m) + get(P::CapVictim) * victim_value(pos, m) / 8;
                if see(pos, m, -value / get(P::GoodCapDiv)) { GOOD_NOISY + value } else { BAD_NOISY + value }
            };
        }
    }

    /// The real scores of the pending quiets from `start` on.
    pub(super) fn score_quiets(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], ply: usize, start: usize) {
        let threats = Threats::of(pos);
        let ci = pos.check_info();
        let pawn_hit = get(P::PawnHit);
        let targets = [KNIGHT, BISHOP, ROOK, QUEEN].iter().fold(0, |t, &pt| t | pos.pieces_of(pos.stm ^ 1, pt));
        for (i, m) in list.iter().enumerate().skip(start) {
            if scores[i] != PENDING {
                continue;
            }
            let key = key_of(pos, m);
            let (main, pawn, c1, c2) = self.quiet_parts(pos, m, ply);
            let mut s = 2 * main + 2 * pawn + c1 + c2 + self.cont_at(ply, 3, key) + self.cont_at(ply, 4, key) + self.cont_at(ply, 6, key);
            if ply < LOW_PLY {
                s += get(P::LowPlyW) * self.low_ply[ply][m.from() * 64 + m.to()] as i32 / (1 + ply as i32);
            }
            s += threats.quiet_bonus(pos, m);
            if pos.gives_check_fast(m, &ci) && see(pos, m, -SEE_VALUE[PAWN]) {
                s += get(P::CheckBonus);
            }
            if pawn_hit != 0 && piece_type(pos.board[m.from()]) == PAWN && PAWN_ATTACKS[pos.stm][m.to()] & targets != 0 && see(pos, m, 0) {
                s += pawn_hit;
            }
            scores[i] = if s > get(P::GoodQuiet) { s } else { BAD_QUIET + s };
        }
    }
}
