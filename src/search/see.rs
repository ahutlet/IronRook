//! Static exchange evaluation: does a capture win at least this much?

use super::*;

pub(super) fn captured_type(pos: &Position, m: Move) -> usize {
    if m.is_ep() { PAWN } else { piece_type(pos.board[m.to()]) }
}

/// Static exchange evaluation: does `m` win at least `threshold` once all
/// captures on its target square are played out, cheapest attacker first?
pub fn see(pos: &Position, m: Move, threshold: i32) -> bool {
    if m.is_castle() {
        return threshold <= 0;
    }
    let (from, to) = (m.from(), m.to());
    let mut gain = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
    let mut next_victim = piece_type(pos.board[from]);
    if m.is_promo() {
        gain += SEE_VALUE[m.promo_piece()] - SEE_VALUE[PAWN];
        next_victim = m.promo_piece();
    }
    let mut balance = gain - threshold;
    if balance < 0 {
        return false;
    }
    balance -= SEE_VALUE[next_victim];
    if balance >= 0 {
        return true;
    }
    let mut occ = (pos.occ() ^ bb(from)) | bb(to);
    if m.is_ep() {
        occ ^= bb(to ^ 8);
    }
    let bishops = pos.pieces[BISHOP] | pos.pieces[QUEEN];
    let rooks = pos.pieces[ROOK] | pos.pieces[QUEEN];
    let mut attackers = pos.attackers_to(to, occ) & occ;
    let mut color = pos.stm ^ 1;
    // Absolute pins: a pinned piece cannot recapture while its pinner is on
    // the board, unless the capture stays on the pin line (review 2026-12-07:
    // in 4k3/4n3/8/3p4/2B5/8/8/4R1K1 w Bxd5 was scored as losing a bishop,
    // though Ne7xd5 is illegal). Found only when the exchange gets this far.
    let mut pins: [[(u8, u8); 8]; 2] = [[(0, 0); 8]; 2];
    let mut n_pins = [0usize; 2];
    let mut pins_known = false;
    loop {
        let mut mine = attackers & pos.colors[color];
        if mine == 0 {
            break;
        }
        if !pins_known {
            pins_known = true;
            let start = pos.occ();
            for c in [WHITE, BLACK] {
                let k = pos.king_sq(c);
                let mut snipers = ((rook_attacks(k, 0) & (pos.pieces[ROOK] | pos.pieces[QUEEN]))
                    | (bishop_attacks(k, 0) & (pos.pieces[BISHOP] | pos.pieces[QUEEN])))
                    & pos.colors[c ^ 1];
                while snipers != 0 && n_pins[c] < 8 {
                    let s = pop_lsb(&mut snipers);
                    let b = between(k, s) & start;
                    if b.count_ones() == 1 && b & pos.colors[c] != 0 {
                        pins[c][n_pins[c]] = (lsb(b) as u8, s as u8);
                        n_pins[c] += 1;
                    }
                }
            }
        }
        for &(p, s) in &pins[color][..n_pins[color]] {
            let (p, s) = (p as usize, s as usize);
            if mine & bb(p) != 0 && occ & bb(s) != 0 && (between(pos.king_sq(color), s) | bb(s)) & bb(to) == 0 {
                mine &= !bb(p);
            }
        }
        if mine == 0 {
            break;
        }
        let mut pt = PAWN;
        while mine & pos.pieces[pt] == 0 {
            pt += 1;
        }
        occ ^= bb(lsb(mine & pos.pieces[pt]));
        if pt == PAWN || pt == BISHOP || pt == QUEEN {
            attackers |= bishop_attacks(to, occ) & bishops;
        }
        if pt == ROOK || pt == QUEEN {
            attackers |= rook_attacks(to, occ) & rooks;
        }
        attackers &= occ;
        color ^= 1;
        balance = -balance - 1 - SEE_VALUE[pt];
        if balance >= 0 {
            // A king cannot capture into a defended square.
            if pt == KING && attackers & pos.colors[color] != 0 {
                color ^= 1;
            }
            break;
        }
    }
    pos.stm != color
}
