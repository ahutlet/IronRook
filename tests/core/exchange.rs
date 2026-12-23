//! Static exchange evaluation: rules that hold in every position.

use crate::common::{legal, random_games};
use ironrook::search::{SEE_VALUE, see};
use ironrook::types::*;

#[test]
fn bounds_and_order_hold_everywhere() {
    random_games(21, 3, 100, |p, _, _| {
        for m in legal(p) {
            if m.is_castle() {
                assert!(see(p, m, 0) && !see(p, m, 1));
                continue;
            }
            let promo = if m.is_promo() { SEE_VALUE[m.promo_piece()] - SEE_VALUE[PAWN] } else { 0 };
            let taken = if m.is_ep() { SEE_VALUE[PAWN] } else if m.is_capture() { SEE_VALUE[piece_type(p.board[m.to()])] } else { 0 };
            let moved = if m.is_promo() { m.promo_piece() } else { piece_type(p.board[m.from()]) };
            let what = || format!("{} {}", p.to_fen(), m.to_uci());
            assert!(!see(p, m, taken + promo + 1), "{}: wins more than it takes", what());
            assert!(see(p, m, taken + promo - SEE_VALUE[moved]), "{}: loses more than the piece moved", what());
            // Winning at least t means winning at least anything less.
            let mut was = true;
            for t in (-1000..=1900).step_by(50) {
                let now = see(p, m, t);
                assert!(was || !now, "{}: {t} holds but {} does not", what(), t - 50);
                was = now;
            }
            // On a square the other side cannot reach, what is taken is won.
            let occ = (p.occ() ^ bb(m.from())) | bb(m.to());
            if !m.is_ep() && p.attackers_to(m.to(), occ) & p.colors[p.stm ^ 1] & !bb(m.to()) == 0 {
                assert!(see(p, m, taken + promo), "{}: nothing takes back", what());
            }
        }
    });
}
