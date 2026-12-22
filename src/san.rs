//! Moves in standard algebraic notation (Nf3, exd5, O-O, e8=Q+), for PGN
//! files and the web page.

use crate::movegen::{MoveList, generate_all};
use crate::position::Position;
use crate::types::*;

fn legal(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    list.iter().collect()
}

/// Standard algebraic notation of a legal move `m` in `pos`.
pub fn san(pos: &Position, m: Move) -> String {
    let flag = m.flag();
    let mut s = if flag == Move::KING_CASTLE {
        "O-O".to_string()
    } else if flag == Move::QUEEN_CASTLE {
        "O-O-O".to_string()
    } else {
        let uci = m.to_uci();
        let pt = piece_type(pos.board[m.from()]);
        let mut s = String::new();
        if pt != PAWN {
            s.push(b"PNBRQK"[pt] as char);
            let others: Vec<Move> = legal(pos)
                .into_iter()
                .filter(|o| o.to() == m.to() && o.from() != m.from() && piece_type(pos.board[o.from()]) == pt)
                .collect();
            if !others.is_empty() {
                let same_file = others.iter().any(|o| o.from() % 8 == m.from() % 8);
                let same_rank = others.iter().any(|o| o.from() / 8 == m.from() / 8);
                if !same_file {
                    s.push_str(&uci[0..1]);
                } else if !same_rank {
                    s.push_str(&uci[1..2]);
                } else {
                    s.push_str(&uci[0..2]);
                }
            }
        }
        if m.is_capture() {
            if pt == PAWN {
                s.push_str(&uci[0..1]);
            }
            s.push('x');
        }
        s.push_str(&uci[2..4]);
        if m.is_promo() {
            s.push('=');
            s.push(b"NBRQ"[m.promo_piece() - KNIGHT] as char);
        }
        s
    };
    let mut next = pos.clone();
    next.make(m);
    if next.in_check() {
        s.push(if legal(&next).is_empty() { '#' } else { '+' });
    }
    s
}

/// A game's moves as PGN movetext (numbered, lines of at most 80 characters),
/// from `start`; `end` is the result.
pub fn movetext(start: &Position, moves: &[Move], end: &str) -> String {
    let mut pos = start.clone();
    let mut words = Vec::with_capacity(moves.len() * 3 / 2 + 1);
    for (i, &m) in moves.iter().enumerate() {
        if pos.stm == WHITE {
            words.push(format!("{}.", pos.fullmove));
        } else if i == 0 {
            words.push(format!("{}...", pos.fullmove));
        }
        words.push(san(&pos, m));
        pos.make(m);
    }
    words.push(end.into());
    let (mut out, mut line) = (String::new(), 0);
    for w in words {
        if line > 0 && line + 1 + w.len() > 80 {
            out.push('\n');
            line = 0;
        } else if line > 0 {
            out.push(' ');
            line += 1;
        }
        out.push_str(&w);
        line += w.len();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notation() {
        crate::attacks::init();
        for (fen, uci, want) in [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "g1f3", "Nf3"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "O-O-O"),
            ("4k3/8/8/8/8/8/8/R4RK1 w - - 0 1", "a1c1", "Rac1"),
            ("4k3/8/8/R7/8/8/8/R5K1 w - - 0 1", "a1a3", "R1a3"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a8=Q+"),
            ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6", "exf6"),
            ("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1", "d1d8", "Rd8#"),
        ] {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(san(&pos, pos.parse_uci_move(uci).unwrap()), want, "{fen}");
        }
        let start = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 b - - 0 7").unwrap();
        let mut pos = start.clone();
        let moves: Vec<Move> = ["e8e7", "a1a7", "e7e6"].iter().map(|u| { let m = pos.parse_uci_move(u).unwrap(); pos.make(m); m }).collect();
        assert_eq!(movetext(&start, &moves, "*"), "7... Ke7 8. Ra7+ Ke6 *");
    }
}
