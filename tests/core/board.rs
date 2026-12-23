//! What `make` keeps up to date must equal a fresh reading of the position.

use crate::common::{fens, legal, pos, random_games};
use ironrook::position::{BK, BQ, Position, WK, WQ};
use ironrook::types::*;

/// Every field two equal positions share, for one readable comparison.
fn fields(p: &Position) -> String {
    format!(
        "{:x?} {:x?} {:?} stm {} castling {} ep {} clock {} move {} keys {:x} {:x} {:x?} {:x} checkers {:x} pinned {:x}",
        p.pieces, p.colors, p.board, p.stm, p.castling, p.ep, p.halfmove, p.fullmove, p.hash, p.pawn_hash, p.np_hash, p.minor_hash, p.checkers, p.pinned
    )
}

#[test]
fn a_game_and_a_fresh_reading_agree() {
    random_games(1, 6, 120, |_, m, child| {
        let fen = child.to_fen();
        assert_eq!(fields(child), fields(&pos(&fen)), "{fen} after {}", m.to_uci());
    });
}

#[test]
fn bitboards_and_mailbox_agree() {
    random_games(2, 4, 120, |_, _, p| {
        assert_eq!(p.colors[WHITE] & p.colors[BLACK], 0);
        assert_eq!(p.pieces.iter().fold(0, |a, b| a | b), p.occ());
        assert_eq!(p.pieces.iter().map(|b| b.count_ones()).sum::<u32>(), p.occ().count_ones(), "a square holds two pieces");
        for sq in 0..64 {
            let on = (0..12u8).find(|&c| p.pieces_of(piece_color(c), piece_type(c)) & bb(sq) != 0).unwrap_or(NO_PIECE);
            assert_eq!(p.board[sq], on, "{} {}", p.to_fen(), square_name(sq));
        }
        for c in [WHITE, BLACK] {
            assert_eq!(p.pieces_of(c, KING).count_ones(), 1);
        }
    });
}

#[test]
fn castling_rights_need_king_and_rook_at_home() {
    random_games(3, 8, 100, |before, _, p| {
        assert_eq!(p.castling & !before.castling, 0, "a right came back");
        for (right, king, rook, c) in [(WK, 4, 7, WHITE), (WQ, 4, 0, WHITE), (BK, 60, 63, BLACK), (BQ, 60, 56, BLACK)] {
            if p.castling & right != 0 {
                assert_eq!((p.board[king], p.board[rook]), (make_piece(c, KING), make_piece(c, ROOK)), "{}", p.to_fen());
            }
        }
    });
}

#[test]
fn predictions_match_the_move_made() {
    random_games(4, 6, 120, |before, m, child| {
        assert_eq!(before.halfmove_after(m), child.halfmove, "{} {}", before.to_fen(), m.to_uci());
        assert_eq!(before.gives_check(m), child.in_check());
        assert_eq!(before.gives_check_fast(m, &before.check_info()), child.in_check());
        // The early key leaves the child's en-passant file out, on purpose.
        if child.ep == NO_SQ {
            assert_eq!(before.key_after(m), child.hash, "{} {}", before.to_fen(), m.to_uci());
        }
    });
}

#[test]
fn attack_queries_agree() {
    random_games(5, 1, 80, |_, _, p| {
        let occ = p.occ();
        for sq in 0..64 {
            let all = p.attackers_to(sq, occ);
            for by in [WHITE, BLACK] {
                assert_eq!(p.attacked_by(sq, by, occ), all & p.colors[by] != 0, "{} {}", p.to_fen(), square_name(sq));
            }
        }
        assert_eq!(p.in_check(), p.attacked_by(p.king_sq(p.stm), p.stm ^ 1, occ));
        assert!(!p.attacked_by(p.king_sq(p.stm ^ 1), p.stm, occ), "{}: the side that moved is in check", p.to_fen());
    });
}

/// The same position with the colours swapped and the board turned over.
fn flipped(p: &Position) -> Position {
    let fen = p.to_fen();
    let f: Vec<&str> = fen.split(' ').collect();
    let swap = |s: &str| -> String { s.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect() };
    let rows: Vec<String> = f[0].split('/').rev().map(swap).collect();
    let mut castling: Vec<char> = swap(f[2]).chars().collect();
    castling.sort_unstable();
    let ep = if f[3] == "-" { "-".into() } else { format!("{}{}", &f[3][..1], if &f[3][1..] == "3" { 6 } else { 3 }) };
    let castling: String = castling.into_iter().collect();
    pos(&format!("{} {} {castling} {ep} {} {}", rows.join("/"), if f[1] == "w" { "b" } else { "w" }, f[4], f[5]))
}

#[test]
fn both_colours_play_by_the_same_rules() {
    for fen in fens() {
        let (p, q) = (pos(fen), flipped(&pos(fen)));
        assert_eq!(flipped(&q).to_fen(), p.to_fen(), "turning the board twice changes nothing");
        assert_eq!(p.in_check(), q.in_check());
        for depth in 1..=3 {
            assert_eq!(ironrook::movegen::perft(&p, depth), ironrook::movegen::perft(&q, depth), "{fen} depth {depth}");
        }
    }
}

#[test]
fn passing_twice_returns_the_position() {
    random_games(6, 2, 60, |_, _, p| {
        if p.in_check() {
            return;
        }
        let mut q = p.clone();
        q.make_null();
        assert_eq!((q.stm, q.ep, q.halfmove), (p.stm ^ 1, NO_SQ, p.halfmove));
        assert_ne!(q.hash, p.hash);
        if q.in_check() {
            return; // the side that passed could take the king: search never gets here
        }
        q.make_null();
        if p.ep == NO_SQ {
            assert_eq!(fields(&q), fields(p));
        }
    });
}

#[test]
fn dead_material_is_recognised() {
    for (fen, dead) in [
        ("8/8/4k3/8/8/3K4/8/8 w - - 0 1", true),
        ("8/8/4k3/8/8/3KB3/8/8 w - - 0 1", true),
        ("8/8/4kn2/8/8/3K4/8/8 w - - 0 1", true),
        ("8/8/4kn2/8/8/3KN3/8/8 w - - 0 1", false),
        ("8/8/4k3/8/8/3KP3/8/8 w - - 0 1", false),
        ("8/8/4k3/8/8/3K4/3R4/8 w - - 0 1", false),
    ] {
        assert_eq!(pos(fen).insufficient_material(), dead, "{fen}");
    }
}

#[test]
fn uci_spellings_are_unique_and_parse_back() {
    random_games(7, 2, 80, |p, _, _| {
        let moves = legal(p);
        let mut names: Vec<String> = moves.iter().map(|m| m.to_uci()).collect();
        for (m, n) in moves.iter().zip(&names) {
            assert_eq!(p.parse_uci_move(n), Some(*m), "{} {n}", p.to_fen());
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), moves.len());
    });
}
