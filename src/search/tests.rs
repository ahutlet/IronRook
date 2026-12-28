//! Tests of the search's own parts (tests/search.rs has what any search must do).

use super::*;

/// With a clock-reading net the hash key separates fifty-move buckets
/// (the review's position: clock 0 and 99 shared a key) and keeps one key
/// within a bucket; without one the key is the position's.
#[test]
fn tt_key_separates_fifty_move_buckets() {
    crate::attacks::init();
    let at = |hm: u16| Position::from_fen(&format!("4k2r/8/8/8/8/8/8/R3K3 w - - {hm} 1")).unwrap();
    assert_eq!(at(0).hash, at(99).hash, "repetition keys ignore the clock");
    assert_ne!(tt_key(&at(0), true), tt_key(&at(99), true));
    assert_eq!(tt_key(&at(10), true), tt_key(&at(19), true));
    assert_ne!(tt_key(&at(19), true), tt_key(&at(20), true));
    assert_eq!(tt_key(&at(0), false), tt_key(&at(99), false));
    assert_eq!(tt_key(&at(0), true), at(0).hash);
}

#[test]
fn cuckoo_table_holds_every_reversible_move() {
    crate::attacks::init();
    let c = &*CUCKOO;
    assert_eq!(c.keys.iter().filter(|&&k| k != 0).count(), 3668);
    // Ng1-f3 for white: found under either hash.
    let z = &crate::position::ZOBRIST;
    let p = make_piece(WHITE, KNIGHT) as usize;
    let key = z.piece[p][6] ^ z.piece[p][21] ^ z.side;
    assert!(c.keys[cuckoo_h1(key)] == key || c.keys[cuckoo_h2(key)] == key);
}

fn best(fen: &str, depth: i32) -> SearchResult {
    crate::attacks::init();
    let pos = Position::from_fen(fen).unwrap();
    let shared = Shared::new(16);
    let mut s = Searcher::new();
    s.print_info = false;
    s.go(&pos, &[], &Limits { depth: Some(depth), ..Default::default() }, &shared)
}

#[test]
fn repetition_rules() {
    // Positions A B C D A: the last A repeats the first.
    let h = [1u64, 2, 3, 4];
    // A repeat inside the search (root at index 0, so A at 0 is the root:
    // not inside) and of the game before it.
    assert!(repetition(&h, 0, 1, 10, false), "old rule: any repeat is a draw");
    assert!(!repetition(&h, 0, 1, 10, true), "a repeat of the root is not threefold");
    assert!(!repetition(&h, 3, 1, 10, true), "a repeat of game history is not threefold");
    // A B C D A B C D A: the third A is a draw under either rule.
    let h3 = [1u64, 2, 3, 4, 1, 2, 3, 4];
    assert!(repetition(&h3, 7, 1, 10, true));
    // A repeat strictly inside the search counts at once.
    let h_in = [9u64, 1, 2, 3, 4];
    assert!(repetition(&h_in, 0, 1, 10, true), "A first seen after the root");
    // An irreversible move in between (halfmove clock) rules it out.
    assert!(!repetition(&h, 0, 1, 3, false));
}

#[test]
fn wdl_is_sane() {
    assert_eq!(wdl(MATE - 5, 20), (1000, 0, 0));
    let (w, d, l) = wdl(0, 32);
    assert!(w == l && d > 300, "{w} {d} {l}");
    // The same edge wins more often with more pieces on the board.
    assert!(wdl(200, 30).0 > wdl(200, 6).0);
    for s in [-900, -150, 0, 40, 350, 2500] {
        let (w, d, l) = wdl(s, 14);
        assert_eq!(w + d + l, 1000);
    }
}

#[test]
fn finds_mate_in_one() {
    let r = best("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 4);
    assert_eq!(r.best.to_uci(), "d1d8");
    assert_eq!(r.score, MATE - 1);
}

#[test]
fn checkmate_takes_precedence_at_the_fifty_move_limit() {
    for depth in [1, 5] {
        let mate = best("7k/5K2/6Q1/8/8/8/8/8 w - - 99 1", depth);
        assert_eq!(mate.score, MATE - 1);
        let draw = best("7k/8/8/8/8/8/8/R3K3 w - - 99 1", depth);
        assert_eq!(draw.score, 0);
    }
}

#[test]
fn finds_mate_in_two() {
    // Two rooks: 1.Ra7 (or Rb7) and mate next.
    let r = best("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 6);
    assert_eq!(r.score, MATE - 3, "pv {:?}", r.pv.iter().map(|m| m.to_uci()).collect::<Vec<_>>());
}

#[test]
fn wins_hanging_queen() {
    let r = best("rnb1kbnr/pppp1ppp/8/4p1q1/4P3/3P4/PPP2PPP/RNBQKBNR w KQkq - 1 3", 6);
    assert_eq!(r.best.to_uci(), "c1g5");
}

#[test]
fn stalemate_is_a_draw() {
    let r = best("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3);
    assert!(r.best.is_null());
    assert_eq!(r.score, 0);
}

/// A position that only returns across a null move is not a repetition:
/// Ke1-d1 Kh8-g8 Kd1-d2 (null) Kd2-e1 Kg8-h8 rebuilds the start position.
#[test]
fn repetition_does_not_reach_past_a_null_move() {
    crate::attacks::init();
    let start = Position::from_fen("7k/8/8/8/8/8/8/4K3 w - - 20 40").unwrap();
    let mut s = Searcher { hashes: vec![0x1234_5678], root_index: 0, ..Searcher::default() }; // a position before the search's root
    let mut p = start.clone();
    for (ply, mv) in ["e1d1", "h8g8", "d1d2", "null", "d2e1", "g8h8"].iter().enumerate() {
        s.hashes.push(p.hash);
        if *mv == "null" {
            p.make_null();
        } else {
            p.make(p.parse_uci_move(mv).unwrap());
        }
        s.plies_from_null[ply + 1] = if *mv == "null" { 0 } else { s.plies_from_null[ply].saturating_add(1) };
    }
    assert_eq!(p.hash, start.hash, "same pieces, same side to move");
    assert_eq!(s.plies_from_null[6], 2);
    assert!(!s.is_repetition(&p, 6));
    // Without the null-move bound the same scan finds it.
    s.plies_from_null[6] = u16::MAX;
    assert!(s.is_repetition(&p, 6));
}

/// The only legal move captures into K+B v K: a draw at every depth,
/// including when quiescence reaches it (it scored +49 cp at depth 1).
#[test]
fn capture_into_dead_draw_is_a_draw() {
    for depth in 1..=3 {
        let r = best("8/8/8/8/7B/8/r1k5/K7 w - - 0 1", depth);
        assert_eq!(r.best.to_uci(), "a1a2");
        assert_eq!(r.score, 0, "depth {depth}");
    }
}

#[test]
fn deep_search_is_stable() {
    // Exercises singular extensions, multi-cut and correction history.
    let r = best("r1bq1rk1/pp2b1pp/n1pp1n2/3P1p2/2P1p3/2N1P2N/PP2BPPP/R1BQ1RK1 b - - 2 10", 14);
    assert!(!r.best.is_null());
    assert!(r.score.abs() < 300, "score {}", r.score);
}

#[test]
fn threads_agree_on_a_mate() {
    crate::attacks::init();
    let pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
    let shared = Shared::new(16);
    let mut searchers: Vec<Box<Searcher>> = (0..3).map(|_| Box::new(Searcher::new())).collect();
    for s in searchers.iter_mut() {
        s.print_info = false;
    }
    let r = go_smp(&mut searchers, &pos, &[], &Limits { depth: Some(8), ..Default::default() }, &shared);
    assert_eq!(r.best.to_uci(), "d1d8");
}

#[test]
fn see_values() {
    crate::attacks::init();
    // Pawn takes defended knight: wins at least a knight minus a pawn.
    let pos = Position::from_fen("4k3/8/3p4/4n3/3P4/8/8/4K3 w - - 0 1").unwrap();
    let m = pos.parse_uci_move("d4e5").unwrap();
    assert!(see(&pos, m, 200));
    assert!(!see(&pos, m, 301));
    // Queen steps onto a square a pawn guards: loses the queen for nothing.
    let pos = Position::from_fen("4k3/8/8/3p4/8/8/8/4K2Q w - - 0 1").unwrap();
    let m = pos.parse_uci_move("h1e4").unwrap();
    assert!(!see(&pos, m, 0));
    assert!(!see(&pos, m, -899));
    assert!(see(&pos, m, -900));
    // The same square unguarded is safe.
    let pos = Position::from_fen("4k3/8/8/8/3p4/8/8/4K2Q w - - 0 1").unwrap();
    let m = pos.parse_uci_move("h1e4").unwrap();
    assert!(see(&pos, m, 0));
    // The only recapture is by a pinned knight (Re1 pins Ne7 to Ke8): Bxd5 wins a pawn.
    let pos = Position::from_fen("4k3/4n3/8/3p4/2B5/8/8/4R1K1 w - - 0 1").unwrap();
    let m = pos.parse_uci_move("c4d5").unwrap();
    assert!(see(&pos, m, 0));
    assert!(see(&pos, m, 100));
    // Without the rook the knight is free to recapture: the bishop is lost for a pawn.
    let pos = Position::from_fen("4k3/4n3/8/3p4/2B5/8/8/6K1 w - - 0 1").unwrap();
    let m = pos.parse_uci_move("c4d5").unwrap();
    assert!(!see(&pos, m, 0));
    // A pinned piece may still capture along its pin line: Re1 pins Re6 to
    // Ke8, and Qe4 (between them) is taken: Qe4 Rxe4 Rxe4 loses the queen
    // for a rook. Excluding the pinned rook would call the queen safe.
    let pos = Position::from_fen("4k3/8/4r3/8/7Q/8/8/4R2K w - - 0 1").unwrap();
    let m = pos.parse_uci_move("h4e4").unwrap();
    assert!(!see(&pos, m, 0), "Qe4 Rxe4: the pinned rook captures along its pin line");
    assert!(see(&pos, m, -400));
    // Off the line it cannot: Bxc8 would leave the a8-g2 line, and the king
    // on a8 does not reach c8, so the rook is safe there.
    let pos = Position::from_fen("k7/1b6/8/8/8/8/6Q1/K1R5 w - - 0 1").unwrap();
    let m = pos.parse_uci_move("c1c8").unwrap();
    assert!(see(&pos, m, 0), "Rc8: the pinned bishop cannot take off its pin line");
}

#[test]
fn a_lead_counts_for_more_with_much_on_the_board() {
    let (full, bare) = (Position::default(), Position::from_fen("4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1").unwrap());
    for v in [-700, -90, 0, 90, 700] {
        assert_eq!((by_material(v, 0, &full), by_material(v, 0, &bare)), (v, v));
        // 78 and 2 pawns' worth: 25 x 31 / 78 = 9.9% more, 25 x 45 / 78 = 14.4% less.
        assert_eq!((by_material(v, 25, &full), by_material(v, 25, &bare)), (v + v * 25 * 31 / 7800, v - v * 25 * 45 / 7800));
    }
}

#[test]
fn material_counts_only_once_the_net_says_won() {
    let board = |b: &str| Position::from_fen(&format!("{b} w - - 0 1")).unwrap();
    let knight = board("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
    let rook = board("1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
    let queen = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
    // Off, or not near the limit: the net's word stands.
    assert_eq!(count_when_won(1022, 0, &queen), 1022);
    for v in [-800, -300, 0, 300, 800] {
        assert_eq!(count_when_won(v, 160, &queen), v);
    }
    // At the limit a bigger loss is a bigger score, and a knight stays as it is.
    assert_eq!(count_when_won(1022, 160, &knight), 1022);
    assert_eq!(count_when_won(1022, 160, &rook), 1022 + 2 * 160);
    assert_eq!(count_when_won(1022, 160, &queen), 1022 + 6 * 160);
    // It comes in step by step between the two bounds.
    assert_eq!(count_when_won(900, 160, &queen), 900 + 3 * 160);
    // The same for the side that is losing, and nothing for the side that is
    // material up but lost.
    let mut black = queen.clone();
    black.stm = BLACK;
    assert_eq!(count_when_won(-1022, 160, &black), -1022 - 6 * 160);
    assert_eq!(count_when_won(-1022, 160, &queen), -1022);
}
