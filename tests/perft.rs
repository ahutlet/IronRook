//! Perft against the standard positions (chessprogramming.org "Perft Results").
//! `cargo test --release` runs the fast depths; `-- --ignored` runs the deep ones.

use ironrook::movegen::{generate_all, generate_noisy, generate_quiet, perft, MoveList};
use ironrook::position::Position;

const CASES: &[(&str, &[u64])] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[20, 400, 8902, 197_281, 4_865_609, 119_060_324]),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97_862, 4_085_603, 193_690_690]),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43_238, 674_624, 11_030_083]),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467, 422_333, 15_833_292]),
    ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", &[6, 264, 9467, 422_333, 15_833_292]),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62_379, 2_103_487, 89_941_194]),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89_890, 3_894_594, 164_075_551]),
];

fn run(max_nodes: u64) {
    for (fen, counts) in CASES {
        let pos = Position::from_fen(fen).unwrap();
        assert_eq!(&pos.to_fen(), fen, "FEN round trip");
        for (d, &want) in counts.iter().enumerate() {
            if want > max_nodes {
                break;
            }
            assert_eq!(perft(&pos, d as u32 + 1), want, "{fen} depth {}", d + 1);
        }
    }
}

#[test]
fn perft_fast() {
    run(5_000_000);
}

#[test]
#[ignore]
fn perft_deep() {
    run(u64::MAX);
}

/// Noisy + quiet must partition the full list, at every node of a small tree.
#[test]
fn noisy_and_quiet_partition_all() {
    fn walk(pos: &Position, depth: u32) {
        let (mut all, mut noisy, mut quiet) = (MoveList::new(), MoveList::new(), MoveList::new());
        generate_all(pos, &mut all);
        generate_noisy(pos, &mut noisy);
        generate_quiet(pos, &mut quiet);
        let mut a: Vec<u16> = all.iter().map(|m| m.0).collect();
        let mut b: Vec<u16> = noisy.iter().chain(quiet.iter()).map(|m| m.0).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "{}", pos.to_fen());
        assert!(noisy.iter().all(|m| m.is_noisy()));
        assert!(quiet.iter().all(|m| !m.is_noisy()));
        if depth > 0 {
            for m in all.iter() {
                let mut c = pos.clone();
                c.make(m);
                walk(&c, depth - 1);
            }
        }
    }
    for (fen, _) in CASES {
        walk(&Position::from_fen(fen).unwrap(), 3);
    }
}

/// The incrementally kept hash must equal one computed from scratch.
#[test]
fn incremental_hash_matches_fresh() {
    fn walk(pos: &Position, depth: u32) {
        let fresh = Position::from_fen(&pos.to_fen()).unwrap();
        assert_eq!(pos.hash, fresh.hash, "{}", pos.to_fen());
        if depth > 0 {
            let mut all = MoveList::new();
            generate_all(pos, &mut all);
            for m in all.iter() {
                let mut c = pos.clone();
                c.make(m);
                walk(&c, depth - 1);
            }
        }
    }
    for (fen, _) in CASES {
        walk(&Position::from_fen(fen).unwrap(), 3);
    }
}

/// gives_check (both versions) must agree with actually playing the move, everywhere in a small tree.
#[test]
fn gives_check_matches_make() {
    fn walk(pos: &Position, depth: u32) {
        let mut all = MoveList::new();
        generate_all(pos, &mut all);
        let ci = pos.check_info();
        for m in all.iter() {
            let mut c = pos.clone();
            c.make(m);
            assert_eq!(pos.gives_check(m), c.in_check(), "{} {}", pos.to_fen(), m);
            assert_eq!(pos.gives_check_fast(m, &ci), c.in_check(), "fast: {} {}", pos.to_fen(), m);
            if depth > 0 {
                walk(&c, depth - 1);
            }
        }
    }
    for (fen, _) in CASES {
        walk(&Position::from_fen(fen).unwrap(), 3);
    }
}

#[test]
fn impossible_positions_are_rejected() {
    // Black's king is in check with White to move (queen on the long diagonal).
    assert!(Position::from_fen("8/8/8/3k4/8/8/8/4K2Q w - - 0 1").is_err());
    assert!(Position::from_fen("4k2P/8/8/8/8/8/8/4K3 w - - 0 1").is_err());
    assert!(Position::from_fen("8/8/8/8/8/8/8/4K3 w - - 0 1").is_err());
    // The same material, legal.
    assert!(Position::from_fen("8/8/3k4/8/8/8/8/4K2Q w - - 0 1").is_ok());
    assert!(Position::from_fen("8/8/8/3k4/8/8/8/4K2Q b - - 0 1").is_ok());
}

/// The en-passant square is part of the key only when a legal capture onto it
/// exists, after a double push and in FEN import alike, so every route to a
/// position gives one key (review 2026-12-07).
#[test]
fn en_passant_is_hashed_only_when_legal() {
    ironrook::attacks::init();
    let after = |fen: &str, mv: &str| {
        let mut p = Position::from_fen(fen).unwrap();
        p.make(p.parse_uci_move(mv).unwrap());
        p
    };
    let key = |fen: &str| Position::from_fen(fen).unwrap().hash;
    // Re8 pins the e5 pawn to Ke1: exd6 is illegal.
    let p = after("k3r3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5");
    assert_eq!(p.hash, key("k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 2"));
    assert_eq!(p.hash, key("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"));
    assert_eq!(p.to_fen(), "k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 2");
    // Rank pin: bxc6 would take both pawns off the fifth rank, exposing Ka5 to Rh5.
    let p = after("7k/2p5/8/KP5r/8/8/8/8 b - - 0 1", "c7c5");
    assert_eq!(p.hash, key("7k/8/8/KPp4r/8/8/8/8 w - - 0 2"));
    // No pin: the capture is legal and the square counts.
    let p = after("k7/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5");
    assert_ne!(p.hash, key("k7/8/8/3pP3/8/8/8/4K3 w - - 0 2"));
    assert_eq!(p.hash, key("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 2"));
    assert_eq!(p.to_fen(), "k7/8/8/3pP3/8/8/8/4K3 w - d6 0 2");
}

/// A null move passes the turn without touching the fifty-move clock.
#[test]
fn null_move_keeps_the_clock() {
    ironrook::attacks::init();
    let mut p = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 17 30").unwrap();
    let before = p.clone();
    p.make_null();
    assert_eq!(p.halfmove, 17);
    assert_ne!(p.hash, before.hash);
}

/// `is_legal` accepts exactly `generate_all`'s moves: every 16-bit code in
/// every position of a small tree from each perft position (pins, checks,
/// castling, en passant and promotions all occur there).
#[test]
fn is_legal_matches_the_generator() {
    use ironrook::movegen::is_legal;
    use ironrook::types::Move;
    fn walk(pos: &Position, depth: u32, seen: &mut u64) {
        let mut all = MoveList::new();
        generate_all(pos, &mut all);
        let mut legal = vec![false; 1 << 16];
        for m in all.iter() {
            legal[m.0 as usize] = true;
        }
        for code in 1..=u16::MAX {
            assert_eq!(is_legal(pos, Move(code)), legal[code as usize], "{} move {:?}", pos.to_fen(), Move(code));
        }
        *seen += 1;
        if depth > 0 {
            for m in all.iter() {
                let mut c = pos.clone();
                c.make(m);
                walk(&c, depth - 1, seen);
            }
        }
    }
    let mut seen = 0;
    for (fen, _) in CASES {
        walk(&Position::from_fen(fen).unwrap(), 1, &mut seen);
    }
    for fen in [
        "k3r3/3p4/8/4P3/8/8/8/4K3 b - - 0 1",
        "7k/2p5/8/KP5r/8/8/8/8 b - - 0 1",
        "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 2",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/1P6/8/8/8/8/6p1/4K2R w K - 0 1",
        "4k3/8/8/8/1b6/8/3P4/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/2b5/3B4/2Q1K3 w - - 0 1",
        "4k3/4r3/8/8/8/8/4R3/4K3 w - - 0 1",
        "3qk3/8/8/1B6/8/8/8/4K3 b - - 0 1",
    ] {
        walk(&Position::from_fen(fen).unwrap(), 2, &mut seen);
    }
    eprintln!("is_legal: {seen} positions x 65535 codes");
    assert!(seen > 1000, "{seen} positions");
}
