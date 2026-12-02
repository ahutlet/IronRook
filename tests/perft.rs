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
