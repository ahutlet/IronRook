//! Shared by the integration tests: positions, a random number generator and
//! random games.
#![allow(dead_code)]

pub mod search;

use ironrook::movegen::{MoveList, generate_all};
use ironrook::position::Position;
use ironrook::types::Move;

/// The bench positions and the awkward cases: castling through and out of
/// attacks, en passant with pins and checks, promotions, double checks,
/// stalemates, mates and bare endings.
pub fn fens() -> Vec<&'static str> {
    let mut v = ironrook::bench::POSITIONS.to_vec();
    v.extend([
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/8/8/8/3q4/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/6n1/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 98 120",
        "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
        "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1",
        "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
        "8/P7/8/8/8/8/p7/k1K5 w - - 0 1",
        "4k3/8/5N2/8/8/8/4R3/4K3 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1",
        "8/8/8/8/8/5k2/5p2/5K2 w - - 0 1",
        "8/8/4k3/8/8/3BK3/8/8 w - - 10 80",
        "8/8/4k3/8/8/3QK3/8/8 w - - 0 80",
        "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5",
        "qqqqkqqq/8/8/8/8/8/8/QQQQKQQQ w - - 0 1",
    ]);
    v
}

pub fn pos(fen: &str) -> Position {
    ironrook::attacks::init();
    Position::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"))
}

pub fn legal(p: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate_all(p, &mut list);
    list.iter().collect()
}

/// xorshift64*: the same games on every machine.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() >> 33) as usize % n
    }
}

/// Plays random legal moves from every position of `fens()`, `games` games
/// each of at most `plies`, and shows `see` every move: (before, move, after).
pub fn random_games(seed: u64, games: usize, plies: usize, mut see: impl FnMut(&Position, Move, &Position)) {
    let mut rng = Rng(seed);
    for fen in fens() {
        for _ in 0..games {
            let mut p = pos(fen);
            for _ in 0..plies {
                let moves = legal(&p);
                if moves.is_empty() {
                    break;
                }
                let m = moves[rng.below(moves.len())];
                let mut child = p.clone();
                child.make(m);
                see(&p, m, &child);
                p = child;
            }
        }
    }
}
