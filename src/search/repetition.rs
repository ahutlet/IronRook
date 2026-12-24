//! Draws: repetitions, moves that could repeat (the cuckoo tables), the
//! fifty-move rule, and what a draw is worth.

use super::*;

/// Cuckoo tables of every reversible piece move (Zobrist difference of the
/// piece on its two squares plus the side to move), as in Stockfish: a
/// position's hash XOR an earlier one found here means one move connects them.
pub(super) struct Cuckoo {
    pub(super) keys: Vec<u64>,
    pub(super) moves: Vec<(u8, u8)>,
}

const CUCKOO_SIZE: usize = 8192;

pub(super) fn cuckoo_h1(k: u64) -> usize {
    (k & 0x1fff) as usize
}

pub(super) fn cuckoo_h2(k: u64) -> usize {
    ((k >> 16) & 0x1fff) as usize
}

pub(super) static CUCKOO: std::sync::LazyLock<Cuckoo> = std::sync::LazyLock::new(|| {
    let mut c = Cuckoo { keys: vec![0; CUCKOO_SIZE], moves: vec![(0, 0); CUCKOO_SIZE] };
    let mut count = 0;
    for p in 0..12u8 {
        let pt = piece_type(p);
        if pt == PAWN {
            continue;
        }
        for s1 in 0..64 {
            let att = match pt {
                KNIGHT => KNIGHT_ATTACKS[s1],
                BISHOP => bishop_attacks(s1, 0),
                ROOK => rook_attacks(s1, 0),
                QUEEN => bishop_attacks(s1, 0) | rook_attacks(s1, 0),
                _ => KING_ATTACKS[s1],
            };
            for s2 in s1 + 1..64 {
                if (att >> s2) & 1 == 0 {
                    continue;
                }
                let z = &crate::position::ZOBRIST;
                let mut key = z.piece[p as usize][s1] ^ z.piece[p as usize][s2] ^ z.side;
                let mut mv = (s1 as u8, s2 as u8);
                let mut i = cuckoo_h1(key);
                loop {
                    std::mem::swap(&mut c.keys[i], &mut key);
                    std::mem::swap(&mut c.moves[i], &mut mv);
                    if key == 0 {
                        break;
                    }
                    i = if i == cuckoo_h1(key) { cuckoo_h2(key) } else { cuckoo_h1(key) };
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 3668, "cuckoo table");
    c
});

/// Whether the position with `hash` (after `hashes`, the positions before
/// it, of which `root_index` is the search's root) is a draw by repetition;
/// see `Searcher::is_repetition`.
pub(super) fn repetition(hashes: &[u64], root_index: usize, hash: u64, halfmove: usize, threefold: bool) -> bool {
    let n = hashes.len();
    let limit = halfmove.min(n);
    let mut seen_before = false;
    let mut d = 4;
    while d <= limit {
        let j = n - d;
        if hashes[j] == hash {
            if !threefold || j > root_index || seen_before {
                return true;
            }
            seen_before = true;
        }
        d += 2;
    }
    false
}

impl Searcher {
    /// Whether the side to move can play a reversible move back to a position
    /// earlier in this search (so the node can score at least a draw). Only
    /// positions inside the search, with no null move in between.
    pub(super) fn upcoming_repetition(&self, pos: &Position, ply: usize) -> bool {
        let mut end = (pos.halfmove as usize).min(ply);
        if end < 3 {
            return false;
        }
        if let Some(k) = (0..end).find(|&k| self.cont_key[ply - k] == NO_KEY) {
            end = k;
        }
        let n = self.hashes.len();
        let occ = pos.occ();
        let c = &*CUCKOO;
        let mut i = 3;
        while i <= end {
            let key = pos.hash ^ self.hashes[n - i];
            let mut j = cuckoo_h1(key);
            if c.keys[j] != key {
                j = cuckoo_h2(key);
            }
            if c.keys[j] == key {
                let (s1, s2) = c.moves[j];
                if between(s1 as usize, s2 as usize) & occ == 0 {
                    return true;
                }
            }
            i += 2;
        }
        false
    }

    /// A draw by repetition. A repeat of a position inside this search counts
    /// at once (if it's good for someone, they can repeat again). With
    /// `RepThreefold`, a repeat of a position from before the search (the
    /// root included) only counts when that makes three: otherwise the
    /// opponent is free to play on, and treating it as a draw made the engine
    /// see draws everywhere in positions where both sides shuffle.
    ///
    /// Positions before a null move do not count: the pass is not a move
    /// (review 2026-12-07; the null child itself is the earliest that does).
    pub(super) fn is_repetition(&self, pos: &Position, ply: usize) -> bool {
        let window = (pos.halfmove as usize).min(self.plies_from_null[ply] as usize);
        repetition(&self.hashes, self.root_index, pos.hash, window, get(P::RepThreefold) != 0)
    }

    /// A draw from the side to move's view: worse for the root side by `contempt`.
    #[inline]
    pub(super) fn draw_score(&self, pos: &Position) -> i32 {
        if pos.stm == self.root_stm { -self.contempt } else { self.contempt }
    }

    /// A quiet move can deliver checkmate on the same ply the fifty-move clock reaches 100.
    pub(super) fn fifty_move_score(&self, pos: &Position, ply: usize) -> i32 {
        if pos.in_check() {
            let mut evasions = MoveList::new();
            generate_all(pos, &mut evasions);
            if evasions.is_empty() {
                return -MATE + ply as i32;
            }
        }
        self.draw_score(pos)
    }
}
