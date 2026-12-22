//! Training records: one position in 32 bytes, so a file is a flat array.
//!
//! | bytes  | field |
//! |--------|-------|
//! | 0..8   | occupancy, u64 little-endian |
//! | 8..24  | pieces: a nibble per occupied square in occupancy order (a1 upward), low nibble first; nibble = type (0 pawn .. 5 king) \| colour << 3 |
//! | 24     | side to move (0 white, 1 black) |
//! | 25     | halfmove clock (saturating at 255) |
//! | 26..28 | search score in centipawns, white's point of view, i16 LE |
//! | 28     | game result, white's point of view: 0 loss, 1 draw, 2 win |
//! | 29     | plies since the self-play game's recorded start + 1, saturating at 254 (0: unknown, records unpacked before 2026-12-10; 255: a search-tree sample with no game result) |
//! | 30..32 | the move the search chose, u16 LE (engine encoding) |

use crate::attacks::{KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, bishop_attacks, rook_attacks};
use crate::position::Position;
use crate::types::*;

pub const RECORD_SIZE: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub occ: u64,
    pub pieces: [u8; 16],
    pub stm: u8,
    pub halfmove: u8,
    pub score: i16,
    pub result: u8,
    pub best: Move,
    /// Plies since the game's recorded start + 1 (0: unknown).
    pub ply1: u8,
}

/// Packs a position (result left as a draw until the game ends).
pub fn pack(pos: &Position, score_white: i16, best: Move) -> [u8; RECORD_SIZE] {
    let mut r = [0u8; RECORD_SIZE];
    let occ = pos.occ();
    r[0..8].copy_from_slice(&occ.to_le_bytes());
    let mut b = occ;
    let mut i = 0;
    while b != 0 {
        let sq = pop_lsb(&mut b);
        let p = pos.board[sq];
        let nibble = (piece_type(p) as u8) | ((piece_color(p) as u8) << 3);
        r[8 + i / 2] |= nibble << (4 * (i % 2));
        i += 1;
    }
    r[24] = pos.stm as u8;
    r[25] = pos.halfmove.min(255) as u8;
    r[26..28].copy_from_slice(&score_white.to_le_bytes());
    r[28] = 1;
    r[30..32].copy_from_slice(&best.0.to_le_bytes());
    r
}

/// Sets a record's ply (plies since its game's recorded start; saturates at
/// 254: 255 marks a search-tree sample, `TREE_SAMPLE`).
pub fn set_ply(r: &mut [u8], ply: usize) {
    r[29] = (ply + 1).min(254) as u8;
}

/// Record byte 29 of a search-tree sample (datagen `tree=N`): a position off
/// the game's path, labelled by a search, with no game result of its own.
pub const TREE_SAMPLE: u8 = 255;

pub fn set_result(r: &mut [u8], result_white: u8) {
    r[28] = result_white;
}

pub fn unpack(r: &[u8]) -> Record {
    let mut pieces = [0u8; 16];
    pieces.copy_from_slice(&r[8..24]);
    Record {
        occ: u64::from_le_bytes(r[0..8].try_into().unwrap()),
        pieces,
        stm: r[24],
        halfmove: r[25],
        score: i16::from_le_bytes([r[26], r[27]]),
        result: r[28],
        best: Move(u16::from_le_bytes([r[30], r[31]])),
        ply1: r[29],
    }
}

impl Record {
    /// (square, piece code) for every piece.
    pub fn squares(&self) -> Vec<(usize, u8)> {
        let mut out = Vec::with_capacity(32);
        let mut b = self.occ;
        let mut i = 0;
        while b != 0 {
            let sq = pop_lsb(&mut b);
            let nib = (self.pieces[i / 2] >> (4 * (i % 2))) & 15;
            out.push((sq, make_piece((nib >> 3) as usize, (nib & 7) as usize)));
            i += 1;
        }
        out
    }

    /// The position (castling and en passant are not stored).
    pub fn position(&self) -> Position {
        Position::from_pieces(&self.squares(), self.stm as usize, self.halfmove as u16)
    }

    /// Whether the side to move is in check: `position().in_check()`, without
    /// building the position (the trainer asks this of every record it reads).
    pub fn in_check(&self) -> bool {
        let (mut left, mut codes) = (self.occ, u128::from_le_bytes(self.pieces));
        let mut on = [0u64; 16];
        while left != 0 {
            on[(codes & 15) as usize] |= bb(pop_lsb(&mut left));
            codes >>= 4;
        }
        let us = self.stm as usize;
        let king = on[us << 3 | KING].trailing_zeros() as usize;
        let them = &on[(us ^ 1) << 3..][..8];
        (PAWN_ATTACKS[us][king] & them[PAWN])
            | (KNIGHT_ATTACKS[king] & them[KNIGHT])
            | (KING_ATTACKS[king] & them[KING])
            | (bishop_attacks(king, self.occ) & (them[BISHOP] | them[QUEEN]))
            | (rook_attacks(king, self.occ) & (them[ROOK] | them[QUEEN]))
            != 0
    }

    /// The position as FEN (castling and en passant are not stored).
    pub fn fen(&self) -> String {
        let mut board = [NO_PIECE; 64];
        for (sq, p) in self.squares() {
            board[sq] = p;
        }
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = board[r * 8 + f];
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(PIECE_CHARS[p as usize] as char);
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        format!("{s} {} - - {} 1", if self.stm == 0 { 'w' } else { 'b' }, self.halfmove)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b - - 7 1";
        let pos = Position::from_fen(fen).unwrap();
        let mut rec = pack(&pos, -123, Move::new(12, 28, Move::DOUBLE_PUSH));
        set_result(&mut rec, 2);
        let r = unpack(&rec);
        assert_eq!(r.fen(), fen);
        assert_eq!(r.score, -123);
        assert_eq!(r.result, 2);
        assert_eq!(r.best, Move::new(12, 28, Move::DOUBLE_PUSH));
    }

    /// The direct check test agrees with the position's own, on random games
    /// (which reach checks of every kind).
    #[test]
    fn records_know_check() {
        crate::attacks::init();
        let (mut seed, mut checks, mut all) = (1u64, [0; 2], 0);
        for _ in 0..300 {
            let mut pos = Position::from_fen(crate::position::START_FEN).unwrap();
            for _ in 0..200 {
                let rec = unpack(&pack(&pos, 0, Move::NULL));
                assert_eq!(rec.in_check(), pos.in_check(), "{}", pos.to_fen());
                assert_eq!(rec.in_check(), rec.position().in_check(), "{}", pos.to_fen());
                checks[pos.stm] += pos.in_check() as usize;
                all += 1;
                let mut list = crate::movegen::MoveList::new();
                crate::movegen::generate_all(&pos, &mut list);
                if list.is_empty() {
                    break;
                }
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
                pos.make(list.iter().nth((seed >> 33) as usize % list.len()).unwrap());
            }
        }
        assert!(all > 20_000 && checks[0] > 300 && checks[1] > 300, "{all} positions, {checks:?} checks");
    }
}
