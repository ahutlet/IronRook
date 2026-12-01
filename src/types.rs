//! Colours, pieces, squares and moves as plain integers.
//!
//! Squares run a1 = 0, b1 = 1 … h8 = 63. A piece code is `type * 2 + colour`,
//! so `code >> 1` is the type and `code & 1` the colour; 12 means empty.

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

pub const NO_PIECE: u8 = 12;
pub const NO_SQ: u8 = 64;

#[inline(always)]
pub const fn make_piece(color: usize, pt: usize) -> u8 {
    (pt * 2 + color) as u8
}

#[inline(always)]
pub const fn piece_type(p: u8) -> usize {
    (p >> 1) as usize
}

#[inline(always)]
pub const fn piece_color(p: u8) -> usize {
    (p & 1) as usize
}

#[inline(always)]
pub const fn bb(sq: usize) -> u64 {
    1u64 << sq
}

#[inline(always)]
pub fn lsb(b: u64) -> usize {
    b.trailing_zeros() as usize
}

#[inline(always)]
pub fn pop_lsb(b: &mut u64) -> usize {
    let s = b.trailing_zeros() as usize;
    *b &= b.wrapping_sub(1);
    s
}

#[inline(always)]
pub const fn rank_of(sq: usize) -> usize {
    sq >> 3
}

#[inline(always)]
pub const fn file_of(sq: usize) -> usize {
    sq & 7
}

pub fn square_name(sq: usize) -> String {
    let f = (b'a' + file_of(sq) as u8) as char;
    let r = (b'1' + rank_of(sq) as u8) as char;
    format!("{f}{r}")
}

pub fn parse_square(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return None;
    }
    Some(((b[1] - b'1') * 8 + (b[0] - b'a')) as usize)
}

pub const PIECE_CHARS: &[u8; 12] = b"PpNnBbRrQqKk";

/// A move in 16 bits: from (6) | to (6) | flag (4), the flag laid out so that
/// bit 2 means capture and bit 3 means promotion.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EP: u16 = 5;
    pub const PROMO: u16 = 8; // + (piece - KNIGHT)
    pub const PROMO_CAPTURE: u16 = 12; // + (piece - KNIGHT)

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: u16) -> Move {
        Move(from as u16 | ((to as u16) << 6) | (flag << 12))
    }

    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 63) as usize
    }

    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        self.flag() & 4 != 0
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        self.flag() & 8 != 0
    }

    /// Captures and promotions: the moves quiescence search looks at.
    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        self.flag() & 12 != 0
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        (self.flag() & 3) as usize + KNIGHT
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flag();
        f == Self::KING_CASTLE || f == Self::QUEEN_CASTLE
    }

    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flag() == Self::EP
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = square_name(self.from()) + &square_name(self.to());
        if self.is_promo() {
            s.push(b"nbrq"[self.promo_piece() - KNIGHT] as char);
        }
        s
    }
}

impl std::fmt::Display for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_uci())
    }
}
