//! Extra net inputs beside the piece-squares (net version 5, flag bits 1-3):
//! threats, pawn pairs and the fifty-move clock.
//!
//! - Threats: "piece A on square s attacks piece V on square t", for these
//!   attacker -> victim types: pawn -> knight, rook; knight and queen -> pawn,
//!   knight, bishop, rook, queen; bishop and rook -> pawn, knight, bishop,
//!   rook. Kings neither attack nor are attacked here. Sliders see only the
//!   first piece in each direction. Victims of either colour count (defended
//!   pieces too). A pair of equal piece types attacks both ways, so only one
//!   direction (from the higher square, after orientation) has a row.
//!   59808 rows: the same feature choice as Stockfish's 2026 nets; the
//!   numbering and this code are our own.
//! - Pawn pairs: two pawns (either colour) on the same or adjacent files,
//!   one row per unordered pair of (colour, square): 96 * 95 / 2 = 4560.
//! - Fifty-move clock: one row per bucket of `halfmove / 10` (10 buckets).
//!
//! Every row is seen from a perspective: colours swapped for black, squares
//! flipped with the perspective's `Orient::flip` (vertical for black, and
//! left-right when the net mirrors and that side's king is on files e-h).
//! The rows are 8-bit and their sum is added to the piece-square accumulator
//! before clipping.
//!
//! In the search, `ThreatDelta::of_move` lists what a move changes, as raw
//! records (pieces and squares), by replaying the move's piece removals and
//! placements on a scratch board; each removal or placement changes the
//! piece's own threats, the threats onto its square, and the threats of
//! sliders whose ray it opens or blocks. Records are orientation-free, so a
//! perspective's accumulator can be brought forward over several plies in
//! one pass (`nnue::Network::x_update`).

use crate::attacks::*;
use crate::position::Position;
use crate::types::*;
use std::sync::LazyLock;

pub const THREAT_ROWS: usize = 59808;
pub const PAIR_ROWS: usize = 96 * 95 / 2;
pub const HM_BUCKETS: usize = 10;
/// No row (an excluded threat).
pub const NONE: u16 = u16::MAX;

/// Most records one move can produce (castling with many sliders around is
/// the worst case; ~40 is typical at most).
pub const MAX_RECORDS: usize = 256;
/// Room for one move's rows of one sign, plus a fifty-move row.
pub const ROW_LIST: usize = MAX_RECORDS + 2;

/// Victim class of an attacker -> victim type pair, if it has rows.
const fn class(a: usize, v: usize) -> Option<usize> {
    match a {
        PAWN => match v {
            KNIGHT => Some(0),
            ROOK => Some(1),
            _ => None,
        },
        KNIGHT | QUEEN if v <= QUEEN => Some(v),
        BISHOP | ROOK if v <= ROOK => Some(v),
        _ => None,
    }
}

/// Number of victim classes per attacker type.
const CLASSES: [usize; 6] = [2, 5, 4, 4, 5, 0];

/// Victim types each attacker type threatens, as a mask over piece types.
#[inline(always)]
fn victims(pos_pieces: &[u64; 6], a: usize) -> u64 {
    match a {
        PAWN => pos_pieces[KNIGHT] | pos_pieces[ROOK],
        KNIGHT | QUEEN => pos_pieces[PAWN] | pos_pieces[KNIGHT] | pos_pieces[BISHOP] | pos_pieces[ROOK] | pos_pieces[QUEEN],
        BISHOP | ROOK => pos_pieces[PAWN] | pos_pieces[KNIGHT] | pos_pieces[BISHOP] | pos_pieces[ROOK],
        _ => 0,
    }
}

/// Whether a slider of type `slider` threatens a piece of type `v`.
#[inline(always)]
fn slider_threatens(slider: usize, v: usize) -> bool {
    v < KING && (v != QUEEN || slider == QUEEN)
}

fn empty_attacks(p: u8, s: usize) -> u64 {
    match piece_type(p) {
        PAWN => PAWN_ATTACKS[piece_color(p)][s],
        KNIGHT => KNIGHT_ATTACKS[s],
        BISHOP => bishop_attacks(s, 0),
        ROOK => rook_attacks(s, 0),
        QUEEN => queen_attacks(s, 0),
        _ => 0,
    }
}

pub struct Tables {
    /// [attacker piece][from]: the number of (from, to) pairs of that piece
    /// before `from`; the pair's own number adds the empty-board attacks of
    /// the piece from `from` below `to` (`empty`).
    /// (16 pieces: the 4-bit fields index without checks; 12-15 unused.)
    sq_base: [[u16; 64]; 16],
    /// [attacker piece][from]: empty-board attacks (0 for pawns on ranks 1, 8).
    empty: [[u64; 64]; 16],
    /// [attacker piece][victim piece][from < to]: first row, or NONE.
    base: [[[u16; 2]; 16]; 16],
    /// hi * (hi - 1) / 2: pawn-pair rows before those whose larger end is hi.
    tri: [u16; 128],
    /// [colour * 64 + square]: a pawn's number among the 96 pawn places
    /// (48 squares on ranks 2-7 per colour); garbage elsewhere, but < 128.
    pawn_sq: [u8; 128],
    /// Squares that pair with a pawn on each square (same and adjacent files,
    /// ranks 2-7, not the square itself).
    pub pair_mask: [u64; 64],
}

fn build() -> Tables {
    init();
    let mut sq_base = [[0u16; 64]; 16];
    let mut empty = [[0u64; 64]; 16];
    let mut base = [[[NONE; 2]; 16]; 16];
    let mut total = 0usize;
    for a in 0..12u8 {
        let mut count = 0usize;
        for s in 0..64 {
            sq_base[a as usize][s] = count as u16;
            if piece_type(a) == PAWN && !(8..56).contains(&s) {
                continue;
            }
            empty[a as usize][s] = empty_attacks(a, s);
            count += empty_attacks(a, s).count_ones() as usize;
        }
        let kinds = CLASSES[piece_type(a)];
        for v in 0..12u8 {
            if let Some(k) = class(piece_type(a), piece_type(v)) {
                let row = (total + (k + piece_color(v) * kinds) * count) as u16;
                base[a as usize][v as usize] = [row, if piece_type(a) == piece_type(v) { NONE } else { row }];
            }
        }
        total += 2 * kinds * count;
    }
    assert_eq!(total, THREAT_ROWS);
    let mut pair_mask = [0u64; 64];
    for (s, m) in pair_mask.iter_mut().enumerate() {
        let f = s % 8;
        let mut files = file_bb(f);
        if f > 0 {
            files |= file_bb(f - 1);
        }
        if f < 7 {
            files |= file_bb(f + 1);
        }
        *m = files & !(rank_bb(0) | rank_bb(7)) & !bb(s);
    }
    let tri = std::array::from_fn(|h| (h * h.saturating_sub(1) / 2) as u16);
    let pawn_sq = std::array::from_fn(|i| ((48 * (i >> 6) + (i & 63)).wrapping_sub(8) & 127) as u8);
    Tables { sq_base, empty, base, tri, pawn_sq, pair_mask }
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(build);

/// Which extra input blocks a net has, and where each one's rows start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub threats: bool,
    pub pairs: bool,
    pub hm: bool,
    pub pair_base: u16,
    pub hm_base: u16,
    pub rows: usize,
}

impl Layout {
    pub fn new(threats: bool, pairs: bool, hm: bool) -> Layout {
        let pair_base = if threats { THREAT_ROWS } else { 0 };
        let hm_base = pair_base + if pairs { PAIR_ROWS } else { 0 };
        let rows = hm_base + if hm { HM_BUCKETS } else { 0 };
        Layout { threats, pairs, hm, pair_base: pair_base as u16, hm_base: hm_base as u16, rows }
    }

    pub fn any(&self) -> bool {
        self.rows > 0
    }

    /// The row of one record seen from `persp` with square flip `flip`.
    #[inline(always)]
    pub fn row(&self, t: &Tables, rec: u32, persp: usize, flip: u8) -> u16 {
        let s = (rec & 63) as usize ^ flip as usize;
        let to = ((rec >> 10) & 63) as usize ^ flip as usize;
        let a = ((rec >> 6) & 15) as usize ^ persp;
        let v = ((rec >> 16) & 15) as usize ^ persp;
        if rec & PAIR != 0 {
            if !self.pairs {
                return NONE;
            }
            let ia = 48 * (a & 1) + s - 8;
            let ib = 48 * (v & 1) + to - 8;
            let (hi, lo) = if ia > ib { (ia, ib) } else { (ib, ia) };
            self.pair_base + (hi * (hi - 1) / 2 + lo) as u16
        } else {
            if !self.threats {
                return NONE;
            }
            let b = t.base[a][v][(s < to) as usize];
            if b == NONE {
                NONE
            } else {
                b + t.sq_base[a][s] + (t.empty[a][s] & ((1u64 << to) - 1)).count_ones() as u16
            }
        }
    }

    /// The rows of `recs` (records this layout emits: `of_move` was given its
    /// `threats` / `pairs`) seen from `persp` with square flip `flip`: added
    /// rows to `add`, removed ones to `sub`, counts returned. `seen` gets
    /// every row (for prefetching). No branches per record.
    #[inline(always)]
    pub fn rows_of(
        &self,
        t: &Tables,
        recs: &Records,
        persp: usize,
        flip: u8,
        add: &mut [u16; ROW_LIST],
        sub: &mut [u16; ROW_LIST],
        mut seen: impl FnMut(u32),
    ) -> (usize, usize) {
        let lim = self.rows as u32;
        // Orientation is an xor on the fields: both squares, both colours.
        let x = (flip as u32 * FLIP_BITS) | (persp as u32 * SWAP_BITS);
        let (mut na, mut ns) = (0usize, 0usize);
        let mut put = |row: u32, r: u32| {
            let ok = row < lim;
            let plus = r & ADD != 0;
            // SAFETY: na, ns <= the records seen so far <= MAX_RECORDS < ROW_LIST
            // (Records never holds more than MAX_RECORDS).
            unsafe {
                *add.get_unchecked_mut(na) = row as u16;
                *sub.get_unchecked_mut(ns) = row as u16;
            }
            na += (ok & plus) as usize;
            ns += (ok & !plus) as usize;
            seen(if ok { row } else { 0 });
        };
        let (base, sq_base, empty) = (t.base.as_flattened().as_flattened(), t.sq_base.as_flattened(), t.empty.as_flattened());
        for &r0 in recs.threats() {
            let r = r0 ^ x;
            let i = (r & 0x3ff) as usize; // attacker * 64 + from
            let to = (r >> 10) & 63;
            let lt = ((r & 63) < to) as usize;
            // NONE bases push the sum past every row.
            let row = base[((r >> 21) & 0x1fe) as usize | lt] as u32
                + sq_base[i] as u32
                + (empty[i] & ((1u64 << to) - 1)).count_ones();
            put(row, r);
        }
        let pair_base = self.pair_base as u32;
        for &r0 in recs.pairs() {
            let r = r0 ^ x;
            // Pawns (pieces 0, 1): colour * 64 + square in 7 bits.
            let ia = t.pawn_sq[(r & 0x7f) as usize] as usize;
            let ib = t.pawn_sq[((r >> 10) & 0x7f) as usize] as usize;
            put(pair_base + t.tri[ia.max(ib)] as u32 + ia.min(ib) as u32, r);
        }
        (na, ns)
    }

    /// `rows_of` for both perspectives in one walk over the records (white
    /// with square flip `fw`, black with `fb`). Counts returned as
    /// (white added, white removed, black added, black removed).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn rows_of2(
        &self,
        t: &Tables,
        recs: &Records,
        fw: u8,
        fb: u8,
        add: &mut [[u16; ROW_LIST]; 2],
        sub: &mut [[u16; ROW_LIST]; 2],
        mut seen: impl FnMut(u32),
    ) -> [usize; 4] {
        let lim = self.rows as u32;
        let xs = [fw as u32 * FLIP_BITS, (fb as u32 * FLIP_BITS) | SWAP_BITS];
        let mut n = [0usize; 4];
        let (base, sq_base, empty) = (t.base.as_flattened().as_flattened(), t.sq_base.as_flattened(), t.empty.as_flattened());
        for &r0 in recs.threats() {
            let plus = r0 & ADD != 0;
            for p in 0..2 {
                let r = r0 ^ xs[p];
                let i = (r & 0x3ff) as usize;
                let to = (r >> 10) & 63;
                let lt = ((r & 63) < to) as usize;
                let row = base[((r >> 21) & 0x1fe) as usize | lt] as u32 + sq_base[i] as u32 + (empty[i] & ((1u64 << to) - 1)).count_ones();
                let ok = row < lim;
                // SAFETY: counts <= records seen <= MAX_RECORDS < ROW_LIST.
                unsafe {
                    *add[p].get_unchecked_mut(n[2 * p]) = row as u16;
                    *sub[p].get_unchecked_mut(n[2 * p + 1]) = row as u16;
                }
                n[2 * p] += (ok & plus) as usize;
                n[2 * p + 1] += (ok & !plus) as usize;
                seen(if ok { row } else { 0 });
            }
        }
        let pair_base = self.pair_base as u32;
        for &r0 in recs.pairs() {
            let plus = r0 & ADD != 0;
            for p in 0..2 {
                let r = r0 ^ xs[p];
                let ia = t.pawn_sq[(r & 0x7f) as usize] as usize;
                let ib = t.pawn_sq[((r >> 10) & 0x7f) as usize] as usize;
                let row = pair_base + t.tri[ia.max(ib)] as u32 + ia.min(ib) as u32;
                let ok = row < lim;
                // SAFETY: as above.
                unsafe {
                    *add[p].get_unchecked_mut(n[2 * p]) = row as u16;
                    *sub[p].get_unchecked_mut(n[2 * p + 1]) = row as u16;
                }
                n[2 * p] += (ok & plus) as usize;
                n[2 * p + 1] += (ok & !plus) as usize;
                seen(if ok { row } else { 0 });
            }
        }
        n
    }

    #[inline(always)]
    pub fn hm_row(&self, bucket: u8) -> u16 {
        self.hm_base + bucket as u16
    }

    /// Every active row of `pos` seen from `persp` (flip `flip`), unsorted.
    pub fn active(&self, pos: &Position, persp: usize, flip: u8, out: &mut Vec<u16>) {
        let t = &*TABLES;
        let occ = pos.occ();
        let mut emit = |r: u32| {
            let row = self.row(t, r, persp, flip);
            if row != NONE {
                out.push(row);
            }
        };
        if self.threats {
            let mut b = occ & !pos.pieces[KING];
            while b != 0 {
                let s = pop_lsb(&mut b);
                let p = pos.board[s];
                let mut targets = attacks(p, s, occ) & victims(&pos.pieces, piece_type(p));
                while targets != 0 {
                    let to = pop_lsb(&mut targets);
                    emit(record(p, s, to, pos.board[to], true, false));
                }
            }
        }
        if self.pairs {
            let pawns = pos.pieces[PAWN];
            let mut b = pawns;
            while b != 0 {
                let s = pop_lsb(&mut b);
                // Each unordered pair once (pawns are never on rank 8, so s < 56).
                let mut partners = t.pair_mask[s] & pawns & !((2u64 << s) - 1);
                while partners != 0 {
                    let to = pop_lsb(&mut partners);
                    emit(record(pos.board[s], s, to, pos.board[to], true, true));
                }
            }
        }
        if self.hm {
            out.push(self.hm_row(hm_bucket(pos.halfmove)));
        }
    }
}

#[inline(always)]
pub fn hm_bucket(halfmove: u16) -> u8 {
    (halfmove / 10).min(HM_BUCKETS as u16 - 1) as u8
}

// A record, laid out so the decoder's table indices are bit fields:
//   bits 0-5 from square, 6-9 attacker piece (so 0-9 = attacker * 64 + from),
//   10-15 to square, 16-19 victim piece, 20 ADD, 21 PAIR,
//   22-29 attacker * 16 + victim again (the base table's index).
// Orientation: the squares xor the flip; the other side's view xors every
// piece's colour bit (bit 0 of each piece field).
const ADD: u32 = 1 << 20;
const PAIR: u32 = 1 << 21;
const FLIP_BITS: u32 = 1 | 1 << 10;
const SWAP_BITS: u32 = 1 << 6 | 1 << 16 | 1 << 22 | 1 << 26;

#[inline(always)]
fn record(a: u8, s: usize, to: usize, v: u8, add: bool, pair: bool) -> u32 {
    s as u32
        | (a as u32) << 6
        | (to as u32) << 10
        | (v as u32) << 16
        | if add { ADD } else { 0 }
        | if pair { PAIR } else { 0 }
        | ((a as u32) << 4 | v as u32) << 22
}

/// Whether a record adds its row (else removes it).
#[inline(always)]
pub fn is_add(rec: u32) -> bool {
    rec & ADD != 0
}

#[inline(always)]
fn attacks(p: u8, s: usize, occ: u64) -> u64 {
    match piece_type(p) {
        PAWN => PAWN_ATTACKS[piece_color(p)][s],
        KNIGHT => KNIGHT_ATTACKS[s],
        BISHOP => bishop_attacks(s, occ),
        ROOK => rook_attacks(s, occ),
        QUEEN => queen_attacks(s, occ),
        _ => 0,
    }
}

/// A move's changes as raw records: threats from the front of one array,
/// pawn pairs from its back (decoded by separate loops).
#[derive(Clone, Copy)]
pub struct Records {
    rec: [u32; MAX_RECORDS],
    n: usize,
    p: usize,
    /// While they are made: threats a piece uncovered by leaving its square.
    opened: usize,
}

impl Default for Records {
    fn default() -> Self {
        Records { rec: [0; MAX_RECORDS], n: 0, p: 0, opened: 0 }
    }
}

impl Records {
    #[inline(always)]
    fn push(&mut self, r: u32) {
        if self.n + self.p < MAX_RECORDS {
            self.rec[self.n] = r;
            self.n += 1;
        } else {
            debug_assert!(false, "threat record overflow");
        }
    }

    /// `push` for a threat that goes: when this move uncovered it a moment
    /// ago, both records are left out (their rows would cancel).
    #[inline(always)]
    fn push_gone(&mut self, r: u32) {
        if self.opened > 0
            && let Some(i) = self.rec[..self.n].iter().position(|&x| x == r | ADD)
        {
            self.n -= 1;
            self.rec[i] = self.rec[self.n];
            self.opened -= 1;
            return;
        }
        self.push(r);
    }

    #[inline(always)]
    fn push_pair(&mut self, r: u32) {
        if self.n + self.p < MAX_RECORDS {
            self.p += 1;
            self.rec[MAX_RECORDS - self.p] = r;
        } else {
            debug_assert!(false, "threat record overflow");
        }
    }

    pub fn len(&self) -> usize {
        self.n + self.p
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Threat records, in no particular order.
    pub fn threats(&self) -> &[u32] {
        &self.rec[..self.n]
    }

    /// Pawn-pair records (reverse order made; pairs are independent of threats).
    pub fn pairs(&self) -> &[u32] {
        &self.rec[MAX_RECORDS - self.p..]
    }

    pub fn clear(&mut self) {
        self.n = 0;
        self.p = 0;
        self.opened = 0;
    }

    /// What `m` changes in `pos` (nothing for a null move). Never truncates
    /// in legal chess (asserted in debug builds).
    pub fn of_move(&mut self, pos: &Position, m: Move, threats: bool, pairs: bool) {
        self.of_saved(&Before::new(pos, m), threats, pairs);
    }

    /// `of_move` from a saved copy of the board.
    pub fn of_saved(&mut self, before: &Before, threats: bool, pairs: bool) {
        self.clear();
        let m = before.m;
        if m.is_null() || !(threats || pairs) {
            return;
        }
        let mut b = Scratch { pieces: before.pieces, colors: before.colors, board: before.board, threats, pairs };
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let p = before.board[from];
        let placed = if m.is_promo() { make_piece(before.stm as usize, m.promo_piece()) } else { p };
        if m.is_capture() && flag != Move::EP {
            // The capturer takes the captured piece's place: the square stays
            // occupied, so no line through it opens or closes. (Taking one
            // off and putting the other on made 10% of all rows cancel.)
            b.remove(from, self);
            b.replace(to, placed, self);
            return;
        }
        if m.is_capture() {
            b.remove(to ^ 8, self);
        }
        b.remove(from, self);
        b.put(to, placed, self);
        if flag == Move::KING_CASTLE {
            let r = b.remove(to + 1, self);
            b.put(to - 1, r, self);
        } else if flag == Move::QUEEN_CASTLE {
            let r = b.remove(to - 2, self);
            b.put(to + 1, r, self);
        }
    }
}

/// What a move's records need of the position before it, saved when the
/// move is made so the records can be built later, only if needed.
#[derive(Clone, Copy)]
pub struct Before {
    pub(crate) pieces: [u64; 6],
    pub(crate) colors: [u64; 2],
    board: [u8; 64],
    stm: u8,
    m: Move,
}

impl Default for Before {
    fn default() -> Self {
        Before { pieces: [0; 6], colors: [0; 2], board: [NO_PIECE; 64], stm: 0, m: Move::NULL }
    }
}

impl Before {
    #[inline(always)]
    pub fn new(pos: &Position, m: Move) -> Before {
        Before { pieces: pos.pieces, colors: pos.colors, board: pos.board, stm: pos.stm as u8, m }
    }
}

/// The board while a move is replayed piece by piece.
struct Scratch {
    pieces: [u64; 6],
    colors: [u64; 2],
    board: [u8; 64],
    threats: bool,
    pairs: bool,
}

impl Scratch {
    #[inline(always)]
    fn remove(&mut self, s: usize, out: &mut Records) -> u8 {
        let p = self.board[s];
        self.emit(p, s, false, out);
        self.pieces[piece_type(p)] ^= bb(s);
        self.colors[piece_color(p)] ^= bb(s);
        self.board[s] = NO_PIECE;
        p
    }

    #[inline(always)]
    fn put(&mut self, s: usize, p: u8, out: &mut Records) {
        self.pieces[piece_type(p)] |= bb(s);
        self.colors[piece_color(p)] |= bb(s);
        self.board[s] = p;
        self.emit(p, s, true, out);
    }

    /// The piece on `s` gives way to `p` (a capture; `p` has left its square).
    #[inline(always)]
    fn replace(&mut self, s: usize, p: u8, out: &mut Records) {
        let old = self.board[s];
        let occ = self.colors[0] | self.colors[1];
        let (diag, orth) = if self.threats { (bishop_attacks(s, occ), rook_attacks(s, occ)) } else { (0, 0) };
        self.pairs_of(old, s, false, out);
        if self.threats {
            let mut sliders = self.sliders(diag, orth);
            while sliders != 0 {
                let x = pop_lsb(&mut sliders);
                let sp = self.board[x];
                let st = piece_type(sp);
                if slider_threatens(st, piece_type(old)) {
                    out.push_gone(record(sp, x, s, old, false, false));
                }
                if slider_threatens(st, piece_type(p)) {
                    out.push(record(sp, x, s, p, true, false));
                }
            }
            self.near(old, s, diag, orth, false, out);
        }
        self.pieces[piece_type(old)] ^= bb(s);
        self.colors[piece_color(old)] ^= bb(s);
        self.pieces[piece_type(p)] |= bb(s);
        self.colors[piece_color(p)] |= bb(s);
        self.board[s] = p;
        self.pairs_of(p, s, true, out);
        if self.threats {
            self.near(p, s, diag, orth, true, out);
        }
    }

    /// Sliders that see the square whose empty-ended lines are `diag` and `orth`.
    #[inline(always)]
    fn sliders(&self, diag: u64, orth: u64) -> u64 {
        (diag & (self.pieces[BISHOP] | self.pieces[QUEEN])) | (orth & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    /// The pawn pairs of `p` on `s`.
    #[inline(always)]
    fn pairs_of(&self, p: u8, s: usize, add: bool, out: &mut Records) {
        if self.pairs && piece_type(p) == PAWN {
            let mut partners = TABLES.pair_mask[s] & self.pieces[PAWN];
            while partners != 0 {
                let to = pop_lsb(&mut partners);
                out.push_pair(record(p, s, to, self.board[to], add, true));
            }
        }
    }

    /// The records of `p` on `s` appearing (`add`, just placed) or going
    /// (about to be removed); `p` is on the board either way.
    #[inline(always)]
    fn emit(&self, p: u8, s: usize, add: bool, out: &mut Records) {
        self.pairs_of(p, s, add, out);
        if !self.threats {
            return;
        }
        let occ = self.colors[0] | self.colors[1];
        let pt = piece_type(p);
        let diag = bishop_attacks(s, occ);
        let orth = rook_attacks(s, occ);
        let kings = self.pieces[KING];
        // Sliders that see `s`: their threat on `p` (if any), and the piece
        // beyond `s` on their ray, which `p` hides (placed) or reveals (removed).
        let mut sliders = self.sliders(diag, orth);
        while sliders != 0 {
            let x = pop_lsb(&mut sliders);
            let sp = self.board[x];
            let st = piece_type(sp);
            let beyond = line(x, s) & (if bb(x) & diag != 0 { diag } else { orth }) & occ & !kings & !bb(x);
            if beyond != 0 {
                let y = lsb(beyond);
                if slider_threatens(st, piece_type(self.board[y])) {
                    if add {
                        out.push_gone(record(sp, x, y, self.board[y], false, false));
                    } else {
                        out.push(record(sp, x, y, self.board[y], true, false));
                        out.opened += 1;
                    }
                }
            }
            if slider_threatens(st, pt) {
                out.push(record(sp, x, s, p, add, false));
            }
        }
        self.near(p, s, diag, orth, add, out);
    }

    /// `p`'s own threats from `s` (its lines there: `diag`, `orth`), and the
    /// knights and pawns that threaten it.
    #[inline(always)]
    fn near(&self, p: u8, s: usize, diag: u64, orth: u64, add: bool, out: &mut Records) {
        let pt = piece_type(p);
        if pt == KING {
            return;
        }
        let own = match pt {
            PAWN => PAWN_ATTACKS[piece_color(p)][s],
            KNIGHT => KNIGHT_ATTACKS[s],
            BISHOP => diag,
            ROOK => orth,
            _ => diag | orth,
        };
        let mut targets = own & victims(&self.pieces, pt);
        while targets != 0 {
            let to = pop_lsb(&mut targets);
            let r = record(p, s, to, self.board[to], add, false);
            // A captured slider may just have been given a view through the
            // square its captor left.
            if add { out.push(r) } else { out.push_gone(r) }
        }
        // Pawns only threaten knights and rooks.
        let mut incoming = KNIGHT_ATTACKS[s] & self.pieces[KNIGHT];
        if pt == KNIGHT || pt == ROOK {
            incoming |= (PAWN_ATTACKS[BLACK][s] & self.pieces[PAWN] & self.colors[WHITE])
                | (PAWN_ATTACKS[WHITE][s] & self.pieces[PAWN] & self.colors[BLACK]);
        }
        while incoming != 0 {
            let x = pop_lsb(&mut incoming);
            out.push(record(self.board[x], x, s, p, add, false));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{generate_all, MoveList};

    fn sorted_active(l: &Layout, pos: &Position, persp: usize, flip: u8) -> Vec<u16> {
        let mut v = Vec::new();
        l.active(pos, persp, flip, &mut v);
        v.sort_unstable();
        v
    }

    /// Applying a move's records to the parent's active rows must give the
    /// child's active rows, from both perspectives and any orientation.
    #[test]
    fn records_match_full_enumeration() {
        crate::attacks::init();
        let l = Layout::new(true, true, false);
        let t = &*TABLES;
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 8",
            "4k3/1P6/8/8/8/8/6p1/4K2R w K - 0 1",
        ];
        fn walk(l: &Layout, t: &Tables, pos: &Position, depth: u32, n: &mut usize) {
            let mut list = MoveList::new();
            generate_all(pos, &mut list);
            let mut recs = Records::default();
            for m in list.iter() {
                let mut child = pos.clone();
                child.make(m);
                recs.of_move(pos, m, true, true);
                if !m.is_castle() {
                    let all: std::collections::HashSet<u32> = recs.threats().iter().copied().collect();
                    for &r in recs.threats() {
                        assert!(is_add(r) || !all.contains(&(r | ADD)), "{} then {m:?}: a threat goes and comes", pos.to_fen());
                    }
                }
                for persp in [WHITE, BLACK] {
                    for flip in [56 * persp as u8, (56 * persp as u8) ^ 7] {
                        let mut rows = sorted_active(l, pos, persp, flip);
                        // The fast decoder gives the same rows.
                        let (mut fa, mut fs) = ([0u16; ROW_LIST], [0u16; ROW_LIST]);
                        let (na, ns) = l.rows_of(t, &recs, persp, flip, &mut fa, &mut fs, |_| ());
                        let (mut sa, mut ss) = (fa[..na].to_vec(), fs[..ns].to_vec());
                        let (mut ea, mut es) = (Vec::new(), Vec::new());
                        for &r in recs.threats().iter().chain(recs.pairs()) {
                            let row = l.row(t, r, persp, flip);
                            if row != NONE {
                                if is_add(r) { ea.push(row) } else { es.push(row) }
                            }
                        }
                        sa.sort_unstable();
                        ss.sort_unstable();
                        ea.sort_unstable();
                        es.sort_unstable();
                        assert_eq!((sa, ss), (ea, es), "fast rows differ: {} then {:?}", pos.to_fen(), m);
                        for &r in recs.threats().iter().chain(recs.pairs()) {
                            let row = l.row(t, r, persp, flip);
                            if row == NONE {
                                continue;
                            }
                            if is_add(r) {
                                rows.push(row);
                            } else {
                                let i = rows.iter().position(|&x| x == row).unwrap_or_else(|| panic!("{} {:?}: removes absent row {row}", pos.to_fen(), m));
                                rows.swap_remove(i);
                            }
                        }
                        rows.sort_unstable();
                        assert_eq!(rows, sorted_active(l, &child, persp, flip), "{} then {:?}", pos.to_fen(), m);
                        *n += 1;
                    }
                }
                if depth > 1 {
                    walk(l, t, &child, depth - 1, n);
                }
            }
        }
        let mut n = 0;
        for fen in fens {
            walk(&l, t, &Position::from_fen(fen).unwrap(), 2, &mut n);
        }
        assert!(n > 10_000, "{n}");
    }

    #[test]
    fn row_counts() {
        let t = &*TABLES;
        let _ = t;
        assert_eq!(Layout::new(true, true, true).rows, THREAT_ROWS + PAIR_ROWS + HM_BUCKETS);
        assert!(Layout::new(true, true, true).rows < NONE as usize);
    }
}
