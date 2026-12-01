//! NNUE evaluation: (K×768 → H)×2 → buckets, SCReLU. H is read from the file
//! (256, 512, 768 or 1024; the hot loops are compiled for each); the output
//! layer has one set of weights per material bucket (1 = no buckets).
//!
//! Inputs: one feature per (piece colour relative to the perspective, piece
//! type, square), with the board flipped for black's perspective, so both
//! halves of the accumulator are "own pieces first". The side to move's half
//! goes into the first half of the output layer. Optionally (version 3) the
//! board is also mirrored left-right when the perspective's own king is on
//! files e-h, and there are K sets of input weights chosen by that king's
//! square (a 64-entry layout, relative to the perspective). A king move that
//! changes either makes that position's accumulator be rebuilt from scratch.
//!
//! Output bucket: `min((pieces - 2) * buckets / 31, buckets - 1)`, pieces
//! counted with both kings.
//!
//! Quantisation: feature transformer ×QA, output weights ×QB, output bias
//! ×QA·QB; eval = (Σ screlu(acc)·w / QA + bias) · SCALE / (QA·QB).
//!
//! File format (little-endian): `HDXN`, u32 version (1, 2 or 3), u32 hidden
//! size, u32 buckets (version 1: reserved, one bucket); version 3 adds u32
//! flags (bit 0: mirror), u32 K and the layout as 64 bytes; then ft weights
//! [K×768][H] i16, ft bias [H] i16, output weights [buckets][2H] i16 (side to
//! move first), output biases [buckets] i16.

use crate::position::Position;
use crate::types::*;
use std::sync::{Arc, LazyLock, RwLock};

pub const MAX_HIDDEN: usize = 1024;
pub const SIZES: [usize; 4] = [256, 512, 768, 1024];
pub const INPUTS: usize = 768;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

pub struct Network {
    pub hidden: usize,
    pub buckets: usize,
    /// Mirror the board left-right when the own king is on files e-h.
    pub mirror: bool,
    /// Number of king input buckets, and each relative king square's bucket.
    pub kbuckets: usize,
    pub layout: [u8; 64],
    /// [kbuckets * INPUTS][hidden]
    pub ft_w: Vec<i16>,
    pub ft_b: Vec<i16>,
    /// [buckets][2 * hidden], side to move's half first.
    pub out_w: Vec<i16>,
    pub out_b: Vec<i16>,
}

/// How one perspective sees the board: its king bucket's first feature and
/// the square flip (56 for black's view, ^7 when mirrored).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Orient {
    pub base: u32,
    pub flip: u8,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    /// `v[WHITE]` is white's perspective, `v[BLACK]` black's; the first
    /// `hidden` entries are used.
    pub v: [[i16; MAX_HIDDEN]; 2],
    pub orient: [Orient; 2],
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator { v: [[0; MAX_HIDDEN]; 2], orient: [Orient::default(); 2] }
    }
}

#[inline(always)]
pub fn feature(o: Orient, persp: usize, piece: u8, sq: usize) -> usize {
    o.base as usize + ((piece_color(piece) != persp) as usize) * 384 + piece_type(piece) * 64 + (sq ^ o.flip as usize)
}

#[inline(always)]
pub fn bucket(pieces: u32, buckets: usize) -> usize {
    ((pieces.saturating_sub(2) as usize * buckets) / 31).min(buckets - 1)
}

#[inline(always)]
fn arr<const H: usize>(s: &[i16]) -> &[i16; H] {
    s[..H].try_into().unwrap()
}

#[inline(always)]
fn arr_mut<const H: usize>(s: &mut [i16]) -> &mut [i16; H] {
    (&mut s[..H]).try_into().unwrap()
}

/// Σ clamp(x, 0, QA)² · w, computed as (c·w)·c so the inner product stays in
/// 16 bits (output weights are clipped to |w| ≤ 127 in training).
#[inline(always)]
fn screlu_dot<const H: usize>(x: &[i16; H], w: &[i16; H]) -> i32 {
    let mut sum = 0i32;
    for i in 0..H {
        let c = x[i].clamp(0, QA as i16);
        sum += (c.wrapping_mul(w[i]) as i32) * c as i32;
    }
    sum
}

const HEADER: usize = 16;
const HEADER_V3: usize = HEADER + 8 + 64;

impl Network {
    pub fn from_bytes(b: &[u8]) -> Result<Box<Network>, String> {
        if b.len() < HEADER || &b[0..4] != b"HDXN" {
            return Err("not an IronRook network (bad magic)".into());
        }
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let version = word(4);
        let hidden = word(8) as usize;
        let (buckets, header) = match version {
            1 => (1, HEADER),
            2 => (word(12) as usize, HEADER),
            3 if b.len() >= HEADER_V3 => (word(12) as usize, HEADER_V3),
            v => return Err(format!("unsupported network version {v}")),
        };
        let (mut mirror, mut kbuckets, mut layout) = (false, 1, [0u8; 64]);
        if version == 3 {
            mirror = word(16) & 1 != 0;
            kbuckets = word(20) as usize;
            layout.copy_from_slice(&b[24..88]);
            if !(1..=32).contains(&kbuckets) || layout.iter().any(|&k| k as usize >= kbuckets) {
                return Err(format!("bad king buckets ({kbuckets}, layout {layout:?})"));
            }
            if mirror && (0..64).any(|sq| layout[sq] != layout[sq ^ 7]) {
                return Err("a mirrored network needs a left-right symmetric king layout".into());
            }
        }
        if !SIZES.contains(&hidden) {
            return Err(format!("unsupported hidden size {hidden} (supported: {SIZES:?})"));
        }
        if !(1..=16).contains(&buckets) {
            return Err(format!("unsupported bucket count {buckets}"));
        }
        let inputs = kbuckets * INPUTS;
        let want = header + 2 * (inputs * hidden + hidden + buckets * 2 * hidden + buckets);
        if b.len() != want {
            return Err(format!("network file is {} bytes, expected {want}", b.len()));
        }
        let mut vals = b[header..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
        let mut take = |n: usize| (&mut vals).take(n).collect::<Vec<i16>>();
        let ft_w = take(inputs * hidden);
        let ft_b = take(hidden);
        let out_w = take(buckets * 2 * hidden);
        let out_b = take(buckets);
        Ok(Box::new(Network { hidden, buckets, mirror, kbuckets, layout, ft_w, ft_b, out_w, out_b }))
    }

    pub fn load(path: &str) -> Result<Box<Network>, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Network::from_bytes(&b)
    }

    pub fn describe(&self) -> String {
        let inputs = match (self.kbuckets, self.mirror) {
            (1, false) => "768".to_string(),
            (1, true) => "768 mirrored".to_string(),
            (k, m) => format!("{k}x768{}", if m { " mirrored" } else { "" }),
        };
        format!("({inputs} -> {})x2 -> {}", self.hidden, self.buckets)
    }

    /// How `persp` sees the board with its king on `king_sq`.
    #[inline]
    pub fn orient(&self, king_sq: usize, persp: usize) -> Orient {
        let vflip = if persp == BLACK { 56 } else { 0 };
        let k = king_sq ^ vflip;
        let mirrored = self.mirror && file_of(k) >= 4;
        Orient { base: self.layout[k] as u32 * INPUTS as u32, flip: (vflip ^ if mirrored { 7 } else { 0 }) as u8 }
    }

    /// Whether `m` moves the side to move's king into another king bucket
    /// or mirror half (its accumulator must then be rebuilt).
    #[inline]
    pub fn needs_refresh(&self, pos: &Position, m: Move) -> bool {
        if self.kbuckets == 1 && !self.mirror {
            return false;
        }
        let from = m.from();
        piece_type(pos.board[from]) == KING && self.orient(from, pos.stm) != self.orient(m.to(), pos.stm)
    }

    /// The accumulator for `pos`, built from scratch.
    pub fn refresh(&self, pos: &Position, acc: &mut Accumulator) {
        let h = self.hidden;
        for persp in [WHITE, BLACK] {
            let o = self.orient(pos.king_sq(persp), persp);
            acc.orient[persp] = o;
            acc.v[persp][..h].copy_from_slice(&self.ft_b);
            let mut occ = pos.occ();
            while occ != 0 {
                let sq = pop_lsb(&mut occ);
                let f = feature(o, persp, pos.board[sq], sq);
                let row = &self.ft_w[f * h..(f + 1) * h];
                for (a, w) in acc.v[persp][..h].iter_mut().zip(row) {
                    *a = a.wrapping_add(*w);
                }
            }
        }
    }

    /// `child` = `parent` with the pieces in `d` taken off and put on.
    #[inline]
    pub fn apply(&self, parent: &Accumulator, d: &Dirty, child: &mut Accumulator) {
        match self.hidden {
            256 => self.apply_h::<256>(parent, d, child),
            512 => self.apply_h::<512>(parent, d, child),
            768 => self.apply_h::<768>(parent, d, child),
            _ => self.apply_h::<1024>(parent, d, child),
        }
    }

    #[inline(always)]
    fn apply_h<const H: usize>(&self, parent: &Accumulator, d: &Dirty, child: &mut Accumulator) {
        child.orient = parent.orient;
        for persp in [WHITE, BLACK] {
            let o = parent.orient[persp];
            let src = arr::<H>(&parent.v[persp]);
            let dst = arr_mut::<H>(&mut child.v[persp]);
            let row = |(p, sq): (u8, u8)| {
                let f = feature(o, persp, p, sq as usize);
                arr::<H>(&self.ft_w[f * H..])
            };
            match (d.n_add, d.n_sub) {
                (1, 1) => {
                    let (a, s) = (row(d.add[0]), row(d.sub[0]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a[i]).wrapping_sub(s[i]);
                    }
                }
                (1, 2) => {
                    let (a, s1, s2) = (row(d.add[0]), row(d.sub[0]), row(d.sub[1]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                    }
                }
                (2, 2) => {
                    let (a1, a2, s1, s2) = (row(d.add[0]), row(d.add[1]), row(d.sub[0]), row(d.sub[1]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a1[i]).wrapping_add(a2[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                    }
                }
                _ => {
                    *dst = *src;
                    for k in 0..d.n_add as usize {
                        let a = row(d.add[k]);
                        for i in 0..H {
                            dst[i] = dst[i].wrapping_add(a[i]);
                        }
                    }
                    for k in 0..d.n_sub as usize {
                        let s = row(d.sub[k]);
                        for i in 0..H {
                            dst[i] = dst[i].wrapping_sub(s[i]);
                        }
                    }
                }
            }
        }
    }

    /// Evaluation in centipawns for the side to move.
    #[inline]
    pub fn evaluate(&self, acc: &Accumulator, pos: &Position) -> i32 {
        let b = bucket(pos.occ().count_ones(), self.buckets);
        match self.hidden {
            256 => self.eval_h::<256>(acc, pos.stm, b),
            512 => self.eval_h::<512>(acc, pos.stm, b),
            768 => self.eval_h::<768>(acc, pos.stm, b),
            _ => self.eval_h::<1024>(acc, pos.stm, b),
        }
    }

    #[inline(always)]
    fn eval_h<const H: usize>(&self, acc: &Accumulator, stm: usize, b: usize) -> i32 {
        let w = &self.out_w[b * 2 * H..(b + 1) * 2 * H];
        let sum = screlu_dot::<H>(arr::<H>(&acc.v[stm]), arr::<H>(w))
            + screlu_dot::<H>(arr::<H>(&acc.v[stm ^ 1]), arr::<H>(&w[H..]));
        (sum / QA + self.out_b[b] as i32) * SCALE / (QA * QB)
    }
}

/// The pieces a move takes off and puts on (castling moves two of each).
#[derive(Clone, Copy, Default)]
pub struct Dirty {
    pub add: [(u8, u8); 2],
    pub sub: [(u8, u8); 2],
    pub n_add: u8,
    pub n_sub: u8,
}

impl Dirty {
    #[inline(always)]
    fn add(&mut self, p: u8, sq: usize) {
        self.add[self.n_add as usize] = (p, sq as u8);
        self.n_add += 1;
    }

    #[inline(always)]
    fn sub(&mut self, p: u8, sq: usize) {
        self.sub[self.n_sub as usize] = (p, sq as u8);
        self.n_sub += 1;
    }

    /// What `m` changes, worked out from the position before it is played.
    #[inline]
    pub fn of_move(pos: &Position, m: Move) -> Dirty {
        let mut d = Dirty::default();
        let (from, to) = (m.from(), m.to());
        let p = pos.board[from];
        d.sub(p, from);
        d.add(if m.is_promo() { make_piece(pos.stm, m.promo_piece()) } else { p }, to);
        if m.is_capture() {
            let cap = if m.is_ep() { to ^ 8 } else { to };
            d.sub(pos.board[cap], cap);
        } else if m.flag() == Move::KING_CASTLE {
            d.sub(pos.board[to + 1], to + 1);
            d.add(pos.board[to + 1], to - 1);
        } else if m.flag() == Move::QUEEN_CASTLE {
            d.sub(pos.board[to - 2], to - 2);
            d.add(pos.board[to - 2], to + 1);
        }
        d
    }
}

static EMBEDDED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embedded.nnue"));

static CURRENT: LazyLock<RwLock<Option<Arc<Network>>>> = LazyLock::new(|| {
    let net = if EMBEDDED.is_empty() {
        None
    } else {
        Some(Arc::from(Network::from_bytes(EMBEDDED).expect("embedded network is invalid")))
    };
    RwLock::new(net)
});

/// The network searches use (None: the hand-written evaluation).
pub fn current() -> Option<Arc<Network>> {
    CURRENT.read().unwrap().clone()
}

pub fn set_current(net: Option<Box<Network>>) {
    *CURRENT.write().unwrap() = net.map(Arc::from);
}

/// Loads `path` as the network to use; "none"/"hce" switches back to the
/// hand-written evaluation, "embedded" to the one built into the binary.
pub fn load_current(path: &str) -> Result<(), String> {
    match path {
        "none" | "hce" | "" => set_current(None),
        "embedded" | "<embedded>" => {
            if EMBEDDED.is_empty() {
                return Err("this binary has no embedded network".into());
            }
            set_current(Some(Network::from_bytes(EMBEDDED)?));
        }
        _ => set_current(Some(Network::load(path)?)),
    }
    Ok(())
}

pub fn has_embedded() -> bool {
    !EMBEDDED.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{MoveList, generate_all};

    /// Four king buckets on the mirrored half: a1-b1, c1-d1, rank 2, ranks 3-8.
    fn test_layout() -> [u8; 64] {
        let mut l = [3u8; 64];
        for sq in 0..64 {
            let f = file_of(sq).min(7 - file_of(sq));
            l[sq] = match sq / 8 {
                0 => (f >= 2) as u8,
                1 => 2,
                _ => 3,
            };
        }
        l
    }

    fn random_net(seed: u64, hidden: usize, buckets: usize) -> Box<Network> {
        random_net_with(seed, hidden, buckets, false, 1, [0; 64])
    }

    fn random_net_with(seed: u64, hidden: usize, buckets: usize, mirror: bool, kbuckets: usize, layout: [u8; 64]) -> Box<Network> {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 201) as i16) - 100
        };
        let mut v = |n: usize| (0..n).map(|_| next()).collect::<Vec<i16>>();
        Box::new(Network {
            hidden,
            buckets,
            mirror,
            kbuckets,
            layout,
            ft_w: v(kbuckets * INPUTS * hidden),
            ft_b: v(hidden),
            out_w: v(buckets * 2 * hidden),
            out_b: v(buckets),
        })
    }

    /// Incremental updates must equal a fresh refresh after every move.
    #[test]
    fn incremental_matches_refresh() {
        crate::attacks::init();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        fn walk(net: &Network, pos: &Position, acc: &Accumulator, depth: u32) {
            let mut fresh = Accumulator::default();
            net.refresh(pos, &mut fresh);
            let h = net.hidden;
            assert!(fresh.v[0][..h] == acc.v[0][..h] && fresh.v[1][..h] == acc.v[1][..h], "{}", pos.to_fen());
            if depth == 0 {
                return;
            }
            let mut list = MoveList::new();
            generate_all(pos, &mut list);
            for m in list.iter() {
                let mut child = pos.clone();
                child.make(m);
                let mut child_acc = Accumulator::default();
                if net.needs_refresh(pos, m) {
                    net.refresh(&child, &mut child_acc);
                } else {
                    net.apply(acc, &Dirty::of_move(pos, m), &mut child_acc);
                }
                walk(net, &child, &child_acc, depth - 1);
            }
        }
        let nets = [
            random_net(0x1234_5678, 256, 8),
            random_net(0x1234_5679, 512, 8),
            random_net_with(7, 256, 8, true, 1, [0; 64]),
            random_net_with(8, 256, 8, true, 4, test_layout()),
            random_net_with(9, 512, 1, false, 4, test_layout()),
        ];
        for net in &nets {
            for fen in fens {
                let pos = Position::from_fen(fen).unwrap();
                let mut acc = Accumulator::default();
                net.refresh(&pos, &mut acc);
                walk(net, &pos, &acc, 2);
            }
        }
    }

    /// Mirroring the board and swapping colours must not change the evaluation.
    #[test]
    fn colour_symmetric() {
        crate::attacks::init();
        for (hidden, buckets, mirror, kb) in [(256, 1, false, 1), (768, 8, false, 1), (1024, 8, false, 1), (256, 8, true, 4)] {
            let net = random_net_with(99, hidden, buckets, mirror, kb, if kb > 1 { test_layout() } else { [0; 64] });
            let a = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
            let b = Position::from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3").unwrap();
            let (mut aa, mut ab) = (Accumulator::default(), Accumulator::default());
            net.refresh(&a, &mut aa);
            net.refresh(&b, &mut ab);
            assert_eq!(net.evaluate(&aa, &a), net.evaluate(&ab, &b));
        }
    }

    #[test]
    fn buckets_cover_every_piece_count() {
        assert_eq!(bucket(2, 8), 0);
        assert_eq!(bucket(32, 8), 7);
        assert_eq!(bucket(17, 1), 0);
        let seen: std::collections::HashSet<usize> = (2..=32).map(|n| bucket(n, 8)).collect();
        assert_eq!(seen.len(), 8);
    }
}
