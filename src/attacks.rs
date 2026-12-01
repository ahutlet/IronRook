//! Attack tables: leapers built at compile time, sliders by fancy magic
//! bitboards found once at start-up (fixed seed, a few milliseconds).

use crate::types::*;
use std::sync::LazyLock;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const RANK_1: u64 = 0xFF;

pub const fn file_bb(f: usize) -> u64 {
    FILE_A << f
}

pub const fn rank_bb(r: usize) -> u64 {
    RANK_1 << (8 * r)
}

const fn leaper(sq: usize, deltas: &[(i32, i32)]) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut b = 0u64;
    let mut i = 0;
    while i < deltas.len() {
        let (dr, df) = deltas[i];
        let (nr, nf) = (r + dr, f + df);
        if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
            b |= 1u64 << (nr * 8 + nf);
        }
        i += 1;
    }
    b
}

const fn leaper_table(deltas: &[(i32, i32)]) -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut s = 0;
    while s < 64 {
        t[s] = leaper(s, deltas);
        s += 1;
    }
    t
}

const KNIGHT_DELTAS: [(i32, i32); 8] =
    [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING_DELTAS: [(i32, i32); 8] =
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

pub static KNIGHT_ATTACKS: [u64; 64] = leaper_table(&KNIGHT_DELTAS);
pub static KING_ATTACKS: [u64; 64] = leaper_table(&KING_DELTAS);
/// `PAWN_ATTACKS[c][sq]`: the squares a pawn of colour `c` on `sq` attacks.
pub static PAWN_ATTACKS: [[u64; 64]; 2] =
    [leaper_table(&[(1, -1), (1, 1)]), leaper_table(&[(-1, -1), (-1, 1)])];

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn on_board(r: i32, f: i32) -> bool {
    (0..8).contains(&r) && (0..8).contains(&f)
}

fn slide(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let mut att = 0u64;
    for &(dr, df) in dirs {
        let (mut r, mut f) = ((sq / 8) as i32 + dr, (sq % 8) as i32 + df);
        while on_board(r, f) {
            let s = (r * 8 + f) as usize;
            att |= bb(s);
            if occ & bb(s) != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    att
}

/// The squares whose occupancy matters for a slider on `sq` (board edges excluded).
fn relevant_mask(sq: usize, dirs: &[(i32, i32); 4]) -> u64 {
    let mut mask = 0u64;
    for &(dr, df) in dirs {
        let (mut r, mut f) = ((sq / 8) as i32 + dr, (sq % 8) as i32 + df);
        while on_board(r + dr, f + df) {
            mask |= bb((r * 8 + f) as usize);
            r += dr;
            f += df;
        }
    }
    mask
}

#[derive(Clone, Copy, Default)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: u32,
}

pub struct Tables {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    slider: Vec<u64>,
    /// Squares strictly between two aligned squares (0 if not aligned).
    pub between: Box<[[u64; 64]; 64]>,
    /// The whole line through two aligned squares, both included (0 if not aligned).
    pub line: Box<[[u64; 64]; 64]>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn find_magics(dirs: &[(i32, i32); 4], rng: &mut Rng, table: &mut Vec<u64>) -> [Magic; 64] {
    let mut magics = [Magic::default(); 64];
    for (sq, entry) in magics.iter_mut().enumerate() {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let n = 1usize << bits;
        let mut occs = Vec::with_capacity(n);
        let mut atts = Vec::with_capacity(n);
        let mut sub = 0u64;
        loop {
            occs.push(sub);
            atts.push(slide(sq, sub, dirs));
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }
        let offset = table.len();
        table.resize(offset + n, 0);
        let shift = 64 - bits;
        let mut used = vec![0u32; n];
        let mut attempt = 0u32;
        loop {
            let magic = rng.sparse();
            if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
                continue;
            }
            attempt += 1;
            let mut ok = true;
            for i in 0..n {
                let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
                if used[idx] != attempt {
                    used[idx] = attempt;
                    table[offset + idx] = atts[i];
                } else if table[offset + idx] != atts[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                *entry = Magic { mask, magic, shift, offset: offset as u32 };
                break;
            }
        }
    }
    magics
}

fn build() -> Tables {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut slider = Vec::with_capacity(110_000);
    let rook = find_magics(&ROOK_DIRS, &mut rng, &mut slider);
    let bishop = find_magics(&BISHOP_DIRS, &mut rng, &mut slider);

    let mut between = Box::new([[0u64; 64]; 64]);
    let mut line = Box::new([[0u64; 64]; 64]);
    for a in 0..64 {
        for &(dr, df) in ROOK_DIRS.iter().chain(BISHOP_DIRS.iter()) {
            let full = slide(a, 0, &[(dr, df), (-dr, -df), (dr, df), (dr, df)]) | bb(a);
            let (mut r, mut f) = ((a / 8) as i32 + dr, (a % 8) as i32 + df);
            let mut ray = 0u64;
            while on_board(r, f) {
                let s = (r * 8 + f) as usize;
                between[a][s] = ray;
                line[a][s] = full;
                ray |= bb(s);
                r += dr;
                f += df;
            }
        }
    }
    Tables { rook, bishop, slider, between, line }
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(build);

/// Builds the tables now rather than on first use (call once at start-up).
pub fn init() {
    LazyLock::force(&TABLES);
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*TABLES;
    let m = &t.rook[sq];
    let idx = m.offset as usize + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    // SAFETY: every index the magic can produce was filled when the table was built.
    unsafe { *t.slider.get_unchecked(idx) }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*TABLES;
    let m = &t.bishop[sq];
    let idx = m.offset as usize + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    // SAFETY: as above.
    unsafe { *t.slider.get_unchecked(idx) }
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

#[inline(always)]
pub fn between(a: usize, b: usize) -> u64 {
    TABLES.between[a][b]
}

#[inline(always)]
pub fn line(a: usize, b: usize) -> u64 {
    TABLES.line[a][b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magics_match_slow_slides() {
        let mut rng = Rng(12345);
        for _ in 0..20_000 {
            let occ = rng.next() & rng.next();
            let sq = (rng.next() % 64) as usize;
            assert_eq!(rook_attacks(sq, occ), slide(sq, occ, &ROOK_DIRS));
            assert_eq!(bishop_attacks(sq, occ), slide(sq, occ, &BISHOP_DIRS));
        }
    }

    #[test]
    fn between_and_line() {
        // a1..h8 diagonal
        assert_eq!(between(0, 63).count_ones(), 6);
        assert_eq!(line(0, 63).count_ones(), 8);
        assert_eq!(between(0, 1), 0);
        assert_eq!(line(0, 10), 0); // a1, c2: not aligned
        assert_eq!(between(4, 60), file_bb(4) & !bb(4) & !bb(60));
    }
}
