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
    /// With BMI2: the same attacks indexed by `pext(occ, mask)` (one
    /// instruction instead of mask, multiply and shift; +1.7-2% nodes/s,
    /// 2026-12-08). Every machine we use has fast pext (Intel since Haswell,
    /// AMD Zen 3+); on AMD Zen 1-2 it is microcoded and slow: don't build
    /// with BMI2 there.
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    rook_p: [(u64, u32); 64],
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    bishop_p: [(u64, u32); 64],
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    pext: Vec<u64>,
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

/// The magic numbers `find_magics` finds from `build`'s seed, stored so the
/// engine starts without searching for them (~0.25 s per start, 2026-12-06).
/// Each is still checked while its table is filled; a bad one falls back to
/// the search.
const ROOK_MAGICS: [u64; 64] = [
    0x1080004008801020, 0x0840092002C03000, 0x1900200010400900, 0x0880100008000480,
    0x4200100420080200, 0x8100020100080400, 0x0200040110886200, 0x0200008040220411,
    0x0404800084400220, 0x0000401000402000, 0x0086001081220440, 0x0408800800100280,
    0x000A001201040820, 0x8848800200840080, 0x4001000100040200, 0x0442000102105084,
    0x9080010020804100, 0x0040404000201009, 0x0000808010002009, 0x2200090021D00100,
    0x0008008008040080, 0x0004004002010040, 0x0011040008015042, 0x00000A0001768104,
    0x0000800080204009, 0x2010004140002001, 0x9800200280100080, 0x1000100080080080,
    0x0442000A00049020, 0x2100040080020080, 0x0800120400900148, 0x0010040A00128541,
    0x2800804000800030, 0x1010002000400041, 0x4000200011004100, 0x0610008410800800,
    0x0400802402800800, 0xC100020080800400, 0x0002000802000401, 0x0182085882000401,
    0x0220204000808000, 0x2860100040024022, 0x0001002004110040, 0x99101042000A0020,
    0x0004080004008080, 0x0010040002008080, 0x2012004881020004, 0x8300842444820011,
    0x0088403882010200, 0x0820400080210100, 0x0110910040A00300, 0x0801100280080480,
    0x0242009008200600, 0x1002000489500200, 0x0040800200010080, 0x0091800041000080,
    0x0000209300488001, 0x04C1002414824001, 0x020020000B001041, 0x7000100004200901,
    0x8002002004100802, 0x30010002084C0007, 0x0888221800813004, 0x4000002840840112,
];
const BISHOP_MAGICS: [u64; 64] = [
    0xA010041108003100, 0x006082020A002900, 0x6810010619200000, 0x08281A0520000408,
    0x0001104001000400, 0x0018901008048400, 0x00040A0210245280, 0x000200210808A402,
    0x9140048410821200, 0x0800091010820041, 0x20504804832202C0, 0x0100091401081000,
    0x8021011140000012, 0x0810020804450400, 0x208B0542109008A2, 0x0080084A08040204,
    0x0040E2A80811244C, 0x2505022008008108, 0x0430220100420040, 0x010A040420220040,
    0x1105000290400000, 0x0093001200822120, 0x4000A62048043004, 0x280120048A015004,
    0x006090002A020814, 0x44042000240800D0, 0x01102800040A4400, 0x1004080080220040,
    0x0001001011004024, 0x0010044000805040, 0x0914041200820100, 0x0004821012821480,
    0x0024040500C05021, 0x0088611002080200, 0x0116080A00040020, 0x4000020080080080,
    0x2450450140840040, 0x0000880201484100, 0x0222020404020092, 0x8081110600002E00,
    0x2842101105000801, 0x1100809008001025, 0x00020202221C0400, 0x0422014022009020,
    0x0210046102100C00, 0xC004008082029102, 0x00AA461801101200, 0x0404080080201108,
    0x020542108C205002, 0x0410544804100100, 0x0040910841100000, 0x0400200042021100,
    0x00004204850400C0, 0x0200100410A42102, 0x1040020801210102, 0x0805040410420000,
    0x2884804130100200, 0x800C262201242000, 0x1058000194108800, 0x0014221054420204,
    0x0104000012A02200, 0x0200881003300100, 0x0140400202840100, 0x0402020801010201,
];

fn find_magics(dirs: &[(i32, i32); 4], rng: &mut Rng, table: &mut Vec<u64>, known: &[u64; 64]) -> [Magic; 64] {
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
        let mut first = true;
        loop {
            let magic = if first { known[sq] } else { rng.sparse() };
            first = false;
            if magic == 0 || (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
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

/// Mask and offset per square of a pext-indexed table filled in `table`.
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
fn pext_tables(dirs: &[(i32, i32); 4], table: &mut Vec<u64>) -> [(u64, u32); 64] {
    use std::arch::x86_64::_pext_u64;
    let mut out = [(0u64, 0u32); 64];
    for (sq, e) in out.iter_mut().enumerate() {
        let mask = relevant_mask(sq, dirs);
        let offset = table.len();
        table.resize(offset + (1usize << mask.count_ones()), 0);
        let mut sub = 0u64;
        loop {
            // SAFETY: BMI2 is enabled for this build (cfg above).
            let idx = unsafe { _pext_u64(sub, mask) } as usize;
            table[offset + idx] = slide(sq, sub, dirs);
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }
        *e = (mask, offset as u32);
    }
    out
}

fn build() -> Tables {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut slider = Vec::with_capacity(110_000);
    let rook = find_magics(&ROOK_DIRS, &mut rng, &mut slider, &ROOK_MAGICS);
    let bishop = find_magics(&BISHOP_DIRS, &mut rng, &mut slider, &BISHOP_MAGICS);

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
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    let (rook_p, bishop_p, pext) = {
        let mut pext = Vec::with_capacity(110_000);
        let r = pext_tables(&ROOK_DIRS, &mut pext);
        let b = pext_tables(&BISHOP_DIRS, &mut pext);
        (r, b, pext)
    };
    Tables {
        rook,
        bishop,
        slider,
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        rook_p,
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        bishop_p,
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        pext,
        between,
        line,
    }
}

pub static TABLES: LazyLock<Tables> = LazyLock::new(build);

/// Builds the tables now rather than on first use (call once at start-up).
pub fn init() {
    LazyLock::force(&TABLES);
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*TABLES;
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let (mask, offset) = t.rook_p[sq];
        // SAFETY: BMI2 is enabled; every pext index was filled at build.
        return unsafe { *t.pext.get_unchecked(offset as usize + std::arch::x86_64::_pext_u64(occ, mask) as usize) };
    }
    #[allow(unreachable_code)]
    let m = &t.rook[sq];
    let idx = m.offset as usize + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    // SAFETY: every index the magic can produce was filled when the table was built.
    unsafe { *t.slider.get_unchecked(idx) }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*TABLES;
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        let (mask, offset) = t.bishop_p[sq];
        // SAFETY: as in rook_attacks.
        return unsafe { *t.pext.get_unchecked(offset as usize + std::arch::x86_64::_pext_u64(occ, mask) as usize) };
    }
    #[allow(unreachable_code)]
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

