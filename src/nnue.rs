//! NNUE evaluation. The simplest nets (versions 1 to 3, described first) are
//! (K×768 → H)×2 → buckets, SCReLU. H is read from the file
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
//!
//! Version 4 (layered): the version 3 header plus u32 L1 (16) and u32 L2
//! (32); ft weights and bias as above; then per output bucket a small
//! network: L1 weights [buckets][L1][H] i8 (×64), L1 biases [buckets][L1]
//! f32, L2 weights [buckets][L2][L1] f32, L2 biases [buckets][L2] f32,
//! output weights [buckets][L2] f32, output biases [buckets] f32. Each
//! perspective's accumulator (side to move first) is clamped to 0..QA and
//! multiplied pairwise, (a[i]·a[i + H/2] + 256) >> 9 (0..127), giving H/2 bytes each; L1 sums
//! those times its weights in integers, then everything is f32 (summed in
//! order, no fused multiply-add, so the trainer's numpy check matches
//! exactly), with SCReLU (clamp to 0..1, squared) after L1 and L2;
//! eval = output · SCALE, truncated.
//!
//! Version 5 adds a flags word (the `V5_` constants): 8-bit feature weights,
//! extra inputs (threats, pawn pairs, fifty-move buckets: src/threats.rs) and
//! variations of the layers after the accumulator. The current nets are of
//! this kind; book/src/reference/net-format.md has the whole layout.

use crate::position::Position;
use crate::types::*;
use std::sync::{Arc, LazyLock, RwLock};

pub const MAX_HIDDEN: usize = 1024;
pub const SIZES: [usize; 4] = [256, 512, 768, 1024];
pub const INPUTS: usize = 768;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

/// A read-only buffer whose first element sits on a 64-byte boundary, so every
/// weight row starts at a cache-line (and AVX-512 vector) boundary: +4% nodes/s
/// over a plain `Vec` (code audit, 2026-12-06).
pub struct Aligned<T> {
    buf: crate::mem::Big<T>,
}

impl<T: crate::mem::Zeroable + Copy> From<Vec<T>> for Aligned<T> {
    fn from(v: Vec<T>) -> Self {
        Aligned { buf: crate::mem::Big::from_slice(&v) }
    }
}

impl<T> std::ops::Deref for Aligned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.buf
    }
}

/// A feature-transformer weight: 16-bit (net versions 1-4) or 8-bit (version
/// 5, as Stockfish's feature transformer since 2026: half the memory traffic
/// of every accumulator update and refresh).
pub trait FtW: Copy {
    fn i(self) -> i16;
}
impl FtW for i16 {
    #[inline(always)]
    fn i(self) -> i16 {
        self
    }
}
impl FtW for i8 {
    #[inline(always)]
    fn i(self) -> i16 {
        self as i16
    }
}

pub struct Network {
    pub hidden: usize,
    pub buckets: usize,
    /// Mirror the board left-right when the own king is on files e-h.
    pub mirror: bool,
    /// Number of king input buckets, and each relative king square's bucket.
    pub kbuckets: usize,
    /// King buckets per material band (kbuckets / BANDS), 0 without bands.
    pub per_band: usize,
    pub layout: [u8; 64],
    /// [kbuckets * INPUTS][hidden], 16-bit (versions 1-4) or 8-bit
    /// (`ft_w8`, version 5): exactly one of the two is non-empty.
    pub ft_w: Aligned<i16>,
    pub ft_w8: Aligned<i8>,
    /// Extra inputs (threats, pawn pairs, fifty-move buckets; version 5
    /// flag bits 1-3) and their 8-bit rows [x.rows][hidden], summed into
    /// a separate accumulator (`XAcc`) added before clipping.
    pub x: crate::threats::Layout,
    pub x_w: Aligned<i8>,
    pub ft_b: Vec<i16>,
    /// [buckets][2 * hidden], side to move's half first.
    pub out_w: Vec<i16>,
    pub out_b: Vec<i16>,
    /// Version 4: the hidden layers that replace out_w/out_b.
    pub layers: Option<Box<Layers>>,
    /// The material output (V5_MAT; empty without it), folded for lookup:
    /// [white mirrored][black mirrored][output bucket][piece][square], what
    /// the piece there adds to white's score in 1/64 centipawns.
    pub mat: Vec<i32>,
    /// Unique per loaded network (refresh caches belong to one network).
    pub id: u64,
}

fn next_net_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Accumulator refresh cache ("Finny table"): for each perspective and king
/// orientation (bucket and mirror half), the accumulator of the board that
/// orientation last saw. A refresh then only applies the pieces that differ
/// instead of rebuilding from every piece: with many king buckets, king
/// moves change orientation often.
#[derive(Default)]
pub struct RefreshCache {
    net_id: u64,
    entries: Vec<CacheEntry>,
}

/// Which kernels to use. x86 builds carry the AVX-512, AVX2 and plain ones and
/// take the best the processor has, whatever they were built for; what the
/// build already requires (`-C target-cpu=...`) is known at compile time and
/// costs no check. On ARM the build decides (`BASE` is then NEON).
mod isa {
    pub const BASE: u8 = 0;
    pub const AVX2: u8 = 1;
    pub const AVX512: u8 = 2;

    /// For adding weight rows to accumulators.
    #[inline(always)]
    pub fn rows() -> u8 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512bw") {
                return AVX512;
            } else if is_x86_feature_detected!("avx2") {
                return AVX2;
            }
        }
        BASE
    }

    /// For the layers after the accumulator.
    #[inline(always)]
    pub fn layers() -> u8 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512bw") {
                return AVX512;
            } else if is_x86_feature_detected!("avx2") {
                return AVX2;
            }
        }
        BASE
    }
}

/// `$e` with the constant `$v` = the processor's set for the layers.
macro_rules! run_isa {
    ($v:ident => $e:expr) => {{
        // SAFETY: the set is the one the processor was found to have.
        unsafe {
            match isa::layers() {
                isa::AVX512 => {
                    const $v: u8 = isa::AVX512;
                    $e
                }
                isa::AVX2 => {
                    const $v: u8 = isa::AVX2;
                    $e
                }
                _ => {
                    const $v: u8 = isa::BASE;
                    $e
                }
            }
        }
    }};
}

/// A kernel in the version for instruction set `V` (see `isa`).
macro_rules! kernel {
    ($v:expr, $avx512:expr, $avx2:expr, $base:expr) => {{
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller promises that the processor has V.
        let r = unsafe {
            match $v {
                isa::AVX512 => $avx512,
                isa::AVX2 => $avx2,
                _ => $base,
            }
        };
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(unused_unsafe)]
        // SAFETY: as above.
        let (_, r) = ($v, unsafe { $base });
        r
    }};
}

struct CacheEntry {
    v: Vec<i16>,
    pieces: [u64; 12],
    valid: bool,
}


/// First hidden layer sizes a layered net may have (outputs per bucket).
pub const L1_SIZES: [usize; 2] = [16, 32];
/// Nets whose L1 input has fewer non-zero 4-input blocks than this share
/// (measured after `regroup`) use the sparse L1. With AVX-512 VNNI a sparse
/// block costs what a dense one does and only non-zero blocks' weights are
/// read: TG1-1024 (44% non-zero after regrouping) +1.5% nodes/s, BG1-1024s
/// (58%) -2.3% (2026-12-08, Tiger Lake). Elsewhere the sparse kernels cost
/// more per block (x86 AVX2: 160 vs 147 ns at 60%; Apple M4: 132 vs 96 ns at
/// 60%, and TG1-1024 regrouped to 44% still -3.6% nodes/s), so they are for
/// much sparser nets.
fn sparse_below() -> f64 {
    if isa::layers() == isa::AVX512 { 0.50 } else { 0.40 }
}
/// Room for the non-zero block list: every block, plus slack for the
/// 4- or 8-entry stores that may run past the end.
const NZ_LEN: usize = MAX_HIDDEN / 4 + 8;
pub const L2: usize = 32;
const QL1: f64 = 64.0;

/// Version 4's small per-bucket network (see the module comment).
pub struct Layers {
    /// Outputs of the first hidden layer per bucket (16 or 32): `L1` below.
    pub l1: usize,
    /// Dual heads (V5_DUAL): l2_w is [buckets][L2][2·L1], l3_w [buckets][2·L1 + 2·L2].
    pub dual: bool,
    /// Dual heads: l3_w per bucket padded with zeros to DUAL_OUT lanes.
    pub l3_pad: Vec<f32>,
    /// Integer dual heads (V5_INT); the float fields are then empty.
    pub int: Option<IntHeads>,
    /// [buckets][L1][hidden]
    pub l1_w: Vec<i8>,
    /// The same weights in blocks of 4 inputs for the sparse product:
    /// [buckets][hidden / 4][L1][4] i8, so one 32-byte vector holds a block's
    /// weights for 8 outputs.
    pub l1_blocks: Aligned<i8>,
    pub l1_b: Vec<f32>,
    /// [buckets][L1]: what each L1 output's integer sum is multiplied by
    /// (L1_SCALE unless the net gives its own scale per output, V5_L1S).
    pub l1_s: Vec<f32>,
    /// [buckets][L2][L1]
    pub l2_w: Vec<f32>,
    /// The same, transposed ([buckets][L1][L2]): the L2 loop then runs over
    /// outputs, which vectorizes while each output keeps its summation order.
    pub l2_wt: Vec<f32>,
    pub l2_b: Vec<f32>,
    /// [buckets][L2]
    pub l3_w: Vec<f32>,
    pub l3_b: Vec<f32>,
    /// [buckets][L1]: the direct output's weights (V5_DIRECT), or empty.
    pub direct: Vec<f32>,
    /// Most 4-input blocks of L1's input are zero (a net trained with an
    /// activation penalty): L1 then runs over the non-zero blocks only.
    /// Measured when the net is loaded.
    pub sparse: bool,
}

/// The dual heads in integers (V5_INT; see there).
pub struct IntHeads {
    /// [buckets][L1]: L1 sum z -> (z·m + c) >> 16 at scale INT_K.
    pub l1_m: Vec<i32>,
    pub l1_c: Vec<i32>,
    /// [buckets][2·L1 / 4][L2][4] i8 (x64): L1's block layout, so L2 runs
    /// on the same single-pass kernels (`l1_sums`) as L1 itself.
    pub l2_blocks: Vec<i8>,
    /// [buckets][L2] (x INT_K), plus `L2_SHIFT` x the sum of the output's weights.
    pub l2_bq: Vec<i32>,
    /// [buckets][DUAL_OUT] i16 (x1024), zero past 2·L1 + 2·L2.
    pub l3_q: Vec<i16>,
    /// [buckets] (x 128·1024).
    pub l3_bq: Vec<i32>,
}

/// Dequantisation of L1's integer sums: pairwise products are (255a·255b)/512,
/// at most 127, so that u8 x i8 pairs fit an i16 (`vpmaddubsw`).
const L1_SCALE: f32 = (512.0 / (255.0 * 255.0 * QL1)) as f32;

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

/// Hint the CPU to load the cache line at `p` (no effect on results).
#[inline(always)]
pub(crate) fn prefetch_line(p: *const i8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch(p, _MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// Rows of one 8-bit weight table to add and subtract.
#[derive(Clone, Copy)]
pub struct RowGroup<'a> {
    pub w: &'a [i8],
    pub add: &'a [u16],
    pub sub: &'a [u16],
}

/// Rows of a 16-bit weight table (the piece-square inputs of versions 1-4)
/// to add and subtract.
#[derive(Clone, Copy)]
pub struct Rows16<'a> {
    pub w: &'a [i16],
    pub add: &'a [u16],
    pub sub: &'a [u16],
}

const NO_ROWS16: Rows16 = Rows16 { w: &[], add: &[], sub: &[] };

/// `x_rows` over one table after checking every row lies inside it.
///
/// # Safety
/// src and dst must hold H lanes (they may be the same buffer).
#[inline(always)]
unsafe fn rows8<const H: usize>(w: &[i8], src: *const i16, dst: *mut i16, add: &[u16], sub: &[u16]) {
    // SAFETY: passed on.
    unsafe { rows8_groups::<H>(NO_ROWS16, &[RowGroup { w, add, sub }], src, dst) }
}

/// `dst = src + every group's added rows - its removed rows` (16-bit rows
/// first, then the 8-bit groups), rows checked.
///
/// # Safety
/// src and dst must hold H lanes (they may be the same buffer).
#[inline(always)]
pub unsafe fn rows8_groups<const H: usize>(p16: Rows16, groups: &[RowGroup], src: *const i16, dst: *mut i16) {
    for &r in p16.add.iter().chain(p16.sub) {
        assert!((r as usize + 1) * H <= p16.w.len());
    }
    for g in groups {
        for &r in g.add.iter().chain(g.sub) {
            assert!((r as usize + 1) * H <= g.w.len());
        }
    }
    // SAFETY: rows checked above; lanes by the caller.
    kernel!(
        isa::rows(),
        x_rows_avx512::<H>(p16, groups, src, dst),
        x_rows_avx2::<H>(p16, groups, src, dst),
        x_rows_base::<H>(p16, groups, src, dst)
    )
}

/// `dst = src + the added rows - the removed rows` of every group (8-bit rows
/// of H lanes), in tiles of lanes kept in registers across all rows.
/// AVX-512: 8 zmm (256 lanes) per tile, one widening load and one add per
/// 32 lanes and row.
///
/// # Safety
/// Every row must lie inside its table; src and dst hold H lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn x_rows_avx512<const H: usize>(p16: Rows16, groups: &[RowGroup], src: *const i16, dst: *mut i16) {
    use std::arch::x86_64::*;
    const K: usize = 8;
    unsafe {
        for c in (0..H).step_by(32 * K) {
            let mut r = [_mm512_setzero_si512(); K];
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm512_loadu_si512(src.add(c + 32 * k) as *const _);
            }
            for &a in p16.add {
                let p = p16.w.as_ptr().add(a as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm512_add_epi16(*v, _mm512_loadu_si512(p.add(32 * k) as *const _));
                }
            }
            for &s in p16.sub {
                let p = p16.w.as_ptr().add(s as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm512_sub_epi16(*v, _mm512_loadu_si512(p.add(32 * k) as *const _));
                }
            }
            for g in groups {
                let w = g.w.as_ptr();
                for &a in g.add {
                    let p = w.add(a as usize * H + c);
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(p.add(32 * k) as *const __m256i)));
                    }
                }
                for &s in g.sub {
                    let p = w.add(s as usize * H + c);
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(p.add(32 * k) as *const __m256i)));
                    }
                }
            }
            for (k, v) in r.iter().enumerate() {
                _mm512_storeu_si512(dst.add(c + 32 * k) as *mut _, *v);
            }
        }
    }
}

/// AVX2: 8 ymm (128 lanes) per tile.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn x_rows_avx2<const H: usize>(p16: Rows16, groups: &[RowGroup], src: *const i16, dst: *mut i16) {
    use std::arch::x86_64::*;
    const K: usize = 8;
    unsafe {
        for c in (0..H).step_by(16 * K) {
            let mut r = [_mm256_setzero_si256(); K];
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_loadu_si256(src.add(c + 16 * k) as *const __m256i);
            }
            for &a in p16.add {
                let p = p16.w.as_ptr().add(a as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm256_add_epi16(*v, _mm256_loadu_si256(p.add(16 * k) as *const __m256i));
                }
            }
            for &s in p16.sub {
                let p = p16.w.as_ptr().add(s as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm256_sub_epi16(*v, _mm256_loadu_si256(p.add(16 * k) as *const __m256i));
                }
            }
            for g in groups {
                let w = g.w.as_ptr();
                for &a in g.add {
                    let p = w.add(a as usize * H + c);
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(16 * k) as *const __m128i)));
                    }
                }
                for &s in g.sub {
                    let p = w.add(s as usize * H + c);
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(16 * k) as *const __m128i)));
                    }
                }
            }
            for (k, v) in r.iter().enumerate() {
                _mm256_storeu_si256(dst.add(c + 16 * k) as *mut __m256i, *v);
            }
        }
    }
}

/// NEON: 16 q registers (128 lanes) per tile; `vaddw_s8` widens and adds
/// 8 lanes in one instruction.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn x_rows_base<const H: usize>(p16: Rows16, groups: &[RowGroup], src: *const i16, dst: *mut i16) {
    use std::arch::aarch64::*;
    const K: usize = 16;
    unsafe {
        for c in (0..H).step_by(8 * K) {
            let mut r = [vdupq_n_s16(0); K];
            for (k, v) in r.iter_mut().enumerate() {
                *v = vld1q_s16(src.add(c + 8 * k));
            }
            for &a in p16.add {
                let p = p16.w.as_ptr().add(a as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = vaddq_s16(*v, vld1q_s16(p.add(8 * k)));
                }
            }
            for &s in p16.sub {
                let p = p16.w.as_ptr().add(s as usize * H + c);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = vsubq_s16(*v, vld1q_s16(p.add(8 * k)));
                }
            }
            for g in groups {
                let w = g.w.as_ptr();
                for &a in g.add {
                    let p = w.add(a as usize * H + c);
                    for k in 0..K / 2 {
                        let b = vld1q_s8(p.add(16 * k));
                        r[2 * k] = vaddw_s8(r[2 * k], vget_low_s8(b));
                        r[2 * k + 1] = vaddw_high_s8(r[2 * k + 1], b);
                    }
                }
                for &s in g.sub {
                    let p = w.add(s as usize * H + c);
                    for k in 0..K / 2 {
                        let b = vld1q_s8(p.add(16 * k));
                        r[2 * k] = vsubw_s8(r[2 * k], vget_low_s8(b));
                        r[2 * k + 1] = vsubw_high_s8(r[2 * k + 1], b);
                    }
                }
            }
            for (k, v) in r.iter().enumerate() {
                vst1q_s16(dst.add(c + 8 * k), *v);
            }
        }
    }
}

/// Portable: tiles of 128 lanes.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn x_rows_base<const H: usize>(p16: Rows16, groups: &[RowGroup], src: *const i16, dst: *mut i16) {
    const T: usize = 128;
    unsafe {
        for c in (0..H).step_by(T) {
            let mut t = [0i16; T];
            for (i, v) in t.iter_mut().enumerate() {
                *v = *src.add(c + i);
            }
            for &a in p16.add {
                let p = p16.w.as_ptr().add(a as usize * H + c);
                for (i, v) in t.iter_mut().enumerate() {
                    *v = v.wrapping_add(*p.add(i));
                }
            }
            for &s in p16.sub {
                let p = p16.w.as_ptr().add(s as usize * H + c);
                for (i, v) in t.iter_mut().enumerate() {
                    *v = v.wrapping_sub(*p.add(i));
                }
            }
            for g in groups {
                let w = g.w.as_ptr();
                for &a in g.add {
                    let p = w.add(a as usize * H + c);
                    for (i, v) in t.iter_mut().enumerate() {
                        *v = v.wrapping_add(*p.add(i) as i16);
                    }
                }
                for &s in g.sub {
                    let p = w.add(s as usize * H + c);
                    for (i, v) in t.iter_mut().enumerate() {
                        *v = v.wrapping_sub(*p.add(i) as i16);
                    }
                }
            }
            for (i, v) in t.iter().enumerate() {
                *dst.add(c + i) = *v;
            }
        }
    }
}

/// Sum of the extra-input rows per perspective (no bias: the piece-square
/// accumulator holds it).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct XAcc {
    pub v: [[i16; MAX_HIDDEN]; 2],
}

impl Default for XAcc {
    fn default() -> Self {
        XAcc { v: [[0; MAX_HIDDEN]; 2] }
    }
}

/// Material bands (V5_BANDS): the king buckets exist four times over, one set
/// for each band of the opponent's non-pawn material (minor 3, rook 5, queen
/// 9): below 6, below 14, below 25, and more. About a quarter of self-play's
/// positions each.
pub const BANDS: usize = 4;
#[inline(always)]
pub fn band(pieces: &[u64; 6], colors: &[u64; 2], persp: usize) -> usize {
    let n = |p: usize| (pieces[p] & colors[persp ^ 1]).count_ones();
    let m = 3 * (n(KNIGHT) + n(BISHOP)) + 5 * n(ROOK) + 9 * n(QUEEN);
    (m >= 6) as usize + (m >= 14) as usize + (m >= 25) as usize
}

/// How `persp` sees the board with its king on `king_sq`, for king buckets
/// `layout` (by the king's square from its own side), mirrored or not.
#[inline]
pub fn orient_with(layout: &[u8; 64], mirror: bool, king_sq: usize, persp: usize) -> Orient {
    let vflip = if persp == BLACK { 56 } else { 0 };
    let k = king_sq ^ vflip;
    let mirrored = mirror && file_of(k) >= 4;
    Orient { base: layout[k] as u32 * INPUTS as u32, flip: (vflip ^ if mirrored { 7 } else { 0 }) as u8 }
}

/// A position's inputs from `persp`'s view, exactly as the engine computes
/// them (for trainers): the piece-square feature numbers (king buckets
/// `layout`, mirrored or not) into `psq`, and the extra inputs' rows (`x`)
/// into `rows`. A net's feature table has one row per number.
/// (`per_band`: king buckets per material band, 0 without bands.)
#[allow(clippy::too_many_arguments)]
pub fn inputs_of(pos: &Position, layout: &[u8; 64], mirror: bool, per_band: usize, x: &crate::threats::Layout, persp: usize, psq: &mut Vec<u32>, rows: &mut Vec<u16>) {
    let mut o = orient_with(layout, mirror, pos.king_sq(persp), persp);
    if per_band > 0 {
        o.base += (band(&pos.pieces, &pos.colors, persp) * per_band * INPUTS) as u32;
    }
    let mut occ = pos.occ();
    while occ != 0 {
        let sq = pop_lsb(&mut occ);
        psq.push(feature(o, persp, pos.board[sq], sq) as u32);
    }
    x.active(pos, persp, o.flip, rows);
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
fn arrw<const H: usize, W>(s: &[W]) -> &[W; H] {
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
const HEADER_V4: usize = HEADER_V3 + 8;
/// Version 5 adds a flags word (bit 0: 8-bit feature weights) and a reserved word.
pub(crate) const HEADER_V5: usize = HEADER_V4 + 8;
const V5_FT8: u32 = 1;
const V5_THREATS: u32 = 2;
const V5_PAIRS: u32 = 4;
const V5_HM: u32 = 8;
/// Each L1 output has its own weight scale (weights = round(w · s), at most
/// 127 in size): [buckets][L1] f32 multipliers 512 / (255² · s) follow L1's
/// bias. Weights are mostly far below 1, where one scale of 64 left most of
/// them a step or two (18 cp mean error vs the float net; 7 cp per output).
const V5_L1S: u32 = 16;
/// Version 5 flag: dual heads. L2 reads squared and plain clipped copies of
/// the L1 outputs (2·L1 inputs), the output reads both layers' copies
/// (2·L1 + 2·L2), and the last L1 output, unclipped, is added to the score.
const V5_DUAL: u32 = 32;
/// Lanes of the dual heads' output sum: 2·L1 + 2·L2 = 128 at L1 = 32 (96 at
/// L1 = 16, the rest zero-weighted).
const DUAL_OUT: usize = 128;
/// Version 5 flag: the dual heads in integers (with V5_DUAL and V5_L1S). L1's
/// sums become X = (z·M + C) >> 16 at scale INT_K = 128·64 (M, C per output);
/// activations 0..128 (X clamped to 0..INT_K; plain X >> 6, squared X² >> 19,
/// both exactly x128); L2: i8 weights (x64), i32 biases (x INT_K), back to
/// INT_K; the output: i16 weights (x1024) over the 2·L1 + 64 activations, i32
/// bias (x128·1024), plus the last L1 output's X x16; score = that x SCALE /
/// (128·1024). (128 x 127 still fits `vpmaddubsw`'s 16-bit pair sums.)
const V5_INT: u32 = 64;
/// Version 5 flag: a material output beside the layers. Each piece-square input
/// (without its king bucket) has a value per output bucket that goes straight
/// to the score, nothing clipped on the way: score += (own view's sum - other
/// view's sum) / 2. The layers' activations are bounded, so alone they level
/// off when one side is far ahead. The values end the file:
/// [INPUTS][buckets] i32, in 1/32 centipawns.
const V5_MAT: u32 = 128;
/// Version 5 flag (float heads, plain or dual): a direct output. Every L1 output, before its
/// activation clips it, also goes straight to the score with a weight per
/// output bucket: [buckets][L1] f32 after the output bias. A skip connection:
/// what the net sees in the whole position keeps counting past the activations'
/// bounds, as the material output does for the pieces alone.
const V5_DIRECT: u32 = 256;
/// Version 5 flag: the king buckets come once per material band (`band`): the
/// header's bucket count is BANDS x the layout's.
const V5_BANDS: u32 = 512;
const INT_K: i32 = 128 * 64;
/// The ARM kernels read L1's inputs as signed bytes (`sdot`; the unsigned
/// `usdot` needs newer cores than the M1 or Neoverse-N1). L1's inputs stop at
/// 127, but the integer heads' L2 inputs reach 128, so on ARM they are moved
/// down by 64 (-64..64) and L2's biases carry 64 x the sum of each output's
/// weights: the same integers. x86 reads unsigned bytes and needs no shift.
const L2_SHIFT: u8 = if cfg!(target_arch = "aarch64") { 64 } else { 0 };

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
            4 if b.len() >= HEADER_V4 => (word(12) as usize, HEADER_V4),
            5 if b.len() >= HEADER_V5 => (word(12) as usize, HEADER_V5),
            v => return Err(format!("unsupported network version {v}")),
        };
        let (mut mirror, mut kbuckets, mut layout) = (false, 1, [0u8; 64]);
        let mut per_band = 0;
        if version >= 3 {
            mirror = word(16) & 1 != 0;
            kbuckets = word(20) as usize;
            layout.copy_from_slice(&b[24..88]);
            let bands = version == 5 && b.len() >= HEADER_V5 && word(96) & V5_BANDS != 0;
            let of = if bands { BANDS } else { 1 };
            // (64 x 768 rows still fit the 16-bit row numbers.)
            if !(1..=64).contains(&kbuckets) || !kbuckets.is_multiple_of(of) || layout.iter().any(|&k| k as usize >= kbuckets / of) {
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
        if version == 4 || version == 5 {
            let l1 = word(88) as usize;
            if !L1_SIZES.contains(&l1) || word(92) as usize != L2 {
                return Err(format!("unsupported layer sizes {l1} and {} (supported: {L1_SIZES:?}, {L2})", word(92)));
            }
            let flags = if version == 5 { word(96) } else { 0 };
            if flags & !(V5_FT8 | V5_THREATS | V5_PAIRS | V5_HM | V5_L1S | V5_DUAL | V5_INT | V5_MAT | V5_DIRECT | V5_BANDS) != 0 {
                return Err(format!("unsupported network features (flags {flags:#x})"));
            }
            let ft8 = flags & V5_FT8 != 0;
            let x = crate::threats::Layout::new(flags & V5_THREATS != 0, flags & V5_PAIRS != 0, flags & V5_HM != 0);
            let ft0 = if ft8 { inputs * hidden + 2 * hidden } else { 2 * (inputs * hidden + hidden) };
            let ft = ft0 + x.rows * hidden;
            if flags & V5_BANDS != 0 {
                if !x.any() || flags & V5_MAT != 0 {
                    return Err("material bands need extra inputs and no material output".into());
                }
                per_band = kbuckets / BANDS;
            }
            let l1s = flags & V5_L1S != 0;
            let dual = flags & V5_DUAL != 0;
            let (l2_in, l3_in) = if dual { (2 * l1, 2 * l1 + 2 * L2) } else { (l1, L2) };
            let int = flags & V5_INT != 0;
            if int && !(dual && l1s) {
                return Err("integer heads need dual heads and L1 scales".into());
            }
            let direct = flags & V5_DIRECT != 0;
            if direct && int {
                return Err("the direct output needs float heads".into());
            }
            let mat_bytes = if flags & V5_MAT != 0 { 4 * INPUTS * buckets } else { 0 };
            let want = mat_bytes + header + ft + buckets * l1 * hidden + if int {
                buckets * (8 * l1 + L2 * l2_in + 4 * L2 + 2 * l3_in + 4)
            } else {
                4 * buckets * (l1 + L2 * l2_in + L2 + l3_in + 1) + if l1s { 4 * buckets * l1 } else { 0 } + if direct { 4 * buckets * l1 } else { 0 }
            };
            if b.len() != want {
                return Err(format!("network file is {} bytes, expected {want}", b.len()));
            }
            let mat = b[want - mat_bytes..].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
            let mat = fold_mat(&mat, buckets, mirror);
            let (ft_w, ft_w8, ft_b) = if ft8 {
                let w8 = b[header..header + inputs * hidden].iter().map(|&x| x as i8).collect::<Vec<i8>>();
                let bias = b[header + inputs * hidden..header + ft0].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<i16>>();
                (Vec::new(), w8, bias)
            } else {
                let mut vals = b[header..header + ft0].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
                let w = (&mut vals).take(inputs * hidden).collect::<Vec<i16>>();
                (w, Vec::new(), vals.collect::<Vec<i16>>())
            };
            let x_w = b[header + ft0..header + ft].iter().map(|&v| v as i8).collect::<Vec<i8>>();
            let mut at = header + ft;
            let l1_w = b[at..at + buckets * l1 * hidden].iter().map(|&x| x as i8).collect::<Vec<i8>>();
            at += buckets * l1 * hidden;
            if int {
                let mut i32s = |n: usize| {
                    let v = b[at..at + 4 * n].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
                    at += 4 * n;
                    v
                };
                let l1_m = i32s(buckets * l1);
                let l1_c = i32s(buckets * l1);
                let w2 = b[at..at + buckets * L2 * l2_in].iter().map(|&v| v as i8).collect::<Vec<i8>>();
                at += buckets * L2 * l2_in;
                let mut i32s = |n: usize| {
                    let v = b[at..at + 4 * n].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
                    at += 4 * n;
                    v
                };
                let l2_bq = i32s(buckets * L2);
                let w3 = b[at..at + 2 * buckets * l3_in].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<i16>>();
                at += 2 * buckets * l3_in;
                let l3_bq = b[at..at + 4 * buckets].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<i32>>();
                let l1_blocks = block_layout(&l1_w, buckets, hidden, l1);
                let ints = IntHeads::new(buckets, l1, l1_m, l1_c, &w2, l2_bq, &w3, l3_bq);
                let layers = Some(Box::new(Layers {
                    l1, dual, int: Some(ints), l3_pad: Vec::new(), l1_w, l1_blocks: l1_blocks.into(), l1_b: Vec::new(), l1_s: Vec::new(),
                    l2_w: Vec::new(), l2_wt: Vec::new(), l2_b: Vec::new(), l3_w: Vec::new(), l3_b: Vec::new(), direct: Vec::new(), sparse: false,
                }));
                let mut net = Box::new(Network {
                    hidden, buckets, mirror, kbuckets, per_band, layout, ft_w: ft_w.into(), ft_w8: ft_w8.into(), x, x_w: x_w.into(), ft_b, out_w: Vec::new(), out_b: Vec::new(), layers, mat,
                    id: next_net_id(),
                });
                net.regroup();
                let share = net.nonzero_block_share();
                if let Some(l) = net.layers.as_mut() {
                    l.sparse = share < sparse_below();
                }
                return Ok(net);
            }
            let mut f32s = |n: usize| {
                let v = b[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
                at += 4 * n;
                v
            };
            let l1_b = f32s(buckets * l1);
            let l1_s = if l1s { f32s(buckets * l1) } else { vec![L1_SCALE; buckets * l1] };
            if !l1_s.iter().all(|s| s.is_finite() && *s > 0.0) {
                return Err("bad L1 scales".into());
            }
            let l2_w = f32s(buckets * L2 * l2_in);
            let l2_b = f32s(buckets * L2);
            let l3_w = f32s(buckets * l3_in);
            let l3_b = f32s(buckets);
            let direct = if direct { f32s(buckets * l1) } else { Vec::new() };
            let l1_blocks = block_layout(&l1_w, buckets, hidden, l1);
            let mut l2_wt = vec![0f32; buckets * l2_in * L2];
            for bb in 0..buckets {
                for k in 0..L2 {
                    for j in 0..l2_in {
                        l2_wt[(bb * l2_in + j) * L2 + k] = l2_w[(bb * L2 + k) * l2_in + j];
                    }
                }
            }
            let mut l3_pad = vec![0f32; if dual { buckets * DUAL_OUT } else { 0 }];
            if dual {
                for bb in 0..buckets {
                    l3_pad[bb * DUAL_OUT..bb * DUAL_OUT + l3_in].copy_from_slice(&l3_w[bb * l3_in..(bb + 1) * l3_in]);
                }
            }
            let layers = Some(Box::new(Layers { l1, dual, int: None, l3_pad, l1_w, l1_blocks: l1_blocks.into(), l1_b, l1_s, l2_w, l2_wt, l2_b, l3_w, l3_b, direct, sparse: false }));
            let mut net = Box::new(Network {
                hidden, buckets, mirror, kbuckets, per_band, layout, ft_w: ft_w.into(), ft_w8: ft_w8.into(), x, x_w: x_w.into(), ft_b, out_w: Vec::new(), out_b: Vec::new(), layers, mat,
                id: next_net_id(),
            });
            net.regroup();
            let share = net.nonzero_block_share();
            if let Some(l) = net.layers.as_mut() {
                l.sparse = share < sparse_below();
            }
            return Ok(net);
        }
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
        Ok(Box::new(Network { hidden, buckets, mirror, kbuckets, per_band, layout, ft_w: ft_w.into(), ft_w8: Vec::new().into(), x: Default::default(), x_w: Vec::new().into(), ft_b, out_w, out_b, layers: None, mat: Vec::new(), id: next_net_id() }))
    }

    /// Share of L1's 4-input blocks that are not all zero, over the bench
    /// positions (both sides to move).
    /// The share of L1's 4-input blocks that are non-zero, over the bench
    /// positions and every position one move from them (extra inputs
    /// included).
    pub fn nonzero_block_share(&self) -> f64 {
        let (mut on, mut all) = (0usize, 0usize);
        self.sample_l1_inputs(|s| {
            for q in s.chunks_exact(4) {
                on += q.iter().any(|&x| x != 0) as usize;
                all += 1;
            }
        });
        on as f64 / all.max(1) as f64
    }

    /// Calls `f` with L1's input (the pairwise products, side to move's half
    /// first) for the bench positions and every position one move from them.
    fn sample_l1_inputs(&self, mut f: impl FnMut(&[u8])) {
        crate::attacks::init();
        let h = self.hidden;
        let mut acc = Box::new(Accumulator::default());
        let mut cache = RefreshCache::default();
        let mut s = vec![0u8; MAX_HIDDEN];
        for fen in crate::bench::POSITIONS {
            let Ok(root) = Position::from_fen(fen) else { continue };
            let mut list = crate::movegen::MoveList::new();
            crate::movegen::generate_all(&root, &mut list);
            let children = list.iter().map(|m| {
                let mut c = root.clone();
                c.make(m);
                c
            });
            for pos in std::iter::once(root.clone()).chain(children) {
                if self.x.any() {
                    for persp in [WHITE, BLACK] {
                        self.refresh_combined(&pos, &mut cache, &mut acc, persp);
                    }
                } else {
                    self.refresh(&pos, &mut acc);
                }
                match h {
                    256 => run_isa!(V => pairwise::<V, 256, false>(&acc, std::ptr::null(), pos.stm, (&mut s[..256]).try_into().unwrap())),
                    512 => run_isa!(V => pairwise::<V, 512, false>(&acc, std::ptr::null(), pos.stm, (&mut s[..512]).try_into().unwrap())),
                    768 => run_isa!(V => pairwise::<V, 768, false>(&acc, std::ptr::null(), pos.stm, (&mut s[..768]).try_into().unwrap())),
                    _ => run_isa!(V => pairwise::<V, 1024, false>(&acc, std::ptr::null(), pos.stm, (&mut s[..1024]).try_into().unwrap())),
                }
                f(&s[..h]);
            }
        }
    }

    /// Reorders the hidden neurons by how often their pairwise product is
    /// non-zero (each product's two lanes move together, in every feature row,
    /// the biases and L1's inputs), so rarely active neurons share L1's
    /// 4-input blocks and the sparse L1 skips more of them. Exact: every sum is
    /// the same sum in another order. Layered nets only.
    fn regroup(&mut self) {
        if self.layers.is_none() {
            return;
        }
        let (h, half) = (self.hidden, self.hidden / 2);
        let mut freq = vec![0u32; half];
        self.sample_l1_inputs(|s| {
            for p in 0..half {
                freq[p] += (s[p] != 0) as u32 + (s[half + p] != 0) as u32;
            }
        });
        let mut order: Vec<usize> = (0..half).collect();
        order.sort_by_key(|&p| (freq[p], p));
        fn perm<T: Copy>(v: &[T], h: usize, order: &[usize]) -> Vec<T> {
            let half = h / 2;
            let mut out = v.to_vec();
            for (src, dst) in v.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
                for (q, &p) in order.iter().enumerate() {
                    dst[q] = src[p];
                    dst[half + q] = src[half + p];
                }
            }
            out
        }
        if !self.ft_w.is_empty() {
            self.ft_w = perm(&self.ft_w, h, &order).into();
        }
        if !self.ft_w8.is_empty() {
            self.ft_w8 = perm(&self.ft_w8, h, &order).into();
        }
        if !self.x_w.is_empty() {
            self.x_w = perm(&self.x_w, h, &order).into();
        }
        self.ft_b = perm(&self.ft_b, h, &order);
        let buckets = self.buckets;
        let l = self.layers.as_mut().expect("layered");
        l.l1_w = perm(&l.l1_w, h, &order);
        l.l1_blocks = block_layout(&l.l1_w, buckets, h, l.l1).into();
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
        if let Some(l) = &self.layers {
            let kind = if l.sparse { "sparse" } else { "dense" };
            let heads = match (&l.int, l.dual) {
                (Some(_), _) => ", integer dual heads",
                (None, true) => ", dual heads",
                _ => "",
            };
            let mat = if self.mat.is_empty() { "" } else { ", material output" };
            let direct = if l.direct.is_empty() { "" } else { ", direct output" };
            return format!("({inputs} -> {})x2 -> pairwise -> {} ({kind}) -> {L2} -> 1, {} buckets{heads}{mat}{direct}", self.hidden, l.l1, self.buckets);
        }
        format!("({inputs} -> {})x2 -> {}", self.hidden, self.buckets)
    }

    /// How `persp` sees the board with its king on `king_sq`.
    #[inline]
    pub fn orient(&self, king_sq: usize, persp: usize) -> Orient {
        orient_with(&self.layout, self.mirror, king_sq, persp)
    }

    /// The orientation of `persp`'s inputs on a whole board: king bucket and
    /// mirror half, and with bands the opponent's material.
    #[inline(always)]
    pub fn orient_of(&self, pieces: &[u64; 6], colors: &[u64; 2], persp: usize) -> Orient {
        let mut o = self.orient(lsb(pieces[KING] & colors[persp]), persp);
        if self.per_band > 0 {
            o.base += (band(pieces, colors, persp) * self.per_band * INPUTS) as u32;
        }
        o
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
        if self.ft_w8.is_empty() {
            self.refresh_w(&self.ft_w, pos, acc)
        } else {
            self.refresh_w(&self.ft_w8, pos, acc)
        }
    }

    fn refresh_w<W: FtW>(&self, ft_w: &[W], pos: &Position, acc: &mut Accumulator) {
        let h = self.hidden;
        for persp in [WHITE, BLACK] {
            let o = self.orient_of(&pos.pieces, &pos.colors, persp);
            acc.orient[persp] = o;
            acc.v[persp][..h].copy_from_slice(&self.ft_b);
            let mut occ = pos.occ();
            while occ != 0 {
                let sq = pop_lsb(&mut occ);
                let f = feature(o, persp, pos.board[sq], sq);
                let row = &ft_w[f * h..(f + 1) * h];
                for (a, w) in acc.v[persp][..h].iter_mut().zip(row) {
                    *a = a.wrapping_add(w.i());
                }
            }
        }
    }

    /// The accumulator for `pos` through `cache` (same result as `refresh`).
    pub fn refresh_cached(&self, pos: &Position, cache: &mut RefreshCache, acc: &mut Accumulator) {
        self.refresh_cached_sides(pos, cache, acc, &[WHITE, BLACK]);
    }

    /// `refresh_cached` for the perspectives in `persps` only (a king that
    /// changed bucket needs only its own side rebuilt; the other side is
    /// updated by `apply_sides`).
    pub fn refresh_cached_sides(&self, pos: &Position, cache: &mut RefreshCache, acc: &mut Accumulator, persps: &[usize]) {
        let h = self.hidden;
        for &persp in persps {
            let (idx, o) = self.sync_entry(cache, &pos.pieces, &pos.colors, persp);
            acc.v[persp][..h].copy_from_slice(&cache.entries[idx].v);
            acc.orient[persp] = o;
        }
    }

    /// Brings `persp`'s cache entry for the orientation of the board given by
    /// `pieces` / `colors` up to that board (bias plus its piece-square rows);
    /// returns the entry's index and the orientation.
    fn sync_entry(&self, cache: &mut RefreshCache, pieces: &[u64; 6], colors: &[u64; 2], persp: usize) -> (usize, Orient) {
        let per_persp = self.kbuckets * 2;
        if cache.net_id != self.id || cache.entries.len() != 2 * per_persp {
            cache.net_id = self.id;
            cache.entries =
                (0..2 * per_persp).map(|_| CacheEntry { v: vec![0; self.hidden], pieces: [0; 12], valid: false }).collect();
        }
        let h = self.hidden;
        let o = self.orient_of(pieces, colors, persp);
        let idx = persp * per_persp + (o.base as usize / INPUTS) * 2 + (o.flip & 7 != 0) as usize;
        let e = &mut cache.entries[idx];
        if !e.valid {
            e.v.copy_from_slice(&self.ft_b);
            e.pieces = [0; 12];
            e.valid = true;
        }
        // Every change in one register-tiled pass over the lanes (8- or
        // 16-bit rows); row by row, a 1024-wide 16-bit entry was read and
        // written once per changed piece: 9% of the M4's time in bench.
        let (mut add, mut sub) = ([0u16; 32], [0u16; 32]);
        let (mut na, mut ns) = (0, 0);
        for p in 0..12u8 {
            let now = pieces[piece_type(p)] & colors[piece_color(p)];
            let old = e.pieces[p as usize];
            let mut gone = old & !now;
            while gone != 0 {
                sub[ns] = feature(o, persp, p, pop_lsb(&mut gone)) as u16;
                ns += 1;
            }
            let mut came = now & !old;
            while came != 0 {
                add[na] = feature(o, persp, p, pop_lsb(&mut came)) as u16;
                na += 1;
            }
            e.pieces[p as usize] = now;
        }
        let (add, sub) = (&add[..na], &sub[..ns]);
        let g8 = [RowGroup { w: &self.ft_w8, add, sub }];
        let (w16, groups): (Rows16, &[RowGroup]) =
            if self.ft_w8.is_empty() { (Rows16 { w: &self.ft_w, add, sub }, &[]) } else { (NO_ROWS16, &g8) };
        let v = e.v.as_mut_ptr();
        // SAFETY: the entry holds `hidden` lanes; in place is allowed; rows
        // are checked by rows8_groups.
        unsafe {
            match h {
                256 => rows8_groups::<256>(w16, groups, v, v),
                512 => rows8_groups::<512>(w16, groups, v, v),
                768 => rows8_groups::<768>(w16, groups, v, v),
                _ => rows8_groups::<1024>(w16, groups, v, v),
            }
        }
        (idx, o)
    }

    /// `persp`'s combined accumulator after its king changed bucket but not
    /// mirror half: the extra-input part carries over. `child` = the new
    /// bucket's cache entry (synced to `pos`) + (`parent` - the old bucket's
    /// entry, synced to the board before the move, `before_pieces` /
    /// `before_colors`) + the move's extra-input rows `x_add` / `x_sub`. The
    /// same lanes as a rebuild (exact integer sums), without re-adding every
    /// threat (26 rows on average, 2026-12-07); the move's piece-square rows
    /// are in the entries.
    #[allow(clippy::too_many_arguments)]
    pub fn bucket_change(
        &self,
        cache: &mut RefreshCache,
        before_pieces: &[u64; 6],
        before_colors: &[u64; 2],
        pos: &Position,
        parent: &Accumulator,
        child: &mut Accumulator,
        persp: usize,
        x_add: &[u16],
        x_sub: &[u16],
    ) {
        let h = self.hidden;
        let (old, _) = self.sync_entry(cache, before_pieces, before_colors, persp);
        let (new, o) = self.sync_entry(cache, &pos.pieces, &pos.colors, persp);
        let (eo, en) = (&cache.entries[old].v, &cache.entries[new].v);
        for (((c, &n), &p), &e) in child.v[persp][..h].iter_mut().zip(&en[..h]).zip(&parent.v[persp][..h]).zip(&eo[..h]) {
            *c = n.wrapping_add(p).wrapping_sub(e);
        }
        child.orient[persp] = o;
        let v = child.v[persp].as_mut_ptr();
        // SAFETY: the accumulator holds MAX_HIDDEN lanes; in place is allowed.
        unsafe { self.combined_update(v, v, &[], &[], x_add, x_sub) }
    }

    /// `child` = `parent` with the pieces in `d` taken off and put on.
    #[inline]
    pub fn apply(&self, parent: &Accumulator, d: &Dirty, child: &mut Accumulator) {
        self.apply_sides(parent, d, child, &[WHITE, BLACK]);
    }

    /// `apply` for the perspectives in `persps` only.
    #[inline]
    pub fn apply_sides(&self, parent: &Accumulator, d: &Dirty, child: &mut Accumulator, persps: &[usize]) {
        if self.ft_w8.is_empty() {
            self.apply_w(&self.ft_w, parent, d, child, persps)
        } else {
            self.apply8(parent, d, child, persps)
        }
    }

    #[inline(always)]
    fn apply_w<W: FtW>(&self, ft_w: &[W], parent: &Accumulator, d: &Dirty, child: &mut Accumulator, persps: &[usize]) {
        match self.hidden {
            256 => self.apply_h::<256, W>(ft_w, parent, d, child, persps),
            512 => self.apply_h::<512, W>(ft_w, parent, d, child, persps),
            768 => self.apply_h::<768, W>(ft_w, parent, d, child, persps),
            _ => self.apply_h::<1024, W>(ft_w, parent, d, child, persps),
        }
    }

    #[inline(always)]
    fn apply_h<const H: usize, W: FtW>(&self, ft_w: &[W], parent: &Accumulator, d: &Dirty, child: &mut Accumulator, persps: &[usize]) {
        for &persp in persps {
            child.orient[persp] = parent.orient[persp];
            let o = parent.orient[persp];
            let src = arr::<H>(&parent.v[persp]);
            let dst = arr_mut::<H>(&mut child.v[persp]);
            let row = |(p, sq): (u8, u8)| {
                let f = feature(o, persp, p, sq as usize);
                arrw::<H, W>(&ft_w[f * H..])
            };
            match (d.n_add, d.n_sub) {
                (1, 1) => {
                    let (a, s) = (row(d.add[0]), row(d.sub[0]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a[i].i()).wrapping_sub(s[i].i());
                    }
                }
                (1, 2) => {
                    let (a, s1, s2) = (row(d.add[0]), row(d.sub[0]), row(d.sub[1]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a[i].i()).wrapping_sub(s1[i].i()).wrapping_sub(s2[i].i());
                    }
                }
                (2, 2) => {
                    let (a1, a2, s1, s2) = (row(d.add[0]), row(d.add[1]), row(d.sub[0]), row(d.sub[1]));
                    for i in 0..H {
                        dst[i] = src[i].wrapping_add(a1[i].i()).wrapping_add(a2[i].i()).wrapping_sub(s1[i].i()).wrapping_sub(s2[i].i());
                    }
                }
                _ => {
                    *dst = *src;
                    for k in 0..d.n_add as usize {
                        let a = row(d.add[k]);
                        for i in 0..H {
                            dst[i] = dst[i].wrapping_add(a[i].i());
                        }
                    }
                    for k in 0..d.n_sub as usize {
                        let s = row(d.sub[k]);
                        for i in 0..H {
                            dst[i] = dst[i].wrapping_sub(s[i].i());
                        }
                    }
                }
            }
        }
    }

    /// Evaluation in centipawns for the side to move.
    #[inline]
    /// The evaluation of `pos` from its piece-square accumulator; a net with
    /// extra inputs gets them from scratch (the search keeps them updated and
    /// calls `evaluate_x`).
    pub fn evaluate(&self, acc: &Accumulator, pos: &Position) -> i32 {
        if !self.x.any() {
            return self.evaluate_core(acc, None, pos);
        }
        let mut x = Box::new(XAcc::default());
        for persp in [WHITE, BLACK] {
            self.x_refresh(pos, persp, acc.orient[persp].flip, &mut x.v[persp]);
        }
        self.evaluate_x(acc, &x, pos)
    }

    /// `evaluate` with the extra inputs' accumulator given.
    /// The two accumulators are added lane by lane (wrapping, in 16 bits)
    /// as the pairwise stage loads them.
    pub fn evaluate_x(&self, acc: &Accumulator, x: &XAcc, pos: &Position) -> i32 {
        self.evaluate_core(acc, Some(x), pos)
    }

    /// Start loading an extra-input row's first cache line.
    #[inline(always)]
    pub fn prefetch_x_row(&self, row: u32) {
        // A hint only: any address is harmless, so no bounds check.
        prefetch_line(self.x_w.as_ptr().wrapping_add(row as usize * self.hidden));
    }

    /// The extra inputs' sum for one perspective (square flip `flip`), from scratch.
    pub fn x_refresh(&self, pos: &Position, persp: usize, flip: u8, dst: &mut [i16; MAX_HIDDEN]) {
        let mut rows = Vec::with_capacity(160);
        self.x.active(pos, persp, flip, &mut rows);
        let zero = [0i16; MAX_HIDDEN];
        self.x_update(&zero, dst, &rows, &[]);
    }

    /// `dst = src + the added rows - the removed rows` over the first `hidden`
    /// lanes, in register-sized tiles (each lane read and written once).
    pub fn x_update(&self, src: &[i16; MAX_HIDDEN], dst: &mut [i16; MAX_HIDDEN], add: &[u16], sub: &[u16]) {
        match self.hidden {
            256 => self.x_update_h::<256>(src, dst, add, sub),
            512 => self.x_update_h::<512>(src, dst, add, sub),
            768 => self.x_update_h::<768>(src, dst, add, sub),
            _ => self.x_update_h::<1024>(src, dst, add, sub),
        }
    }

    #[inline(always)]
    fn x_update_h<const H: usize>(&self, src: &[i16; MAX_HIDDEN], dst: &mut [i16; MAX_HIDDEN], add: &[u16], sub: &[u16]) {
        // SAFETY: the accumulators hold MAX_HIDDEN >= H lanes.
        unsafe { rows8::<H>(&self.x_w, src.as_ptr(), dst.as_mut_ptr(), add, sub) }
    }

    /// Combined accumulators (piece-square and extra inputs summed in one):
    /// `dst = src + piece-square rows (this net's 8- or 16-bit table) + extra-input
    /// rows`, all in one pass over the lanes. `dst` may be `src`.
    ///
    /// # Safety
    /// `src` and `dst` must each hold MAX_HIDDEN lanes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn combined_update(&self, src: *const i16, dst: *mut i16, psq_add: &[u16], psq_sub: &[u16], x_add: &[u16], x_sub: &[u16]) {
        // SAFETY: lanes by the caller; rows checked by rows8_groups.
        unsafe {
            match self.hidden {
                256 => self.combined_h::<256>(src, dst, psq_add, psq_sub, x_add, x_sub),
                512 => self.combined_h::<512>(src, dst, psq_add, psq_sub, x_add, x_sub),
                768 => self.combined_h::<768>(src, dst, psq_add, psq_sub, x_add, x_sub),
                _ => self.combined_h::<1024>(src, dst, psq_add, psq_sub, x_add, x_sub),
            }
        }
    }

    #[inline(always)]
    unsafe fn combined_h<const H: usize>(&self, src: *const i16, dst: *mut i16, psq_add: &[u16], psq_sub: &[u16], x_add: &[u16], x_sub: &[u16]) {
        let x = RowGroup { w: &self.x_w, add: x_add, sub: x_sub };
        // SAFETY: passed on.
        unsafe {
            if self.ft_w8.is_empty() {
                rows8_groups::<H>(Rows16 { w: &self.ft_w, add: psq_add, sub: psq_sub }, &[x], src, dst)
            } else {
                rows8_groups::<H>(NO_ROWS16, &[RowGroup { w: &self.ft_w8, add: psq_add, sub: psq_sub }, x], src, dst)
            }
        }
    }

    /// Perspective `persp`'s combined accumulator for `pos` from scratch: the
    /// piece-square part through `cache`, then every active extra input.
    pub fn refresh_combined(&self, pos: &Position, cache: &mut RefreshCache, acc: &mut Accumulator, persp: usize) {
        self.refresh_cached_sides(pos, cache, acc, &[persp]);
        let mut rows = Vec::with_capacity(160);
        self.x.active(pos, persp, acc.orient[persp].flip, &mut rows);
        let v = acc.v[persp].as_mut_ptr();
        // SAFETY: the accumulator holds MAX_HIDDEN lanes; in place is allowed.
        unsafe { self.combined_update(v, v, &[], &[], &rows, &[]) }
    }

    /// The evaluation from a combined accumulator (extra inputs included).
    pub fn evaluate_combined(&self, acc: &Accumulator, pos: &Position) -> i32 {
        self.evaluate_core(acc, None, pos)
    }

    /// 8-bit piece-square rows applied with the same register tiles.
    #[inline(always)]
    fn apply8(&self, parent: &Accumulator, d: &Dirty, child: &mut Accumulator, persps: &[usize]) {
        for &persp in persps {
            let o = parent.orient[persp];
            child.orient[persp] = o;
            let mut add = [0u16; 2];
            let mut sub = [0u16; 2];
            for k in 0..d.n_add as usize {
                add[k] = feature(o, persp, d.add[k].0, d.add[k].1 as usize) as u16;
            }
            for k in 0..d.n_sub as usize {
                sub[k] = feature(o, persp, d.sub[k].0, d.sub[k].1 as usize) as u16;
            }
            let (add, sub) = (&add[..d.n_add as usize], &sub[..d.n_sub as usize]);
            let (src, dst) = (parent.v[persp].as_ptr(), child.v[persp].as_mut_ptr());
            // SAFETY: both accumulators hold MAX_HIDDEN lanes.
            unsafe {
                match self.hidden {
                    256 => rows8::<256>(&self.ft_w8, src, dst, add, sub),
                    512 => rows8::<512>(&self.ft_w8, src, dst, add, sub),
                    768 => rows8::<768>(&self.ft_w8, src, dst, add, sub),
                    _ => rows8::<1024>(&self.ft_w8, src, dst, add, sub),
                }
            }
        }
    }

    fn evaluate_core(&self, acc: &Accumulator, x: Option<&XAcc>, pos: &Position) -> i32 {
        let b = bucket(pos.occ().count_ones(), self.buckets);
        if let Some(l) = &self.layers {
            let xp: *const XAcc = x.map_or(std::ptr::null(), |x| x as *const XAcc);
            let v = kernel!(
                isa::layers(),
                eval_layers_avx512(l, self.hidden, acc, xp, pos.stm, b),
                eval_layers_avx2(l, self.hidden, acc, xp, pos.stm, b),
                eval_layers::<{ isa::BASE }>(l, self.hidden, acc, xp, pos.stm, b)
            );
            return if self.mat.is_empty() { v } else { v + self.material(pos, b) };
        }
        match self.hidden {
            256 => self.eval_h::<256>(acc, pos.stm, b),
            512 => self.eval_h::<512>(acc, pos.stm, b),
            768 => self.eval_h::<768>(acc, pos.stm, b),
            _ => self.eval_h::<1024>(acc, pos.stm, b),
        }
    }

    /// The material output for the side to move, in centipawns.
    fn material(&self, pos: &Position, b: usize) -> i32 {
        let half = |c: usize| (self.mirror && file_of(pos.king_sq(c)) >= 4) as usize;
        let at = ((half(WHITE) * 2 + half(BLACK)) * self.buckets + b) * MAT_SLOT;
        let t: &[i32; MAT_SLOT] = self.mat[at..at + MAT_SLOT].try_into().unwrap();
        let mut occ = pos.occ();
        let mut sum = 0;
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            sum += t[(pos.board[sq] as usize * 64 + sq) % MAT_SLOT];
        }
        // Rounds toward zero, so both colours get the same score.
        (if pos.stm == WHITE { sum } else { -sum }) / 64
    }

    #[inline(always)]
    fn eval_h<const H: usize>(&self, acc: &Accumulator, stm: usize, b: usize) -> i32 {
        let w = &self.out_w[b * 2 * H..(b + 1) * 2 * H];
        let sum = screlu_dot::<H>(arr::<H>(&acc.v[stm]), arr::<H>(w))
            + screlu_dot::<H>(arr::<H>(&acc.v[stm ^ 1]), arr::<H>(&w[H..]));
        (sum / QA + self.out_b[b] as i32) * SCALE / (QA * QB)
    }
}

/// One board's worth of `Network::mat`: 16 piece codes x 64 squares.
const MAT_SLOT: usize = 16 * 64;

/// The file's material values ([INPUTS][buckets]) as `Network::mat`.
fn fold_mat(w: &[i32], buckets: usize, mirror: bool) -> Vec<i32> {
    if w.is_empty() {
        return Vec::new();
    }
    let mut t = vec![0; 4 * buckets * MAT_SLOT];
    let flat = [0u8; 64];
    for half in 0..4 {
        // A king on the e-file mirrors that side's view, one on the a-file does not.
        let king = |on: bool, persp: usize| orient_with(&flat, mirror, if on { 4 } else { 0 } ^ if persp == BLACK { 56 } else { 0 }, persp);
        let (ow, ob) = (king(half & 2 != 0, WHITE), king(half & 1 != 0, BLACK));
        for b in 0..buckets {
            for (c, pt) in [WHITE, BLACK].into_iter().flat_map(|c| (0..6).map(move |pt| (c, pt))) {
                let p = make_piece(c, pt);
                for sq in 0..64 {
                    let v = |o: Orient, persp: usize| w[feature(o, persp, p, sq) * buckets + b];
                    t[(half * buckets + b) * MAT_SLOT + p as usize * 64 + sq] = v(ow, WHITE) - v(ob, BLACK);
                }
            }
        }
    }
    t
}

impl IntHeads {
    /// From the file's order: `w2` is [buckets][L2][2·L1], `w3` [buckets][2·L1 + 2·L2].
    #[allow(clippy::too_many_arguments)]
    fn new(buckets: usize, l1: usize, l1_m: Vec<i32>, l1_c: Vec<i32>, w2: &[i8], mut l2_bq: Vec<i32>, w3: &[i16], l3_bq: Vec<i32>) -> IntHeads {
        let (l2_in, l3_in) = (2 * l1, 2 * l1 + 2 * L2);
        for (bias, row) in l2_bq.iter_mut().zip(w2.chunks_exact(l2_in)) {
            *bias += L2_SHIFT as i32 * row.iter().map(|&w| w as i32).sum::<i32>();
        }
        // L2 in L1's block layout; the output weights padded to DUAL_OUT lanes.
        let l2_blocks = block_layout(w2, buckets, l2_in, L2);
        let mut l3_q = vec![0i16; buckets * DUAL_OUT];
        for b in 0..buckets {
            l3_q[b * DUAL_OUT..b * DUAL_OUT + l3_in].copy_from_slice(&w3[b * l3_in..(b + 1) * l3_in]);
        }
        IntHeads { l1_m, l1_c, l2_blocks, l2_bq, l3_q, l3_bq }
    }
}

/// L1 weights [buckets][l1][hidden] -> [buckets][hidden / 4][l1][4]: a
/// block of 4 inputs holds its weights for every output, 16 outputs (64
/// bytes) after another; the kernels below work on one such 16-output chunk.
fn block_layout(l1_w: &[i8], buckets: usize, hidden: usize, l1: usize) -> Vec<i8> {
    let mut out = vec![0i8; buckets * hidden * l1];
    for b in 0..buckets {
        for i in 0..hidden {
            for j in 0..l1 {
                out[((b * hidden / 4 + i / 4) * l1 + j) * 4 + i % 4] = l1_w[(b * l1 + j) * hidden + i];
            }
        }
    }
    out
}

/// L1's integer sums for all N outputs where no single-pass kernel exists:
/// N / 16 chunks of 16 (a block is 4·N bytes; chunk c starts 64·c bytes into it).
#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
#[inline(always)]
fn l1_sums_base<const N: usize>(s: &[u8], blocks: &[i8], h: usize) -> [i32; N] {
    let mut z = [0i32; N];
    for c in 0..N / 16 {
        z[16 * c..16 * c + 16].copy_from_slice(&l1_sums16(s, blocks, h, 4 * N, 64 * c));
    }
    z
}

/// The same over the listed non-zero blocks only.
#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
#[inline(always)]
fn l1_sparse_base<const N: usize>(s: &[u8], blocks: &[i8], nz: &[u16]) -> [i32; N] {
    let mut z = [0i32; N];
    for c in 0..N / 16 {
        z[16 * c..16 * c + 16].copy_from_slice(&l1_sparse16(s, blocks, nz, 4 * N, 64 * c));
    }
    z
}

/// x86 with AVX-512 VNNI (Zen 4+, Intel Ice Lake+), dense (BG1-1024 leaves
/// ~70% of the 4-input blocks non-zero, too many for the sparse path): a
/// block's weights for all 16 outputs are 64 contiguous bytes, so one 512-bit
/// load and one `vpdpbusd` per block. Two 256-bit halves needed three loads
/// per block (with the activations' broadcast), and Intel client cores do
/// two a cycle: L1 was load-bound (102 ns for H = 1024 on Tiger Lake).
/// 8 blocks per step into 8 independent sums hide the latency. Exact.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
fn l1_sums_avx512<const N: usize>(s: &[u8], blocks: &[i8], h: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    // One pass over the inputs for all N outputs: per block, one broadcast and
    // one 64-byte load + `vpdpbusd` per 16 outputs. Eight accumulators in all
    // (8 sets of 1 at N = 16, 4 sets of 2 at N = 32) hide the latency.
    let (c_n, u_n) = (N / 16, 8 / (N / 16));
    let mut z = [0i32; N];
    assert!((N == 16 || N == 32) && h.is_multiple_of(32) && s.len() >= h && blocks.len() >= h * N);
    // SAFETY: AVX-512 VNNI is enabled; block q's weights are bytes q·4N ..
    // (q + 1)·4N of `blocks` (h/4 blocks), its inputs bytes 4q .. 4q + 4 of `s`.
    unsafe {
        let mut a = [[_mm512_setzero_si512(); 2]; 8];
        let mut q = 0;
        while q < h / 4 {
            for (u, set) in a.iter_mut().enumerate().take(u_n) {
                let x = _mm512_set1_epi32(std::ptr::read_unaligned(s.as_ptr().add(4 * (q + u)) as *const i32));
                let w = blocks.as_ptr().add((q + u) * 4 * N);
                for (c, acc) in set.iter_mut().enumerate().take(c_n) {
                    *acc = _mm512_dpbusd_epi32(*acc, x, _mm512_loadu_si512(w.add(64 * c) as *const _));
                }
            }
            q += u_n;
        }
        for c in 0..c_n {
            let mut r = a[0][c];
            for set in a.iter().take(u_n).skip(1) {
                r = _mm512_add_epi32(r, set[c]);
            }
            _mm512_storeu_si512(z.as_mut_ptr().add(16 * c) as *mut _, r);
        }
    }
    z
}

/// x86 with AVX2, dense: per block of 4 inputs, `vpmaddubsw` + `vpmaddwd`
/// give its dot products for 8 outputs per register. Exact integers.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn l1_sums_avx2<const N: usize>(s: &[u8], blocks: &[i8], h: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    // One pass over the inputs: per block, `vpmaddubsw` + `vpmaddwd` give
    // 8 outputs per register (N / 8 registers); two blocks per step into two
    // independent sets.
    let r_n = N / 8;
    let mut z = [0i32; N];
    assert!((N == 16 || N == 32) && h.is_multiple_of(8) && s.len() >= h && blocks.len() >= h * N);
    // SAFETY: AVX2 is enabled; block q's weights are bytes q·4N .. (q + 1)·4N
    // of `blocks`, its inputs bytes 4q .. 4q + 4 of `s`.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut a = [[_mm256_setzero_si256(); 4]; 2];
        for g in 0..h / 8 {
            for (u, set) in a.iter_mut().enumerate() {
                let q = 2 * g + u;
                let x = _mm256_set1_epi32(std::ptr::read_unaligned(s.as_ptr().add(4 * q) as *const i32));
                let w = blocks.as_ptr().add(q * 4 * N);
                for (r, acc) in set.iter_mut().enumerate().take(r_n) {
                    let p = _mm256_maddubs_epi16(x, _mm256_loadu_si256(w.add(32 * r) as *const __m256i));
                    *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(p, ones));
                }
            }
        }
        for r in 0..r_n {
            _mm256_storeu_si256(z.as_mut_ptr().add(8 * r) as *mut __m256i, _mm256_add_epi32(a[0][r], a[1][r]));
        }
    }
    z
}

/// ARM with the dot-product extension (Apple M-series, recent Cortex). Dense:
/// trained nets leave ~90% of the 4-input blocks non-zero, so skipping them
/// costs more than it saves. 16 inputs per step: each lane of `x` holds one
/// block of 4 activations (read as signed bytes: L1's are 0..127, L2's are
/// moved into range first, see `L2_SHIFT`) and `sdot` by lane adds
/// that block's 4-term dot product to 4 outputs. 16 independent sums (4 per
/// lane) keep the multiply units busy instead of waiting on each other. Exact.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
fn l1_sums_base<const N: usize>(s: &[u8], blocks: &[i8], h: usize) -> [i32; N] {
    use std::arch::aarch64::*;
    // One pass, 16 inputs (4 blocks, one per lane of `x`) per step: `sdot` by
    // lane adds a block's 4-term products to 4 outputs; N / 4 output vectors.
    // Lane k goes to set k % S (S = 4 at N = 16, 2 at N = 32: 16 accumulators).
    let (v_n, sets) = (N / 4, 16 / (N / 4));
    let mut z = [0i32; N];
    assert!((N == 16 || N == 32) && h.is_multiple_of(16) && s.len() >= h && blocks.len() >= h * N);
    // SAFETY: NEON and dotprod are enabled; h is a multiple of 16; block q's
    // weights are bytes q·4N .. (q + 1)·4N of `blocks`, every 16-byte read inside.
    unsafe {
        let mut a = [[vdupq_n_s32(0); 8]; 4];
        for g in 0..h / 16 {
            let x = vld1q_s8(s.as_ptr().add(16 * g) as *const i8);
            let w = blocks.as_ptr().add(16 * g * N);
            for v in 0..v_n {
                a[0][v] = vdotq_laneq_s32::<0>(a[0][v], vld1q_s8(w.add(16 * v)), x);
            }
            for v in 0..v_n {
                a[1 % sets][v] = vdotq_laneq_s32::<1>(a[1 % sets][v], vld1q_s8(w.add(4 * N + 16 * v)), x);
            }
            for v in 0..v_n {
                a[2 % sets][v] = vdotq_laneq_s32::<2>(a[2 % sets][v], vld1q_s8(w.add(8 * N + 16 * v)), x);
            }
            for v in 0..v_n {
                a[3 % sets][v] = vdotq_laneq_s32::<3>(a[3 % sets][v], vld1q_s8(w.add(12 * N + 16 * v)), x);
            }
        }
        for v in 0..v_n {
            let mut r = a[0][v];
            for set in a.iter().take(sets).skip(1) {
                r = vaddq_s32(r, set[v]);
            }
            vst1q_s32(z.as_mut_ptr().add(4 * v), r);
        }
    }
    z
}

/// NEON without the dot-product extension: 8-bit widening multiplies and
/// pairwise accumulation into i32. Exact integers.
#[cfg(all(target_arch = "aarch64", not(target_feature = "dotprod")))]
fn l1_sums16(s: &[u8], blocks: &[i8], h: usize, stride: usize, off: usize) -> [i32; 16] {
    use std::arch::aarch64::*;
    let mut z = [0i32; 16];
    // SAFETY: NEON is always present on aarch64; every block's 64 weight
    // bytes are inside `blocks` and every 4-byte input read inside `s`.
    unsafe {
        // acc[r] holds outputs 2r and 2r+1, each as two partial sums.
        let mut acc = [vdupq_n_s32(0); 8];
        for q in 0..h / 4 {
            let xw = std::ptr::read_unaligned(s.as_ptr().add(4 * q) as *const u32);
            if xw == 0 {
                continue;
            }
            let x = vreinterpretq_s8_u32(vdupq_n_u32(xw));
            let w = blocks.as_ptr().add(q * stride + off);
            for v in 0..4 {
                // 16 weight bytes: outputs 4v..4v+3, 4 inputs each.
                let wv = vld1q_s8(w.add(16 * v));
                acc[2 * v] = vpadalq_s16(acc[2 * v], vmull_s8(vget_low_s8(wv), vget_low_s8(x)));
                acc[2 * v + 1] = vpadalq_s16(acc[2 * v + 1], vmull_high_s8(wv, x));
            }
        }
        for v in 0..4 {
            // (o0a, o0b, o1a, o1b) + (o2a, o2b, o3a, o3b) pairwise -> o0..o3.
            let r = vpaddq_s32(acc[2 * v], acc[2 * v + 1]);
            vst1q_s32(z.as_mut_ptr().add(4 * v), r);
        }
    }
    z
}

#[cfg(not(target_arch = "aarch64"))]
fn l1_sums16(s: &[u8], blocks: &[i8], h: usize, stride: usize, off: usize) -> [i32; 16] {
    let mut z = [0i32; 16];
    for q in 0..h / 4 {
        let x = &s[4 * q..4 * q + 4];
        if x == [0, 0, 0, 0] {
            continue;
        }
        let w = &blocks[q * stride + off..q * stride + off + 64];
        for j in 0..16 {
            for k in 0..4 {
                z[j] += x[k] as i32 * w[j * 4 + k] as i32;
            }
        }
    }
    z
}

/// The layered nets' evaluation from the accumulators, in code compiled for
/// AVX-512 (with VNNI), AVX2 or what the build is for.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
fn eval_layers_avx512(l: &Layers, hidden: usize, acc: &Accumulator, x: *const XAcc, stm: usize, b: usize) -> i32 {
    // SAFETY: this function's own features.
    unsafe { eval_layers::<{ isa::AVX512 }>(l, hidden, acc, x, stm, b) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn eval_layers_avx2(l: &Layers, hidden: usize, acc: &Accumulator, x: *const XAcc, stm: usize, b: usize) -> i32 {
    // SAFETY: this function's own features.
    unsafe { eval_layers::<{ isa::AVX2 }>(l, hidden, acc, x, stm, b) }
}

/// # Safety
/// The processor must have `V`; `x` is null or the extra inputs' accumulator.
#[inline(always)]
unsafe fn eval_layers<const V: u8>(l: &Layers, hidden: usize, acc: &Accumulator, x: *const XAcc, stm: usize, b: usize) -> i32 {
    // SAFETY: passed on.
    unsafe {
        match (!x.is_null(), hidden, l.l1) {
        (false, 256, 16) => eval_layered::<V, 256, false, 16>(l, acc, x, stm, b),
        (false, 512, 16) => eval_layered::<V, 512, false, 16>(l, acc, x, stm, b),
        (false, 768, 16) => eval_layered::<V, 768, false, 16>(l, acc, x, stm, b),
        (false, _, 16) => eval_layered::<V, 1024, false, 16>(l, acc, x, stm, b),
        (true, 256, 16) => eval_layered::<V, 256, true, 16>(l, acc, x, stm, b),
        (true, 512, 16) => eval_layered::<V, 512, true, 16>(l, acc, x, stm, b),
        (true, 768, 16) => eval_layered::<V, 768, true, 16>(l, acc, x, stm, b),
        (true, _, 16) => eval_layered::<V, 1024, true, 16>(l, acc, x, stm, b),
        (false, 256, _) => eval_layered::<V, 256, false, 32>(l, acc, x, stm, b),
        (false, 512, _) => eval_layered::<V, 512, false, 32>(l, acc, x, stm, b),
        (false, 768, _) => eval_layered::<V, 768, false, 32>(l, acc, x, stm, b),
        (false, _, _) => eval_layered::<V, 1024, false, 32>(l, acc, x, stm, b),
        (true, 256, _) => eval_layered::<V, 256, true, 32>(l, acc, x, stm, b),
        (true, 512, _) => eval_layered::<V, 512, true, 32>(l, acc, x, stm, b),
        (true, 768, _) => eval_layered::<V, 768, true, 32>(l, acc, x, stm, b),
        (true, _, _) => eval_layered::<V, 1024, true, 32>(l, acc, x, stm, b),
        }
    }
}

/// The kernels by instruction set: `V` is `isa::layers()`, or in tests any
/// set the processor has.
///
/// # Safety
/// The processor must have `V`.
#[inline(always)]
unsafe fn pairwise<const V: u8, const H: usize, const X: bool>(acc: &Accumulator, xa: *const XAcc, stm: usize, s: &mut [u8; H]) {
    kernel!(V, pairwise_avx512::<H, X>(acc, xa, stm, s), pairwise_avx2::<H, X>(acc, xa, stm, s), pairwise_base::<H, X>(acc, xa, stm, s))
}

/// # Safety
/// The processor must have `V`.
#[inline(always)]
unsafe fn find_nnz<const V: u8>(s: &[u8], nz: &mut [u16; NZ_LEN]) -> usize {
    kernel!(V, find_nnz_avx2(s, nz), find_nnz_avx2(s, nz), find_nnz_base(s, nz))
}

/// # Safety
/// The processor must have `V`.
#[inline(always)]
unsafe fn l1_sums<const V: u8, const N: usize>(s: &[u8], blocks: &[i8], h: usize) -> [i32; N] {
    kernel!(V, l1_sums_avx512::<N>(s, blocks, h), l1_sums_avx2::<N>(s, blocks, h), l1_sums_base::<N>(s, blocks, h))
}

/// # Safety
/// The processor must have `V`.
#[inline(always)]
unsafe fn l1_sparse<const V: u8, const N: usize>(s: &[u8], blocks: &[i8], nz: &[u16]) -> [i32; N] {
    kernel!(V, l1_sparse_avx512::<N>(s, blocks, nz), l1_sparse_avx2::<N>(s, blocks, nz), l1_sparse_base::<N>(s, blocks, nz))
}

/// # Safety
/// The processor must have `V`.
#[inline(always)]
unsafe fn layered_tail<const V: u8, const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    kernel!(V, layered_tail_avx2::<N>(l, z, b), layered_tail_avx2::<N>(l, z, b), layered_tail_base::<N>(l, z, b))
}

/// Version 4's evaluation (see the module comment).
#[inline(always)]
/// `X`: add the extra inputs' accumulator `x` (else `x` is null and unused).
unsafe fn eval_layered<const V: u8, const H: usize, const X: bool, const N: usize>(l: &Layers, acc: &Accumulator, x: *const XAcc, stm: usize, b: usize) -> i32 {
    let blocks = &l.l1_blocks[b * H * N..(b + 1) * H * N];
    // Exact integer sums: the order does not matter, so dense and sparse agree.
    let z: [i32; N] = if l.sparse {
        let mut s = [0u8; H];
        unsafe { pairwise::<V, H, X>(acc, x, stm, &mut s) };
        let mut nz = [0u16; NZ_LEN];
        let n = unsafe { find_nnz::<V>(&s, &mut nz) };
        unsafe { l1_sparse::<V, N>(&s, blocks, &nz[..n]) }
    } else {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        if N == 16 {
            let mut z = [0i32; N];
            z[..16].copy_from_slice(&l1_fused_neon::<H, X>(acc, x, stm, blocks));
            z
        } else {
            let mut s = [0u8; H];
            unsafe { pairwise::<V, H, X>(acc, x, stm, &mut s) };
            unsafe { l1_sums::<V, N>(&s, blocks, H) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        {
            let mut s = [0u8; H];
            unsafe { pairwise::<V, H, X>(acc, x, stm, &mut s) };
            unsafe { l1_sums::<V, N>(&s, blocks, H) }
        }
    };
    if let Some(ints) = &l.int {
        unsafe { layered_tail_int::<V, N>(ints, &z, b) }
    } else {
        let v = if l.dual { layered_tail_dual::<N>(l, &z, b) } else { unsafe { layered_tail::<V, N>(l, &z, b) } };
        if l.direct.is_empty() { v } else { v + direct_output::<N>(l, &z, b) }
    }
}

/// The direct output (V5_DIRECT) in centipawns.
#[inline(always)]
fn direct_output<const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    let at = |v: &[f32]| -> [f32; N] { v[b * N..(b + 1) * N].try_into().unwrap() };
    let (s, bias, w) = (at(&l.l1_s), at(&l.l1_b), at(&l.direct));
    let mut t: [f32; N] = std::array::from_fn(|j| (z[j] as f32 * s[j] + bias[j]) * w[j]);
    // Summed as a tree, as the output layer is: the same order everywhere.
    let mut n = N / 2;
    while n >= 1 {
        for k in 0..n {
            t[k] += t[k + n];
        }
        n /= 2;
    }
    (t[0] * SCALE as f32) as i32
}

/// The dual heads in integers (V5_INT): every step is integer arithmetic,
/// so any order the compiler vectorises in gives the same score everywhere.
#[inline(always)]
unsafe fn layered_tail_int<const V: u8, const N: usize>(q: &IntHeads, z: &[i32; N], b: usize) -> i32 {
    let m: &[i32; N] = q.l1_m[b * N..(b + 1) * N].try_into().unwrap();
    let c: &[i32; N] = q.l1_c[b * N..(b + 1) * N].try_into().unwrap();
    let mut x = [0i32; N];
    for j in 0..N {
        x[j] = ((z[j] as i64 * m[j] as i64 + c[j] as i64) >> 16) as i32;
    }
    let mut act = [0u8; DUAL_OUT];
    for j in 0..N {
        let v = x[j].clamp(0, INT_K);
        act[j] = ((v * v) >> 19) as u8;
        act[N + j] = (v >> 6) as u8;
    }
    // L2: the 2·L1 activations x i8 weights on L1's single-pass kernel.
    let mut shifted = [0u8; DUAL_OUT];
    let l2_in = if L2_SHIFT == 0 {
        &act[..2 * N]
    } else {
        for i in 0..2 * N {
            shifted[i] = act[i].wrapping_sub(L2_SHIFT);
        }
        &shifted[..2 * N]
    };
    // SAFETY: passed on.
    let z2 = unsafe { l1_sums::<V, L2>(l2_in, &q.l2_blocks[b * 2 * N * L2..(b + 1) * 2 * N * L2], 2 * N) };
    let b2: &[i32; L2] = q.l2_bq[b * L2..(b + 1) * L2].try_into().unwrap();
    for k in 0..L2 {
        let v = (z2[k] + b2[k]).clamp(0, INT_K);
        act[2 * N + k] = ((v * v) >> 19) as u8;
        act[2 * N + L2 + k] = (v >> 6) as u8;
    }
    let w3: &[i16; DUAL_OUT] = q.l3_q[b * DUAL_OUT..(b + 1) * DUAL_OUT].try_into().unwrap();
    let mut sum = 0i32;
    for i in 0..DUAL_OUT {
        sum += act[i] as i32 * w3[i] as i32;
    }
    let out = q.l3_bq[b] as i64 + sum as i64 + x[N - 1] as i64 * 16;
    (out * SCALE as i64 / (128 * 1024)) as i32
}

/// The dual heads (V5_DUAL) after L1's integer sums: squared and plain
/// clipped copies of each layer, the output reading both layers, plus the
/// last L1 output unclipped. Written so every loop runs across lanes in a
/// fixed order (the compiler vectorises it the same way everywhere, and
/// floats are never reassociated): L2 adds its inputs one by one into all 32
/// outputs at once; the output's 2·L1 + 64 products sit in 128 lanes (zero
/// weights past the end, `l3_pad`) and are summed as a halving tree.
#[inline(always)]
fn layered_tail_dual<const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    let s: &[f32; N] = l.l1_s[b * N..(b + 1) * N].try_into().unwrap();
    let b1: &[f32; N] = l.l1_b[b * N..(b + 1) * N].try_into().unwrap();
    let mut act = [0f32; DUAL_OUT];
    for j in 0..N {
        let c = (z[j] as f32 * s[j] + b1[j]).clamp(0.0, 1.0);
        act[j] = c * c;
        act[N + j] = c;
    }
    let lin = z[N - 1] as f32 * s[N - 1] + b1[N - 1];
    let mut z2: [f32; L2] = l.l2_b[b * L2..(b + 1) * L2].try_into().unwrap();
    let w2 = &l.l2_wt[b * 2 * N * L2..(b + 1) * 2 * N * L2];
    for (row, &hj) in w2.chunks_exact(L2).zip(&act[..2 * N]) {
        let row: &[f32; L2] = row.try_into().unwrap();
        for k in 0..L2 {
            z2[k] += hj * row[k];
        }
    }
    for k in 0..L2 {
        let c = z2[k].clamp(0.0, 1.0);
        act[2 * N + k] = c * c;
        act[2 * N + L2 + k] = c;
    }
    let w3: &[f32; DUAL_OUT] = l.l3_pad[b * DUAL_OUT..(b + 1) * DUAL_OUT].try_into().unwrap();
    let mut t = [0f32; DUAL_OUT];
    for i in 0..DUAL_OUT {
        t[i] = act[i] * w3[i];
    }
    let mut w = DUAL_OUT / 2;
    while w >= 1 {
        for k in 0..w {
            t[k] += t[k + w];
        }
        w /= 2;
    }
    ((l.l3_b[b] + t[0] + lin) * SCALE as f32) as i32
}

/// For each 4-bit mask, the positions of its set bits as u16 lanes.
#[cfg(target_arch = "aarch64")]
const NNZ4: [u64; 16] = {
    let mut t = [0u64; 16];
    let mut m = 0;
    while m < 16 {
        let (mut k, mut bit) = (0, 0);
        while bit < 4 {
            if m & (1 << bit) != 0 {
                t[m] |= (bit as u64) << (16 * k);
                k += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    t
};

/// The 4-input blocks of `s` that are not all zero, listed without branches
/// (each step writes 4 entries and advances by the number that count).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn find_nnz_base(s: &[u8], nz: &mut [u16; NZ_LEN]) -> usize {
    use std::arch::aarch64::*;
    let mut n = 0;
    assert!(s.len().is_multiple_of(16) && s.len() / 4 + 4 <= NZ_LEN);
    // SAFETY: NEON is always present on aarch64; 16-byte reads inside `s`;
    // the 8-byte write at n <= s.len() / 4 stays inside `nz` (NZ_LEN slack).
    unsafe {
        let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        for g in 0..s.len() / 16 {
            let v = vld1q_u32(s.as_ptr().add(16 * g) as *const u32);
            let m = vaddvq_u32(vandq_u32(vtstq_u32(v, v), bits)) as usize;
            let idx = NNZ4[m] + (4 * g as u64) * 0x0001_0001_0001_0001;
            std::ptr::write_unaligned(nz.as_mut_ptr().add(n) as *mut u64, idx);
            n += m.count_ones() as usize;
        }
    }
    n
}

/// For each 8-bit mask, the positions of its set bits.
#[cfg(target_arch = "x86_64")]
const NNZ8: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut bit) = (0, 0);
        while bit < 8 {
            if m & (1 << bit) != 0 {
                t[m][k] = bit as u16;
                k += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    t
};

/// The 4-input blocks of `s` that are not all zero, listed without branches
/// (each step writes 8 entries and advances by the number that count).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn find_nnz_avx2(s: &[u8], nz: &mut [u16; NZ_LEN]) -> usize {
    use std::arch::x86_64::*;
    let mut n = 0;
    assert!(s.len().is_multiple_of(32) && s.len() / 4 + 8 <= NZ_LEN);
    // SAFETY: AVX2 is enabled; 32-byte reads inside `s`; the 16-byte write at
    // n <= s.len() / 4 stays inside `nz` (NZ_LEN slack).
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut base = _mm_setzero_si128();
        let eight = _mm_set1_epi16(8);
        for c in 0..s.len() / 32 {
            let v = _mm256_loadu_si256(s.as_ptr().add(32 * c) as *const __m256i);
            let zeros = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) as usize;
            let mask = !zeros & 0xff;
            let idx = _mm_loadu_si128(NNZ8[mask].as_ptr() as *const __m128i);
            _mm_storeu_si128(nz.as_mut_ptr().add(n) as *mut __m128i, _mm_add_epi16(base, idx));
            n += mask.count_ones() as usize;
            base = _mm_add_epi16(base, eight);
        }
    }
    n
}

#[cfg(not(target_arch = "aarch64"))]
fn find_nnz_base(s: &[u8], nz: &mut [u16; NZ_LEN]) -> usize {
    let mut n = 0;
    for q in 0..s.len() / 4 {
        nz[n] = q as u16;
        n += (s[4 * q..4 * q + 4] != [0; 4]) as usize;
    }
    n
}

/// L1 over the listed non-zero blocks only (ARM, dotprod): per block, its 4
/// activations in every lane and one `sdot` per 4 outputs; 4 blocks per step
/// into 16 independent sums. Exact.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
fn l1_sparse_base<const N: usize>(s: &[u8], blocks: &[i8], nz: &[u16]) -> [i32; N] {
    use std::arch::aarch64::*;
    // One pass over the listed blocks: the block's 4 activations in every lane
    // and one `sdot` per 4 outputs (N / 4 vectors); blocks alternate between
    // sets (4 at N = 16, 2 at N = 32: 16 accumulators).
    let (v_n, sets) = (N / 4, 16 / (N / 4));
    let mut z = [0i32; N];
    // Indices come from `find_nnz` over `s`; clamping them keeps every read in bounds.
    let last = (s.len() / 4).min(blocks.len() / (4 * N)).checked_sub(1).expect("empty L1 input");
    // SAFETY: NEON and dotprod are enabled; every block index is clamped to
    // `last`, so its 4 inputs and 4N weight bytes are inside `s` and `blocks`.
    unsafe {
        let mut a = [[vdupq_n_s32(0); 8]; 4];
        let step = |set: &mut [int32x4_t; 8], q: u16| {
            let q = (q as usize).min(last);
            let x = vreinterpretq_s8_u32(vld1q_dup_u32(s.as_ptr().add(4 * q) as *const u32));
            let w = blocks.as_ptr().add(q * 4 * N);
            for (v, acc) in set.iter_mut().enumerate().take(v_n) {
                *acc = vdotq_s32(*acc, vld1q_s8(w.add(16 * v)), x);
            }
        };
        let chunks = nz.chunks_exact(sets);
        let rest = chunks.remainder();
        for c in chunks {
            for (set, &q) in a.iter_mut().zip(c) {
                step(set, q);
            }
        }
        for (set, &q) in a.iter_mut().zip(rest) {
            step(set, q);
        }
        for v in 0..v_n {
            let mut r = a[0][v];
            for set in a.iter().take(sets).skip(1) {
                r = vaddq_s32(r, set[v]);
            }
            vst1q_s32(z.as_mut_ptr().add(4 * v), r);
        }
    }
    z
}

/// L1 over the listed non-zero blocks only (x86, AVX-512 VNNI): a block's
/// weights for all 16 outputs are one 64-byte line, so each block is one
/// load and one `vpdpbusd`, and only the lines of non-zero blocks are read
/// (the dense kernel streams all 16 KB of the bucket's weights). 8 blocks per
/// step into independent sums hide the latency. Exact.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
fn l1_sparse_avx512<const N: usize>(s: &[u8], blocks: &[i8], nz: &[u16]) -> [i32; N] {
    use std::arch::x86_64::*;
    // One pass over the listed blocks: per block one broadcast and one 64-byte
    // load + `vpdpbusd` per 16 outputs; blocks alternate between sets (8 sets
    // of 1 at N = 16, 4 of 2 at N = 32).
    let (c_n, u_n) = (N / 16, 8 / (N / 16));
    let mut z = [0i32; N];
    // Indices come from `find_nnz` over `s`; clamping them keeps every read in bounds.
    let last = (s.len() / 4).min(blocks.len() / (4 * N)).checked_sub(1).expect("empty L1 input");
    // SAFETY: AVX-512 VNNI is enabled; every block index is clamped to `last`,
    // so its 4 inputs and 4N weight bytes are inside `s` and `blocks`.
    unsafe {
        let mut a = [[_mm512_setzero_si512(); 2]; 8];
        let step = |set: &mut [__m512i; 2], q: u16| {
            let q = (q as usize).min(last);
            let x = _mm512_set1_epi32(std::ptr::read_unaligned(s.as_ptr().add(4 * q) as *const i32));
            let w = blocks.as_ptr().add(q * 4 * N);
            for (c, acc) in set.iter_mut().enumerate().take(c_n) {
                *acc = _mm512_dpbusd_epi32(*acc, x, _mm512_loadu_si512(w.add(64 * c) as *const _));
            }
        };
        let chunks = nz.chunks_exact(u_n);
        let rest = chunks.remainder();
        for c in chunks {
            for (set, &q) in a.iter_mut().zip(c) {
                step(set, q);
            }
        }
        for (set, &q) in a.iter_mut().zip(rest) {
            step(set, q);
        }
        for c in 0..c_n {
            let mut r = a[0][c];
            for set in a.iter().take(u_n).skip(1) {
                r = _mm512_add_epi32(r, set[c]);
            }
            _mm512_storeu_si512(z.as_mut_ptr().add(16 * c) as *mut _, r);
        }
    }
    z
}

/// L1 over the listed non-zero blocks only (x86, AVX2): per block
/// `vpmaddubsw` + `vpmaddwd` for 8 outputs per register; 4 blocks per step
/// into independent sums. Exact.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn l1_sparse_avx2<const N: usize>(s: &[u8], blocks: &[i8], nz: &[u16]) -> [i32; N] {
    use std::arch::x86_64::*;
    // One pass over the listed blocks: `vpmaddubsw` + `vpmaddwd`, 8 outputs
    // per register (N / 8); blocks alternate between sets (4 at N = 16, 2 at N = 32).
    let (r_n, sets) = (N / 8, 8 / (N / 8));
    let mut z = [0i32; N];
    // Indices come from `find_nnz` over `s`; clamping them keeps every read in bounds.
    let last = (s.len() / 4).min(blocks.len() / (4 * N)).checked_sub(1).expect("empty L1 input");
    // SAFETY: AVX2 is enabled; every block index is clamped to `last`, so its
    // 4 inputs and 4N weight bytes are inside `s` and `blocks`.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut a = [[_mm256_setzero_si256(); 4]; 4];
        let step = |set: &mut [__m256i; 4], q: u16| {
            let q = (q as usize).min(last);
            let x = _mm256_set1_epi32(std::ptr::read_unaligned(s.as_ptr().add(4 * q) as *const i32));
            let w = blocks.as_ptr().add(q * 4 * N);
            for (r, acc) in set.iter_mut().enumerate().take(r_n) {
                let p = _mm256_maddubs_epi16(x, _mm256_loadu_si256(w.add(32 * r) as *const __m256i));
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(p, ones));
            }
        };
        let chunks = nz.chunks_exact(sets);
        let rest = chunks.remainder();
        for c in chunks {
            for (set, &q) in a.iter_mut().zip(c) {
                step(set, q);
            }
        }
        for (set, &q) in a.iter_mut().zip(rest) {
            step(set, q);
        }
        for r in 0..r_n {
            let mut v = a[0][r];
            for set in a.iter().take(sets).skip(1) {
                v = _mm256_add_epi32(v, set[r]);
            }
            _mm256_storeu_si256(z.as_mut_ptr().add(8 * r) as *mut __m256i, v);
        }
    }
    z
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
fn l1_sparse16(s: &[u8], blocks: &[i8], nz: &[u16], stride: usize, off: usize) -> [i32; 16] {
    let mut z = [0i32; 16];
    for &q in nz {
        let q = q as usize;
        for j in 0..16 {
            for k in 0..4 {
                z[j] += s[4 * q + k] as i32 * blocks[q * stride + off + j * 4 + k] as i32;
            }
        }
    }
    z
}

/// ARM: the pairwise products and L1 in one pass, 16 inputs at a time, so the
/// products (arithmetic) overlap L1's weight loads. Per 16: x = clamp(a, 0,
/// 255) << 6 (a saturating shift, then a cap) and y = min(b, 255); `sqrdmulh` gives (2·x·y + 2^15) >> 16 = (a·b + 256) >> 9
/// (a negative y gives a negative product, which the unsigned narrowing
/// saturates to 0, as clamping y would). Exact; same sums as `l1_sums`.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn l1_fused_neon<const H: usize, const X: bool>(acc: &Accumulator, xa: *const XAcc, stm: usize, blocks: &[i8]) -> [i32; 16] {
    use std::arch::aarch64::*;
    let half = H / 2;
    let mut z = [0i32; 16];
    assert!(blocks.len() >= H * 16 && half.is_multiple_of(16));
    // SAFETY: NEON and dotprod are enabled; each perspective's row holds H
    // i16 (16-element reads at g·16 and half + g·16 stay below H) and
    // `blocks` holds H · L1 bytes (256-byte reads at (k·half + 16g) · L1).
    unsafe {
        let top = vdupq_n_s16(QA as i16);
        let cap = vdupq_n_u16((QA as u16) << 6);
        let mut a = [vdupq_n_s32(0); 16];
        for (k, persp) in [stm, stm ^ 1].into_iter().enumerate() {
            let v = acc.v[persp].as_ptr();
            let xv = if X { (*xa).v[persp].as_ptr() } else { v };
            let ld = |i: usize| if X { vaddq_s16(vld1q_s16(v.add(i)), vld1q_s16(xv.add(i))) } else { vld1q_s16(v.add(i)) };
            for g in 0..half / 16 {
                // Saturating unsigned shift: negative -> 0, then cap at 255 << 6.
                let x0 = vreinterpretq_s16_u16(vminq_u16(vqshluq_n_s16::<6>(ld(16 * g)), cap));
                let x1 = vreinterpretq_s16_u16(vminq_u16(vqshluq_n_s16::<6>(ld(16 * g + 8)), cap));
                let y0 = vminq_s16(ld(half + 16 * g), top);
                let y1 = vminq_s16(ld(half + 16 * g + 8), top);
                let p = vqmovun_high_s16(vqmovun_s16(vqrdmulhq_s16(x0, y0)), vqrdmulhq_s16(x1, y1));
                let x = vreinterpretq_s8_u8(p);
                let w = blocks.as_ptr().add((k * half + 16 * g) * 16);
                let w0 = vld1q_s8_x4(w);
                let w1 = vld1q_s8_x4(w.add(64));
                let w2 = vld1q_s8_x4(w.add(128));
                let w3 = vld1q_s8_x4(w.add(192));
                a[0] = vdotq_laneq_s32::<0>(a[0], w0.0, x);
                a[1] = vdotq_laneq_s32::<0>(a[1], w0.1, x);
                a[2] = vdotq_laneq_s32::<0>(a[2], w0.2, x);
                a[3] = vdotq_laneq_s32::<0>(a[3], w0.3, x);
                a[4] = vdotq_laneq_s32::<1>(a[4], w1.0, x);
                a[5] = vdotq_laneq_s32::<1>(a[5], w1.1, x);
                a[6] = vdotq_laneq_s32::<1>(a[6], w1.2, x);
                a[7] = vdotq_laneq_s32::<1>(a[7], w1.3, x);
                a[8] = vdotq_laneq_s32::<2>(a[8], w2.0, x);
                a[9] = vdotq_laneq_s32::<2>(a[9], w2.1, x);
                a[10] = vdotq_laneq_s32::<2>(a[10], w2.2, x);
                a[11] = vdotq_laneq_s32::<2>(a[11], w2.3, x);
                a[12] = vdotq_laneq_s32::<3>(a[12], w3.0, x);
                a[13] = vdotq_laneq_s32::<3>(a[13], w3.1, x);
                a[14] = vdotq_laneq_s32::<3>(a[14], w3.2, x);
                a[15] = vdotq_laneq_s32::<3>(a[15], w3.3, x);
            }
        }
        for v in 0..4 {
            let r = vaddq_s32(vaddq_s32(a[v], a[4 + v]), vaddq_s32(a[8 + v], a[12 + v]));
            vst1q_s32(z.as_mut_ptr().add(4 * v), r);
        }
    }
    z
}

/// The pairwise products of both perspectives (side to move first), AVX2:
/// x = clamp(a, 0, 255) << 6, y = min(b, 255); the rounded high product is
/// (x·y + 2^14) >> 15 = (a·b + 256) >> 9, and a negative y gives a product
/// of at most 0 that the unsigned packing saturates to 0, as clamping y
/// would. Exact.
///
/// AVX-512: the same operations on 64 products per step. (Left to itself
/// the compiler turned the AVX2 version into 512-bit `vpmovwb` stores, slow
/// on Intel: 97 ns for H = 1024 on the laptop's Tiger Lake.)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
fn pairwise_avx512<const H: usize, const X: bool>(acc: &Accumulator, xa: *const XAcc, stm: usize, s: &mut [u8; H]) {
    use std::arch::x86_64::*;
    let half = H / 2;
    assert!(half.is_multiple_of(64));
    // SAFETY: AVX-512 BW is enabled; reads stay inside each H-long row
    // (g·64 + 32 + 32 <= half, and half + the same), writes inside `s`
    // (k·half + g·64 + 64 <= H).
    unsafe {
        let zero = _mm512_setzero_si512();
        let top = _mm512_set1_epi16(QA as i16);
        // packus works per 128-bit lane: its qwords come out a0 b0 a1 b1 a2
        // b2 a3 b3 (8 products each); this puts them back in order.
        let order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        for (k, persp) in [stm, stm ^ 1].into_iter().enumerate() {
            let v = acc.v[persp].as_ptr();
            let xv = if X { (*xa).v[persp].as_ptr() } else { v };
            for g in 0..half / 64 {
                let ld = |i: usize| {
                    let a = _mm512_loadu_si512(v.add(i) as *const _);
                    if X { _mm512_add_epi16(a, _mm512_loadu_si512(xv.add(i) as *const _)) } else { a }
                };
                let x0 = _mm512_slli_epi16::<6>(_mm512_min_epi16(_mm512_max_epi16(ld(64 * g), zero), top));
                let x1 = _mm512_slli_epi16::<6>(_mm512_min_epi16(_mm512_max_epi16(ld(64 * g + 32), zero), top));
                let y0 = _mm512_min_epi16(ld(half + 64 * g), top);
                let y1 = _mm512_min_epi16(ld(half + 64 * g + 32), top);
                let p = _mm512_packus_epi16(_mm512_mulhrs_epi16(x0, y0), _mm512_mulhrs_epi16(x1, y1));
                let p = _mm512_permutexvar_epi64(order, p);
                _mm512_storeu_si512(s.as_mut_ptr().add(k * half + 64 * g) as *mut _, p);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn pairwise_avx2<const H: usize, const X: bool>(acc: &Accumulator, xa: *const XAcc, stm: usize, s: &mut [u8; H]) {
    use std::arch::x86_64::*;
    let half = H / 2;
    assert!(half.is_multiple_of(32));
    // SAFETY: AVX2 is enabled; reads stay inside each H-long row (g·32 + 16
    // + 16 <= half, and half + the same), writes inside `s` (k·half + g·32 + 32 <= H).
    unsafe {
        let zero = _mm256_setzero_si256();
        let top = _mm256_set1_epi16(QA as i16);
        for (k, persp) in [stm, stm ^ 1].into_iter().enumerate() {
            let v = acc.v[persp].as_ptr();
            let xv = if X { (*xa).v[persp].as_ptr() } else { v };
            for g in 0..half / 32 {
                let ld = |i: usize| {
                    let a = _mm256_loadu_si256(v.add(i) as *const __m256i);
                    if X { _mm256_add_epi16(a, _mm256_loadu_si256(xv.add(i) as *const __m256i)) } else { a }
                };
                let x0 = _mm256_slli_epi16::<6>(_mm256_min_epi16(_mm256_max_epi16(ld(32 * g), zero), top));
                let x1 = _mm256_slli_epi16::<6>(_mm256_min_epi16(_mm256_max_epi16(ld(32 * g + 16), zero), top));
                let y0 = _mm256_min_epi16(ld(half + 32 * g), top);
                let y1 = _mm256_min_epi16(ld(half + 32 * g + 16), top);
                let p = _mm256_packus_epi16(_mm256_mulhrs_epi16(x0, y0), _mm256_mulhrs_epi16(x1, y1));
                // packus works per 128-bit lane: restore the element order.
                let p = _mm256_permute4x64_epi64::<0b11_01_10_00>(p);
                _mm256_storeu_si256(s.as_mut_ptr().add(k * half + 32 * g) as *mut __m256i, p);
            }
        }
    }
}

/// The pairwise products of both perspectives (side to move first), rounded,
/// in 16-bit lanes: 255 · 255 + 256 < 65536, so the unsigned sum is exact.
#[inline(always)]
fn pairwise_base<const H: usize, const X: bool>(acc: &Accumulator, xa: *const XAcc, stm: usize, s: &mut [u8; H]) {
    let half = H / 2;
    for (k, persp) in [stm, stm ^ 1].into_iter().enumerate() {
        let v = arr::<H>(&acc.v[persp]);
        // SAFETY: `xa` is a valid XAcc whenever X is set.
        let xv = if X { arr::<H>(unsafe { &(*xa).v[persp] }) } else { v };
        let ld = |i: usize| if X { v[i].wrapping_add(xv[i]) } else { v[i] };
        let out = &mut s[k * half..(k + 1) * half];
        for i in 0..half {
            let x = ld(i).clamp(0, QA as i16) as u16;
            let y = ld(i + half).clamp(0, QA as i16) as u16;
            out[i] = ((x * y + 256) >> 9) as u8;
        }
    }
}

/// L1's activation, L2 and the output, in NEON registers: the same operations
/// in the same order as the portable version below (multiply, then add: no
/// fused multiply-add; the output summed as a tree).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn layered_tail_base<const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    use std::arch::aarch64::*;
    let l1b: &[f32; N] = l.l1_b[b * N..(b + 1) * N].try_into().unwrap();
    let l1s: &[f32; N] = l.l1_s[b * N..(b + 1) * N].try_into().unwrap();
    let l2b: &[f32; L2] = l.l2_b[b * L2..(b + 1) * L2].try_into().unwrap();
    let l2wt: &[f32] = &l.l2_wt[b * N * L2..(b + 1) * N * L2];
    let l3w: &[f32; L2] = l.l3_w[b * L2..(b + 1) * L2].try_into().unwrap();
    // SAFETY: NEON is always present on aarch64; every read is inside the
    // arrays above (N and L2 = 32 floats; `l2wt` holds N · L2).
    unsafe {
        let (f0, f1) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0));
        let mut h1 = [0f32; N];
        for v in 0..N / 4 {
            let zf = vcvtq_f32_s32(vld1q_s32(z.as_ptr().add(4 * v)));
            let c = vaddq_f32(vmulq_f32(zf, vld1q_f32(l1s.as_ptr().add(4 * v))), vld1q_f32(l1b.as_ptr().add(4 * v)));
            let c = vminq_f32(vmaxq_f32(c, f0), f1);
            vst1q_f32(h1.as_mut_ptr().add(4 * v), vmulq_f32(c, c));
        }
        let mut z2 = [f0; L2 / 4];
        for (v, r) in z2.iter_mut().enumerate() {
            *r = vld1q_f32(l2b.as_ptr().add(4 * v));
        }
        for (j, &hj) in h1.iter().enumerate() {
            let row = l2wt.as_ptr().add(j * L2);
            for (v, r) in z2.iter_mut().enumerate() {
                *r = vaddq_f32(*r, vmulq_n_f32(vld1q_f32(row.add(4 * v)), hj));
            }
        }
        let mut t = [f0; L2 / 4];
        for v in 0..L2 / 4 {
            let c = vminq_f32(vmaxq_f32(z2[v], f0), f1);
            t[v] = vmulq_f32(vmulq_f32(c, c), vld1q_f32(l3w.as_ptr().add(4 * v)));
        }
        // Tree: lanes k and k + 16, then k + 8, k + 4, k + 2, k + 1.
        let u = [vaddq_f32(t[0], t[4]), vaddq_f32(t[1], t[5]), vaddq_f32(t[2], t[6]), vaddq_f32(t[3], t[7])];
        let u = [vaddq_f32(u[0], u[2]), vaddq_f32(u[1], u[3])];
        let u = vaddq_f32(u[0], u[1]);
        let u = vadd_f32(vget_low_f32(u), vget_high_f32(u));
        let sum = vget_lane_f32::<0>(u) + vget_lane_f32::<1>(u);
        ((l.l3_b[b] + sum) * SCALE as f32) as i32
    }
}

/// L1's activation, L2 and the output in AVX registers: the same operations in
/// the same order as the portable version below (multiply, then add: no fused
/// multiply-add; the output summed as a tree).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn layered_tail_avx2<const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    use std::arch::x86_64::*;
    let l1b: &[f32; N] = l.l1_b[b * N..(b + 1) * N].try_into().unwrap();
    let l1s: &[f32; N] = l.l1_s[b * N..(b + 1) * N].try_into().unwrap();
    let l2b: &[f32; L2] = l.l2_b[b * L2..(b + 1) * L2].try_into().unwrap();
    let l2wt: &[f32] = &l.l2_wt[b * N * L2..(b + 1) * N * L2];
    let l3w: &[f32; L2] = l.l3_w[b * L2..(b + 1) * L2].try_into().unwrap();
    // SAFETY: AVX2 is enabled; every read is inside the fixed-size arrays
    // above (N and L2 = 32 floats; `l2wt` holds N · L2).
    unsafe {
        let (f0, f1) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let mut h1 = [0f32; N];
        for v in 0..N / 8 {
            let zf = _mm256_cvtepi32_ps(_mm256_loadu_si256(z.as_ptr().add(8 * v) as *const __m256i));
            let c = _mm256_add_ps(_mm256_mul_ps(zf, _mm256_loadu_ps(l1s.as_ptr().add(8 * v))), _mm256_loadu_ps(l1b.as_ptr().add(8 * v)));
            let c = _mm256_min_ps(_mm256_max_ps(c, f0), f1);
            _mm256_storeu_ps(h1.as_mut_ptr().add(8 * v), _mm256_mul_ps(c, c));
        }
        let mut z2 = [f0; L2 / 8];
        for (v, r) in z2.iter_mut().enumerate() {
            *r = _mm256_loadu_ps(l2b.as_ptr().add(8 * v));
        }
        for (j, &hj) in h1.iter().enumerate() {
            let row = l2wt.as_ptr().add(j * L2);
            let hv = _mm256_set1_ps(hj);
            for (v, r) in z2.iter_mut().enumerate() {
                *r = _mm256_add_ps(*r, _mm256_mul_ps(hv, _mm256_loadu_ps(row.add(8 * v))));
            }
        }
        let mut t = [f0; L2 / 8];
        for v in 0..L2 / 8 {
            let c = _mm256_min_ps(_mm256_max_ps(z2[v], f0), f1);
            t[v] = _mm256_mul_ps(_mm256_mul_ps(c, c), _mm256_loadu_ps(l3w.as_ptr().add(8 * v)));
        }
        // Tree: lanes k and k + 16, then k + 8, k + 4, k + 2, k + 1.
        let u = _mm256_add_ps(_mm256_add_ps(t[0], t[2]), _mm256_add_ps(t[1], t[3]));
        let x = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps::<1>(u));
        let x = _mm_add_ps(x, _mm_movehl_ps(x, x));
        let x = _mm_add_ss(x, _mm_shuffle_ps::<1>(x, x));
        ((l.l3_b[b] + _mm_cvtss_f32(x)) * SCALE as f32) as i32
    }
}

/// L1's activation, L2 and the output.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn layered_tail_base<const N: usize>(l: &Layers, z: &[i32; N], b: usize) -> i32 {
    let mut h1 = [0f32; N];
    for (j, h) in h1.iter_mut().enumerate() {
        let c = (z[j] as f32 * l.l1_s[b * N + j] + l.l1_b[b * N + j]).clamp(0.0, 1.0);
        *h = c * c;
    }
    // L2 over all 32 outputs at once (vector lanes); each output still sums
    // bias + h1[0]·w + h1[1]·w + ... in that order, as the trainer does.
    let mut z2: [f32; L2] = l.l2_b[b * L2..(b + 1) * L2].try_into().unwrap();
    for (j, &hj) in h1.iter().enumerate() {
        let row: &[f32; L2] = l.l2_wt[(b * N + j) * L2..(b * N + j + 1) * L2].try_into().unwrap();
        for k in 0..L2 {
            z2[k] += hj * row[k];
        }
    }
    let w3: &[f32; L2] = l.l3_w[b * L2..(b + 1) * L2].try_into().unwrap();
    let mut t = [0f32; L2];
    for k in 0..L2 {
        let c = z2[k].clamp(0.0, 1.0);
        t[k] = c * c * w3[k];
    }
    // Summed as a tree (halves added lane by lane), which vectorizes; the
    // trainer's reference model (train/ironrook.py) sums in the same order.
    let mut w = L2 / 2;
    while w >= 1 {
        for k in 0..w {
            t[k] += t[k + w];
        }
        w /= 2;
    }
    ((l.l3_b[b] + t[0]) * SCALE as f32) as i32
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

/// `ironrook evalbench <net> <check file>`: times each stage of the
/// evaluation over the check file's positions (ns per evaluation).
pub fn evalbench(net_path: &str, check_path: &str) {
    use std::hint::black_box;
    use std::time::Instant;
    crate::attacks::init();
    let net = Network::load(net_path).expect("net");
    let text = std::fs::read_to_string(check_path).expect("check file");
    let mut items = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let fen = line.rsplit_once(';').map_or(line, |x| x.0);
        let pos = Position::from_fen(fen).expect("FEN");
        let mut acc = Box::new(Accumulator::default());
        net.refresh(&pos, &mut acc);
        items.push((pos, acc));
    }
    match (&net.layers, net.hidden) {
        (Some(_), 512) => evalbench_sparsity::<512>(&items),
        (Some(_), 1024) => evalbench_sparsity::<1024>(&items),
        _ => {}
    }
    // A handful of positions, so everything stays in cache as in a search
    // (the accumulator was just updated there).
    items.truncate(std::env::var("EVALBENCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(8));
    let n = items.len();
    let reps = 4_000_000 / n.max(1) + 1;
    let time = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        t.elapsed().as_nanos() as f64 / (reps * n) as f64
    };
    let full = time(&mut || {
        for (pos, acc) in &items {
            black_box(net.evaluate(black_box(acc), pos));
        }
    });
    println!("{}: {} positions, full evaluation {:.1} ns", net.describe(), n, full);
    let Some(l) = &net.layers else { return };
    match net.hidden {
        512 if l.l1 == 16 => evalbench_stages::<512, 16>(l, &items, net.buckets, &time),
        512 => evalbench_stages::<512, 32>(l, &items, net.buckets, &time),
        1024 if l.l1 == 16 => evalbench_stages::<1024, 16>(l, &items, net.buckets, &time),
        1024 => evalbench_stages::<1024, 32>(l, &items, net.buckets, &time),
        _ => {}
    }

}

/// How sparse the 4-input blocks would be if the hidden neurons were
/// reordered by how often their pairwise product is non-zero.
fn evalbench_sparsity<const H: usize>(items: &[(Position, Box<Accumulator>)]) {
    let all_items = items;
    let mut freq = vec![0usize; H / 2];
    let mut all = Vec::new();
    for (pos, acc) in all_items {
        let mut s = [0u8; H];
        run_isa!(V => pairwise::<V, H, false>(acc, std::ptr::null(), pos.stm, &mut s));
        for p in 0..H / 2 {
            freq[p] += (s[p] != 0) as usize + (s[H / 2 + p] != 0) as usize;
        }
        all.push(s);
    }
    let mut order: Vec<usize> = (0..H / 2).collect();
    order.sort_by_key(|&p| freq[p]);
    let blocks = |perm: &[usize]| {
        let mut nz = 0;
        for s in &all {
            for half in [0, H / 2] {
                for q in 0..H / 8 {
                    nz += (0..4).any(|k| s[half + perm[4 * q + k]] != 0) as usize;
                }
            }
        }
        100.0 * nz as f64 / (all.len() * H / 4) as f64
    };
    let ident: Vec<usize> = (0..H / 2).collect();
    let dead = freq.iter().filter(|&&f| f == 0).count();
    let mut fs: Vec<f64> = freq.iter().map(|&f| f as f64 / (2 * all.len()) as f64).collect();
    fs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "non-zero 4-blocks: {:.0}% as stored, {:.0}% sorted by activity; {} never active; activity deciles {:?}",
        blocks(&ident),
        blocks(&order),
        dead,
        (0..=10).map(|d| (100.0 * fs[(d * (fs.len() - 1)) / 10]).round() as i32).collect::<Vec<_>>()
    );
}

/// Times the stages of a layered evaluation separately (no threat inputs).
fn evalbench_stages<const H: usize, const N: usize>(
    l: &Layers,
    items: &[(Position, Box<Accumulator>)],
    buckets: usize,
    time: &dyn Fn(&mut dyn FnMut()) -> f64,
) {
    use std::hint::black_box;
    let n = items.len();
    let mut ss = vec![[0u8; H]; n];
    let pw = time(&mut || {
        for ((pos, acc), s) in items.iter().zip(ss.iter_mut()) {
            run_isa!(V => pairwise::<V, H, false>(black_box(acc), std::ptr::null(), pos.stm, s));
            black_box(&*s);
        }
    });
    let bs: Vec<usize> = items.iter().map(|(p, _)| bucket(p.occ().count_ones(), buckets)).collect();
    let mut zs = vec![[0i32; N]; n];
    let l1t = time(&mut || {
        for ((s, &b), z) in ss.iter().zip(&bs).zip(zs.iter_mut()) {
            *z = run_isa!(V => l1_sums::<V, N>(black_box(&s[..]), &l.l1_blocks[b * H * N..(b + 1) * H * N], H));
            black_box(&*z);
        }
    });
    let tail = time(&mut || {
        for (z, &b) in zs.iter().zip(&bs) {
            black_box(match &l.int {
                Some(ints) => run_isa!(V => layered_tail_int::<V, N>(ints, black_box(z), b)),
                None if l.dual => layered_tail_dual::<N>(l, black_box(z), b),
                None => run_isa!(V => layered_tail::<V, N>(l, black_box(z), b)),
            });
        }
    });
    let nnz: usize = ss.iter().map(|s| (0..H / 4).filter(|&q| s[4 * q..4 * q + 4] != [0; 4]).count()).sum();
    let nzb: usize = ss.iter().map(|s| s[..H].iter().filter(|&&x| x != 0).count()).sum();
    println!(
        "pairwise {:.1} ns, L1 {:.1} ns, L2+out {:.1} ns; non-zero: {:.0}% of 4-blocks, {:.0}% of inputs",
        pw,
        l1t,
        tail,
        100.0 * nnz as f64 / (n * H / 4) as f64,
        100.0 * nzb as f64 / (n * H) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{MoveList, generate_all};

    /// Four king buckets on the mirrored half: a1-b1, c1-d1, rank 2, ranks 3-8.
    /// Runs `$e` for every instruction set this processor has kernels for.
    macro_rules! each_isa {
        ($v:ident => $e:expr) => {{
            #[allow(unused_unsafe)]
            // SAFETY: each set only where the processor has it.
            unsafe {
                {
                    const $v: u8 = isa::BASE;
                    $e;
                }
                if isa::layers() >= isa::AVX2 {
                    const $v: u8 = isa::AVX2;
                    $e;
                }
                if isa::layers() == isa::AVX512 {
                    const $v: u8 = isa::AVX512;
                    $e;
                }
            }
        }};
    }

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
            per_band: 0,
            layout,
            ft_w: v(kbuckets * INPUTS * hidden).into(),
            ft_w8: Vec::new().into(),
            x: Default::default(),
            x_w: Vec::new().into(),
            ft_b: v(hidden),
            out_w: v(buckets * 2 * hidden),
            out_b: v(buckets),
            layers: None,
            mat: Vec::new(),
            id: next_net_id(),
        })
    }

    /// The same net with its feature weights in 8 bits (version 5).
    fn to_8bit(mut net: Box<Network>) -> Box<Network> {
        let w8 = net.ft_w.iter().map(|&w| w.clamp(-127, 127) as i8).collect::<Vec<i8>>();
        net.ft_w8 = w8.into();
        net.ft_w = Vec::new().into();
        net
    }

    /// The folded material table gives what the piece-square inputs' own values
    /// sum to, and both colours get the same score.
    #[test]
    fn material_output_matches_inputs() {
        crate::attacks::init();
        const B: usize = 8;
        for mirror in [false, true] {
            let mut net = random_net_with(5, 256, B, mirror, 1, [0; 64]);
            let w: Vec<i32> = (0..INPUTS * B).map(|i| (i as i32).wrapping_mul(7919) % 40_001 - 20_000).collect();
            net.mat = fold_mat(&w, B, mirror);
            for fen in crate::bench::POSITIONS {
                let pos = Position::from_fen(fen).unwrap();
                let b = bucket(pos.occ().count_ones(), B);
                let view = |persp: usize| -> i32 {
                    let (mut psq, mut rows) = (Vec::new(), Vec::new());
                    inputs_of(&pos, &net.layout, mirror, net.per_band, &net.x, persp, &mut psq, &mut rows);
                    psq.iter().map(|&f| w[f as usize * B + b]).sum()
                };
                assert_eq!(net.material(&pos, b), (view(pos.stm) - view(pos.stm ^ 1)) / 64, "{fen}");
            }
        }
    }

    /// A version 5 file with a direct and a material output, all other weights
    /// zero: the score is the L1 biases times the direct weights (the last
    /// biases are past where the activations clip) plus the material.
    #[test]
    fn direct_output_is_unclipped() {
        crate::attacks::init();
        direct_output_adds_up(false);
        direct_output_adds_up(true);
    }

    fn direct_output_adds_up(dual: bool) {
        const H: usize = 256;
        const B: usize = 8;
        const L1: usize = 16;
        let (l2_in, l3_in) = if dual { (2 * L1, 2 * L1 + 2 * L2) } else { (L1, L2) };
        let mut f = b"HDXN".to_vec();
        for w in [5, H as u32, B as u32, 0, 1] {
            f.extend(w.to_le_bytes());
        }
        f.extend([0u8; 64]);
        for w in [L1 as u32, L2 as u32, V5_L1S | V5_MAT | V5_DIRECT | if dual { V5_DUAL } else { 0 }, 0] {
            f.extend(w.to_le_bytes());
        }
        f.extend(vec![0u8; 2 * (INPUTS * H + H) + B * L1 * H]);
        let mut floats = |v: Vec<f32>| v.iter().for_each(|x| f.extend(x.to_le_bytes()));
        let bias: Vec<f32> = (0..B * L1).map(|i| (i % L1) as f32 * 0.25).collect();
        let direct: Vec<f32> = (0..B * L1).map(|i| if i % 2 == 0 { 0.5 } else { -0.125 } * (1 + i / L1) as f32).collect();
        floats(bias.clone());
        floats(vec![1.0; B * L1]);
        floats(vec![0.0; B * L2 * l2_in + B * L2 + B * l3_in + B]);
        floats(direct.clone());
        // Own queens are worth 10 pawns, theirs minus 10, in 1/32 centipawns.
        for i in 0..INPUTS * B {
            let v: i32 = match i / B / 64 {
                4 => 32_000,
                10 => -32_000,
                _ => 0,
            };
            f.extend(v.to_le_bytes());
        }
        let net = Network::from_bytes(&f).unwrap();
        for fen in ["rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"] {
            let pos = Position::from_fen(fen).unwrap();
            let b = bucket(pos.occ().count_ones(), B);
            // Dual heads also add the last output itself.
            let own = if dual { bias[b * L1 + L1 - 1] * 400.0 } else { 0.0 };
            let want: f32 = (0..L1).map(|j| bias[b * L1 + j] * direct[b * L1 + j]).sum::<f32>() * 400.0 + own;
            let mut acc = Accumulator::default();
            net.refresh(&pos, &mut acc);
            assert_eq!(net.evaluate(&acc, &pos), want as i32 + if pos.stm == WHITE { 1000 } else { -1000 }, "{fen}, dual {dual}");
        }
    }

    /// Material bands: the bands' limits, each side reading the other's
    /// material, and a net file whose king buckets come once per band.
    #[test]
    fn material_bands_pick_the_opponents_band() {
        crate::attacks::init();
        const H: usize = 256;
        const B: usize = 8;
        // White: king alone, a rook, queen and rook, everything. Black: a minor.
        for (white, want) in [("4K3", 0), ("R3K3", 0), ("RN2K3", 1), ("R2QK3", 2), ("RNBQK2R", 3)] {
            let gap = 8 - white.chars().map(|c| c.to_digit(10).unwrap_or(1)).sum::<u32>();
            let row = if gap > 0 { format!("{white}{gap}") } else { white.to_string() };
            let pos = Position::from_fen(&format!("2n1k3/8/8/8/8/8/8/{row} w - - 0 1")).unwrap();
            assert_eq!(band(&pos.pieces, &pos.colors, BLACK), want, "{white}");
            assert_eq!(band(&pos.pieces, &pos.colors, WHITE), 0);
        }
        let layout: [u8; 64] = std::array::from_fn(|sq| (sq / 8 / 4) as u8);
        let file = |buckets: u32, flags: u32| {
            let rows = crate::threats::Layout::new(flags & V5_THREATS != 0, false, false).rows;
            let mut f = b"HDXN".to_vec();
            for w in [5, H as u32, B as u32, 1, buckets] {
                f.extend(w.to_le_bytes());
            }
            f.extend(layout);
            for w in [16, L2 as u32, flags, 0] {
                f.extend(w.to_le_bytes());
            }
            f.extend(vec![0u8; 2 * (buckets as usize * INPUTS * H + H) + rows * H + B * 16 * H + 4 * B * (16 + L2 * 16 + L2 + L2 + 1)]);
            f
        };
        let net = Network::from_bytes(&file(8, V5_THREATS | V5_BANDS)).unwrap();
        assert_eq!((net.kbuckets, net.per_band), (8, 2));
        // Black's king on its last rank is in bucket 0, white's in the opponent's half in bucket 1.
        let pos = Position::from_fen("3qkr2/8/8/3K4/8/8/8/R2Q4 w - - 0 1").unwrap();
        for (persp, bucket) in [(WHITE, 1), (BLACK, 0)] {
            let o = net.orient_of(&pos.pieces, &pos.colors, persp);
            assert_eq!(o.base as usize / INPUTS, 2 * 2 + bucket);
            let (mut psq, mut rows) = (Vec::new(), Vec::new());
            inputs_of(&pos, &net.layout, net.mirror, net.per_band, &net.x, persp, &mut psq, &mut rows);
            assert!(psq.iter().all(|&f| f as usize / INPUTS == 2 * 2 + bucket));
        }
        // Without the extra inputs, or with buckets that are not in sets of four: refused.
        assert!(Network::from_bytes(&file(8, V5_BANDS)).is_err());
        assert!(Network::from_bytes(&file(6, V5_THREATS | V5_BANDS)).is_err());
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
        fn walk(net: &Network, pos: &Position, acc: &Accumulator, depth: u32, cache: &mut RefreshCache) {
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
                    net.refresh_cached(&child, cache, &mut child_acc);
                } else {
                    net.apply(acc, &Dirty::of_move(pos, m), &mut child_acc);
                }
                walk(net, &child, &child_acc, depth - 1, cache);
            }
        }
        let nets = [
            random_net(0x1234_5678, 256, 8),
            random_net(0x1234_5679, 512, 8),
            random_net_with(7, 256, 8, true, 1, [0; 64]),
            random_net_with(8, 256, 8, true, 4, test_layout()),
            random_net_with(9, 512, 1, false, 4, test_layout()),
            to_8bit(random_net_with(10, 1024, 8, true, 4, test_layout())),
            to_8bit(random_net(11, 256, 8)),
        ];
        for net in &nets {
            let mut cache = RefreshCache::default();
            for fen in fens {
                let pos = Position::from_fen(fen).unwrap();
                let mut acc = Accumulator::default();
                net.refresh_cached(&pos, &mut cache, &mut acc);
                walk(net, &pos, &acc, 2, &mut cache);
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

    /// Every kernel gives the same numbers in every instruction set: weight
    /// rows, pairwise products, the list of non-zero blocks, and whole
    /// evaluations (their float layers to the bit).
    #[test]
    fn every_instruction_set_agrees() {
        crate::attacks::init();
        let mut rng = 0xD1B54A32D192ED03u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        fn check<const H: usize>(next: &mut dyn FnMut() -> u64) {
            const ROWS: usize = 40;
            let w8: Vec<i8> = (0..ROWS * H).map(|_| next() as i8).collect();
            let w16: Vec<i16> = (0..ROWS * H).map(|_| next() as i16).collect();
            for (na, ns, pa, ps) in [(0, 0, 1, 1), (3, 5, 1, 2), (9, 7, 2, 2), (1, 0, 0, 0)] {
                let mut list = |n: usize| (0..n).map(|_| (next() % ROWS as u64) as u16).collect::<Vec<u16>>();
                let (add, sub, padd, psub) = (list(na), list(ns), list(pa), list(ps));
                let src: Vec<i16> = (0..H).map(|_| next() as i16).collect();
                let (p16, g) = (Rows16 { w: &w16, add: &padd, sub: &psub }, [RowGroup { w: &w8, add: &add, sub: &sub }]);
                let want: Vec<i16> = (0..H)
                    .map(|i| {
                        let at = |r: &u16| *r as usize * H + i;
                        let sum = add.iter().map(|r| w8[at(r)] as i32).sum::<i32>() - sub.iter().map(|r| w8[at(r)] as i32).sum::<i32>()
                            + padd.iter().map(|r| w16[at(r)] as i32).sum::<i32>()
                            - psub.iter().map(|r| w16[at(r)] as i32).sum::<i32>();
                        (src[i] as i32 + sum) as i16
                    })
                    .collect();
                each_isa!(V => {
                    let mut dst = vec![0i16; H];
                    kernel!(
                        V,
                        x_rows_avx512::<H>(p16, &g, src.as_ptr(), dst.as_mut_ptr()),
                        x_rows_avx2::<H>(p16, &g, src.as_ptr(), dst.as_mut_ptr()),
                        x_rows_base::<H>(p16, &g, src.as_ptr(), dst.as_mut_ptr())
                    );
                    assert!(dst == want, "{H} lanes, {na} + {ns} rows, set {V}");
                });
            }
            for round in 0..20 {
                // Around and past both ends of the clipping range.
                let mut acc = Box::new(Accumulator::default());
                for v in acc.v.iter_mut().flat_map(|v| v.iter_mut()) {
                    *v = (next() % 900) as i16 - 450;
                }
                let stm = round & 1;
                let mut want = [0u8; H];
                pairwise_base::<H, false>(&acc, std::ptr::null(), stm, &mut want);
                assert!(want.iter().any(|&x| x > 0) && want.contains(&0));
                let blocks: Vec<u16> = (0..H / 4).filter(|&q| want[4 * q..4 * q + 4] != [0; 4]).map(|q| q as u16).collect();
                each_isa!(V => {
                    let (mut s, mut nz) = ([0u8; H], [0u16; NZ_LEN]);
                    pairwise::<V, H, false>(&acc, std::ptr::null(), stm, &mut s);
                    assert!(s == want, "pairwise, {H} lanes, set {V}");
                    let n = find_nnz::<V>(&s, &mut nz);
                    assert_eq!(nz[..n], blocks, "non-zero blocks, {H} lanes, set {V}");
                });
            }
        }
        check::<256>(&mut next);
        check::<512>(&mut next);
        check::<768>(&mut next);
        check::<1024>(&mut next);
        fn tail<const N: usize>(next: &mut dyn FnMut() -> u64) {
            let mut f = |n: usize, size: f32| (0..n).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * size).collect::<Vec<f32>>();
            let (l1_b, l1_s, l2_wt, l2_b) = (f(N, 0.5), f(N, 1e-3), f(N * L2, 1.0), f(L2, 0.5));
            let (l3_w, l3_b) = (f(L2, 2.0), f(1, 0.2));
            let l = Layers {
                l1: N, dual: false, l3_pad: vec![], int: None, l1_w: vec![], l1_blocks: vec![].into(), l1_b, l1_s,
                l2_w: vec![], l2_wt, l2_b, l3_w, l3_b, direct: vec![], sparse: false,
            };
            let mut seen = std::collections::HashSet::new();
            for _ in 0..500 {
                let z: [i32; N] = std::array::from_fn(|_| (next() % 4000) as i32 - 2000);
                let want = layered_tail_base::<N>(&l, &z, 0);
                seen.insert(want);
                each_isa!(V => assert_eq!(layered_tail::<V, N>(&l, &z, 0), want, "{N} outputs, set {V}"));
            }
            assert!(seen.len() > 50, "only {} different scores", seen.len());
        }
        tail::<16>(&mut next);
        tail::<32>(&mut next);
    }

    #[test]
    fn sparse_l1_matches_dense() {
        // Random activations (0..127) with whole blocks zeroed, random weights.
        let mut rng = 0x2545F4914F6CDD1Du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for h in [256usize, 512, 1024] {
            for density in [0u64, 10, 30, 70, 100] {
                let mut s = vec![0u8; h];
                for q in 0..h / 4 {
                    if next() % 100 < density {
                        for k in 0..4 {
                            s[4 * q + k] = if next() % 3 == 0 { 0 } else { (next() % 128) as u8 };
                        }
                    }
                }
                let mut nz = [0u16; NZ_LEN];
                let n = run_isa!(V => find_nnz::<V>(&s, &mut nz));
                let expect_n = (0..h / 4).filter(|&q| s[4 * q..4 * q + 4] != [0; 4]).count();
                assert_eq!(n, expect_n, "h {h} density {density}");
                fn check<const N: usize>(s: &[u8], h: usize, nz: &[u16], next: &mut dyn FnMut() -> u64, what: &str) {
                    let blocks: Vec<i8> = (0..h * N).map(|_| (next() % 256) as u8 as i8).collect();
                    let mut want = [0i32; N];
                    for q in 0..h / 4 {
                        for j in 0..N {
                            for k in 0..4 {
                                want[j] += s[4 * q + k] as i32 * blocks[(q * N + j) * 4 + k] as i32;
                            }
                        }
                    }
                    each_isa!(V => {
                        assert_eq!(l1_sparse::<V, N>(s, &blocks, nz), want, "sparse, {N} outputs, {what}, set {V}");
                        assert_eq!(l1_sums::<V, N>(s, &blocks, h), want, "dense, {N} outputs, {what}, set {V}");
                    });
                }
                let what = format!("h {h} density {density}");
                check::<16>(&s, h, &nz[..n], &mut next, &what);
                check::<32>(&s, h, &nz[..n], &mut next, &what);
            }
        }
    }

    /// The integer heads against the same steps written out plainly, with many
    /// L1 outputs at and past full activation (128, one more than a signed
    /// byte holds: until 2026-12-21 the ARM kernels read it as -128).
    #[test]
    fn integer_heads_match_plain_arithmetic() {
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        fn check<const N: usize>(next: &mut dyn FnMut() -> u64) {
            const BUCKETS: usize = 2;
            let (l2_in, l3_in) = (2 * N, 2 * N + 2 * L2);
            let mut full = 0;
            for round in 0..200 {
                let mut range = |n: usize, lo: i64, hi: i64| (0..n).map(|_| lo + (next() % (hi - lo + 1) as u64) as i64).collect::<Vec<i64>>();
                let m = range(BUCKETS * N, 1, 1 << 16);
                let c = range(BUCKETS * N, -(1 << 28), 1 << 29);
                let w2 = range(BUCKETS * L2 * l2_in, -127, 127);
                let b2 = range(BUCKETS * L2, -INT_K as i64, INT_K as i64);
                let w3 = range(BUCKETS * l3_in, -2000, 2000);
                let b3 = range(BUCKETS, -100_000, 100_000);
                let z: [i32; N] = range(N, -20_000, 20_000).iter().map(|&v| v as i32).collect::<Vec<_>>().try_into().unwrap();
                let i32s = |v: &[i64]| v.iter().map(|&x| x as i32).collect::<Vec<i32>>();
                let heads = IntHeads::new(
                    BUCKETS, N, i32s(&m), i32s(&c),
                    &w2.iter().map(|&x| x as i8).collect::<Vec<i8>>(), i32s(&b2),
                    &w3.iter().map(|&x| x as i16).collect::<Vec<i16>>(), i32s(&b3),
                );
                let k = INT_K as i64;
                for b in 0..BUCKETS {
                    let x: Vec<i64> = (0..N).map(|j| (z[j] as i64 * m[b * N + j] + c[b * N + j]) >> 16).collect();
                    let copies = |v: &[i64]| -> Vec<i64> {
                        let v: Vec<i64> = v.iter().map(|x| x.clamp(&0, &k)).copied().collect();
                        v.iter().map(|x| (x * x) >> 19).chain(v.iter().map(|x| x >> 6)).collect()
                    };
                    let mut act = copies(&x);
                    full += act.iter().filter(|&&a| a == 128).count();
                    let z2: Vec<i64> = (0..L2)
                        .map(|o| (0..l2_in).map(|i| act[i] * w2[(b * L2 + o) * l2_in + i]).sum::<i64>() + b2[b * L2 + o])
                        .collect();
                    act.extend(copies(&z2));
                    let out = b3[b] + act.iter().zip(&w3[b * l3_in..]).map(|(a, w)| a * w).sum::<i64>() + 16 * x[N - 1];
                    let want = (out * SCALE as i64 / (128 * 1024)) as i32;
                    each_isa!(V => assert_eq!(layered_tail_int::<V, N>(&heads, &z, b), want, "L1 {N}, round {round}, bucket {b}, set {V}"));
                }
            }
            assert!(full > 1000, "only {full} fully active inputs: the test misses its case");
        }
        check::<16>(&mut next);
        check::<32>(&mut next);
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
