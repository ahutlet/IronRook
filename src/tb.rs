//! Syzygy WDL tablebase probing: our own reader of the public file format
//! (files like `KQvKR.rtbw`, from tablebase.lichess.ovh), Ronald de Man's
//! encoding: per-table piece order and grouping, a canonical Huffman code
//! over "recursive pairing" symbols, sparse block index.
//!
//! `probe_wdl` gives the result with best play from the side to move's view:
//! -2 loss, -1 loss that the fifty-move rule saves (blessed), 0 draw,
//! 1 win that the fifty-move rule spoils (cursed), 2 win. Captures are
//! resolved by search, because a table may hold any value where a capture
//! is the best move. Tables load lazily, on first use.

use crate::movegen::{MoveList, generate_all};
use crate::position::Position;
use crate::types::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering::{Acquire, Release}};

const MAX_PIECES: usize = 7;
const WDL_MAGIC: [u8; 4] = [0x71, 0xE8, 0x23, 0x5D];
const SINGLE_VALUE: u8 = 128;

/// Index tables shared by every table, built once.
struct Maps {
    b1h1h7: [u64; 64],
    a1d1d4: [u64; 64],
    kk: [[u64; 64]; 10],
    binomial: [[u64; 64]; 6],
    pawns: [usize; 64],
    lead_pawn_idx: [[u64; 64]; 6],
    lead_pawns_size: [[u64; 4]; 6],
}

fn off_diag(s: usize) -> i32 {
    rank_of(s) as i32 - file_of(s) as i32
}

fn maps() -> &'static Maps {
    static M: OnceLock<Box<Maps>> = OnceLock::new();
    M.get_or_init(|| {
        let mut m = Box::new(Maps {
            b1h1h7: [0; 64],
            a1d1d4: [0; 64],
            kk: [[0; 64]; 10],
            binomial: [[0; 64]; 6],
            pawns: [0; 64],
            lead_pawn_idx: [[0; 64]; 6],
            lead_pawns_size: [[0; 4]; 6],
        });
        let mut code = 0;
        for s in 0..64 {
            if off_diag(s) < 0 {
                m.b1h1h7[s] = code;
                code += 1;
            }
        }
        // a1-d1-d4 triangle: below the diagonal first (b1..d3 -> 0..5), then
        // the diagonal squares a1, b2, c3, d4 (6..9).
        let mut diagonal = Vec::new();
        code = 0;
        for s in 0..=27 {
            if off_diag(s) < 0 && file_of(s) <= 3 {
                m.a1d1d4[s] = code;
                code += 1;
            } else if off_diag(s) == 0 && file_of(s) <= 3 {
                diagonal.push(s);
            }
        }
        for s in diagonal {
            m.a1d1d4[s] = code;
            code += 1;
        }
        // The 462 placements of two kings with the first in the triangle.
        let adjacent = |a: usize, b: usize| {
            (file_of(a) as i32 - file_of(b) as i32).abs() <= 1 && (rank_of(a) as i32 - rank_of(b) as i32).abs() <= 1
        };
        let mut both_on_diagonal = Vec::new();
        code = 0;
        for idx in 0..10u64 {
            for s1 in 0..=27 {
                if m.a1d1d4[s1] == idx && (idx != 0 || s1 == 1) {
                    for s2 in 0..64 {
                        if adjacent(s1, s2) || (off_diag(s1) == 0 && off_diag(s2) > 0) {
                            continue;
                        } else if off_diag(s1) == 0 && off_diag(s2) == 0 {
                            both_on_diagonal.push((idx as usize, s2));
                        } else {
                            m.kk[idx as usize][s2] = code;
                            code += 1;
                        }
                    }
                }
            }
        }
        for (i, s2) in both_on_diagonal {
            m.kk[i][s2] = code;
            code += 1;
        }
        assert_eq!(code, 462);
        m.binomial[0][0] = 1;
        for n in 1..64 {
            for k in 0..6.min(n + 1) {
                m.binomial[k][n] = if k > 0 { m.binomial[k - 1][n - 1] } else { 0 } + if k < n { m.binomial[k][n - 1] } else { 0 };
            }
        }
        // Pawn squares a2..h7 -> 47..0, edge files and low ranks highest:
        // the pawn with the highest value leads.
        let mut available = 47;
        for lead in 1..=5 {
            for f in 0..4 {
                let mut idx = 0u64;
                for r in 1..=6 {
                    let sq = r * 8 + f;
                    if lead == 1 {
                        m.pawns[sq] = available;
                        available -= 1;
                        m.pawns[sq ^ 7] = available;
                        available = available.wrapping_sub(1);
                    }
                    m.lead_pawn_idx[lead][sq] = idx;
                    idx += m.binomial[lead - 1][m.pawns[sq]];
                }
                m.lead_pawns_size[lead][f] = idx;
            }
        }
        m
    })
}

#[derive(Clone, Default)]
struct PairsData {
    flags: u8,
    min_sym_len: u8,
    num_blocks: u64,
    sizeof_block: u64,
    span: u64,
    lowest_sym: usize,
    btree: usize,
    block_length: usize,
    block_length_size: u64,
    sparse_index: usize,
    sparse_index_size: u64,
    data: usize,
    base64: Vec<u64>,
    symlen: Vec<u32>,
    pieces: [u8; MAX_PIECES],
    group_idx: [u64; MAX_PIECES + 1],
    group_len: [usize; MAX_PIECES + 1],
}

fn le16(d: &[u8], p: usize) -> u64 {
    u16::from_le_bytes([d[p], d[p + 1]]) as u64
}
fn le32(d: &[u8], p: usize) -> u64 {
    u32::from_le_bytes(d[p..p + 4].try_into().unwrap()) as u64
}
fn be32(d: &[u8], p: usize) -> u64 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap()) as u64
}
fn be64(d: &[u8], p: usize) -> u64 {
    u64::from_be_bytes(d[p..p + 8].try_into().unwrap())
}

impl PairsData {
    fn left(&self, d: &[u8], s: usize) -> usize {
        let p = self.btree + 3 * s;
        (((d[p + 1] & 0xF) as usize) << 8) | d[p] as usize
    }
    fn right(&self, d: &[u8], s: usize) -> usize {
        let p = self.btree + 3 * s;
        ((d[p + 2] as usize) << 4) | (d[p + 1] >> 4) as usize
    }

    fn set_symlen(&mut self, d: &[u8], s: usize, visited: &mut [bool]) -> u32 {
        visited[s] = true;
        let sr = self.right(d, s);
        if sr == 0xFFF {
            return 0;
        }
        let sl = self.left(d, s);
        if !visited[sl] {
            self.symlen[sl] = self.set_symlen(d, sl, visited);
        }
        if !visited[sr] {
            self.symlen[sr] = self.set_symlen(d, sr, visited);
        }
        self.symlen[sl] + self.symlen[sr] + 1
    }

    /// Reads the block and Huffman parameters at `p`; returns the next offset.
    fn set_sizes(&mut self, d: &[u8], mut p: usize) -> usize {
        self.flags = d[p];
        p += 1;
        if self.flags & SINGLE_VALUE != 0 {
            self.min_sym_len = d[p]; // the single value
            return p + 1;
        }
        let groups = self.group_len.iter().position(|&l| l == 0).unwrap();
        let tb_size = self.group_idx[groups];
        self.sizeof_block = 1 << d[p];
        self.span = 1 << d[p + 1];
        self.sparse_index_size = tb_size.div_ceil(self.span);
        let padding = d[p + 2] as u64;
        self.num_blocks = le32(d, p + 3);
        self.block_length_size = self.num_blocks + padding;
        let max_sym_len = d[p + 7];
        self.min_sym_len = d[p + 8];
        p += 9;
        self.lowest_sym = p;
        let n = (max_sym_len - self.min_sym_len + 1) as usize;
        self.base64 = vec![0; n];
        for i in (0..n.saturating_sub(1)).rev() {
            self.base64[i] = self.base64[i + 1]
                .wrapping_add(le16(d, self.lowest_sym + 2 * i))
                .wrapping_sub(le16(d, self.lowest_sym + 2 * (i + 1)))
                / 2;
        }
        for i in 0..n {
            let shift = 64 - i - self.min_sym_len as usize;
            self.base64[i] = if shift >= 64 { 0 } else { self.base64[i] << shift };
        }
        p += n * 2;
        let nsym = le16(d, p) as usize;
        p += 2;
        self.btree = p;
        self.symlen = vec![0; nsym];
        let mut visited = vec![false; nsym];
        for s in 0..nsym {
            if !visited[s] {
                self.symlen[s] = self.set_symlen(d, s, &mut visited);
            }
        }
        p + nsym * 3 + (nsym & 1)
    }

    /// The stored value at index `idx`.
    fn decompress(&self, d: &[u8], idx: u64) -> u32 {
        if self.flags & SINGLE_VALUE != 0 {
            return self.min_sym_len as u32;
        }
        let k = (idx / self.span) as usize;
        let mut block = le32(d, self.sparse_index + 6 * k) as i64;
        let mut offset = le16(d, self.sparse_index + 6 * k + 4) as i64;
        offset += (idx % self.span) as i64 - (self.span / 2) as i64;
        let blen = |b: i64| le16(d, self.block_length + 2 * b as usize) as i64;
        while offset < 0 {
            block -= 1;
            offset += blen(block) + 1;
        }
        while offset > blen(block) {
            offset -= blen(block) + 1;
            block += 1;
        }
        let mut ptr = self.data + block as usize * self.sizeof_block as usize;
        let mut buf = be64(d, ptr);
        ptr += 8;
        let mut buf_size = 64;
        let min = self.min_sym_len as usize;
        let mut sym;
        loop {
            let mut len = 0;
            while buf < self.base64[len] {
                len += 1;
            }
            sym = ((buf - self.base64[len]) >> (64 - len - min)) as usize;
            sym += le16(d, self.lowest_sym + 2 * len) as usize;
            if offset < self.symlen[sym] as i64 + 1 {
                break;
            }
            offset -= self.symlen[sym] as i64 + 1;
            let l = len + min;
            buf <<= l;
            buf_size -= l;
            if buf_size <= 32 {
                buf_size += 32;
                buf |= be32(d, ptr) << (64 - buf_size);
                ptr += 4;
            }
        }
        while self.symlen[sym] != 0 {
            let left = self.left(d, sym);
            if offset < self.symlen[left] as i64 + 1 {
                sym = left;
            } else {
                offset -= self.symlen[left] as i64 + 1;
                sym = self.right(d, sym);
            }
        }
        self.left(d, sym) as u32
    }
}

/// Piece code in the file format: pawn 1 .. king 6, black + 8.
fn tb_code(p: u8) -> u8 {
    (piece_type(p) as u8 + 1) | ((piece_color(p) as u8) << 3)
}

/// Counts of each non-king piece by color: 4 bits each.
fn material_key(pos: &Position) -> u64 {
    let mut k = 0u64;
    for c in 0..2 {
        for pt in 0..5 {
            k |= (pos.pieces_of(c, pt).count_ones() as u64) << (4 * (c * 5 + pt));
        }
    }
    k
}

/// A file's contents: mapped, so only the parts that are used are ever read
/// (6-piece files are up to gigabytes), or read whole where that is not
/// available.
enum Bytes {
    #[cfg(all(unix, target_pointer_width = "64"))]
    Mapped(&'static [u8]),
    Read(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(all(unix, target_pointer_width = "64"))]
            Bytes::Mapped(b) => b,
            Bytes::Read(v) => v,
        }
    }
}

impl Bytes {
    fn open(path: &std::path::Path) -> Option<Bytes> {
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            use std::os::fd::AsRawFd;
            use std::ffi::{c_int, c_long, c_void};
            unsafe extern "C" {
                fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
            }
            const PROT_READ: c_int = 1;
            const MAP_SHARED: c_int = 1;
            let f = std::fs::File::open(path).ok()?;
            let len = f.metadata().ok()?.len() as usize;
            if len > 0 {
                // SAFETY: a new read-only mapping of the whole file; it is never
                // unmapped, so the slice stays valid.
                let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
                if p as isize != -1 {
                    return Some(Bytes::Mapped(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) }));
                }
            }
        }
        std::fs::read(path).ok().map(Bytes::Read)
    }
}

struct Loaded {
    data: Bytes,
    /// [side to move][file of the leading pawn, or 0 without pawns]
    pd: [[PairsData; 4]; 2],
}

struct Table {
    path: std::path::PathBuf,
    key: u64,
    key2: u64,
    piece_count: usize,
    has_pawns: bool,
    has_unique: bool,
    pawn_count: [usize; 2],
    loaded: OnceLock<Option<Loaded>>,
}

impl Table {
    /// `name` like "KRPvKN": white's pieces, then black's.
    fn new(name: &str, path: std::path::PathBuf) -> Option<Table> {
        let (w, b) = name.split_once('v')?;
        let mut counts = [[0usize; 6]; 2];
        for (c, side) in [w, b].iter().enumerate() {
            for ch in side.chars() {
                let pt = "PNBRQK".find(ch)?;
                counts[c][pt] += 1;
            }
        }
        if counts[0][KING] != 1 || counts[1][KING] != 1 {
            return None;
        }
        let key_of = |c0: usize| {
            let mut k = 0u64;
            for c in 0..2 {
                for pt in 0..5 {
                    k |= (counts[c ^ c0][pt] as u64) << (4 * (c * 5 + pt));
                }
            }
            k
        };
        let (wp, bp) = (counts[0][PAWN], counts[1][PAWN]);
        let lead_white = bp == 0 || (wp > 0 && bp >= wp);
        Some(Table {
            path,
            key: key_of(0),
            key2: key_of(1),
            piece_count: counts.iter().flatten().sum(),
            has_pawns: wp + bp > 0,
            has_unique: (0..2).any(|c| (0..5).any(|pt| counts[c][pt] == 1)),
            pawn_count: if lead_white { [wp, bp] } else { [bp, wp] },
            loaded: OnceLock::new(),
        })
    }

    fn get(&self) -> Option<&Loaded> {
        self.loaded.get_or_init(|| self.load()).as_ref()
    }

    fn load(&self) -> Option<Loaded> {
        let data = Bytes::open(&self.path)?;
        if data.len() < 5 || data[..4] != WDL_MAGIC {
            eprintln!("info string tablebase {} is not a WDL file", self.path.display());
            return None;
        }
        let mut pd: [[PairsData; 4]; 2] = Default::default();
        let mut p = 4;
        let flags = data[p];
        p += 1;
        if (flags & 2 != 0) != self.has_pawns || (flags & 1 != 0) != (self.key != self.key2) {
            eprintln!("info string tablebase {} does not match its name", self.path.display());
            return None;
        }
        let sides = if self.key != self.key2 { 2 } else { 1 };
        let files = if self.has_pawns { 4 } else { 1 };
        let pp = self.has_pawns && self.pawn_count[1] > 0;
        for f in 0..files {
            let o2 = if pp { data[p + 1] } else { 0xFF };
            let order = [[data[p] & 0xF, o2 & 0xF], [data[p] >> 4, o2 >> 4]];
            p += 1 + pp as usize;
            for k in 0..self.piece_count {
                for (i, side) in pd.iter_mut().enumerate().take(sides) {
                    side[f].pieces[k] = if i == 1 { data[p] >> 4 } else { data[p] & 0xF };
                }
                p += 1;
            }
            for i in 0..sides {
                self.set_groups(&mut pd[i][f], order[i], f);
            }
        }
        p += p & 1;
        for f in 0..files {
            for side in pd.iter_mut().take(sides) {
                p = side[f].set_sizes(&data, p);
            }
        }
        for f in 0..files {
            for side in pd.iter_mut().take(sides) {
                side[f].sparse_index = p;
                p += side[f].sparse_index_size as usize * 6;
            }
        }
        for f in 0..files {
            for side in pd.iter_mut().take(sides) {
                side[f].block_length = p;
                p += side[f].block_length_size as usize * 2;
            }
        }
        for f in 0..files {
            for side in pd.iter_mut().take(sides) {
                p = (p + 0x3F) & !0x3F;
                side[f].data = p;
                p += (side[f].num_blocks * side[f].sizeof_block) as usize;
            }
        }
        if p > data.len() {
            eprintln!("info string tablebase {} is truncated", self.path.display());
            return None;
        }
        Some(Loaded { data, pd })
    }

    /// Splits the stored piece sequence into groups and sets each group's
    /// multiplier, in the per-table order.
    fn set_groups(&self, d: &mut PairsData, order: [u8; 2], f: usize) {
        let m = maps();
        let mut n = 0;
        let mut first_len: i32 = if self.has_pawns { 0 } else if self.has_unique { 3 } else { 2 };
        d.group_len[0] = 1;
        for i in 1..self.piece_count {
            first_len -= 1;
            if first_len > 0 || d.pieces[i] == d.pieces[i - 1] {
                d.group_len[n] += 1;
            } else {
                n += 1;
                d.group_len[n] = 1;
            }
        }
        n += 1;
        d.group_len[n] = 0;
        let pp = self.has_pawns && self.pawn_count[1] > 0;
        let mut next = if pp { 2 } else { 1 };
        let mut free = 64 - d.group_len[0] - if pp { d.group_len[1] } else { 0 };
        let mut idx = 1u64;
        let mut k = 0u8;
        while next < n || k == order[0] || k == order[1] {
            if k == order[0] {
                d.group_idx[0] = idx;
                idx *= if self.has_pawns {
                    m.lead_pawns_size[d.group_len[0]][f]
                } else if self.has_unique {
                    31332
                } else {
                    462
                };
            } else if k == order[1] {
                d.group_idx[1] = idx;
                idx *= m.binomial[d.group_len[1]][48 - d.group_len[0]];
            } else {
                d.group_idx[next] = idx;
                idx *= m.binomial[d.group_len[next]][free];
                free -= d.group_len[next];
                next += 1;
            }
            k += 1;
        }
        d.group_idx[n] = idx;
    }

    /// The stored WDL value of `pos` (whose material matches this table).
    fn probe(&self, pos: &Position, key: u64) -> Option<i32> {
        let t = self.get()?;
        let m = maps();
        let symmetric_btm = self.key == self.key2 && pos.stm == BLACK;
        let flip = symmetric_btm || key != self.key;
        let flip_color = if flip { 8 } else { 0 };
        let flip_sq = if flip { 56 } else { 0 };
        let stm = flip as usize ^ pos.stm;
        let mut squares = [0usize; MAX_PIECES];
        let mut pieces = [0u8; MAX_PIECES];
        let mut size = 0;
        let mut lead_cnt = 0;
        let mut lead_pawns = 0u64;
        let mut tb_file = 0;
        if self.has_pawns {
            let pc = t.pd[0][0].pieces[0] ^ flip_color;
            lead_pawns = pos.pieces_of((pc >> 3) as usize, PAWN);
            let mut b = lead_pawns;
            while b != 0 {
                squares[size] = pop_lsb(&mut b) ^ flip_sq;
                size += 1;
            }
            lead_cnt = size;
            let mut best = 0;
            for i in 1..lead_cnt {
                if m.pawns[squares[i]] > m.pawns[squares[best]] {
                    best = i;
                }
            }
            squares.swap(0, best);
            let f = file_of(squares[0]);
            tb_file = f.min(7 - f);
        }
        let mut b = pos.occ() ^ lead_pawns;
        while b != 0 {
            let s = pop_lsb(&mut b);
            squares[size] = s ^ flip_sq;
            pieces[size] = tb_code(pos.board[s]) ^ flip_color;
            size += 1;
        }
        let d = &t.pd[stm % 2][tb_file];
        if size != self.piece_count {
            return None;
        }
        for i in lead_cnt..size - 1 {
            for j in i + 1..size {
                if d.pieces[i] == pieces[j] {
                    pieces.swap(i, j);
                    squares.swap(i, j);
                    break;
                }
            }
        }
        if file_of(squares[0]) > 3 {
            for s in squares.iter_mut().take(size) {
                *s ^= 7;
            }
        }
        let mut idx;
        if self.has_pawns {
            idx = m.lead_pawn_idx[lead_cnt][squares[0]];
            squares[1..lead_cnt].sort_by_key(|&s| m.pawns[s]);
            for i in 1..lead_cnt {
                idx += m.binomial[i][m.pawns[squares[i]]];
            }
        } else {
            if rank_of(squares[0]) > 3 {
                for s in squares.iter_mut().take(size) {
                    *s ^= 56;
                }
            }
            for i in 0..d.group_len[0] {
                let o = off_diag(squares[i]);
                if o == 0 {
                    continue;
                }
                if o > 0 {
                    for s in squares.iter_mut().take(size).skip(i) {
                        *s = ((*s >> 3) | (*s << 3)) & 63;
                    }
                }
                break;
            }
            if self.has_unique {
                let s = &squares;
                let adj1 = (s[1] > s[0]) as u64;
                let adj2 = (s[2] > s[0]) as u64 + (s[2] > s[1]) as u64;
                let (s1, s2) = (s[1] as u64, s[2] as u64);
                let r = |x: usize| rank_of(x) as u64;
                idx = if off_diag(s[0]) != 0 {
                    (m.a1d1d4[s[0]] * 63 + (s1 - adj1)) * 62 + s2 - adj2
                } else if off_diag(s[1]) != 0 {
                    (6 * 63 + r(s[0]) * 28 + m.b1h1h7[s[1]]) * 62 + s2 - adj2
                } else if off_diag(s[2]) != 0 {
                    6 * 63 * 62 + 4 * 28 * 62 + r(s[0]) * 7 * 28 + (r(s[1]) - adj1) * 28 + m.b1h1h7[s[2]]
                } else {
                    6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + r(s[0]) * 7 * 6 + (r(s[1]) - adj1) * 6 + (r(s[2]) - adj2)
                };
            } else {
                idx = m.kk[m.a1d1d4[squares[0]] as usize][squares[1]];
            }
        }
        idx *= d.group_idx[0];
        let mut gs = d.group_len[0];
        let mut remaining_pawns = self.has_pawns && self.pawn_count[1] > 0;
        let mut next = 1;
        while d.group_len[next] != 0 {
            let gl = d.group_len[next];
            squares[gs..gs + gl].sort_unstable();
            let mut n = 0u64;
            for i in 0..gl {
                let s = squares[gs + i];
                let adjust = squares[..gs].iter().filter(|&&x| s > x).count();
                n += m.binomial[i + 1][s - adjust - 8 * remaining_pawns as usize];
            }
            remaining_pawns = false;
            idx += n * d.group_idx[next];
            gs += gl;
            next += 1;
        }
        Some(d.decompress(&t.data, idx) as i32 - 2)
    }
}

pub struct Tablebases {
    tables: HashMap<u64, std::sync::Arc<Table>>,
    pub max_pieces: usize,
    dirs: String,
}

/// The tables in use. Replaced ones are never freed: a search could still
/// hold them, and the path changes a few times at most.
static TB: AtomicPtr<Tablebases> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn tables() -> Option<&'static Tablebases> {
    // SAFETY: null, or a leaked box.
    unsafe { TB.load(Acquire).as_ref() }
}

/// Uses the WDL files in `dirs` (separated by ':' or ';'; empty: none) from
/// now on; returns the number of tables and the largest piece count.
pub fn init(dirs: &str) -> (usize, usize) {
    if tables().is_none_or(|t| t.dirs != dirs) {
        let mut tables = HashMap::new();
        let mut max_pieces = 0;
        for dir in dirs.split([':', ';']).filter(|d| !d.is_empty()) {
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            for e in rd.flatten() {
                let path = e.path();
                if path.extension().and_then(|x| x.to_str()) != Some("rtbw") {
                    continue;
                }
                let Some(name) = path.file_stem().and_then(|x| x.to_str()).map(str::to_string) else { continue };
                let Some(t) = Table::new(&name, path) else { continue };
                if t.piece_count > MAX_PIECES {
                    continue;
                }
                max_pieces = max_pieces.max(t.piece_count);
                let t = std::sync::Arc::new(t);
                tables.insert(t.key2, t.clone());
                tables.insert(t.key, t);
            }
        }
        TB.store(Box::leak(Box::new(Tablebases { tables, max_pieces, dirs: dirs.into() })), Release);
    }
    let tb = tables().expect("just set");
    let n = tb.tables.values().map(|t| std::sync::Arc::as_ptr(t) as usize).collect::<std::collections::HashSet<_>>().len();
    (n, tb.max_pieces)
}

/// Largest piece count with tables (0 before `init` or with none found).
pub fn max_pieces() -> usize {
    tables().map_or(0, |t| t.max_pieces)
}

fn probe_table(pos: &Position) -> Option<i32> {
    if pos.occ().count_ones() == 2 {
        return Some(0);
    }
    let key = material_key(pos);
    tables()?.tables.get(&key)?.probe(pos, key)
}

/// Win/draw/loss with best play for the side to move (-2..2, see the module
/// notes), or None: castling rights, too many pieces, or a table missing.
pub fn probe_wdl(pos: &Position) -> Option<i32> {
    if pos.castling != 0 || pos.occ().count_ones() as usize > max_pieces() {
        return None;
    }
    search(pos)
}

fn search(pos: &Position) -> Option<i32> {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    if list.is_empty() {
        return Some(if pos.in_check() { -2 } else { 0 });
    }
    let mut best = -2;
    let mut captures = 0;
    for m in list.iter() {
        if !m.is_capture() {
            continue;
        }
        captures += 1;
        let mut child = pos.clone();
        child.make(m);
        let v = -search(&child)?;
        if v > best {
            best = v;
            if v >= 2 {
                return Some(v);
            }
        }
    }
    let value = if captures == list.len() { best } else { probe_table(pos)? };
    Some(best.max(value))
}

/// `ironrook tbprobe <dirs> [fens file]`: prints "fen | wdl" for each FEN
/// (one per line, from the file or standard input); "none" when no table.
pub fn tbprobe_cmd(dirs: &str, file: Option<&str>) {
    crate::attacks::init();
    let (n, maxp) = init(dirs);
    eprintln!("{n} tables, up to {maxp} pieces");
    let text = match file {
        Some(f) => std::fs::read_to_string(f).expect("read FEN file"),
        None => std::io::read_to_string(std::io::stdin()).expect("read stdin"),
    };
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let v = Position::from_fen(line).ok().and_then(|p| probe_wdl(&p));
        println!("{line} | {}", v.map_or("none".to_string(), |v| v.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the 3-4-5 WDL files: `IRONROOK_SYZYGY=<dir> cargo test tb_`. The
    /// reader was checked against python-chess's on 24,750 positions (en
    /// passant included); these are a few hand-checked ones.
    #[test]
    fn tb_known_positions() {
        let Ok(dir) = std::env::var("IRONROOK_SYZYGY") else { return };
        crate::attacks::init();
        assert!(init(&dir).0 > 0);
        for (fen, wdl) in [
            ("4k3/8/8/8/8/8/8/4KQ2 w - - 0 1", Some(2)),
            ("4k3/8/8/8/8/8/8/4KQ2 b - - 0 1", Some(-2)),
            ("8/8/8/8/8/8/8/K1k5 w - - 0 1", Some(0)),
            ("8/8/8/8/8/2k5/8/K1N1N3 w - - 0 1", Some(0)),
            ("8/7R/8/4K3/6r1/8/4k3/8 b - - 0 1", Some(0)),
            ("8/8/8/3K1r2/8/8/4k3/5R2 w - - 0 1", Some(2)),
            ("r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1", None),
        ] {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(probe_wdl(&pos), wdl, "{fen}");
        }
    }
}
