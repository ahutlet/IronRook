//! Transposition table: lock-free 16-byte slots (key XOR data), safe to share
//! between search threads.

use crate::types::Move;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

pub const BOUND_LOWER: u8 = 1;
pub const BOUND_UPPER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub struct TtEntry {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
}

#[derive(Default)]
struct Slot {
    key: AtomicU64,
    data: AtomicU64,
}

pub struct TT {
    slots: Vec<Slot>,
    age: AtomicU8,
}

fn pack(mv: Move, score: i32, eval: i32, depth: i32, bound: u8, age: u8) -> u64 {
    mv.0 as u64
        | ((score as i16 as u16 as u64) << 16)
        | ((eval as i16 as u16 as u64) << 32)
        | ((depth.clamp(0, 255) as u64) << 48)
        | (((bound & 3) | (age << 2)) as u64) << 56
}

fn unpack(d: u64) -> (TtEntry, u8) {
    let flags = (d >> 56) as u8;
    (
        TtEntry {
            mv: Move(d as u16),
            score: (d >> 16) as u16 as i16 as i32,
            eval: (d >> 32) as u16 as i16 as i32,
            depth: ((d >> 48) & 0xFF) as i32,
            bound: flags & 3,
        },
        flags >> 2,
    )
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let n = (mb.max(1) << 20) / std::mem::size_of::<Slot>();
        let mut slots = Vec::with_capacity(n);
        slots.resize_with(n, Slot::default);
        TT { slots, age: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for s in &self.slots {
            s.key.store(0, Relaxed);
            s.data.store(0, Relaxed);
        }
        self.age.store(0, Relaxed);
    }

    /// Marks the start of a new search so older entries are preferred for replacement.
    pub fn new_search(&self) {
        let a = self.age.load(Relaxed);
        self.age.store((a + 1) & 63, Relaxed);
    }

    #[inline(always)]
    fn index(&self, hash: u64) -> usize {
        ((hash as u128 * self.slots.len() as u128) >> 64) as usize
    }

    #[inline]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let p = &self.slots[self.index(hash)] as *const Slot as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        let s = &self.slots[self.index(hash)];
        let d = s.data.load(Relaxed);
        let k = s.key.load(Relaxed);
        if d != 0 && k ^ d == hash { Some(unpack(d).0) } else { None }
    }

    #[inline]
    pub fn store(&self, hash: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: u8) {
        let s = &self.slots[self.index(hash)];
        let age = self.age.load(Relaxed);
        let old_d = s.data.load(Relaxed);
        let old_k = s.key.load(Relaxed);
        let same = old_d != 0 && old_k ^ old_d == hash;
        let mut mv = mv;
        if same {
            let (old, old_age) = unpack(old_d);
            if mv.is_null() {
                mv = old.mv;
            }
            if bound != BOUND_EXACT && depth + 4 <= old.depth && old_age == age {
                return;
            }
        }
        let d = pack(mv, score, eval, depth, bound, age);
        s.data.store(d, Relaxed);
        s.key.store(hash ^ d, Relaxed);
    }

    /// Per-mille of a sample of slots written during the current search.
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        let n = self.slots.len().min(1000);
        self.slots[..n]
            .iter()
            .filter(|s| {
                let d = s.data.load(Relaxed);
                d != 0 && unpack(d).1 == age
            })
            .count()
            * 1000
            / n.max(1)
    }
}
