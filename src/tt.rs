//! Transposition table: 64-byte buckets of four lock-free 16-byte slots
//! (key XOR data), safe to share between search threads. A new entry goes
//! into the slot already holding its position, else an empty slot, else the
//! one with the least depth left, counting older searches as shallower.

use crate::types::Move;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// An entry that only carries the static eval (no score, no move).
pub const BOUND_NONE: u8 = 0;
pub const BOUND_LOWER: u8 = 1;
pub const BOUND_UPPER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

const SLOTS: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct TtEntry {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
    /// The position was on a principal variation when stored ("ttPv").
    pub pv: bool,
}

#[derive(Default)]
struct Slot {
    key: AtomicU64,
    data: AtomicU64,
}

#[derive(Default)]
#[repr(C, align(64))]
struct Bucket {
    slots: [Slot; SLOTS],
}

// SAFETY: a bucket is atomics only: all-zero bytes are empty slots.
unsafe impl crate::mem::Zeroable for Bucket {}

pub struct TT {
    /// On 2 MB pages where the OS allows (crate::mem).
    buckets: crate::mem::Big<Bucket>,
    age: AtomicU8,
}

/// Flags byte: bound (2 bits), pv (1 bit), age (5 bits).
const AGES: u8 = 32;

#[allow(clippy::too_many_arguments)]
fn pack(mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool, age: u8) -> u64 {
    mv.0 as u64
        | ((score as i16 as u16 as u64) << 16)
        | ((eval as i16 as u16 as u64) << 32)
        | ((depth.clamp(0, 255) as u64) << 48)
        | (((bound & 3) | ((pv as u8) << 2) | (age << 3)) as u64) << 56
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
            pv: flags & 4 != 0,
        },
        flags >> 3,
    )
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let n = ((mb.max(1) << 20) / std::mem::size_of::<Bucket>()).max(1);
        TT { buckets: crate::mem::Big::zeroed(n), age: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for b in self.buckets.iter() {
            for s in &b.slots {
                s.key.store(0, Relaxed);
                s.data.store(0, Relaxed);
            }
        }
        self.age.store(0, Relaxed);
    }

    /// Marks the start of a new search so older entries are preferred for replacement.
    pub fn new_search(&self) {
        let a = self.age.load(Relaxed);
        self.age.store((a + 1) % AGES, Relaxed);
    }

    #[inline(always)]
    fn bucket(&self, hash: u64) -> &Bucket {
        &self.buckets[((hash as u128 * self.buckets.len() as u128) >> 64) as usize]
    }

    #[inline]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch(self.bucket(hash) as *const Bucket as *const i8, _MM_HINT_T0);
        }
        // ARM (the M4 bot): `prfm` load hint into L1.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let p = self.bucket(hash) as *const Bucket;
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = hash;
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        for s in &self.bucket(hash).slots {
            let d = s.data.load(Relaxed);
            let k = s.key.load(Relaxed);
            if d != 0 && k ^ d == hash {
                return Some(unpack(d).0);
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, hash: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let b = self.bucket(hash);
        let age = self.age.load(Relaxed);
        let mut target = 0;
        let mut worst = i32::MAX;
        let mut mv = mv;
        for (i, s) in b.slots.iter().enumerate() {
            let d = s.data.load(Relaxed);
            let k = s.key.load(Relaxed);
            if d == 0 {
                if worst > i32::MIN {
                    target = i;
                    worst = i32::MIN; // an empty slot beats any replacement
                }
                continue;
            }
            let (old, old_age) = unpack(d);
            if k ^ d == hash {
                // Same position: keep a deeper entry from this search unless ours is exact.
                if mv.is_null() {
                    mv = old.mv;
                }
                let rules = crate::params::get(crate::params::P::TtRules) != 0;
                let bonus = if rules { 2 * pv as i32 } else { 0 };
                if bound != BOUND_EXACT && depth + bonus + 4 <= old.depth && old_age == age {
                    if rules && old.depth >= 5 && old.bound != BOUND_EXACT && old.score.abs() >= crate::search::MATE_BOUND {
                        // Refused: a deep mate bound ages by a ply.
                        let aged = pack(old.mv, old.score, old.eval, old.depth - 1, old.bound, old.pv, old_age);
                        s.data.store(aged, Relaxed);
                        s.key.store(hash ^ aged, Relaxed);
                    }
                    return;
                }
                target = i;
                break;
            }
            let staleness = ((AGES as i32 + age as i32 - old_age as i32) % AGES as i32) * 8;
            let value = old.depth - staleness;
            if value < worst {
                worst = value;
                target = i;
            }
        }
        let d = pack(mv, score, eval, depth, bound, pv, age);
        let s = &b.slots[target];
        s.data.store(d, Relaxed);
        s.key.store(hash ^ d, Relaxed);
    }

    /// Per-mille of a sample of slots written during the current search.
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        let n = self.buckets.len().min(250);
        let used = self.buckets[..n]
            .iter()
            .flat_map(|b| b.slots.iter())
            .filter(|s| {
                let d = s.data.load(Relaxed);
                d != 0 && unpack(d).1 == age
            })
            .count();
        used * 1000 / (n * SLOTS).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_and_finds_four_in_a_bucket() {
        let tt = TT::new(1);
        // Hashes that land in the same bucket: equal top bits.
        let base = 0x1234_0000_0000_0000u64;
        for i in 0..4u64 {
            tt.store(base | (i + 1), Move(i as u16 + 1), 10 * i as i32, 0, 5, BOUND_EXACT, i == 2);
        }
        for i in 0..4u64 {
            let e = tt.probe(base | (i + 1)).expect("entry kept");
            assert_eq!(e.mv, Move(i as u16 + 1));
            assert_eq!(e.score, 10 * i as i32);
            assert_eq!(e.pv, i == 2);
        }
        // A fifth replaces the shallowest.
        tt.store(base | 9, Move(9), 0, 0, 1, BOUND_LOWER, false);
        assert!(tt.probe(base | 9).is_some());
    }

    #[test]
    fn packs_negative_values() {
        for pv in [false, true] {
            let d = pack(Move(1234), -31_000, -45, 17, BOUND_UPPER, pv, AGES - 1);
            let (e, age) = unpack(d);
            assert_eq!((e.mv, e.score, e.eval, e.depth, e.bound, e.pv, age), (Move(1234), -31_000, -45, 17, BOUND_UPPER, pv, AGES - 1));
        }
    }
}
