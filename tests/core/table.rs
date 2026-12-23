//! The hash table: what comes out is what went in, or nothing.

use crate::common::Rng;
use ironrook::search::{MATE, TB_WIN};
use ironrook::tt::*;
use ironrook::types::Move;

#[test]
fn extremes_survive() {
    let tt = TT::new(1);
    let mut key = 0x9E37_79B9_7F4A_7C15u64;
    for score in [-MATE, -TB_WIN, -1, 0, 1, TB_WIN, MATE] {
        for eval in [-MATE, -200, 0, 31_000] {
            for (depth, bound, pv) in [(0, BOUND_NONE, false), (1, BOUND_UPPER, true), (127, BOUND_LOWER, false), (255, BOUND_EXACT, true)] {
                key = key.wrapping_mul(0x2545_F491_4F6C_DD1D).rotate_left(17);
                tt.store(key, Move(0x1234), score, eval, depth, bound, pv);
                let e = tt.probe(key).expect("just stored");
                assert_eq!((e.mv, e.score, e.eval, e.depth, e.bound, e.pv), (Move(0x1234), score, eval, depth, bound, pv));
            }
        }
    }
}

#[test]
fn a_store_without_a_move_keeps_the_old_one() {
    let tt = TT::new(1);
    tt.store(77, Move(5), 10, 10, 3, BOUND_LOWER, false);
    tt.store(77, Move::NULL, 20, 10, 9, BOUND_UPPER, false);
    let e = tt.probe(77).unwrap();
    assert_eq!((e.mv, e.score, e.depth), (Move(5), 20, 9));
}

#[test]
fn a_shallow_result_does_not_replace_a_deep_one() {
    let tt = TT::new(1);
    tt.store(77, Move(5), 10, 0, 20, BOUND_LOWER, false);
    tt.store(77, Move(6), 99, 0, 2, BOUND_LOWER, false);
    assert_eq!(tt.probe(77).unwrap().depth, 20);
    tt.store(77, Move(6), 99, 0, 2, BOUND_EXACT, false);
    assert_eq!(tt.probe(77).unwrap().depth, 2, "an exact score always goes in");
    tt.store(77, Move(5), 10, 0, 20, BOUND_LOWER, false);
    tt.new_search();
    tt.store(77, Move(6), 99, 0, 2, BOUND_LOWER, false);
    assert_eq!(tt.probe(77).unwrap().depth, 2, "last search's entries give way");
}

#[test]
fn clearing_forgets_everything() {
    let tt = TT::new(1);
    let mut rng = Rng(5);
    let keys: Vec<u64> = (0..50_000).map(|_| rng.next()).collect();
    assert_eq!(tt.hashfull(), 0);
    keys.iter().for_each(|&k| tt.store(k, Move(1), 1, 1, 1, BOUND_EXACT, false));
    assert!(tt.hashfull() > 300);
    tt.clear();
    assert_eq!(tt.hashfull(), 0);
    assert!(keys.iter().all(|&k| tt.probe(k).is_none()));
}

/// Threads write and read the same few buckets without locks: a torn entry
/// must read as missing, never as another position's.
#[test]
fn threads_never_read_each_others_halves() {
    let tt = TT::new(1);
    let entry = |k: u64| (Move((k >> 7) as u16 | 1), (k >> 20) as i32 % 30_000, (k >> 40) as i32 % 30_000, (k % 100) as i32);
    std::thread::scope(|s| {
        for t in 0..4 {
            let tt = &tt;
            s.spawn(move || {
                let mut rng = Rng(100 + t);
                for _ in 0..400_000 {
                    // 64 keys that differ in the high and low bits only.
                    let r = rng.next();
                    let k = 0xABCD_0000_0000_0000 ^ ((r & 7) << 60) ^ (r >> 3 & 7);
                    let (m, score, eval, depth) = entry(k);
                    if r >> 63 == 0 {
                        tt.store(k, m, score, eval, depth, BOUND_EXACT, false);
                    } else if let Some(e) = tt.probe(k) {
                        assert_eq!((e.mv, e.score, e.eval, e.depth), (m, score, eval, depth));
                    }
                }
            });
        }
    });
}
