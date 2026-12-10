//! Measurement only (cargo feature `cutstats`): how often the experimental
//! reverse-futility cuts (`RfpSf`) are wrong. A sampled cut is re-searched at
//! the same depth with a null window just below beta by the default engine
//! (no RfpSf from that node down); the cut was wrong when that search fails low. Counts are
//! kept per depth and per slack (how far the eval cleared the margin), and
//! printed after `bench`. The re-searches change the tree, so node counts and
//! speed of such a build mean nothing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const D: usize = 20;
/// Slack bucket edges in centipawns (about 50/100/200/400/800 Stockfish units).
const EDGES: [i32; 5] = [35, 70, 140, 280, 560];
const B: usize = EDGES.len() + 1;

static ELIGIBLE: [AtomicU64; D] = [const { AtomicU64::new(0) }; D];
static PASSED: [AtomicU64; D] = [const { AtomicU64::new(0) }; D];
static TOTAL: [AtomicU64; D * B * 2] = [const { AtomicU64::new(0) }; D * B * 2];
static WRONG: [AtomicU64; D * B * 2] = [const { AtomicU64::new(0) }; D * B * 2];
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Every how many cuts one is re-searched (`CUTSTATS_EVERY`, default 8).
fn every() -> u64 {
    static E: OnceLock<u64> = OnceLock::new();
    *E.get_or_init(|| std::env::var("CUTSTATS_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1))
}

fn d(depth: i32) -> usize {
    (depth.max(0) as usize).min(D - 1)
}

/// A node met every RfpSf condition but the margin; `passed`: it cleared the margin too.
pub fn eligible(depth: i32, passed: bool) {
    ELIGIBLE[d(depth)].fetch_add(1, Relaxed);
    if passed {
        PASSED[d(depth)].fetch_add(1, Relaxed);
    }
}

/// Whether this cut is re-searched.
pub fn sample() -> bool {
    SEQ.fetch_add(1, Relaxed).is_multiple_of(every())
}

pub fn record(depth: i32, slack: i32, improving: bool, _tt_hit: bool, wrong: bool) {
    let b = EDGES.iter().take_while(|&&e| slack >= e).count();
    let i = (d(depth) * B + b) * 2 + improving as usize;
    TOTAL[i].fetch_add(1, Relaxed);
    if wrong {
        WRONG[i].fetch_add(1, Relaxed);
    }
}

fn sum(a: &[AtomicU64; D * B * 2], ds: std::ops::RangeInclusive<usize>, bs: std::ops::Range<usize>, imp: Option<bool>) -> u64 {
    let mut s = 0;
    for dd in ds {
        for b in bs.clone() {
            for im in [false, true] {
                if imp.is_none_or(|x| x == im) {
                    s += a[(dd * B + b) * 2 + im as usize].load(Relaxed);
                }
            }
        }
    }
    s
}

fn rate(w: u64, t: u64) -> String {
    if t == 0 { "-".into() } else { format!("{:.1}% ({t})", 100.0 * w as f64 / t as f64) }
}

/// Prints the tables (stderr).
pub fn report() {
    eprintln!("cutstats: 1 in {} cuts re-searched", every());
    eprintln!("depth | eligible | cleared margin | wrong (sampled) | wrong if improving | wrong if not");
    let groups: [(&str, std::ops::RangeInclusive<usize>); 7] =
        [("1", 1..=1), ("2", 2..=2), ("3", 3..=3), ("4", 4..=4), ("5", 5..=5), ("6", 6..=6), ("7-19", 7..=D - 1)];
    for (name, ds) in groups.iter() {
        let el: u64 = ds.clone().map(|x| ELIGIBLE[x].load(Relaxed)).sum();
        let pa: u64 = ds.clone().map(|x| PASSED[x].load(Relaxed)).sum();
        let t = sum(&TOTAL, ds.clone(), 0..B, None);
        let w = sum(&WRONG, ds.clone(), 0..B, None);
        let (ti, wi) = (sum(&TOTAL, ds.clone(), 0..B, Some(true)), sum(&WRONG, ds.clone(), 0..B, Some(true)));
        let (tn, wn) = (sum(&TOTAL, ds.clone(), 0..B, Some(false)), sum(&WRONG, ds.clone(), 0..B, Some(false)));
        let share = if el == 0 { 0.0 } else { 100.0 * pa as f64 / el as f64 };
        eprintln!("{name} | {el} | {share:.0}% | {} | {} | {}", rate(w, t), rate(wi, ti), rate(wn, tn));
    }
    eprintln!("slack (cp) | wrong at depth 1-2 | 3 | 4 | 5-9");
    for b in 0..B {
        let lo = if b == 0 { "<35".to_string() } else if b == B - 1 { format!(">={}", EDGES[B - 2]) } else { format!("{}-{}", EDGES[b - 1], EDGES[b]) };
        let cell = |ds: std::ops::RangeInclusive<usize>| rate(sum(&WRONG, ds.clone(), b..b + 1, None), sum(&TOTAL, ds, b..b + 1, None));
        eprintln!("{lo} | {} | {} | {} | {}", cell(1..=2), cell(3..=3), cell(4..=4), cell(5..=9));
    }
}
