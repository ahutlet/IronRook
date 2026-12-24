//! Alpha-beta search: iterative deepening with aspiration windows, principal
//! variation search, a shared transposition table, quiescence search, and the
//! usual pruning (reverse futility, null move, late move reductions and
//! pruning, futility, history and SEE pruning), singular extensions, and
//! quiet / continuation / capture / correction histories.
//!
//! Each thread owns a `Searcher`; they share `Shared` (Lazy SMP: helpers
//! search the same root and help through the transposition table).

use crate::attacks::*;
use crate::eval::evaluate;
use crate::movegen::*;
use crate::nnue::{Accumulator, Dirty, Network, Orient};
use crate::threats::{Before, Records, hm_bucket};
use crate::params::{P, get};
use crate::position::Position;
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
/// Mates within MAX_PLY score at or beyond this.
pub const MATE_IN_MAX: i32 = MATE - MAX_PLY as i32;
/// A tablebase win `ply` plies from the root scores TB_WIN - ply: below every mate.
pub const TB_WIN: i32 = MATE_IN_MAX - 1;
/// Decisive scores (mates and tablebase wins/losses) lie at or beyond this and
/// evaluations stay inside it: every "is this an ordinary score" check uses
/// it, so a tablebase win never feeds correction history, fail-high
/// averaging or reverse futility (it did at first: -10.3 Elo), and the
/// transposition table adjusts it by ply like a mate.
pub const MATE_BOUND: i32 = TB_WIN - MAX_PLY as i32;

pub const SEE_VALUE: [i32; 6] = [100, 300, 300, 500, 900, 0];

/// Feature `evalstats`: net evaluations since the start.
#[cfg(feature = "evalstats")]
pub static EVALS: AtomicU64 = AtomicU64::new(0);

/// Feature `evalstats`: combined-accumulator work (`NnueStack::ensure_c`),
/// indexed by the `ACC_*` names; printed with the evaluations.
#[cfg(feature = "evalstats")]
pub static ACC: [AtomicU64; ACC_NAMES.len()] = [const { AtomicU64::new(0) }; ACC_NAMES.len()];
#[cfg(feature = "evalstats")]
pub const ACC_NAMES: [&str; 18] = [
    "ensure calls",
    "already computed",
    "forward both: calls",
    "forward both: plies",
    "forward both: 1 ply",
    "forward both: 2 plies",
    "forward both: 3+ plies",
    "forward one side: calls",
    "forward one side: plies",
    "bucket changes",
    "rebuilds",
    "rebuild back-fill plies",
    "update passes",
    "piece-square rows",
    "extra-input rows",
    "null plies skipped",
    "rebuild: extra-input rows",
    "rebuild: same-orientation ancestor further back",
];
macro_rules! acc_stat {
    ($i:expr, $n:expr) => {
        #[cfg(feature = "evalstats")]
        ACC[$i].fetch_add($n as u64, Relaxed);
    };
}
#[cfg(feature = "evalstats")]
pub fn print_evalstats() {
    eprintln!("evalstats: {} evaluations", EVALS.load(Relaxed));
    for (name, c) in ACC_NAMES.iter().zip(ACC.iter()) {
        eprintln!("evalstats: {name}: {}", c.load(Relaxed));
    }
}

const HIST_MAX: i32 = 16_384;
const PIECE_SQ: usize = 12 * 64;
const NO_KEY: usize = usize::MAX;
const PAWN_HIST: usize = 512;
/// Plies near the root with their own quiet history (SearchV2).
const LOW_PLY: usize = 4;

mod v2;

/// Cuckoo tables of every reversible piece move (Zobrist difference of the
/// piece on its two squares plus the side to move), as in Stockfish: a
/// position's hash XOR an earlier one found here means one move connects them.
struct Cuckoo {
    keys: Vec<u64>,
    moves: Vec<(u8, u8)>,
}

const CUCKOO_SIZE: usize = 8192;

fn cuckoo_h1(k: u64) -> usize {
    (k & 0x1fff) as usize
}

fn cuckoo_h2(k: u64) -> usize {
    ((k >> 16) & 0x1fff) as usize
}

static CUCKOO: std::sync::LazyLock<Cuckoo> = std::sync::LazyLock::new(|| {
    let mut c = Cuckoo { keys: vec![0; CUCKOO_SIZE], moves: vec![(0, 0); CUCKOO_SIZE] };
    let mut count = 0;
    for p in 0..12u8 {
        let pt = piece_type(p);
        if pt == PAWN {
            continue;
        }
        for s1 in 0..64 {
            let att = match pt {
                KNIGHT => KNIGHT_ATTACKS[s1],
                BISHOP => bishop_attacks(s1, 0),
                ROOK => rook_attacks(s1, 0),
                QUEEN => bishop_attacks(s1, 0) | rook_attacks(s1, 0),
                _ => KING_ATTACKS[s1],
            };
            for s2 in s1 + 1..64 {
                if (att >> s2) & 1 == 0 {
                    continue;
                }
                let z = &crate::position::ZOBRIST;
                let mut key = z.piece[p as usize][s1] ^ z.piece[p as usize][s2] ^ z.side;
                let mut mv = (s1 as u8, s2 as u8);
                let mut i = cuckoo_h1(key);
                loop {
                    std::mem::swap(&mut c.keys[i], &mut key);
                    std::mem::swap(&mut c.moves[i], &mut mv);
                    if key == 0 {
                        break;
                    }
                    i = if i == cuckoo_h1(key) { cuckoo_h2(key) } else { cuckoo_h1(key) };
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 3668, "cuckoo table");
    c
});

/// Every square `color`'s pieces attack.
fn attacked_by(pos: &Position, color: usize) -> u64 {
    let occ = pos.occ();
    let mut a = 0u64;
    let mut b = pos.pieces_of(color, PAWN);
    while b != 0 {
        a |= PAWN_ATTACKS[color][pop_lsb(&mut b)];
    }
    let mut b = pos.pieces_of(color, KNIGHT);
    while b != 0 {
        a |= KNIGHT_ATTACKS[pop_lsb(&mut b)];
    }
    let mut b = pos.pieces_of(color, BISHOP) | pos.pieces_of(color, QUEEN);
    while b != 0 {
        a |= bishop_attacks(pop_lsb(&mut b), occ);
    }
    let mut b = pos.pieces_of(color, ROOK) | pos.pieces_of(color, QUEEN);
    while b != 0 {
        a |= rook_attacks(pop_lsb(&mut b), occ);
    }
    a | KING_ATTACKS[pos.king_sq(color)]
}
const CORR_SIZE: usize = 16_384;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 96;
/// CorrSf tables: entries per side to move, and the entry limit.
const CSF_SIZE: usize = 65_536;
const CSF_LIMIT: i32 = 1024;

pub struct Shared {
    pub tt: TT,
    pub stop: AtomicBool,
    /// Set by UCI `ponderhit`: the predicted move was played, start the clock.
    pub ponderhit: AtomicBool,
    /// Nodes searched by all threads (published every 1024 nodes).
    pub nodes: AtomicU64,
}

impl Shared {
    pub fn new(hash_mb: usize) -> Shared {
        Shared { tt: TT::new(hash_mb), stop: AtomicBool::new(false), ponderhit: AtomicBool::new(false), nodes: AtomicU64::new(0) }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    /// Hard node limit: the search stops mid-iteration.
    pub nodes: Option<u64>,
    /// Soft node limit: no new iteration starts once this many nodes are spent.
    pub soft_nodes: Option<u64>,
    pub movetime: Option<u64>,
    /// Our remaining clock and increment, in ms.
    pub time: Option<u64>,
    pub inc: u64,
    /// The opponent's clock and increment, in ms.
    pub opp_time: Option<u64>,
    pub opp_inc: u64,
    pub movestogo: Option<u64>,
    /// No limit: searches, and waits when it has nothing left to search,
    /// until `Shared::stop`.
    pub infinite: bool,
    /// Stop once a mate (for either side) in at most this many moves is found.
    pub mate: Option<i32>,
    /// Consider only these moves at the root (empty: all).
    pub searchmoves: Vec<Move>,
    /// Searching on the opponent's time: no clock until `ponderhit`.
    pub ponder: bool,
    pub move_overhead: u64,
    /// How much (cp) the side to move at the root dislikes a draw.
    pub contempt: i32,
    /// Number of best lines to report (UCI MultiPV; 0 or 1 = just the best).
    pub multipv: usize,
    /// Add win/draw/loss chances to info lines (UCI_ShowWDL).
    pub show_wdl: bool,
    /// Print scores scaled so that +1.00 means a 50% chance to win (NormalizeScore).
    pub normalize_score: bool,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub pv: Vec<Move>,
    /// MultiPV: (score, first move) of each line of the last completed depth.
    pub lines: Vec<(i32, Move)>,
}

static LN: LazyLock<[f64; 64]> = LazyLock::new(|| {
    let mut t = [0.0; 64];
    for (i, v) in t.iter_mut().enumerate().skip(1) {
        *v = (i as f64).ln();
    }
    t
});

/// Placeholder score of a plain quiet move until `score_quiets` runs: above
/// every bad capture (−100M and below), below every killer (89M+).
const QUIET_PENDING: i32 = 0;
/// Moves scored at or above this are picked before any plain quiet move.
const ABOVE_QUIETS: i32 = 89_000_000;

/// Late-move reduction for a move searched at `depth` after `searched` others
/// (the formula; the search reads it from `Searcher::lmr_table`, filled at the
/// start of each search because LmrBase/LmrDiv can change between searches).
fn lmr_formula(depth: i32, searched: usize) -> i32 {
    let (d, m) = (depth.clamp(1, 63) as usize, searched.clamp(1, 63));
    (get(P::LmrBase) as f64 / 100.0 + LN[d] * LN[m] / (get(P::LmrDiv) as f64 / 100.0)) as i32
}

/// Accumulators along the current search path, updated lazily: a ply's is
/// only computed (from its parent's) when something there needs an eval.
/// Evaluations checked by `verify_combined` (feature `verify-acc`).
#[cfg(feature = "verify-acc")]
pub static VERIFIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Feature `verify-acc`: the search's combined accumulator must equal a full
/// rebuild (piece-square refresh plus every active extra input) lane for lane.
#[cfg(feature = "verify-acc")]
fn verify_combined(net: &Network, acc: &crate::nnue::Accumulator, pos: &Position) {
    let mut fresh = crate::nnue::Accumulator::default();
    net.refresh(pos, &mut fresh);
    for persp in [WHITE, BLACK] {
        let mut rows = Vec::new();
        net.x.active(pos, persp, fresh.orient[persp].flip, &mut rows);
        let v = fresh.v[persp].as_mut_ptr();
        // SAFETY: the accumulator holds MAX_HIDDEN lanes; in place is allowed.
        unsafe { net.combined_update(v, v, &[], &[], &rows, &[]) }
        let h = net.hidden;
        if let Some(i) = (0..h).find(|&i| fresh.v[persp][i] != acc.v[persp][i]) {
            panic!(
                "combined accumulator differs from a full rebuild: {} (perspective {persp}, lane {i}: search {}, rebuild {})",
                pos.to_fen(), acc.v[persp][i], fresh.v[persp][i]
            );
        }
    }
    VERIFIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Keys mixed into the hash-table key by fifty-move bucket (0: none), for
/// nets that read the bucket: the same board with a different clock then has
/// a different evaluation (2026-12-07 review: clock 0 and 99 shared a key,
/// so a stored evaluation was reused for the other bucket).
const HM_KEYS: [u64; crate::threats::HM_BUCKETS] = [
    0,
    0x9d39_247e_3377_6d41,
    0x2af7_3980_05aa_a5c7,
    0x44db_0150_2462_3547,
    0x9c15_f73e_62a7_6ae2,
    0x7583_4465_489c_0c89,
    0x3290_ac3a_203b_ba1f,
    0x0fbb_ad1f_6104_2279,
    0xe83a_908f_f2fb_60ca,
    0x0d7e_765d_58a6_de11,
];

/// The hash-table key: the position's key, plus its fifty-move bucket when
/// the net reads it (`hm`). Repetition detection keeps using `pos.hash`.
#[inline(always)]
fn tt_key(pos: &Position, hm: bool) -> u64 {
    if hm { pos.hash ^ HM_KEYS[hm_bucket(pos.halfmove) as usize] } else { pos.hash }
}

/// `tt_key` of the position after `m`, without making it (see `key_after`).
#[inline(always)]
fn tt_key_after(pos: &Position, m: Move, hm: bool) -> u64 {
    let h = pos.key_after(m);
    if hm { h ^ HM_KEYS[hm_bucket(pos.halfmove_after(m)) as usize] } else { h }
}

/// The network's accumulators along the current line, one per ply, and what is
/// needed to bring each forward from its parent.
struct NnueStack {
    acc: Vec<Accumulator>,
    ok: [bool; MAX_PLY + 2],
    dirty: [Dirty; MAX_PLY + 2],
    /// Refreshes after king moves that change bucket or mirror half.
    cache: crate::nnue::RefreshCache,
    /// Nets with extra inputs (threats) keep one combined accumulator per ply
    /// (`acc`: piece-square and extra inputs summed), computed lazily per
    /// perspective when a ply evaluates (`xok`), in one pass per ply: the
    /// piece-square rows of `dirty` in the ply's orientation (`ori`, set at
    /// each move) and the extra inputs' rows. A null move's ply shares its
    /// parent's accumulator.
    xok: [[bool; 2]; MAX_PLY + 2],
    ori: [[Orient; 2]; MAX_PLY + 2],
    null: [bool; MAX_PLY + 2],
    /// Each ply's move as raw records.
    xrec: Vec<Records>,
    /// Each ply's move and the board before it; its records are built from
    /// these on first use (`xrec_ok`), as many moves are never evaluated below.
    xbefore: Vec<Before>,
    xrec_ok: [bool; MAX_PLY + 2],
    hm: [u8; MAX_PLY + 2],
    /// One step's extra-input rows: `xadd[..xna]` added, `xsub[..xns]` removed.
    xadd: [u16; crate::threats::ROW_LIST],
    xsub: [u16; crate::threats::ROW_LIST],
    xna: usize,
    xns: usize,
    /// And its piece-square rows.
    padd: [u16; 2],
    psub: [u16; 2],
    pna: usize,
    pns: usize,
    /// One step's rows for both perspectives at once (`forward_both`):
    /// extra inputs added / removed and piece-square rows, per perspective.
    xadd2: [[u16; crate::threats::ROW_LIST]; 2],
    xsub2: [[u16; crate::threats::ROW_LIST]; 2],
    xn2: [usize; 4],
    padd2: [[u16; 2]; 2],
    psub2: [[u16; 2]; 2],
    pn2: [usize; 2],
}

/// Records to merge before a from-scratch rebuild is cheaper.
const X_WALK_LIMIT: usize = 96;

impl NnueStack {
    fn new() -> NnueStack {
        NnueStack {
            acc: vec![Accumulator::default(); MAX_PLY + 2],
            ok: [false; MAX_PLY + 2],
            dirty: [Dirty::default(); MAX_PLY + 2],
            cache: crate::nnue::RefreshCache::default(),
            xok: [[false; 2]; MAX_PLY + 2],
            ori: [[Orient::default(); 2]; MAX_PLY + 2],
            null: [false; MAX_PLY + 2],
            xrec: vec![Records::default(); MAX_PLY + 2],
            xbefore: vec![Before::default(); MAX_PLY + 2],
            xrec_ok: [false; MAX_PLY + 2],
            hm: [0; MAX_PLY + 2],
            xadd: [0; crate::threats::ROW_LIST],
            xsub: [0; crate::threats::ROW_LIST],
            xna: 0,
            xns: 0,
            padd: [0; 2],
            psub: [0; 2],
            pna: 0,
            pns: 0,
            xadd2: [[0; crate::threats::ROW_LIST]; 2],
            xsub2: [[0; crate::threats::ROW_LIST]; 2],
            xn2: [0; 4],
            padd2: [[0; 2]; 2],
            psub2: [[0; 2]; 2],
            pn2: [0; 2],
        }
    }

    /// The combined accumulator for the position at `ply`, both perspectives:
    /// returns the ply whose accumulator holds it (a null move's ply uses its
    /// parent's). Each perspective goes forward from the nearest computed
    /// ancestor with the same orientation, storing every ply on the way (so
    /// siblings start from their parent), or is rebuilt (refresh cache plus
    /// every active extra input) when the orientation changed on the way or
    /// the walk is long; a rebuild then fills the ancestors backwards.
    fn ensure_c(&mut self, net: &Network, ply: usize, pos: &Position) -> usize {
        acc_stat!(0, 1);
        let mut t = ply;
        while t > 0 && self.null[t] && self.hm[t] == self.hm[t - 1] {
            t -= 1;
        }
        // The common case: both perspectives go forward from the same computed
        // ply, so each step's records are turned into rows in one walk.
        let both = !self.xok[t][WHITE] && !self.xok[t][BLACK];
        if self.xok[t][WHITE] && self.xok[t][BLACK] {
            acc_stat!(1, 1);
        }
        let mut anc = [None, None];
        if both {
            anc = [self.ancestor(net, t, WHITE), self.ancestor(net, t, BLACK)];
            if let [Some(kw), Some(kb)] = anc
                && kw == kb
            {
                acc_stat!(2, 1);
                acc_stat!(3, t - kw);
                acc_stat!(4 + (t - kw).clamp(1, 3) - 1, 1);
                self.forward_both(net, kw, t);
                return t;
            }
        }
        for persp in [WHITE, BLACK] {
            if self.xok[t][persp] {
                continue;
            }
            let o = self.ori[t][persp];
            // Each side's ancestor is unaffected by the other side's work.
            let a = if both { anc[persp] } else { self.ancestor(net, t, persp) };
            if let Some(k) = a {
                acc_stat!(7, 1);
                acc_stat!(8, t - k);
                self.forward(net, persp, k, t);
                continue;
            }
            // The king changed bucket on this ply but stayed on its half: the
            // threats carry over from the parent (`Network::bucket_change`),
            // brought forward first if it was never computed.
            if t >= 1 && !self.null[t] && !self.null[t - 1] && self.ori[t - 1][persp] != o && self.ori[t - 1][persp].flip == o.flip {
                let parent_ok = self.xok[t - 1][persp]
                    || match self.ancestor(net, t - 1, persp) {
                        Some(k) => {
                            self.forward(net, persp, k, t - 1);
                            true
                        }
                        None => false,
                    };
                if parent_ok {
                    acc_stat!(9, 1);
                    self.c_rows(net, persp, o, t - 1, t, false);
                    let (done, rest) = self.acc.split_at_mut(t);
                    let b = &self.xbefore[t];
                    net.bucket_change(
                        &mut self.cache,
                        &b.pieces,
                        &b.colors,
                        pos,
                        &done[t - 1],
                        &mut rest[0],
                        persp,
                        &self.xadd[..self.xna],
                        &self.xsub[..self.xns],
                    );
                    self.xok[t][persp] = true;
                    continue;
                }
            }
            #[cfg(feature = "evalstats")]
            {
                let (mut k, mut n) = (t, 0);
                while k > 0 && n <= X_WALK_LIMIT {
                    if !self.null[k] {
                        n += self.records(net, k).len();
                    }
                    k -= 1;
                    if self.ori[k][persp] == o && self.xok[k][persp] && n <= X_WALK_LIMIT {
                        acc_stat!(17, 1);
                        break;
                    }
                }
                let mut rows = Vec::new();
                net.x.active(pos, persp, o.flip, &mut rows);
                acc_stat!(16, rows.len());
            }
            let (acc, cache) = (&mut self.acc[t], &mut self.cache);
            net.refresh_combined(pos, cache, acc, persp);
            acc_stat!(10, 1);
            self.xok[t][persp] = true;
            let mut j = t;
            let mut n = 0;
            while j > 1 && !self.null[j] && self.ori[j - 1][persp] == o && !self.xok[j - 1][persp] {
                n += self.records(net, j).len();
                if n > X_WALK_LIMIT {
                    break;
                }
                self.c_rows(net, persp, o, j, j - 1, true);
                self.c_apply(net, persp, j, j - 1);
                acc_stat!(11, 1);
                j -= 1;
            }
        }
        t
    }

    /// The nearest computed ancestor of ply `t` that `persp`'s accumulator
    /// can be brought forward from: same orientation all the way, and at most
    /// `X_WALK_LIMIT` records to merge. Stops at the first ply whose
    /// orientation differs (no ancestor beyond it can qualify).
    fn ancestor(&mut self, net: &Network, t: usize, persp: usize) -> Option<usize> {
        let o = self.ori[t][persp];
        let (mut k, mut n) = (t, 0);
        while k > 0 && n <= X_WALK_LIMIT {
            if !self.null[k] {
                n += self.records(net, k).len();
            }
            k -= 1;
            if self.ori[k][persp] != o {
                return None;
            }
            if self.xok[k][persp] {
                return (n <= X_WALK_LIMIT).then_some(k);
            }
        }
        None
    }

    /// Brings `persp`'s accumulator forward from computed ply `k` to ply `t`
    /// (same orientation), storing every ply on the way.
    fn forward(&mut self, net: &Network, persp: usize, k: usize, t: usize) {
        let o = self.ori[t][persp];
        let mut src = k;
        for j in k + 1..=t {
            // A null move changes nothing unless the fifty-move bucket.
            if self.null[j] && j < t && self.hm[j] == self.hm[src] {
                acc_stat!(15, 1);
                continue;
            }
            self.c_rows(net, persp, o, src, j, false);
            self.c_apply(net, persp, src, j);
            src = j;
        }
    }

    /// `forward` for both perspectives from the same computed ply `k`: one
    /// walk over each step's records gives both perspectives' rows.
    fn forward_both(&mut self, net: &Network, k: usize, t: usize) {
        let (ow, ob) = (self.ori[t][WHITE], self.ori[t][BLACK]);
        let mut src = k;
        for j in k + 1..=t {
            if self.null[j] && j < t && self.hm[j] == self.hm[src] {
                acc_stat!(15, 1);
                continue;
            }
            self.c_rows2(net, ow, ob, src, j);
            for persp in [WHITE, BLACK] {
                let s = self.acc[src].v[persp].as_ptr();
                let d = self.acc[j].v[persp].as_mut_ptr();
                let (na, ns, pn) = (self.xn2[2 * persp], self.xn2[2 * persp + 1], self.pn2[persp]);
                let (pa, ps) = (pn & 3, pn >> 2);
                // SAFETY: two different plies' accumulators, MAX_HIDDEN lanes each.
                acc_stat!(12, 1);
                acc_stat!(13, pa + ps);
                acc_stat!(14, na + ns);
                unsafe {
                    net.combined_update(s, d, &self.padd2[persp][..pa], &self.psub2[persp][..ps], &self.xadd2[persp][..na], &self.xsub2[persp][..ns]);
                }
                self.acc[j].orient[persp] = self.acc[src].orient[persp];
                self.xok[j][persp] = true;
            }
            src = j;
        }
    }

    /// `c_rows` (forward, `dst` = `src` + a later ply) for both perspectives.
    fn c_rows2(&mut self, net: &Network, ow: Orient, ob: Orient, src: usize, dst: usize) {
        let j = dst;
        let t = &*crate::threats::TABLES;
        let mut n = [0usize; 4];
        let mut pn = [0usize; 2];
        if !self.null[j] {
            let recs = self.records(net, j) as *const Records;
            // SAFETY: the records live in self.xrec, which nothing below touches.
            n = net.x.rows_of2(t, unsafe { &*recs }, ow.flip, ob.flip, &mut self.xadd2, &mut self.xsub2, |r| net.prefetch_x_row(r));
            let d = &self.dirty[j];
            for (persp, o) in [(WHITE, ow), (BLACK, ob)] {
                for k in 0..d.n_add as usize {
                    self.padd2[persp][k] = crate::nnue::feature(o, persp, d.add[k].0, d.add[k].1 as usize) as u16;
                }
                for k in 0..d.n_sub as usize {
                    self.psub2[persp][k] = crate::nnue::feature(o, persp, d.sub[k].0, d.sub[k].1 as usize) as u16;
                }
                pn[persp] = d.n_add as usize | (d.n_sub as usize) << 2;
            }
        }
        if net.x.hm && self.hm[j] != self.hm[src] {
            let (from, to) = (net.x.hm_row(self.hm[src]), net.x.hm_row(self.hm[j]));
            for persp in [WHITE, BLACK] {
                self.xsub2[persp][n[2 * persp + 1]] = from;
                self.xadd2[persp][n[2 * persp]] = to;
                n[2 * persp + 1] += 1;
                n[2 * persp] += 1;
            }
        }
        self.xn2 = n;
        self.pn2 = pn;
    }

    /// Ply j's records, built on first use.
    #[inline(always)]
    fn records(&mut self, net: &Network, j: usize) -> &Records {
        if !self.xrec_ok[j] {
            self.xrec[j].of_saved(&self.xbefore[j], net.x.threats, net.x.pairs);
            self.xrec_ok[j] = true;
        }
        &self.xrec[j]
    }

    /// The rows taking `persp`'s accumulator (orientation `o`) from ply `src`
    /// to ply `dst`: ply `max(src, dst)`'s move (undone when `undo`, i.e. dst
    /// = src - 1), plus the fifty-move bucket change. Each extra-input row's
    /// first cache line is requested as soon as its number is known.
    fn c_rows(&mut self, net: &Network, persp: usize, o: Orient, src: usize, dst: usize, undo: bool) {
        let j = src.max(dst);
        let t = &*crate::threats::TABLES;
        let (mut na, mut ns) = (0, 0);
        if !self.null[j] {
            let recs = self.records(net, j) as *const Records;
            let (add, sub) = if undo { (&mut self.xsub, &mut self.xadd) } else { (&mut self.xadd, &mut self.xsub) };
            // SAFETY: the records live in self.xrec, which nothing below touches.
            (na, ns) = net.x.rows_of(t, unsafe { &*recs }, persp, o.flip, add, sub, |r| net.prefetch_x_row(r));
            let d = &self.dirty[j];
            let (padd, psub) = if undo { (&mut self.psub, &mut self.padd) } else { (&mut self.padd, &mut self.psub) };
            for k in 0..d.n_add as usize {
                padd[k] = crate::nnue::feature(o, persp, d.add[k].0, d.add[k].1 as usize) as u16;
            }
            for k in 0..d.n_sub as usize {
                psub[k] = crate::nnue::feature(o, persp, d.sub[k].0, d.sub[k].1 as usize) as u16;
            }
            (self.pna, self.pns) = if undo { (d.n_sub as usize, d.n_add as usize) } else { (d.n_add as usize, d.n_sub as usize) };
        } else {
            (self.pna, self.pns) = (0, 0);
        }
        // In the move's own direction (earlier ply to later), swapped below
        // when undoing, as the move's rows are.
        let (add, sub) = if undo { (&mut self.xsub, &mut self.xadd) } else { (&mut self.xadd, &mut self.xsub) };
        let (early, late) = (src.min(dst), j);
        if net.x.hm && self.hm[late] != self.hm[early] {
            sub[ns] = net.x.hm_row(self.hm[early]);
            add[na] = net.x.hm_row(self.hm[late]);
            ns += 1;
            na += 1;
        }
        (self.xna, self.xns) = if undo { (ns, na) } else { (na, ns) };
    }

    /// Applies the rows from `c_rows`: `persp`'s accumulator at ply `dst`
    /// from the one at `src`.
    fn c_apply(&mut self, net: &Network, persp: usize, src: usize, dst: usize) {
        let s = self.acc[src].v[persp].as_ptr();
        let d = self.acc[dst].v[persp].as_mut_ptr();
        // SAFETY: two different plies' accumulators, MAX_HIDDEN lanes each.
        acc_stat!(12, 1);
        acc_stat!(13, self.pna + self.pns);
        acc_stat!(14, self.xna + self.xns);
        unsafe {
            net.combined_update(s, d, &self.padd[..self.pna], &self.psub[..self.pns], &self.xadd[..self.xna], &self.xsub[..self.xns]);
        }
        self.acc[dst].orient[persp] = self.acc[src].orient[persp];
        self.xok[dst][persp] = true;
    }

    fn ensure(&mut self, net: &Network, ply: usize) {
        let mut k = ply;
        while !self.ok[k] {
            k -= 1;
        }
        for j in k + 1..=ply {
            let (done, rest) = self.acc.split_at_mut(j);
            net.apply(&done[j - 1], &self.dirty[j], &mut rest[0]);
            self.ok[j] = true;
        }
    }
}

pub struct Searcher {
    net: Option<Arc<Network>>,
    /// The net reads the fifty-move bucket: its bucket is part of the hash-table key.
    hm_key: bool,
    /// Prefetch a child's hash entry as soon as its move is picked (nets with
    /// combined, lazily updated accumulators: little work then separates the
    /// usual prefetch after `make` from the child's probe; +2-3% nodes/s with
    /// TG1). The eager plain-net update already hides that fetch (-2% there).
    early_tt_prefetch: bool,
    /// `lmr_formula` for every (depth, moves searched) below 64, per search.
    lmr_table: Box<[[i32; 64]; 64]>,
    nn: Box<NnueStack>,
    /// Butterfly history [side][from][to].
    /// [side][from attacked][to attacked][from][to] (the attacked indices are
    /// 0 unless `ThreatHistory` is on).
    history: Box<[[[[[i32; 64]; 64]; 2]; 2]; 2]>,
    /// Squares the opponent attacks at each ply's node (for `ThreatHistory`).
    threat_bb: [u64; MAX_PLY + 2],
    /// The same by attacker, from the same pass (for `ThreatOrdering`).
    threats_at: [Threats; MAX_PLY + 2],
    /// `threat_bb[ply]` is this visit's (the hash move can be searched first,
    /// before it is computed).
    threat_ok: [bool; MAX_PLY + 2],
    /// The move that led to each ply (Move::NULL after a null move / at the root).
    moves: [Move; MAX_PLY + 2],
    /// Moves searched at each ply before the one being searched now.
    move_count: [usize; MAX_PLY + 2],
    /// Beta cutoffs in the move loops of each ply since the node two plies
    /// up was entered (`CutoffCnt`).
    cutoff_cnt: [u32; MAX_PLY + 3],
    /// SearchV2 (V2TtTrust): how often hash moves turned out best lately, -HIST_MAX..HIST_MAX.
    tt_trust: i32,
    /// Pawn-structure history: [pawn key % PAWN_HIST][piece][to].
    pawn_hist: Vec<i16>,
    /// Continuation history [previous piece-square][piece-square], flat.
    cont: Vec<i16>,
    /// Capture history [piece][to][captured type].
    capt: Box<[[[i32; 6]; 64]; 12]>,
    /// Pawn-structure correction of the static eval [side][pawn key], flat.
    /// 16-bit entries (|value| <= CORR_MAX): half the memory traffic of 32.
    corr: Vec<i16>,
    /// Non-pawn correction [side to move][piece colour][that colour's non-pawn key], flat.
    corr_np: Vec<i16>,
    /// Correction by the last two moves [piece-square before last][last piece-square], flat.
    corr_cont: Vec<i16>,
    /// CorrSf tables: [stm][pawn key], [stm][minor key], [stm][colour][that colour's
    /// non-pawn key], [earlier piece-square][last piece-square]; entries +-CSF_LIMIT.
    csf_pawn: Vec<i16>,
    csf_minor: Vec<i16>,
    csf_np: Vec<i16>,
    csf_cont: Vec<i16>,
    killers: [[Move; 2]; MAX_PLY + 2],
    evals: [i32; MAX_PLY + 2],
    /// The net's raw eval at each ply's node (-INF in check), for `NullEvalReuse`.
    raw_evals: [i32; MAX_PLY + 2],
    /// The late-move reduction the parent applied to the search of this ply's
    /// node (0 if none), read once on entry (hindsight extension/reduction).
    reductions: [i32; MAX_PLY + 2],
    /// Each ply's node is on, or was once on, a principal variation (`TtPvProp`).
    pv_flag: [bool; MAX_PLY + 2],
    /// SearchV2: quiet history near the root [ply][from * 64 + to].
    low_ply: Box<[[i16; 4096]; LOW_PLY]>,
    /// SearchV2: the history score of the move that led to each ply.
    stat_score: [i32; MAX_PLY + 2],
    /// SearchV2 (V2NmpPrior): null-move cutoffs so far among the moves of the node before `ply`.
    null_cuts: [i32; MAX_PLY + 2],
    /// SearchV2 (V2EvalRecord): the best gain in static evaluation of this node's reduced moves (-INF: none yet).
    eval_record: [i32; MAX_PLY + 2],
    /// SearchV2 (V2Lateral): doublings of the move numbers on the path to `ply`.
    lateral: [i32; MAX_PLY + 2],
    /// Depths in a row with the same best move and about the same score (V2AspStable).
    root_steady: i32,
    /// SearchV2: each ply's node found a hash entry.
    tt_hit: [bool; MAX_PLY + 2],
    /// SearchV2: the root window's width in this aspiration step.
    root_delta: i32,
    /// TmCarry: the time scale the previous search stopped at, and its score
    /// (i32::MIN: none this game).
    last_scale: f64,
    last_score: i32,
    /// SearchV2: ln(depth) x ln(moves) x V2LmrMult, in 1/1024 ply.
    lmr2: Box<[[i32; 64]; 64]>,
    /// `cutstats`: RfpSf is off from this ply down (a verification search).
    #[cfg(feature = "cutstats")]
    cs_skip: usize,
    /// piece * 64 + to of the move that led to each ply (NO_KEY after a null move / at the root).
    cont_key: [usize; MAX_PLY + 2],
    /// Plies since the last null move at each ply (u16::MAX: none since the
    /// root): repetitions are only looked for after it.
    plies_from_null: [u16; MAX_PLY + 2],
    /// The move a singular-extension search leaves out at each ply.
    excluded: [Move; MAX_PLY + 2],
    pv: Box<[[Move; MAX_PLY + 1]; MAX_PLY + 1]>,
    pv_len: [usize; MAX_PLY + 1],
    /// Hashes of the positions before the one being searched (game + path).
    hashes: Vec<u64>,
    pub nodes: u64,
    synced_nodes: u64,
    /// Nodes spent under each root move this search, by from * 64 + to.
    root_nodes: Box<[u64; 4096]>,
    /// Root moves skipped this search (MultiPV: the lines already found).
    root_excluded: Vec<Move>,
    /// Other threads search along (node limits then count theirs too).
    has_helpers: bool,
    seldepth: usize,
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    node_limit: u64,
    root_depth: i32,
    /// Null moves are off below this ply during a null-move verification search.
    nmp_min_ply: usize,
    stopped: bool,
    pondering: bool,
    contempt: i32,
    root_stm: usize,
    /// Index of the root position in `hashes` (positions before it are game history).
    root_index: usize,
    /// Print UCI `info` lines (the main thread only).
    pub print_info: bool,
    /// The main thread owns the clock; helpers run until told to stop.
    pub is_main: bool,
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

#[inline]
fn score_from_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s - ply as i32
    } else if s <= -MATE_BOUND {
        s + ply as i32
    } else {
        s
    }
}

pub fn format_score(s: i32) -> String {
    if s >= MATE_IN_MAX {
        format!("mate {}", (MATE - s + 1) / 2)
    } else if s <= -MATE_IN_MAX {
        format!("mate {}", -(MATE + s) / 2)
    } else if s >= MATE_BOUND {
        // A tablebase win, as Stockfish shows it: 200 pawns less the distance.
        format!("cp {}", 20_000 - (TB_WIN - s))
    } else if s <= -MATE_BOUND {
        format!("cp {}", -20_000 + (TB_WIN + s))
    } else {
        format!("cp {s}")
    }
}

/// The win/draw/loss model's parameters for `pieces` on the board: `a`, the
/// score the side to move wins with half the time, and `b`, the slope.
/// Fitted on our own self-play (2026-12-09: 18.8M gen14 positions, played and
/// scored by TG13 at 5,000 nodes, search score against the game's result):
/// the score that wins half the time is ~2.6 pawns of our units with a full
/// board and ~4.4 with 8 pieces or fewer. (Previous fit, gen3: 1.5 and 5.1.)
pub fn wdl_params(pieces: u32) -> (f64, f64) {
    const P: [f64; 5] = [5.0, 11.5, 17.5, 23.5, 29.5];
    const A: [f64; 5] = [436.0, 370.0, 330.0, 304.0, 256.0];
    const B: [f64; 5] = [106.0, 118.0, 134.0, 162.0, 172.0];
    let p = (pieces as f64).clamp(P[0], P[4]);
    let i = (0..4).find(|&i| p <= P[i + 1]).unwrap_or(3);
    let t = (p - P[i]) / (P[i + 1] - P[i]);
    (A[i] + t * (A[i + 1] - A[i]), B[i] + t * (B[i + 1] - B[i]))
}

/// Win/draw/loss chances (per mille, side to move) for a score with `pieces`
/// on the board (`wdl_params`).
pub fn wdl(score: i32, pieces: u32) -> (u32, u32, u32) {
    if score >= MATE_BOUND {
        return (1000, 0, 0);
    }
    if score <= -MATE_BOUND {
        return (0, 0, 1000);
    }
    let (a, b) = wdl_params(pieces);
    let s = score as f64;
    let w = (1000.0 / (1.0 + ((a - s) / b).exp())).round() as u32;
    let l = (1000.0 / (1.0 + ((a + s) / b).exp())).round() as u32;
    (w, 1000 - w - l, l)
}

/// The score for an info line: with `normalize` (NormalizeScore), centipawns
/// scaled as Stockfish's are, so that +1.00 means a 50% chance to win with
/// this much material on the board (`wdl_params`); mates and tablebase
/// results as `format_score`.
fn info_score(s: i32, pos: &Position, normalize: bool) -> String {
    if !normalize || s.abs() >= MATE_BOUND {
        return format_score(s);
    }
    format!("cp {}", normalized(s, pos))
}

/// `s` in centipawns scaled as Stockfish's are (`info_score`); mate and
/// tablebase scores as they are.
pub fn normalized(s: i32, pos: &Position) -> i32 {
    if s.abs() >= MATE_BOUND {
        return s;
    }
    let (a, _) = wdl_params(pos.occ().count_ones());
    (s as f64 * 100.0 / a).round() as i32
}

/// " wdl W D L" for an info line when asked for (UCI_ShowWDL), else "".
fn wdl_text(show: bool, score: i32, pos: &Position) -> String {
    if !show {
        return String::new();
    }
    let (w, d, l) = wdl(score, pos.occ().count_ones());
    format!(" wdl {w} {d} {l}")
}

fn captured_type(pos: &Position, m: Move) -> usize {
    if m.is_ep() { PAWN } else { piece_type(pos.board[m.to()]) }
}

/// Static exchange evaluation: does `m` win at least `threshold` once all
/// captures on its target square are played out, cheapest attacker first?
pub fn see(pos: &Position, m: Move, threshold: i32) -> bool {
    if m.is_castle() {
        return threshold <= 0;
    }
    let (from, to) = (m.from(), m.to());
    let mut gain = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
    let mut next_victim = piece_type(pos.board[from]);
    if m.is_promo() {
        gain += SEE_VALUE[m.promo_piece()] - SEE_VALUE[PAWN];
        next_victim = m.promo_piece();
    }
    let mut balance = gain - threshold;
    if balance < 0 {
        return false;
    }
    balance -= SEE_VALUE[next_victim];
    if balance >= 0 {
        return true;
    }
    let mut occ = (pos.occ() ^ bb(from)) | bb(to);
    if m.is_ep() {
        occ ^= bb(to ^ 8);
    }
    let bishops = pos.pieces[BISHOP] | pos.pieces[QUEEN];
    let rooks = pos.pieces[ROOK] | pos.pieces[QUEEN];
    let mut attackers = pos.attackers_to(to, occ) & occ;
    let mut color = pos.stm ^ 1;
    // Absolute pins: a pinned piece cannot recapture while its pinner is on
    // the board, unless the capture stays on the pin line (review 2026-12-07:
    // in 4k3/4n3/8/3p4/2B5/8/8/4R1K1 w Bxd5 was scored as losing a bishop,
    // though Ne7xd5 is illegal). Found only when the exchange gets this far.
    let mut pins: [[(u8, u8); 8]; 2] = [[(0, 0); 8]; 2];
    let mut n_pins = [0usize; 2];
    let mut pins_known = false;
    loop {
        let mut mine = attackers & pos.colors[color];
        if mine == 0 {
            break;
        }
        if !pins_known {
            pins_known = true;
            let start = pos.occ();
            for c in [WHITE, BLACK] {
                let k = pos.king_sq(c);
                let mut snipers = ((rook_attacks(k, 0) & (pos.pieces[ROOK] | pos.pieces[QUEEN]))
                    | (bishop_attacks(k, 0) & (pos.pieces[BISHOP] | pos.pieces[QUEEN])))
                    & pos.colors[c ^ 1];
                while snipers != 0 && n_pins[c] < 8 {
                    let s = pop_lsb(&mut snipers);
                    let b = between(k, s) & start;
                    if b.count_ones() == 1 && b & pos.colors[c] != 0 {
                        pins[c][n_pins[c]] = (lsb(b) as u8, s as u8);
                        n_pins[c] += 1;
                    }
                }
            }
        }
        for &(p, s) in &pins[color][..n_pins[color]] {
            let (p, s) = (p as usize, s as usize);
            if mine & bb(p) != 0 && occ & bb(s) != 0 && (between(pos.king_sq(color), s) | bb(s)) & bb(to) == 0 {
                mine &= !bb(p);
            }
        }
        if mine == 0 {
            break;
        }
        let mut pt = PAWN;
        while mine & pos.pieces[pt] == 0 {
            pt += 1;
        }
        occ ^= bb(lsb(mine & pos.pieces[pt]));
        if pt == PAWN || pt == BISHOP || pt == QUEEN {
            attackers |= bishop_attacks(to, occ) & bishops;
        }
        if pt == ROOK || pt == QUEEN {
            attackers |= rook_attacks(to, occ) & rooks;
        }
        attackers &= occ;
        color ^= 1;
        balance = -balance - 1 - SEE_VALUE[pt];
        if balance >= 0 {
            // A king cannot capture into a defended square.
            if pt == KING && attackers & pos.colors[color] != 0 {
                color ^= 1;
            }
            break;
        }
    }
    pos.stm != color
}

/// Whether the position with `hash` (after `hashes`, the positions before
/// it, of which `root_index` is the search's root) is a draw by repetition;
/// see `Searcher::is_repetition`.
fn repetition(hashes: &[u64], root_index: usize, hash: u64, halfmove: usize, threefold: bool) -> bool {
    let n = hashes.len();
    let limit = halfmove.min(n);
    let mut seen_before = false;
    let mut d = 4;
    while d <= limit {
        let j = n - d;
        if hashes[j] == hash {
            if !threefold || j > root_index || seen_before {
                return true;
            }
            seen_before = true;
        }
        d += 2;
    }
    false
}

/// The best-scored move of `list[i..]`, swapped to `i`: the highest score,
/// the earliest on ties (as a left-to-right scan keeping the first maximum).
/// The maximum is one branch-free pass the compiler vectorises, then its
/// first position; the scan with a compare-and-branch per move was 4-6% of
/// all instructions (2026-12-07).
#[inline(always)]
fn pick(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], i: usize) -> Move {
    let rest = &scores[i..list.len()];
    let m = rest.iter().copied().fold(i32::MIN, i32::max);
    let best = i + rest.iter().position(|&s| s == m).unwrap_or(0);
    list.swap(i, best);
    scores.swap(i, best);
    list.get(i)
}

/// Drops the quiet moves that don't give check from `list[start..]`, keeping
/// the rest and their scores in order: once move-count or futility pruning
/// applies at a node, it applies to every later quiet move but checks.
fn drop_quiets(pos: &Position, list: &mut MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
    let ci = pos.check_info();
    let mut n = start;
    for j in start..list.len() {
        let m = list.get(j);
        if m.is_noisy() || pos.gives_check_fast(m, &ci) {
            list.set(n, m);
            scores[n] = scores[j];
            n += 1;
        }
    }
    list.truncate(n);
}

/// Squares the opponent attacks with pawns, with minor pieces (or pawns), and
/// with rooks (or anything cheaper): a piece standing on one of these to a
/// cheaper attacker is in danger.
#[derive(Clone, Copy)]
struct Threats {
    by_pawns: u64,
    by_minors: u64,
    by_rooks: u64,
}

impl Threats {
    fn of(pos: &Position) -> Threats {
        let them = pos.stm ^ 1;
        let occ = pos.occ();
        let mut by_pawns = 0u64;
        let mut b = pos.pieces_of(them, PAWN);
        while b != 0 {
            by_pawns |= PAWN_ATTACKS[them][pop_lsb(&mut b)];
        }
        let mut by_minors = by_pawns;
        let mut b = pos.pieces_of(them, KNIGHT);
        while b != 0 {
            by_minors |= KNIGHT_ATTACKS[pop_lsb(&mut b)];
        }
        let mut b = pos.pieces_of(them, BISHOP);
        while b != 0 {
            by_minors |= bishop_attacks(pop_lsb(&mut b), occ);
        }
        let mut by_rooks = by_minors;
        let mut b = pos.pieces_of(them, ROOK);
        while b != 0 {
            by_rooks |= rook_attacks(pop_lsb(&mut b), occ);
        }
        Threats { by_pawns, by_minors, by_rooks }
    }

    /// How many of the mover's pieces stand attacked by a cheaper piece.
    #[inline]
    fn en_prise(&self, pos: &Position) -> u32 {
        let us = pos.stm;
        ((pos.pieces_of(us, KNIGHT) | pos.pieces_of(us, BISHOP)) & self.by_pawns).count_ones()
            + (pos.pieces_of(us, ROOK) & self.by_minors).count_ones()
            + (pos.pieces_of(us, QUEEN) & self.by_rooks).count_ones()
    }

    /// Ordering bonus for a quiet move: escaping a cheaper attacker is good,
    /// stepping into one is bad.
    #[inline]
    fn quiet_bonus(&self, pos: &Position, m: Move) -> i32 {
        let (danger, value) = match piece_type(pos.board[m.from()]) {
            QUEEN => (self.by_rooks, 12_000),
            ROOK => (self.by_minors, 8_000),
            KNIGHT | BISHOP => (self.by_pawns, 6_000),
            _ => return 0,
        };
        let from_attacked = danger & bb(m.from()) != 0;
        let to_attacked = danger & bb(m.to()) != 0;
        match (from_attacked, to_attacked) {
            (true, false) => value,
            (false, true) => -value,
            _ => 0,
        }
    }
}

#[inline(always)]
fn gravity(v: &mut i32, bonus: i32) {
    *v += bonus - *v * bonus.abs() / HIST_MAX;
}

#[inline(always)]
fn gravity16(v: &mut i16, bonus: i32) {
    let mut x = *v as i32;
    gravity(&mut x, bonus);
    *v = x as i16;
}

#[inline(always)]
fn stat_bonus(depth: i32) -> i32 {
    (get(P::BonusMult) * depth - get(P::BonusBase)).clamp(0, get(P::BonusMax))
}

#[inline(always)]
fn stat_malus(depth: i32) -> i32 {
    (get(P::MalusMult) * depth - get(P::MalusBase)).clamp(0, get(P::MalusMax))
}

/// Searches with every searcher: `searchers[0]` is the main thread (it owns
/// the clock and the answer), the rest are Lazy SMP helpers.
pub fn go_smp(searchers: &mut [Box<Searcher>], pos: &Position, game: &[u64], limits: &Limits, shared: &Shared) -> SearchResult {
    shared.nodes.store(0, Relaxed);
    let (main, helpers) = searchers.split_first_mut().expect("at least one searcher");
    main.is_main = true;
    main.has_helpers = !helpers.is_empty();
    if helpers.is_empty() {
        return main.go(pos, game, limits, shared);
    }
    // The same contempt: its draw scores go into the shared table.
    let helper_limits = Limits { infinite: true, contempt: limits.contempt, searchmoves: limits.searchmoves.clone(), ..Default::default() };
    std::thread::scope(|s| {
        let running: Vec<_> = helpers
            .iter_mut()
            .map(|h| {
                h.is_main = false;
                h.has_helpers = false;
                h.print_info = false;
                let hl = &helper_limits;
                std::thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn_scoped(s, move || h.go(pos, game, hl, shared))
                    .expect("spawn helper thread")
            })
            .collect();
        let r = main.go(pos, game, limits, shared);
        shared.stop.store(true, Relaxed);
        if get(P::SmpVote) == 0 || limits.multipv > 1 {
            return r;
        }
        let nodes = r.nodes;
        let all: Vec<SearchResult> = std::iter::once(r).chain(running.into_iter().map(|h| h.join().expect("helper thread"))).collect();
        SearchResult { nodes, ..vote(all) }
    })
}

/// The result to play when every thread has a say: each votes for its move
/// with more weight the deeper it got and the better it scores it, and the
/// move with the most weight wins, as told by its strongest voter. A mate the
/// main thread found is played; ties go to the earlier thread.
fn vote(all: Vec<SearchResult>) -> SearchResult {
    let voters: Vec<&SearchResult> = all.iter().filter(|r| r.depth > 0 && !r.best.is_null()).collect();
    if voters.is_empty() || all[0].score.abs() >= MATE_BOUND {
        return all.into_iter().next().expect("the main thread's result");
    }
    let worst = voters.iter().map(|r| r.score).min().unwrap_or(0);
    let weight = |r: &SearchResult| i64::from(r.score - worst + 10) * i64::from(r.depth);
    let total = |m: Move| voters.iter().filter(|r| r.best == m).map(|r| weight(r)).sum::<i64>();
    let mut best = voters[0];
    for &r in &voters[1..] {
        if (total(r.best), weight(r)) > (total(best.best), if r.best == best.best { weight(best) } else { i64::MAX }) {
            best = r;
        }
    }
    best.clone()
}

impl Searcher {
    pub fn new() -> Searcher {
        Searcher {
            net: None,
            hm_key: false,
            early_tt_prefetch: false,
            lmr_table: Box::new([[0; 64]; 64]),
            nn: Box::new(NnueStack::new()),
            history: Box::new([[[[[0; 64]; 64]; 2]; 2]; 2]),
            threat_bb: [0; MAX_PLY + 2],
            threats_at: [Threats { by_pawns: 0, by_minors: 0, by_rooks: 0 }; MAX_PLY + 2],
            threat_ok: [false; MAX_PLY + 2],
            moves: [Move::NULL; MAX_PLY + 2],
            move_count: [0; MAX_PLY + 2],
            cutoff_cnt: [0; MAX_PLY + 3],
            tt_trust: 0,
            pawn_hist: vec![0; PAWN_HIST * PIECE_SQ],
            cont: vec![0; PIECE_SQ * PIECE_SQ],
            capt: Box::new([[[0; 6]; 64]; 12]),
            corr: vec![0; 2 * CORR_SIZE],
            corr_np: vec![0; 4 * CORR_SIZE],
            corr_cont: vec![0; PIECE_SQ * PIECE_SQ],
            csf_pawn: vec![0; 2 * CSF_SIZE],
            csf_minor: vec![0; 2 * CSF_SIZE],
            csf_np: vec![0; 4 * CSF_SIZE],
            csf_cont: vec![0; PIECE_SQ * PIECE_SQ],
            killers: [[Move::NULL; 2]; MAX_PLY + 2],
            evals: [0; MAX_PLY + 2],
            raw_evals: [0; MAX_PLY + 2],
            reductions: [0; MAX_PLY + 2],
            pv_flag: [false; MAX_PLY + 2],
            low_ply: Box::new([[0; 4096]; LOW_PLY]),
            stat_score: [0; MAX_PLY + 2],
            null_cuts: [0; MAX_PLY + 2],
            eval_record: [-INF; MAX_PLY + 2],
            lateral: [0; MAX_PLY + 2],
            root_steady: 0,
            tt_hit: [false; MAX_PLY + 2],
            root_delta: 1,
            last_scale: 1.0,
            last_score: i32::MIN,
            lmr2: Box::new([[0; 64]; 64]),
            #[cfg(feature = "cutstats")]
            cs_skip: usize::MAX,
            cont_key: [NO_KEY; MAX_PLY + 2],
            plies_from_null: [u16::MAX; MAX_PLY + 2],
            excluded: [Move::NULL; MAX_PLY + 2],
            pv: Box::new([[Move::NULL; MAX_PLY + 1]; MAX_PLY + 1]),
            pv_len: [0; MAX_PLY + 1],
            hashes: Vec::with_capacity(1024),
            nodes: 0,
            synced_nodes: 0,
            root_nodes: Box::new([0; 4096]),
            root_excluded: Vec::new(),
            has_helpers: false,
            seldepth: 0,
            start: Instant::now(),
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
            node_limit: u64::MAX,
            root_depth: 0,
            nmp_min_ply: 0,
            stopped: false,
            pondering: false,
            contempt: 0,
            root_stm: 0,
            root_index: 0,
            print_info: true,
            is_main: true,
        }
    }

    /// Forget everything learned (new game).
    pub fn clear(&mut self) {
        self.tt_trust = 0;
        *self.history = [[[[[0; 64]; 64]; 2]; 2]; 2];
        self.pawn_hist.iter_mut().for_each(|v| *v = 0);
        self.cont.iter_mut().for_each(|v| *v = 0);
        *self.capt = [[[0; 6]; 64]; 12];
        self.corr.iter_mut().for_each(|v| *v = 0);
        self.corr_np.iter_mut().for_each(|v| *v = 0);
        self.corr_cont.iter_mut().for_each(|v| *v = 0);
        self.csf_pawn.iter_mut().for_each(|v| *v = 0);
        self.csf_minor.iter_mut().for_each(|v| *v = 0);
        self.csf_np.iter_mut().for_each(|v| *v = 0);
        self.csf_cont.iter_mut().for_each(|v| *v = 0);
        self.killers = [[Move::NULL; 2]; MAX_PLY + 2];
        *self.low_ply = [[0; 4096]; LOW_PLY];
        self.last_scale = 1.0;
        self.last_score = i32::MIN;
    }

    fn set_time(&mut self, limits: &Limits, fullmove: u32, stm: usize) {
        self.soft_ms = u64::MAX;
        self.hard_ms = u64::MAX;
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        if limits.infinite {
            return;
        }
        let overhead = limits.move_overhead;
        if let Some(mt) = limits.movetime {
            // All of it: only the hard limit, no early stop for a clear move.
            self.hard_ms = mt.saturating_sub(overhead).max(1);
        } else if let Some(time) = limits.time {
            let avail = time.saturating_sub(overhead).max(1);
            // Without an increment the clock must last the whole game: plan
            // over more moves (1+0 games ended with 1 s left after 57 moves at
            // a 30-move horizon).
            // With an increment, `TmReserve` plans over 30 moves and counts
            // half the increment (Lichess lag eats part of it), so the clock
            // settles around 15-20 s in 1+1 instead of ~5 s.
            let reserve = get(P::TmReserve) != 0 && limits.inc > 0;
            let sudden = limits.inc == 0 && limits.movestogo.is_none();
            let mtg = limits
                .movestogo
                .unwrap_or(if limits.inc == 0 {
                    get(P::TmMtgNoInc) as u64 + u64::from(fullmove.saturating_sub(1)) * get(P::TmSdGrow) as u64 / 100
                } else if reserve {
                    30
                } else {
                    get(P::TmMtgInc) as u64
                })
                .clamp(1, if sudden && get(P::TmSdGrow) != 0 { 100 } else { 50 });
            let base = if get(P::TmLag) != 0 {
                // The overhead (network lag on Lichess) is paid on every move,
                // not once: plan with the clock left after paying it for each
                // move to go.
                // (Floored, so a low clock still gets a few milliseconds.)
                ((time + limits.inc * (mtg - 1)).saturating_sub(overhead * (mtg + 2)) / mtg).max(avail / (4 * mtg))
            } else {
                avail / mtg + if reserve { limits.inc * 2 / 4 } else { limits.inc * get(P::TmIncPct) as u64 / 100 }
            }
            .max(1);
            // TmPlyShare: the share grows with the game's ply (per mille, slope in tenths).
            let base = if get(P::TmPlyShare) != 0 && limits.movestogo.is_none() {
                let ply = (u64::from(fullmove.max(1)) - 1) * 2 + stm as u64;
                let share = (get(P::TmShareBase) as f64 + get(P::TmShareSlope) as f64 / 10.0 * ((ply + 4) as f64).sqrt()).min(get(P::TmShareMax) as f64);
                let left = (time + limits.inc * 49).saturating_sub(overhead * 52);
                ((left as f64 * share / 1000.0) as u64).max(avail / 200).max(1)
            } else {
                base
            };
            // TmOppClock: with more time than the opponent over the moves to
            // go, spend more of it; with less, save some.
            let base = match (get(P::TmOppClock), limits.opp_time) {
                (pct, Some(opp)) if pct != 0 => {
                    let (own, opp) = ((time + limits.inc * mtg) as f64, (opp + limits.opp_inc * mtg) as f64);
                    ((base as f64 * (1.0 + pct as f64 / 100.0 * (own - opp) / (own + opp).max(1.0))) as u64).max(1)
                }
                _ => base,
            };
            self.hard_ms = if get(P::TmHardClock) != 0 {
                avail * get(P::TmHardClockPct) as u64 / 100
            } else {
                (base * get(P::TmHardMult) as u64 / 100).min(avail * get(P::TmHardMaxPct) as u64 / 100)
            }
            .max(1);
            if sudden && get(P::TmSdHardPct) != 0 {
                self.hard_ms = self.hard_ms.min(base * get(P::TmSdHardPct) as u64 / 100).max(1);
            }
            self.soft_ms = (base * get(P::TmSoftPct) as u64 / 100).min(self.hard_ms);
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn check_stop(&mut self, shared: &Shared) {
        shared.nodes.fetch_add(self.nodes - self.synced_nodes, Relaxed);
        self.synced_nodes = self.nodes;
        if !self.is_main {
            if shared.stop.load(Relaxed) {
                self.stopped = true;
            }
            return;
        }
        self.check_ponderhit(shared);
        if self.root_depth <= 1 {
            return; // always finish depth 1 so there is a move to play
        }
        if shared.stop.load(Relaxed) {
            self.stopped = true;
            return;
        }
        if !self.pondering && (self.spent(shared) >= self.node_limit || self.elapsed_ms() >= self.hard_ms) {
            self.stopped = true;
        }
    }

    /// Nodes that count towards `go nodes`: every thread's.
    fn spent(&self, shared: &Shared) -> u64 {
        if self.has_helpers { shared.nodes.load(Relaxed) + self.nodes - self.synced_nodes } else { self.nodes }
    }

    /// UCI: no bestmove during `go infinite` before `stop`, nor while
    /// pondering, even with nothing left to search.
    fn wait_for_stop(&self, infinite: bool, shared: &Shared) {
        while self.is_main && !shared.stop.load(Relaxed) && (infinite || (self.pondering && !shared.ponderhit.load(Relaxed))) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The predicted move was played: the clock starts now (with
    /// `PonderKeep`, the pondering so far counts towards this move's time).
    fn check_ponderhit(&mut self, shared: &Shared) {
        if self.pondering && shared.ponderhit.load(Relaxed) {
            self.pondering = false;
            if get(P::PonderKeep) == 0 {
                self.start = Instant::now();
            }
        }
    }

    /// Whether the side to move can play a reversible move back to a position
    /// earlier in this search (so the node can score at least a draw). Only
    /// positions inside the search, with no null move in between.
    fn upcoming_repetition(&self, pos: &Position, ply: usize) -> bool {
        let mut end = (pos.halfmove as usize).min(ply);
        if end < 3 {
            return false;
        }
        if let Some(k) = (0..end).find(|&k| self.cont_key[ply - k] == NO_KEY) {
            end = k;
        }
        let n = self.hashes.len();
        let occ = pos.occ();
        let c = &*CUCKOO;
        let mut i = 3;
        while i <= end {
            let key = pos.hash ^ self.hashes[n - i];
            let mut j = cuckoo_h1(key);
            if c.keys[j] != key {
                j = cuckoo_h2(key);
            }
            if c.keys[j] == key {
                let (s1, s2) = c.moves[j];
                if between(s1 as usize, s2 as usize) & occ == 0 {
                    return true;
                }
            }
            i += 2;
        }
        false
    }

    #[inline]
    fn lmr(&self, depth: i32, searched: usize) -> i32 {
        self.lmr_table[depth.clamp(1, 63) as usize][searched.clamp(1, 63)]
    }

    /// A draw by repetition. A repeat of a position inside this search counts
    /// at once (if it's good for someone, they can repeat again). With
    /// `RepThreefold`, a repeat of a position from before the search (the
    /// root included) only counts when that makes three: otherwise the
    /// opponent is free to play on, and treating it as a draw made the engine
    /// see draws everywhere in positions where both sides shuffle.
    ///
    /// Positions before a null move do not count: the pass is not a move
    /// (review 2026-12-07; the null child itself is the earliest that does).
    fn is_repetition(&self, pos: &Position, ply: usize) -> bool {
        let window = (pos.halfmove as usize).min(self.plies_from_null[ply] as usize);
        repetition(&self.hashes, self.root_index, pos.hash, window, get(P::RepThreefold) != 0)
    }

    /// Searches `pos`; `game` holds the hashes of the positions played before it.
    pub fn go(&mut self, pos: &Position, game: &[u64], limits: &Limits, shared: &Shared) -> SearchResult {
        self.start = Instant::now();
        for (d, row) in self.lmr_table.iter_mut().enumerate() {
            for (m, r) in row.iter_mut().enumerate() {
                *r = lmr_formula(d as i32, m);
            }
        }
        for (d, row) in self.lmr2.iter_mut().enumerate() {
            for (m, r) in row.iter_mut().enumerate() {
                *r = (LN[d.max(1)] * LN[m.max(1)] * get(P::V2LmrMult) as f64) as i32;
            }
        }
        // Low-ply history describes this search's root only.
        *self.low_ply = [[0; 4096]; LOW_PLY];
        self.set_time(limits, u32::from(pos.fullmove), pos.stm);
        self.nodes = 0;
        self.synced_nodes = 0;
        self.root_nodes.fill(0);
        self.stopped = false;
        self.pondering = limits.ponder && self.is_main;
        self.contempt = limits.contempt;
        self.root_stm = pos.stm;
        self.hashes.clear();
        self.hashes.extend_from_slice(game);
        self.root_index = game.len();
        self.killers = [[Move::NULL; 2]; MAX_PLY + 2];
        self.excluded = [Move::NULL; MAX_PLY + 2];
        self.cont_key[0] = NO_KEY;
        self.moves[0] = Move::NULL;
        // Per-ply notes a node leaves for its neighbours: none from the last search.
        self.cutoff_cnt = [0; MAX_PLY + 3];
        self.stat_score = [0; MAX_PLY + 2];
        self.null_cuts = [0; MAX_PLY + 2];
        self.eval_record = [-INF; MAX_PLY + 2];
        self.lateral = [0; MAX_PLY + 2];
        self.root_steady = 0;
        self.move_count = [0; MAX_PLY + 2];
        self.reductions = [0; MAX_PLY + 2];
        self.pv_flag = [false; MAX_PLY + 2];
        self.tt_hit = [false; MAX_PLY + 2];
        self.plies_from_null[0] = u16::MAX;
        self.net = crate::nnue::current();
        self.hm_key = self.net.as_ref().is_some_and(|n| n.x.hm);
        self.early_tt_prefetch = self.net.as_ref().is_some_and(|n| n.x.any());
        if let Some(net) = &self.net {
            net.refresh(pos, &mut self.nn.acc[0]);
            self.nn.ok[0] = true;
            self.nn.xok[0] = [false; 2];
            self.nn.hm[0] = hm_bucket(pos.halfmove);
            self.nn.null[0] = false;
            if net.x.any() {
                self.nn.ori[0] = [WHITE, BLACK].map(|persp| net.orient_of(&pos.pieces, &pos.colors, persp));
                self.nn.ensure_c(net, 0, pos);
            }
        }

        let mut root_moves = MoveList::new();
        generate_all(pos, &mut root_moves);
        if root_moves.is_empty() {
            let score = if pos.in_check() { -MATE } else { 0 };
            self.wait_for_stop(limits.infinite, shared);
            return SearchResult { best: Move::NULL, score, depth: 0, nodes: 0, pv: vec![], lines: vec![] };
        }

        // `searchmoves`: the other moves are left out at the root.
        let left_out: Vec<Move> = root_moves.iter().filter(|m| !limits.searchmoves.is_empty() && !limits.searchmoves.contains(m)).collect();
        if !left_out.is_empty() && left_out.len() < root_moves.len() {
            let mut chosen = MoveList::new();
            root_moves.iter().filter(|m| !left_out.contains(m)).for_each(|m| chosen.push(m));
            root_moves = chosen;
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        let mut result =
            SearchResult { best: root_moves.get(0), score: 0, depth: 0, nodes: 0, pv: vec![root_moves.get(0)], lines: vec![] };
        let mut stability = 0usize;
        let mut score_steady = 0usize;
        let mut prev_score = 0;
        let mut last_scale = 1.0f64;

        // MultiPV: after the best line, search again without the moves already
        // shown (main thread only; helpers keep searching the best line).
        let n_lines = if self.is_main { limits.multipv.clamp(1, root_moves.len()) } else { 1 };
        let mut lines: Vec<(i32, Vec<Move>)> = vec![(0, Vec::new()); n_lines];
        self.root_excluded.clone_from(&left_out);

        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.seldepth = 0;
            let score = self.aspiration(pos, depth, result.score, shared);
            if self.stopped {
                // The root's line holds a move only once its search was
                // finished and raised alpha.
                if get(P::UseUnfinished) != 0 && self.pv_len[0] > 0 && result.depth > 0 {
                    result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                    result.best = result.pv[0];
                }
                break;
            }
            let prev_best = result.best;
            if self.pv_len[0] > 0 {
                result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                result.best = result.pv[0];
            }
            self.root_steady = if result.best == prev_best && (score - result.score).abs() <= 10 { self.root_steady + 1 } else { 0 };
            result.score = score;
            result.depth = depth;
            if !self.is_main {
                continue;
            }
            if n_lines > 1 {
                lines[0] = (score, result.pv.clone());
                let mut done = 1;
                for k in 1..n_lines {
                    self.root_excluded = lines[..k].iter().filter_map(|(_, pv)| pv.first().copied()).chain(left_out.iter().copied()).collect();
                    let s = self.aspiration(pos, depth, lines[k].0, shared);
                    if self.stopped {
                        break;
                    }
                    lines[k] = (s, self.pv[0][..self.pv_len[0]].to_vec());
                    done = k + 1;
                }
                self.root_excluded.clone_from(&left_out);
                // A later line can come out ahead of an earlier one: best first.
                lines[..done].sort_by_key(|(s, _)| -s);
                (result.score, result.pv) = lines[0].clone();
                result.best = result.pv[0];
                // The lines as they stand: the best line (always from this depth,
                // so it matches `best` and `pv`), then the others from the depth
                // they were last searched at, without a move shown twice (when
                // time ran out partway, the best move may be another line's).
                let mut shown: Vec<Move> = Vec::with_capacity(n_lines);
                result.lines = lines
                    .iter()
                    .filter(|(_, pv)| !pv.is_empty())
                    .filter(|(_, pv)| {
                        let fresh = !shown.contains(&pv[0]);
                        shown.push(pv[0]);
                        fresh
                    })
                    .map(|(s, pv)| (*s, pv[0]))
                    .collect();
                if self.print_info {
                    let ms = self.elapsed_ms();
                    let total = shared.nodes.load(Relaxed) + self.nodes - self.synced_nodes;
                    for (k, (s, pv)) in lines[..done].iter().enumerate() {
                        let pv: Vec<String> = pv.iter().map(|m| m.to_uci()).collect();
                        println!(
                            "info depth {depth} seldepth {} multipv {} score {}{} nodes {total} nps {} hashfull {} time {ms} pv {}",
                            self.seldepth,
                            k + 1,
                            info_score(*s, pos, limits.normalize_score),
                            wdl_text(limits.show_wdl, *s, pos),
                            total * 1000 / ms.max(1),
                            shared.tt.hashfull(),
                            pv.join(" ")
                        );
                    }
                }
                if self.stopped {
                    break;
                }
            } else if self.print_info {
                let ms = self.elapsed_ms();
                let total = shared.nodes.load(Relaxed) + self.nodes - self.synced_nodes;
                let pv: Vec<String> = result.pv.iter().map(|m| m.to_uci()).collect();
                println!(
                    "info depth {depth} seldepth {} score {}{} nodes {total} nps {} hashfull {} time {ms} pv {}",
                    self.seldepth,
                    info_score(score, pos, limits.normalize_score),
                    wdl_text(limits.show_wdl, score, pos),
                    total * 1000 / ms.max(1),
                    shared.tt.hashfull(),
                    pv.join(" ")
                );
            }
            // Time: stop earlier when the best move is stable, later when it keeps
            // changing or the score is falling.
            stability = if result.best == prev_best { stability + 1 } else { 0 };
            let stab = [P::TmStab0, P::TmStab1, P::TmStab2, P::TmStab3, P::TmStab4][stability.min(4)];
            let mut scale = get(stab) as f64 / 1000.0;
            if depth >= 4 && score < prev_score - get(P::TmDropMargin) {
                scale *= get(P::TmDrop) as f64 / 1000.0;
            }
            // Score stability: a score that keeps moving needs more time.
            score_steady = if (score - prev_score).abs() <= 10 { score_steady + 1 } else { 0 };
            if get(P::TmScoreStab) != 0 && depth >= 4 {
                scale *= [1.25, 1.15, 1.0, 0.95, 0.9][score_steady.min(4)];
            }
            last_scale = scale;
            if get(P::TmCarry) != 0 && limits.time.is_some() {
                // Saved time from a stable previous move, and the score against where it ended.
                scale *= (1.0 + (1.0 - self.last_scale).max(0.0) * get(P::TmCarryW) as f64 / 100.0).min(1.4);
                if self.last_score != i32::MIN && depth >= 4 && score.abs() < MATE_BOUND && self.last_score.abs() < MATE_BOUND {
                    scale *= (1.0 + (self.last_score - score) as f64 * get(P::TmPrevW) as f64 / 10000.0).clamp(0.85, 1.5);
                }
            }
            scale = scale.min(get(P::TmScaleMax) as f64 / 1000.0);
            // Effort: when the best move took most of the nodes the choice is
            // clear; when the search was spread out, think longer.
            if get(P::NodeTm) != 0 && depth >= 6 && self.nodes > 0 {
                let frac = self.root_nodes[result.best.from() * 64 + result.best.to()] as f64 / self.nodes as f64;
                scale *= (1.6 - frac).clamp(0.7, 1.5);
            }
            prev_score = score;
            let soft = (self.soft_ms as f64 * scale) as u64;
            self.check_ponderhit(shared);
            if shared.stop.load(Relaxed) {
                break;
            }
            if limits.mate.is_some_and(|n| score.abs() >= MATE - 2 * n) {
                break;
            }
            if !self.pondering
                && (self.elapsed_ms() >= soft.min(self.hard_ms)
                    || self.spent(shared) >= self.node_limit
                    || self.nodes >= limits.soft_nodes.unwrap_or(u64::MAX)
                    // Only one legal move: nothing to think about on the clock.
                    || (root_moves.len() == 1 && limits.time.is_some() && depth >= 4))
            {
                break;
            }
        }
        if limits.time.is_some() {
            self.last_scale = last_scale;
            self.last_score = prev_score;
        }
        self.wait_for_stop(limits.infinite, shared);
        shared.nodes.fetch_add(self.nodes - self.synced_nodes, Relaxed);
        self.synced_nodes = self.nodes;
        result.nodes = self.nodes;
        result
    }

    fn aspiration(&mut self, pos: &Position, depth: i32, prev: i32, shared: &Shared) -> i32 {
        let mut delta = (get(P::AspDelta) - self.root_steady.min(get(P::V2AspStable))).max(4);
        let (mut alpha, mut beta) =
            if depth >= 5 { ((prev - delta).max(-INF), (prev + delta).min(INF)) } else { (-INF, INF) };
        let mut d = depth;
        loop {
            let score = if get(P::SearchV2) != 0 {
                self.root_delta = (beta - alpha).max(1);
                self.search2(pos, d, 0, alpha, beta, false, shared)
            } else {
                self.negamax(pos, d, 0, alpha, beta, false, false, shared)
            };
            if self.stopped {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INF);
                d = depth;
            } else if score >= beta {
                beta = (score + delta).min(INF);
                // a fail high is usually confirmed with less depth
                if get(P::AspFailHigh) != 0 {
                    d = (d - 1).max(depth - 3).max(1);
                }
            } else {
                return score;
            }
            delta += delta * get(P::AspGrowth) / 100;
        }
    }

    /// A draw from the side to move's view: worse for the root side by `contempt`.
    #[inline]
    fn draw_score(&self, pos: &Position) -> i32 {
        if pos.stm == self.root_stm { -self.contempt } else { self.contempt }
    }

    /// A quiet move can deliver checkmate on the same ply the fifty-move clock reaches 100.
    fn fifty_move_score(&self, pos: &Position, ply: usize) -> i32 {
        if pos.in_check() {
            let mut evasions = MoveList::new();
            generate_all(pos, &mut evasions);
            if evasions.is_empty() {
                return -MATE + ply as i32;
            }
        }
        self.draw_score(pos)
    }

    /// Uncorrected static evaluation (NNUE when loaded, else hand-written).
    #[inline]
    fn raw_eval(&mut self, pos: &Position, ply: usize) -> i32 {
        #[cfg(feature = "evalstats")]
        EVALS.fetch_add(1, Relaxed);
        match &self.net {
            Some(net) => {
                let v = if net.x.any() {
                    let t = self.nn.ensure_c(net, ply, pos);
                    #[cfg(feature = "verify-acc")]
                    verify_combined(net, &self.nn.acc[t], pos);
                    net.evaluate_combined(&self.nn.acc[t], pos)
                } else {
                    self.nn.ensure(net, ply);
                    net.evaluate(&self.nn.acc[ply], pos)
                };
                v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
            }
            None => evaluate(pos),
        }
    }

    #[inline]
    fn corr_index(pos: &Position) -> usize {
        let queens = if get(P::V2CorrQueens) != 0 && pos.pieces[QUEEN] != 0 { 0x5A5 } else { 0 };
        pos.stm * CORR_SIZE + ((pos.pawn_hash as usize ^ queens) & (CORR_SIZE - 1))
    }

    #[inline]
    fn np_index(pos: &Position, color: usize) -> usize {
        (pos.stm * 2 + color) * CORR_SIZE + (pos.np_hash[color] as usize & (CORR_SIZE - 1))
    }

    /// Index into `corr_cont` for the move 4 plies back and the last move.
    #[inline]
    fn cont_corr_index4(&self, ply: usize) -> Option<usize> {
        if get(P::CorrCont) == 0 || get(P::CorrCont4) == 0 || ply < 4 {
            return None;
        }
        let (k1, k2) = (self.cont_key[ply - 3], self.cont_key[ply]);
        (k1 != NO_KEY && k2 != NO_KEY).then(|| k1 * PIECE_SQ + k2)
    }

    /// Index into `corr_cont` for the two moves before `ply`, if both were real moves.
    #[inline]
    fn cont_corr_index(&self, ply: usize) -> Option<usize> {
        if get(P::CorrCont) == 0 || ply < 2 {
            return None;
        }
        let (k1, k2) = (self.cont_key[ply - 1], self.cont_key[ply]);
        (k1 != NO_KEY && k2 != NO_KEY).then(|| k1 * PIECE_SQ + k2)
    }

    /// CorrSf indices: pawn, minor, white non-pawn, black non-pawn.
    #[inline]
    fn csf_indices(pos: &Position) -> [usize; 4] {
        let m = CSF_SIZE - 1;
        let s = pos.stm;
        [
            s * CSF_SIZE + (pos.pawn_hash as usize & m),
            s * CSF_SIZE + (pos.minor_hash as usize & m),
            (s * 2 + WHITE) * CSF_SIZE + (pos.np_hash[WHITE] as usize & m),
            (s * 2 + BLACK) * CSF_SIZE + (pos.np_hash[BLACK] as usize & m),
        ]
    }

    /// Index into `csf_cont` for the last move paired with the move `back` plies
    /// before it (1: the move before; 3: four plies back), if both were real moves.
    #[inline]
    fn csf_cont_index(&self, ply: usize, back: usize) -> Option<usize> {
        if ply <= back {
            return None;
        }
        let (k1, k2) = (self.cont_key[ply - back], self.cont_key[ply]);
        (k1 != NO_KEY && k2 != NO_KEY).then(|| k1 * PIECE_SQ + k2)
    }

    /// The CorrSf correction in eval units.
    #[inline]
    fn csf_value(&self, pos: &Position, ply: usize) -> i32 {
        let [p, mi, nw, nb] = Self::csf_indices(pos);
        let cont = self.csf_cont_index(ply, 1).map_or(0, |i| self.csf_cont[i] as i32)
            + self.csf_cont_index(ply, 3).map_or(0, |i| self.csf_cont[i] as i32);
        (get(P::CorrSfPawn) * self.csf_pawn[p] as i32
            + get(P::CorrSfMinor) * self.csf_minor[mi] as i32
            + get(P::CorrSfNp) * (self.csf_np[nw] as i32 + self.csf_np[nb] as i32)
            + get(P::CorrSfCont) * cont)
            / 131_072
    }

    /// CorrSf update after a search of this node: `has_best` when a move raised alpha.
    fn update_csf(&mut self, pos: &Position, diff: i32, depth: i32, ply: usize, has_best: bool) {
        let mult = if has_best { get(P::CorrSfBonus) } else { get(P::CorrSfBonusLow) };
        let b = (diff * depth * mult / 128).clamp(-CSF_LIMIT / 4, CSF_LIMIT / 4) * get(P::CorrSfScale) / 1024;
        // Gravity: moves toward +-CSF_LIMIT more slowly the closer it already is.
        let g = |e: &mut i16, bonus: i32| {
            let bonus = bonus.clamp(-CSF_LIMIT, CSF_LIMIT);
            let v = *e as i32;
            *e = (v + bonus - v * bonus.abs() / CSF_LIMIT) as i16;
        };
        let [p, mi, nw, nb] = Self::csf_indices(pos);
        g(&mut self.csf_pawn[p], b);
        g(&mut self.csf_minor[mi], b * get(P::CorrSfUpMinor) / 128);
        g(&mut self.csf_np[nw], b * get(P::CorrSfUpNp) / 128);
        g(&mut self.csf_np[nb], b * get(P::CorrSfUpNp) / 128);
        if let Some(i) = self.csf_cont_index(ply, 1) {
            g(&mut self.csf_cont[i], b * get(P::CorrSfUpCont) / 128);
        }
        if let Some(i) = self.csf_cont_index(ply, 3) {
            g(&mut self.csf_cont[i], b * get(P::CorrSfUpCont4) / 128);
        }
    }

    /// Requests the correction-history entries `corrected` will read at the
    /// child on `ply` (its move already recorded by `push_move`), so they
    /// load while the child's hash entry does. No effect on results.
    #[inline(always)]
    fn prefetch_corr(&self, child: &Position, ply: usize) {
        if get(P::CorrSf) != 0 {
            return;
        }
        let p = |v: &[i16], i: usize| crate::nnue::prefetch_line(v.as_ptr().wrapping_add(i) as *const i8);
        p(&self.corr, Self::corr_index(child));
        if get(P::CorrNonPawn) != 0 {
            p(&self.corr_np, Self::np_index(child, WHITE));
            p(&self.corr_np, Self::np_index(child, BLACK));
            if let Some(i) = self.cont_corr_index(ply) {
                p(&self.corr_cont, i);
            }
        }
    }

    /// The correction histories' adjustment to the raw eval (cp), before the fifty-move fade.
    #[inline]
    fn correction(&self, pos: &Position, ply: usize) -> i32 {
        let pawn = self.corr[Self::corr_index(pos)] as i32;
        if get(P::CorrSf) != 0 {
            self.csf_value(pos, ply)
        } else if get(P::CorrNonPawn) != 0 {
            let np = (self.corr_np[Self::np_index(pos, WHITE)] as i32 + self.corr_np[Self::np_index(pos, BLACK)] as i32) / 2;
            // The last-two-moves table counts half as much as the others.
            let cont = self.cont_corr_index(ply).map_or(0, |i| self.corr_cont[i] as i32)
                + self.cont_corr_index4(ply).map_or(0, |i| self.corr_cont[i] as i32);
            (get(P::CorrPawnW) * pawn + get(P::CorrNpW) * np + get(P::CorrContW) * cont) / (256 * CORR_GRAIN)
        } else {
            pawn / CORR_GRAIN
        }
    }

    #[inline]
    fn corrected(&self, pos: &Position, raw: i32, ply: usize) -> i32 {
        let v = raw + self.correction(pos, ply);
        // Fade toward a draw as the fifty-move counter climbs.
        let v = if get(P::FiftyFade) != 0 { v * (200 - pos.halfmove.min(100) as i32) / 200 } else { v };
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn update_corr(&mut self, pos: &Position, diff: i32, depth: i32, ply: usize) {
        let w = (depth + 1).min(get(P::CorrWMax));
        let blend = |c: &mut i16| *c = ((*c as i32 * (256 - w) + diff * CORR_GRAIN * w) / 256).clamp(-CORR_MAX, CORR_MAX) as i16;
        blend(&mut self.corr[Self::corr_index(pos)]);
        blend(&mut self.corr_np[Self::np_index(pos, WHITE)]);
        blend(&mut self.corr_np[Self::np_index(pos, BLACK)]);
        if let Some(i) = self.cont_corr_index(ply) {
            blend(&mut self.corr_cont[i]);
        }
        if let Some(i) = self.cont_corr_index4(ply) {
            blend(&mut self.corr_cont[i]);
        }
    }

    /// Records the move leading to `ply` (NNUE delta and continuation key).
    #[inline]
    fn push_move(&mut self, pos: &Position, child: &Position, m: Move, ply: usize) {
        if let Some(net) = self.net.as_deref().filter(|n| n.x.any()) {
            // Combined accumulators: only bookkeeping here, the rows come
            // when (and if) a position below needs evaluating.
            let nn = &mut *self.nn;
            nn.null[ply] = m.is_null();
            nn.ori[ply] = nn.ori[ply - 1];
            if !m.is_null() {
                nn.dirty[ply] = Dirty::of_move(pos, m);
                if net.per_band > 0 && (m.is_capture() || m.is_promo()) {
                    // Someone's material changed: maybe the other side's band.
                    nn.ori[ply] = [WHITE, BLACK].map(|persp| net.orient_of(&child.pieces, &child.colors, persp));
                } else if net.needs_refresh(pos, m) {
                    nn.ori[ply][pos.stm] = net.orient_of(&child.pieces, &child.colors, pos.stm);
                }
            }
            nn.xbefore[ply] = Before::new(pos, m);
            nn.xrec_ok[ply] = false;
            nn.xok[ply] = [false; 2];
            nn.hm[ply] = hm_bucket(child.halfmove);
        } else if let Some(net) = &self.net {
            if !m.is_null() && net.needs_refresh(pos, m) {
                // The mover's king changed bucket or mirror half: rebuild only
                // its side (through the refresh cache) and update the other side
                // as for any move. (Was: make the move again and rebuild both.)
                self.nn.ensure(net, ply - 1);
                let nn = &mut *self.nn;
                let (done, rest) = nn.acc.split_at_mut(ply);
                net.apply_sides(&done[ply - 1], &Dirty::of_move(pos, m), &mut rest[0], &[pos.stm ^ 1]);
                net.refresh_cached_sides(child, &mut nn.cache, &mut rest[0], &[pos.stm]);
                nn.ok[ply] = true;
            } else {
                self.nn.dirty[ply] = if m.is_null() { Dirty::default() } else { Dirty::of_move(pos, m) };
                self.nn.ok[ply] = false;
                // Update the accumulator now, not lazily in the child: the work
                // overlaps the child's hash-entry fetch (+5.6% nodes/s, 2026-12-06).
                self.nn.ensure(net, ply);
            }
        }
        self.cont_key[ply] = if m.is_null() { NO_KEY } else { pos.board[m.from()] as usize * 64 + m.to() };
        self.moves[ply] = m;
        self.plies_from_null[ply] = if m.is_null() { 0 } else { self.plies_from_null[ply - 1].saturating_add(1) };
    }

    fn update_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][0] = m;
        let child_len = self.pv_len[ply + 1];
        for i in 0..child_len {
            self.pv[ply][i + 1] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = child_len + 1;
    }

    #[inline]
    fn quiet_score(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        let key = pos.board[m.from()] as usize * 64 + m.to();
        let tb = self.threat_bb[ply];
        let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
        let mut s = self.history[pos.stm][fi][ti][m.from()][m.to()];
        if get(P::PawnHist) != 0 {
            s += self.pawn_hist[(pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ + key] as i32;
        }
        let k1 = self.cont_key[ply];
        if k1 != NO_KEY {
            s += self.cont[k1 * PIECE_SQ + key] as i32;
        }
        if ply >= 1 {
            let k2 = self.cont_key[ply - 1];
            if k2 != NO_KEY {
                s += self.cont[k2 * PIECE_SQ + key] as i32;
            }
        }
        if ply >= 3 && get(P::Cont4) != 0 {
            let k4 = self.cont_key[ply - 3];
            if k4 != NO_KEY {
                s += self.cont[k4 * PIECE_SQ + key] as i32;
            }
        }
        s
    }

    fn update_quiet(&mut self, pos: &Position, m: Move, ply: usize, bonus: i32) {
        let key = pos.board[m.from()] as usize * 64 + m.to();
        self.update_quiet_at(pos.stm, m, key, ply, bonus, true, Some(pos.pawn_hash as usize));
    }

    /// The histories of quiet move `m` (continuation key `key`) played by
    /// `stm` at the node on `ply`: its main history only when `main` (that
    /// node's threat map is known), pawn history only with the node's pawn key.
    #[allow(clippy::too_many_arguments)]
    fn update_quiet_at(&mut self, stm: usize, m: Move, key: usize, ply: usize, bonus: i32, main: bool, pawn_hash: Option<usize>) {
        if main {
            let tb = self.threat_bb[ply];
            let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
            gravity(&mut self.history[stm][fi][ti][m.from()][m.to()], bonus);
        }
        if get(P::PawnHist) != 0
            && let Some(ph) = pawn_hash
        {
            gravity16(&mut self.pawn_hist[(ph % PAWN_HIST) * PIECE_SQ + key], bonus);
        }
        if get(P::ContSum) != 0 {
            // Each table moves toward the bonus by how far the tables' sum is
            // from saturation, so together they stay bounded.
            let mut idx = [(usize::MAX, 0i32); 3];
            if self.cont_key[ply] != NO_KEY {
                idx[0] = (self.cont_key[ply] * PIECE_SQ + key, bonus);
            }
            if ply >= 1 && self.cont_key[ply - 1] != NO_KEY {
                idx[1] = (self.cont_key[ply - 1] * PIECE_SQ + key, bonus);
            }
            if ply >= 3 && get(P::Cont4) != 0 && self.cont_key[ply - 3] != NO_KEY {
                idx[2] = (self.cont_key[ply - 3] * PIECE_SQ + key, bonus / 2);
            }
            let sum: i32 = idx.iter().filter(|e| e.0 != usize::MAX).map(|e| self.cont[e.0] as i32).sum();
            for &(i, b) in idx.iter().filter(|e| e.0 != usize::MAX) {
                let x = self.cont[i] as i32 + b - sum * b.abs() / HIST_MAX;
                self.cont[i] = x.clamp(-32_767, 32_767) as i16;
            }
            return;
        }
        let k1 = self.cont_key[ply];
        if k1 != NO_KEY {
            gravity16(&mut self.cont[k1 * PIECE_SQ + key], bonus);
        }
        if ply >= 1 {
            let k2 = self.cont_key[ply - 1];
            if k2 != NO_KEY {
                gravity16(&mut self.cont[k2 * PIECE_SQ + key], bonus);
            }
        }
        if ply >= 3 && get(P::Cont4) != 0 {
            let k4 = self.cont_key[ply - 3];
            if k4 != NO_KEY {
                gravity16(&mut self.cont[k4 * PIECE_SQ + key], bonus / 2);
            }
        }
    }

    #[inline]
    fn capture_score(&self, pos: &Position, m: Move) -> i32 {
        if m.is_capture() { self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)] } else { 0 }
    }

    fn update_capture(&mut self, pos: &Position, m: Move, bonus: i32) {
        if m.is_capture() {
            gravity(&mut self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)], bonus);
        }
    }

    /// Scores `list[start..]` for ordering: captures, promotions and killers;
    /// plain quiet moves get
    /// `QUIET_PENDING` until `score_quiets` (staged ordering: a cut-off by the
    /// hash move, a capture or a killer never pays for scoring the quiets).
    /// Quiet scores always lie between the killers and the bad captures, so
    /// the order is exactly that of scoring everything at once.
    fn score_moves(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], tt_move: Move, ply: usize, start: usize) {
        for (i, m) in list.iter().enumerate().skip(start) {
            scores[i] = if m == tt_move {
                1_000_000_000
            } else if m.is_noisy() {
                if m.is_promo() && m.promo_piece() != QUEEN {
                    -200_000_000
                } else {
                    let victim = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
                    let promo = if m.is_promo() { 800 } else { 0 };
                    let base = if see(pos, m, 0) { 100_000_000 } else { -100_000_000 };
                    base + 16 * (victim + promo) + self.capture_score(pos, m) / 16
                }
            } else if m == self.killers[ply][0] {
                90_000_000
            } else if m == self.killers[ply][1] {
                89_000_000
            } else {
                QUIET_PENDING
            };
        }
    }

    /// What the opponent attacks at this node, in one pass over its pieces
    /// for both users of it.
    #[inline(always)]
    fn set_attacks(&mut self, pos: &Position, ply: usize) {
        let t = Threats::of(pos);
        self.threats_at[ply] = t;
        let them = pos.stm ^ 1;
        let occ = pos.occ();
        let mut a = t.by_rooks | KING_ATTACKS[pos.king_sq(them)];
        let mut b = pos.pieces_of(them, QUEEN);
        while b != 0 {
            let s = pop_lsb(&mut b);
            a |= bishop_attacks(s, occ) | rook_attacks(s, occ);
        }
        self.threat_bb[ply] = if get(P::ThreatHist) != 0 { a } else { 0 };
    }

    /// The real scores of the plain quiet moves from `start` on (see `score_moves`).
    fn score_quiets(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], ply: usize, start: usize) {
        let threats = if get(P::Threats) != 0 { Some(self.threats_at[ply]) } else { None };
        // `quiet_score` per move, with what is the same for every move of the
        // node read once: the switches and the history rows (the same sums).
        const ZERO: [i16; PIECE_SQ] = [0; PIECE_SQ];
        let row = |k: usize| -> &[i16] { if k == NO_KEY { &ZERO } else { &self.cont[k * PIECE_SQ..(k + 1) * PIECE_SQ] } };
        let pawn: &[i16] = if get(P::PawnHist) != 0 {
            let b = (pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ;
            &self.pawn_hist[b..b + PIECE_SQ]
        } else {
            &ZERO
        };
        let c1 = row(self.cont_key[ply]);
        let c2 = if ply >= 1 { row(self.cont_key[ply - 1]) } else { &ZERO };
        let c4 = if ply >= 3 && get(P::Cont4) != 0 { row(self.cont_key[ply - 3]) } else { &ZERO };
        let hist = &self.history[pos.stm];
        let tb = self.threat_bb[ply];
        for (i, m) in list.iter().enumerate().skip(start) {
            if scores[i] == QUIET_PENDING && !m.is_noisy() {
                let (from, to) = (m.from(), m.to());
                let key = pos.board[from] as usize * 64 + to;
                let (fi, ti) = ((tb >> from) as usize & 1, (tb >> to) as usize & 1);
                let s = hist[fi][ti][from][to] + pawn[key] as i32 + c1[key] as i32 + c2[key] as i32 + c4[key] as i32;
                debug_assert_eq!(s, self.quiet_score(pos, m, ply));
                scores[i] = s + threats.as_ref().map_or(0, |t| t.quiet_bonus(pos, m));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &Position,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        do_null: bool,
        cut_node: bool,
        shared: &Shared,
    ) -> i32 {
        self.pv_len[ply] = 0;
        if depth <= 0 {
            return self.qsearch(pos, ply, alpha, beta, shared);
        }
        if self.nodes & 1023 == 0 {
            self.check_stop(shared);
        }
        if self.stopped {
            return 0;
        }
        let pv_node = beta - alpha > 1;
        let root = ply == 0;
        let in_check = pos.in_check();
        let excluded = self.excluded[ply];
        self.seldepth = self.seldepth.max(ply);
        self.threat_ok[ply] = false;
        self.cutoff_cnt[ply + 2] = 0;

        if !root {
            if pos.halfmove >= 100 {
                return self.fifty_move_score(pos, ply);
            }
            if pos.insufficient_material() || self.is_repetition(pos, ply) {
                return self.draw_score(pos);
            }
            if get(P::Cuckoo) != 0 {
                let ds = self.draw_score(pos);
                if alpha < ds && self.upcoming_repetition(pos, ply) {
                    alpha = ds;
                    if alpha >= beta {
                        return alpha;
                    }
                }
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
            if ply >= MAX_PLY - 1 {
                return if in_check {
                    0
                } else {
                    let raw = self.raw_eval(pos, ply);
                    self.corrected(pos, raw, ply)
                };
            }
        }

        // The singular search of this same node skips the table entirely.
        let tt = if excluded.is_null() { shared.tt.probe(tt_key(pos, self.hm_key)) } else { None };
        // On (or once on) a principal variation: such nodes are reduced less.
        let tt_pv = pv_node || tt.is_some_and(|e| e.pv);
        self.pv_flag[ply] = tt_pv;
        let mut tt_move = Move::NULL;
        let mut tt_score = 0;
        if let Some(e) = tt {
            tt_move = e.mv;
            tt_score = score_from_tt(e.score, ply);
            if !pv_node
                && e.depth >= depth
                && (e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && tt_score >= beta)
                    || (e.bound == BOUND_UPPER && tt_score <= alpha))
            {
                // TtCutHist: a quiet hash move that beats beta here is rewarded
                // as if it had cut off in the move loop.
                if get(P::TtCutHist) != 0 && tt_score >= beta && !tt_move.is_null() && !tt_move.is_noisy() && is_legal(pos, tt_move) {
                    self.set_attacks(pos, ply);
                    self.threat_ok[ply] = true;
                    self.update_quiet(pos, tt_move, ply, stat_bonus(depth) * get(P::TtCutHistW) / 128);
                }
                return tt_score;
            }
        }

        // Tablebases (SyzygyPath): right after a capture or pawn move with few
        // enough pieces, the result with best play is known. A win or loss
        // only bounds the score (a quicker one is better), so it cuts only
        // when the bound allows. Not stored in the table (no eval to store).
        // On a principal-variation node (open window) it bounds the node's
        // final score instead: otherwise the search there
        // ignored the tables entirely.
        let (mut tb_floor, mut tb_ceiling) = (-INF, INF);
        if !root
            && excluded.is_null()
            && pos.halfmove == 0
            && pos.castling == 0
            && pos.occ().count_ones() as usize <= crate::tb::max_pieces()
            && let Some(wdl) = crate::tb::probe_wdl(pos) {
                let (score, bound) = match wdl {
                    2 => (TB_WIN - ply as i32, BOUND_LOWER),
                    -2 => (-TB_WIN + ply as i32, BOUND_UPPER),
                    w => (self.draw_score(pos) + w, BOUND_EXACT),
                };
                if bound == BOUND_EXACT || (bound == BOUND_LOWER && score >= beta) || (bound == BOUND_UPPER && score <= alpha) {
                    return score;
                }
                if pv_node {
                    if bound == BOUND_LOWER {
                        tb_floor = score;
                    } else {
                        tb_ceiling = score;
                    }
                }
            }

        let (raw_eval, static_eval) = if in_check {
            (-INF, -INF)
        } else if !excluded.is_null() {
            (self.evals[ply], self.evals[ply])
        } else {
            let raw = match tt {
                Some(e) => e.eval,
                None if get(P::NullEvalReuse) != 0 && ply > 0 && self.cont_key[ply] == NO_KEY && self.raw_evals[ply - 1] != -INF => {
                    -self.raw_evals[ply - 1] // after a null move (not stored)
                }
                None => {
                    let r = self.raw_eval(pos, ply);
                    if get(P::EvalOnlyTT) != 0 {
                        shared.tt.store(tt_key(pos, self.hm_key), Move::NULL, 0, r, 0, BOUND_NONE, pv_node);
                    }
                    r
                }
            };
            (raw, self.corrected(pos, raw, ply))
        };
        self.raw_evals[ply] = raw_eval;
        // The table's score is a better guess than the static eval when its bound allows.
        let mut eval = static_eval;
        if let Some(e) = tt
            && !in_check
                && tt_score.abs() < MATE_BOUND
                && (e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && tt_score > eval)
                    || (e.bound == BOUND_UPPER && tt_score < eval))
            {
                eval = tt_score;
            }
        self.evals[ply] = static_eval;
        // EvalSwing: how much the quiet move into this node changed the static
        // eval (from its mover's side) scores it in the mover's main history.
        if get(P::EvalSwing) != 0 && !in_check && excluded.is_null() && ply >= 1 && self.evals[ply - 1] != -INF && self.threat_ok[ply - 1] {
            let pm = self.moves[ply];
            if !pm.is_null() && !pm.is_noisy() {
                let cap = get(P::EvalSwingMax);
                let d = (get(P::EvalSwingOff) - (static_eval + self.evals[ply - 1])).clamp(-cap, cap);
                let tb = self.threat_bb[ply - 1];
                let (fi, ti) = ((tb >> pm.from()) as usize & 1, (tb >> pm.to()) as usize & 1);
                gravity(&mut self.history[pos.stm ^ 1][fi][ti][pm.from()][pm.to()], d * get(P::EvalSwingMult) / 8);
            }
        }
        // CorrLmr: the size of the correction-history adjustment.
        let corr_abs = if get(P::CorrLmr) != 0 && !in_check { self.correction(pos, ply).abs() } else { 0 };
        // Hindsight: the parent reduced this search. If the opponent's position
        // did not get worse, the reduction was too much: give a ply back; if
        // both sides' evals are comfortable, the position is quiet: take one.
        let prior_r = std::mem::replace(&mut self.reductions[ply], 0);
        if prior_r > 0 && !in_check && excluded.is_null() && ply >= 1 && self.evals[ply - 1] != -INF {
            let sum = static_eval + self.evals[ply - 1];
            if get(P::HindExt) != 0 && prior_r >= 3 && sum <= 0 {
                depth += 1;
            } else if get(P::HindRed) != 0 && depth >= 2 && sum > get(P::HindRedMargin) {
                depth -= 1;
            }
        }
        let improving = if in_check || ply < 2 {
            false
        } else if get(P::ImprovingFallback) != 0 && self.evals[ply - 2] == -INF {
            // Two plies back was in check (no eval): compare with four back.
            ply < 4 || self.evals[ply - 4] == -INF || static_eval > self.evals[ply - 4]
        } else {
            static_eval > self.evals[ply - 2]
        };

        // cutstats: a verification search runs as the default engine (no RfpSf) from its node down.
        #[cfg(feature = "cutstats")]
        let sf_ok = ply < self.cs_skip;
        #[cfg(not(feature = "cutstats"))]
        let sf_ok = true;
        if !pv_node && !in_check && excluded.is_null() {
            // Reverse futility: far enough above beta that nothing needs searching.
            let sf_rfp = sf_ok
                && get(P::RfpSf) != 0
                && (get(P::RfpSfThreat) == 0 || eval < beta || Threats::of(pos).en_prise(pos) < get(P::RfpSfThreat) as u32);
            // The old reverse futility runs when RfpSf is off, and behind a slack-gated RfpSf.
            let old_rfp = !sf_rfp || get(P::RfpSfSlack) != 0;
            if sf_rfp {
                let tt_capture = !tt_move.is_null() && tt_move.is_noisy();
                if !tt_pv
                    && depth < get(P::RfpSfDepth)
                    && eval >= beta
                    && (tt_move.is_null() || tt_capture)
                    && beta > -MATE_BOUND
                    && eval < MATE_BOUND
                {
                    let opp_worsening = ply >= 1 && self.evals[ply - 1] != -INF && static_eval > -self.evals[ply - 1];
                    let mult = (get(P::RfpSfBase) + get(P::RfpSfSlope) * depth).min(get(P::RfpSfCap)) - get(P::RfpSfNoTt) * tt.is_none() as i32;
                    let margin_sf = mult * depth
                        - (get(P::RfpSfImp) * improving as i32 + get(P::RfpSfOw) * opp_worsening as i32) * mult / 1024;
                    let margin = margin_sf * get(P::SfScale) / 1024 + get(P::RfpSfCorr) * (static_eval - raw_eval).abs() / 1024;
                    #[cfg(feature = "cutstats")]
                    crate::cutstats::eligible(depth, eval - margin >= beta);
                    if eval - margin >= beta + get(P::RfpSfSlack) {
                        #[cfg(feature = "cutstats")]
                        if crate::cutstats::sample() {
                            let saved = std::mem::replace(&mut self.cs_skip, ply);
                            let v = self.negamax(pos, depth, ply, beta - 1, beta, do_null, cut_node, shared);
                            self.cs_skip = saved;
                            crate::cutstats::record(depth, eval - margin - beta, improving, tt.is_some(), v < beta);
                        }
                        return (get(P::RfpSfBlend) * beta + (1024 - get(P::RfpSfBlend)) * eval) / 1024;
                    }
                }
            }
            if old_rfp && depth <= get(P::RfpDepth) && eval.abs() < MATE_BOUND && eval - get(P::RfpMargin) * (depth - improving as i32) >= beta {
                return (eval + beta) / 2;
            }
            // Razoring: hopelessly below alpha at low depth, so let quiescence decide.
            if depth <= get(P::RazorDepth) && eval + get(P::RazorBase) + get(P::RazorMult) * depth * depth <= alpha {
                let v = self.qsearch(pos, ply, alpha, alpha + 1, shared);
                if v <= alpha {
                    return v;
                }
            }
            // Null move, experimental shape: cut nodes only, static eval well
            // above beta at low depth, bigger reductions, verified when deep.
            if get(P::NmpSf) != 0
                && do_null
                && cut_node
                && ply >= self.nmp_min_ply
                && beta > -MATE_BOUND
                && beta >= -get(P::SfScale) * 2000 / 1024
                && static_eval >= beta + (get(P::NmpSfBase) - get(P::NmpSfDepthW) * depth - get(P::NmpSfImp) * improving as i32) * get(P::SfScale) / 1024
                && pos.has_non_pawn_material(pos.stm)
            {
                let eval_div = (get(P::NmpSfEvalDiv) * get(P::SfScale) / 1024).max(1);
                let r = get(P::NmpSfR) + depth / get(P::NmpSfRDiv) + ((static_eval - beta) / eval_div).max(0);
                let mut child = pos.clone();
                child.make_null();
                shared.tt.prefetch(tt_key(&child, self.hm_key));
                self.push_move(pos, &child, Move::NULL, ply + 1);
                self.hashes.push(pos.hash);
                let score = -self.negamax(&child, depth - r, ply + 1, -beta, -beta + 1, false, false, shared);
                self.hashes.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    if self.nmp_min_ply != 0 || depth < get(P::NmpSfVerify) {
                        return score;
                    }
                    // Verify at high depth: the same node, shallower, with null
                    // moves off for most of the verification's own depth.
                    self.nmp_min_ply = ply + (3 * (depth - r).max(0) / 4) as usize;
                    let v = self.negamax(pos, depth - r, ply, beta - 1, beta, false, false, shared);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        return score;
                    }
                }
            }
            // Null move: if passing still beats beta, a real move will too.
            if get(P::NmpSf) == 0
                && do_null
                && (cut_node || get(P::NmpCutOnly) == 0)
                && depth >= get(P::NmpDepth)
                && eval >= beta && static_eval >= beta && pos.has_non_pawn_material(pos.stm) {
                let r = get(P::NmpBase) + depth * 100 / get(P::NmpDepthDiv) + ((eval - beta) / get(P::NmpEvalDiv)).min(3);
                let mut child = pos.clone();
                child.make_null();
                shared.tt.prefetch(tt_key(&child, self.hm_key));
                self.push_move(pos, &child, Move::NULL, ply + 1);
                self.hashes.push(pos.hash);
                let score = -self.negamax(&child, depth - r, ply + 1, -beta, -beta + 1, false, !cut_node, shared);
                self.hashes.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
            // ProbCut: a capture that beats beta by a margin in a shallow search
            // almost certainly beats beta at full depth.
            let pc_margin = get(P::ProbCut);
            let pc_beta = beta + pc_margin;
            if pc_margin < 10_000
                && depth >= get(P::ProbCutDepth)
                && beta.abs() < MATE_BOUND
                && !(tt.is_some_and(|e| e.depth > depth - get(P::ProbCutRed)) && tt_score < pc_beta)
            {
                let mut caps = MoveList::new();
                generate_noisy(pos, &mut caps);
                for m in caps.iter() {
                    if (m.is_promo() && m.promo_piece() != QUEEN) || !see(pos, m, pc_beta - static_eval) {
                        continue;
                    }
                    let mut child = pos.clone();
                    child.make(m);
                    shared.tt.prefetch(tt_key(&child, self.hm_key));
                    self.push_move(pos, &child, m, ply + 1);
                    self.prefetch_corr(&child, ply + 1);
                    self.nodes += 1;
                    self.hashes.push(pos.hash);
                    let mut v = -self.qsearch(&child, ply + 1, -pc_beta, -pc_beta + 1, shared);
                    if v >= pc_beta {
                        v = -self.negamax(&child, depth - get(P::ProbCutRed), ply + 1, -pc_beta, -pc_beta + 1, true, !cut_node, shared);
                    }
                    self.hashes.pop();
                    if self.stopped {
                        return 0;
                    }
                    if v >= pc_beta {
                        shared.tt.store(tt_key(pos, self.hm_key), m, score_to_tt(v, ply), raw_eval, depth - get(P::ProbCutRed) + 1, BOUND_LOWER, tt_pv);
                        return v;
                    }
                }
            }
        }

        // Internal iterative reduction: no hash move means a less promising
        // node; more so where a cutoff is expected.
        if depth >= get(P::IirDepth) && tt_move.is_null() && excluded.is_null() {
            depth -= 1;
            if get(P::IirCut) != 0 && cut_node && depth >= get(P::IirCutDepth) {
                depth -= 1;
            }
        }

        let mut list = MoveList::new();
        // A legal hash move is searched before the list and the opponent's
        // attack map are built: it often cuts off on its own (19% of full
        // lists in the 2026-12-07 review's count). Same tree as building first.
        let mut lazy = !root && !tt_move.is_null() && get(P::HashFirst) != 0 && is_legal(pos, tt_move);
        let mut threats_known = !lazy;
        if lazy {
            list.push(tt_move);
        } else {
            generate_all(pos, &mut list);
            if list.is_empty() {
                return if in_check { -MATE + ply as i32 } else { self.draw_score(pos) };
            }
            self.set_attacks(pos, ply);
            self.threat_ok[ply] = true;
        }
        // The hash move goes first, and is tried before the rest are scored:
        // it often cuts off on its own. (Same order as scoring everything.)
        let mut scores = [0i32; MAX_MOVES];
        let tt_idx = if tt_move.is_null() || lazy { None } else { list.iter().position(|m| m == tt_move) };
        let tt_first = lazy
            || match tt_idx {
                Some(j) => {
                    list.swap(0, j);
                    true
                }
                None => false,
            };
        // Moves still to pick that rank above the quiets (good captures,
        // promotions, killers): once none is left, the quiets get scored.
        let mut above_left = 0usize;
        let mut quiets_scored = false;
        if !tt_first {
            self.score_moves(pos, &list, &mut scores, tt_move, ply, 0);
            above_left = (0..list.len()).filter(|&j| scores[j] >= ABOVE_QUIETS).count();
            if get(P::StagedQuiets) == 0 {
                self.score_quiets(pos, &list, &mut scores, ply, 0);
                quiets_scored = true;
            }
        }

        let old_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut quiets = [Move::NULL; 64];
        let mut n_quiets = 0;
        let mut captures = [Move::NULL; 32];
        let mut n_captures = 0;
        let mut searched = 0usize;
        // Move-count or futility pruning has started: every later quiet move
        // that doesn't give check is pruned, so those are dropped from the list.
        let mut skip_quiets = false;
        let lmp_limit = (get(P::LmpBase) + depth * depth) as usize / (2 - improving as usize);
        let mut check_info = None;

        for i in 0..MAX_MOVES {
            if lazy && i == 1 {
                // The hash move did not cut off: build the rest, hash move first.
                lazy = false;
                list.truncate(0);
                generate_all(pos, &mut list);
                let j = list.iter().position(|m| m == tt_move).expect("a legal hash move is generated");
                list.swap(0, j);
                if !threats_known {
                    self.set_attacks(pos, ply);
                    self.threat_ok[ply] = true;
                    threats_known = true;
                }
            }
            if i >= list.len() {
                break;
            }
            if tt_first && i == 1 {
                self.score_moves(pos, &list, &mut scores, tt_move, ply, 1);
                above_left = (1..list.len()).filter(|&j| scores[j] >= ABOVE_QUIETS).count();
                if get(P::StagedQuiets) == 0 {
                    self.score_quiets(pos, &list, &mut scores, ply, 1);
                    quiets_scored = true;
                }
            }
            if !quiets_scored && above_left == 0 && !(tt_first && i == 0) {
                self.score_quiets(pos, &list, &mut scores, ply, i);
                quiets_scored = true;
            }
            let m = if tt_first && i == 0 { list.get(0) } else { pick(&mut list, &mut scores, i) };
            // Fetch the child's hash entry while this move is screened.
            if self.early_tt_prefetch {
                shared.tt.prefetch(tt_key_after(pos, m, self.hm_key));
            }
            if !(tt_first && i == 0) && scores[i] >= ABOVE_QUIETS {
                above_left -= 1;
            }
            if m == excluded || (root && self.root_excluded.contains(&m)) {
                continue;
            }
            let is_quiet = !m.is_noisy();
            let had_skip = skip_quiets;
            let mut hist = if is_quiet && !had_skip { self.quiet_score(pos, m, ply) } else { 0 };

            if !root && best_score > -MATE_BOUND {
                if is_quiet {
                    // Margins from the depth this move would be searched to.
                    let pd = if get(P::LmrDepthPrune) != 0 { (depth - self.lmr(depth, searched)).max(0) } else { depth };
                    // HistFut: futility from the LMR depth moved by history.
                    let fd = if get(P::HistFut) != 0 { depth - self.lmr(depth, searched) + hist / get(P::HistFutDiv) } else { pd };
                    if !skip_quiets
                        && depth <= get(P::FutDepth)
                        && (searched >= lmp_limit
                            || (!in_check && static_eval + get(P::FutBase) + get(P::FutMult) * fd <= alpha))
                    {
                        skip_quiets = true;
                        drop_quiets(pos, &mut list, &mut scores, i + 1);
                    }
                    // Quiet-move pruning, which spares checks (those get the
                    // capture SEE test instead). Checks are looked for last.
                    let pruned = skip_quiets
                        || (depth <= get(P::HistPruneDepth) && hist < -get(P::HistPrune) * pd)
                        || (depth <= get(P::SeeQuietDepth) && !see(pos, m, -get(P::SeeQuiet) * pd));
                    if pruned {
                        let ci = check_info.get_or_insert_with(|| pos.check_info());
                        if !pos.gives_check_fast(m, ci) || (depth <= get(P::SeeNoisyDepth) && !see(pos, m, -get(P::SeeNoisy) * depth)) {
                            continue;
                        }
                    } else if depth <= get(P::SeeNoisyDepth)
                        && get(P::SeeNoisy) < get(P::SeeQuiet)
                        && !see(pos, m, -get(P::SeeNoisy) * depth)
                        && pos.gives_check(m)
                    {
                        continue;
                    }
                } else {
                    if depth <= get(P::SeeNoisyDepth) && !see(pos, m, -get(P::SeeNoisy) * depth) {
                        continue;
                    }
                    // Capture futility: even winning the piece leaves us far below alpha.
                    if get(P::CapFut) > 0
                        && !in_check
                        && depth <= 6
                        && !m.is_promo()
                        && static_eval + get(P::CapFut) + 100 * depth + SEE_VALUE[captured_type(pos, m)] <= alpha
                        && !pos.gives_check(m)
                    {
                        continue;
                    }
                }
            }
            if is_quiet && had_skip {
                hist = self.quiet_score(pos, m, ply); // a check, kept for searching
            }

            // Singular extension: if every other move falls well short of the
            // table's score, this one is the only move here: look deeper.
            let mut ext = 0;
            if !root && m == tt_move && excluded.is_null() && depth >= get(P::SeDepth) && ply < 2 * self.root_depth as usize
                && let Some(e) = tt
                    && e.depth >= depth - get(P::SeTtMargin) && e.bound != BOUND_UPPER && tt_score.abs() < MATE_BOUND {
                        let s_beta = tt_score - get(P::SeMargin) * depth / 10;
                        self.excluded[ply] = m;
                        let v = self.negamax(pos, (depth - 1) / 2, ply, s_beta - 1, s_beta, false, cut_node, shared);
                        self.excluded[ply] = Move::NULL;
                        // It searched this same ply and wrote its own.
                        (self.pv_flag[ply], self.raw_evals[ply]) = (tt_pv, raw_eval);
                        if self.stopped {
                            return 0;
                        }
                        if v < s_beta {
                            ext = if !pv_node && v < s_beta - get(P::SeDouble) { 2 } else { 1 };
                        } else if s_beta >= beta {
                            return s_beta; // multi-cut: several moves beat beta
                        } else if get(P::NegExt) != 0 {
                            ext = if tt_score >= beta {
                                -get(P::NegExtTt)
                            } else if cut_node {
                                -get(P::NegExtCut)
                            } else {
                                0
                            };
                        } else if tt_score >= beta {
                            ext = -1;
                        }
                    }

            // Make the move and start fetching the child's hash entry first:
            // push_move's bookkeeping then overlaps the memory fetch.
            let mut child = pos.clone();
            child.make(m);
            debug_assert!(child.ep != NO_SQ || tt_key_after(pos, m, self.hm_key) == tt_key(&child, self.hm_key));
            shared.tt.prefetch(tt_key(&child, self.hm_key));
            self.push_move(pos, &child, m, ply + 1);
            self.prefetch_corr(&child, ply + 1);
            self.nodes += 1;
            self.move_count[ply] = searched;
            let gives_check = child.in_check();
            if ext == 0 && gives_check && get(P::CheckExt) != 0 {
                ext = 1;
            }
            let new_depth = depth - 1 + ext;
            self.hashes.push(pos.hash);
            let nodes_before = self.nodes;

            let mut score;
            if searched == 0 {
                score = -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, true, !pv_node && !cut_node, shared);
            } else {
                let mut r = 0;
                // NoisyLmr: good captures are reduced too.
                let noisy_lmr = get(P::NoisyLmr) != 0 && !is_quiet && scores[i] >= 0 && !m.is_promo();
                if depth >= 3 && searched > pv_node as usize && (is_quiet || scores[i] < 0 || noisy_lmr) {
                    r = self.lmr(depth, searched);
                    // Adjustments in 1/1024 ply, summed then truncated (each
                    // weight is 1024 by default: whole plies, as before).
                    let is_killer = is_quiet && (m == self.killers[ply][0] || m == self.killers[ply][1]);
                    let mut frac = !pv_node as i32 * get(P::LmrNonPvW) - improving as i32 * get(P::LmrImprovingW)
                        - gives_check as i32 * get(P::LmrGivesCheckW)
                        - in_check as i32 * get(P::LmrInCheckW)
                        - is_killer as i32 * get(P::LmrKillerW);
                    if noisy_lmr {
                        frac -= get(P::NoisyLmrBase) + self.capture_score(pos, m) * 1024 / get(P::NoisyLmrHistDiv);
                    }
                    if get(P::CutoffCnt) != 0 && self.cutoff_cnt[ply + 1] > get(P::CutoffCntMin) as u32 {
                        frac += get(P::CutoffCntW);
                    }
                    frac -= corr_abs * get(P::CorrLmrW);
                    r += frac / 1024;
                    r += cut_node as i32 * get(P::LmrCut);
                    r -= (tt_pv && !pv_node) as i32 * get(P::TtPv);
                    if is_quiet {
                        r += (!tt_move.is_null() && tt_move.is_noisy()) as i32 * get(P::LmrTtCapture);
                        r -= hist / get(P::LmrHistDiv);
                    }
                    r = r.clamp(0, (new_depth - 1).max(0));
                }
                self.reductions[ply + 1] = r;
                score = -self.negamax(&child, new_depth - r, ply + 1, -alpha - 1, -alpha, true, true, shared);
                self.reductions[ply + 1] = 0;
                let mut full_depth = new_depth;
                if score > alpha && r > 0 {
                    // A reduced search that beat alpha: go one deeper when it
                    // did so by a lot, one shallower when only just.
                    if get(P::LmrDeeper) != 0 {
                        full_depth += (score > best_score + get(P::LmrDeeperBase) + get(P::LmrDeeperMult) * r) as i32 - (score < best_score + new_depth) as i32;
                    }
                    if full_depth > new_depth - r {
                        score = -self.negamax(&child, full_depth, ply + 1, -alpha - 1, -alpha, true, !cut_node, shared);
                    }
                }
                if score > alpha && score < beta {
                    score = -self.negamax(&child, full_depth, ply + 1, -beta, -alpha, true, false, shared);
                }
            }
            self.hashes.pop();
            if root {
                self.root_nodes[m.from() * 64 + m.to()] += self.nodes - nodes_before;
            }
            if self.stopped {
                return 0;
            }
            searched += 1;

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if pv_node {
                        self.update_pv(ply, m);
                    }
                    if score >= beta {
                        self.cutoff_cnt[ply] += 1;
                        let bonus = stat_bonus(depth);
                        let malus = stat_malus(depth);
                        if !threats_known {
                            // The hash move cut off before the list was built.
                            self.set_attacks(pos, ply);
                            self.threat_ok[ply] = true;
                        }
                        if is_quiet {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            self.update_quiet(pos, m, ply, bonus);
                            for &q in &quiets[..n_quiets] {
                                self.update_quiet(pos, q, ply, -malus);
                            }
                        } else {
                            self.update_capture(pos, m, bonus);
                        }
                        for &c in &captures[..n_captures] {
                            self.update_capture(pos, c, -malus);
                        }
                        break;
                    }
                    // AlphaRaise: a move raised alpha (no cutoff): the rest
                    // only need to beat it, at less depth.
                    if get(P::AlphaRaise) != 0 && depth > get(P::AlphaRaiseMin) && depth < get(P::AlphaRaiseMax) && score.abs() < MATE_BOUND {
                        depth -= get(P::AlphaRaiseRed);
                    }
                }
            }
            if is_quiet {
                if n_quiets < quiets.len() {
                    quiets[n_quiets] = m;
                    n_quiets += 1;
                }
            } else if n_captures < captures.len() {
                captures[n_captures] = m;
                n_captures += 1;
            }
        }

        if searched == 0 && !excluded.is_null() {
            return alpha; // the excluded move was the only one
        }
        // A fail high is only a lower bound: pull it toward beta, less so the
        // deeper the search that found it.
        if get(P::FhBlend) != 0 && !root && best_score >= beta && best_score.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
            best_score = (best_score * depth + beta) / (depth + 1);
        }
        best_score = best_score.max(tb_floor).min(tb_ceiling);
        if excluded.is_null() {
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else if alpha > old_alpha {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            if get(P::CorrSf) != 0 {
                // Experimental rule: not after a capture; only when the error
                // points the same way as the result (above the static eval
                // with a best move, below it without one).
                let has_best = !best_move.is_null();
                if !in_check
                    && !(has_best && best_move.is_capture())
                    && best_score.abs() < MATE_BOUND
                    && (best_score > static_eval) == has_best
                {
                    self.update_csf(pos, best_score - static_eval, depth, ply, has_best);
                }
            } else if !in_check
                && (best_move.is_null() || !best_move.is_noisy())
                && best_score.abs() < MATE_BOUND
                && !(bound == BOUND_LOWER && best_score <= static_eval)
                && !(bound == BOUND_UPPER && best_score >= static_eval)
            {
                self.update_corr(pos, best_score - static_eval, depth, ply);
            }
            // FailLowBonus: every move here failed low, so the quiet move
            // that led here refuted the opponent: reward it for its mover.
            if get(P::FailLowBonus) != 0 && !root && best_move.is_null() && searched > 0 {
                let pm = self.moves[ply];
                if !pm.is_null() && !pm.is_noisy() {
                    let scale = get(P::FlBonus)
                        + get(P::FlLate) * (self.move_count[ply - 1] > 8) as i32
                        + get(P::FlEval) * (!in_check && best_score <= static_eval - 100) as i32;
                    let main = self.threat_ok[ply - 1];
                    self.update_quiet_at(pos.stm ^ 1, pm, self.cont_key[ply], ply - 1, stat_bonus(depth) * scale / 128, main, None);
                }
            }
            let store_move = if best_move.is_null() { tt_move } else { best_move };
            let raw_to_store = if in_check { 0 } else { raw_eval };
            let store_pv = tt_pv || (get(P::TtPvProp) != 0 && bound == BOUND_UPPER && ply >= 1 && self.pv_flag[ply - 1]);
            shared.tt.store(tt_key(pos, self.hm_key), store_move, score_to_tt(best_score, ply), raw_to_store, depth, bound, store_pv);
        }
        best_score
    }

    fn qsearch(&mut self, pos: &Position, ply: usize, mut alpha: i32, beta: i32, shared: &Shared) -> i32 {
        self.pv_len[ply] = 0;
        if self.nodes & 1023 == 0 {
            self.check_stop(shared);
        }
        if self.stopped {
            return 0;
        }
        if pos.halfmove >= 100 {
            return self.fifty_move_score(pos, ply);
        }
        // Dead draws by material, as in the main search: a capture into K+minor
        // v K scored +49 cp at depth 1 (review 2026-12-07, 8/8/8/8/7B/8/r1k5/K7 w).
        if pos.insufficient_material() {
            return self.draw_score(pos);
        }
        self.seldepth = self.seldepth.max(ply);
        let in_check = pos.in_check();
        if ply >= MAX_PLY - 1 {
            return if in_check {
                0
            } else {
                let raw = self.raw_eval(pos, ply);
                self.corrected(pos, raw, ply)
            };
        }
        let pv_node = beta - alpha > 1;

        let tt = shared.tt.probe(tt_key(pos, self.hm_key));
        let mut tt_move = Move::NULL;
        if let Some(e) = tt {
            tt_move = e.mv;
            let s = score_from_tt(e.score, ply);
            if !pv_node
                && (e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && s >= beta)
                    || (e.bound == BOUND_UPPER && s <= alpha))
            {
                return s;
            }
        }

        let raw_eval;
        let static_eval;
        let mut best_score;
        let mut list = MoveList::new();
        if in_check {
            raw_eval = 0;
            static_eval = -INF;
            best_score = -MATE + ply as i32;
            generate_all(pos, &mut list);
            if list.is_empty() {
                return best_score;
            }
        } else {
            raw_eval = match tt {
                Some(e) => e.eval,
                None if get(P::NullEvalReuse) != 0 && ply > 0 && self.cont_key[ply] == NO_KEY && self.raw_evals[ply - 1] != -INF => {
                    -self.raw_evals[ply - 1] // after a null move (not stored)
                }
                None => {
                    let r = self.raw_eval(pos, ply);
                    if get(P::EvalOnlyTT) != 0 {
                        shared.tt.store(tt_key(pos, self.hm_key), Move::NULL, 0, r, 0, BOUND_NONE, pv_node);
                    }
                    r
                }
            };
            static_eval = self.corrected(pos, raw_eval, ply);
            best_score = static_eval;
            // QsTtStandPat: the table's score, when its bound says it is the better estimate.
            if get(P::QsTtStandPat) != 0
                && let Some(e) = tt
            {
                let s = score_from_tt(e.score, ply);
                if e.bound != BOUND_NONE
                    && s.abs() < MATE_BOUND
                    && (e.bound == BOUND_EXACT || (e.bound == BOUND_LOWER && s > best_score) || (e.bound == BOUND_UPPER && s < best_score))
                {
                    best_score = s;
                }
            }
            if best_score >= beta {
                return if get(P::QsFhAvg) != 0 && best_score.abs() < MATE_BOUND { (best_score + beta) / 2 } else { best_score };
            }
            alpha = alpha.max(best_score);
            generate_noisy(pos, &mut list);
        }

        let mut scores = [0i32; MAX_MOVES];
        for (i, m) in list.iter().enumerate() {
            scores[i] = if m == tt_move {
                1_000_000
            } else if m.is_noisy() {
                let victim = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
                let order = if get(P::QsCaptHist) != 0 { self.capture_score(pos, m) / 16 } else { -(piece_type(pos.board[m.from()]) as i32) };
                16 * victim + order + if m.is_promo() { 8000 } else { 0 }
            } else {
                -100_000
            };
        }

        let old_alpha = alpha;
        let mut best_move = Move::NULL;
        let fut_base = if get(P::QsFut) > 0 { static_eval + get(P::QsFut) } else { INF };
        let mut searched = 0;
        for i in 0..list.len() {
            let m = pick(&mut list, &mut scores, i);
            if self.early_tt_prefetch {
                shared.tt.prefetch(tt_key_after(pos, m, self.hm_key));
            }
            if !in_check {
                // Move-count pruning: the best few captures settle it.
                if get(P::QsMcp) > 0 && searched >= get(P::QsMcp) && best_score > -MATE_BOUND {
                    break;
                }
                if m.is_promo() && m.promo_piece() != QUEEN {
                    continue;
                }
                // Delta pruning: even winning the piece cannot reach alpha.
                if !m.is_promo() && static_eval + SEE_VALUE[captured_type(pos, m)] + get(P::QsDelta) <= alpha {
                    continue;
                }
                // Futility: well below alpha, only a capture that gains material can help.
                if fut_base <= alpha && !m.is_promo() && !see(pos, m, 1) {
                    best_score = best_score.max(fut_base);
                    continue;
                }
                if !see(pos, m, 0) {
                    continue;
                }
            }
            let mut child = pos.clone();
            child.make(m);
            debug_assert!(child.ep != NO_SQ || tt_key_after(pos, m, self.hm_key) == tt_key(&child, self.hm_key));
            shared.tt.prefetch(tt_key(&child, self.hm_key));
            self.push_move(pos, &child, m, ply + 1);
            self.prefetch_corr(&child, ply + 1);
            self.nodes += 1;
            searched += 1;
            let score = -self.qsearch(&child, ply + 1, -beta, -alpha, shared);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if pv_node {
                        self.update_pv(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if get(P::QsFhAvg) != 0 && best_score >= beta && best_score.abs() < MATE_BOUND && !in_check {
            best_score = (best_score + beta) / 2;
        }
        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if alpha > old_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        shared.tt.store(tt_key(pos, self.hm_key), best_move, score_to_tt(best_score, ply), raw_eval, 0, bound, pv_node || tt.is_some_and(|e| e.pv));
        best_score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With a clock-reading net the hash key separates fifty-move buckets
    /// (the review's position: clock 0 and 99 shared a key) and keeps one key
    /// within a bucket; without one the key is the position's.
    #[test]
    fn tt_key_separates_fifty_move_buckets() {
        crate::attacks::init();
        let at = |hm: u16| Position::from_fen(&format!("4k2r/8/8/8/8/8/8/R3K3 w - - {hm} 1")).unwrap();
        assert_eq!(at(0).hash, at(99).hash, "repetition keys ignore the clock");
        assert_ne!(tt_key(&at(0), true), tt_key(&at(99), true));
        assert_eq!(tt_key(&at(10), true), tt_key(&at(19), true));
        assert_ne!(tt_key(&at(19), true), tt_key(&at(20), true));
        assert_eq!(tt_key(&at(0), false), tt_key(&at(99), false));
        assert_eq!(tt_key(&at(0), true), at(0).hash);
    }

    #[test]
    fn cuckoo_table_holds_every_reversible_move() {
        crate::attacks::init();
        let c = &*CUCKOO;
        assert_eq!(c.keys.iter().filter(|&&k| k != 0).count(), 3668);
        // Ng1-f3 for white: found under either hash.
        let z = &crate::position::ZOBRIST;
        let p = make_piece(WHITE, KNIGHT) as usize;
        let key = z.piece[p][6] ^ z.piece[p][21] ^ z.side;
        assert!(c.keys[cuckoo_h1(key)] == key || c.keys[cuckoo_h2(key)] == key);
    }

    fn best(fen: &str, depth: i32) -> SearchResult {
        crate::attacks::init();
        let pos = Position::from_fen(fen).unwrap();
        let shared = Shared::new(16);
        let mut s = Searcher::new();
        s.print_info = false;
        s.go(&pos, &[], &Limits { depth: Some(depth), ..Default::default() }, &shared)
    }

    #[test]
    fn repetition_rules() {
        // Positions A B C D A: the last A repeats the first.
        let h = [1u64, 2, 3, 4];
        // A repeat inside the search (root at index 0, so A at 0 is the root:
        // not inside) and of the game before it.
        assert!(repetition(&h, 0, 1, 10, false), "old rule: any repeat is a draw");
        assert!(!repetition(&h, 0, 1, 10, true), "a repeat of the root is not threefold");
        assert!(!repetition(&h, 3, 1, 10, true), "a repeat of game history is not threefold");
        // A B C D A B C D A: the third A is a draw under either rule.
        let h3 = [1u64, 2, 3, 4, 1, 2, 3, 4];
        assert!(repetition(&h3, 7, 1, 10, true));
        // A repeat strictly inside the search counts at once.
        let h_in = [9u64, 1, 2, 3, 4];
        assert!(repetition(&h_in, 0, 1, 10, true), "A first seen after the root");
        // An irreversible move in between (halfmove clock) rules it out.
        assert!(!repetition(&h, 0, 1, 3, false));
    }

    #[test]
    fn wdl_is_sane() {
        assert_eq!(wdl(MATE - 5, 20), (1000, 0, 0));
        let (w, d, l) = wdl(0, 32);
        assert!(w == l && d > 300, "{w} {d} {l}");
        // The same edge wins more often with more pieces on the board.
        assert!(wdl(200, 30).0 > wdl(200, 6).0);
        for s in [-900, -150, 0, 40, 350, 2500] {
            let (w, d, l) = wdl(s, 14);
            assert_eq!(w + d + l, 1000);
        }
    }

    #[test]
    fn finds_mate_in_one() {
        let r = best("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 4);
        assert_eq!(r.best.to_uci(), "d1d8");
        assert_eq!(r.score, MATE - 1);
    }

    #[test]
    fn checkmate_takes_precedence_at_the_fifty_move_limit() {
        for depth in [1, 5] {
            let mate = best("7k/5K2/6Q1/8/8/8/8/8 w - - 99 1", depth);
            assert_eq!(mate.score, MATE - 1);
            let draw = best("7k/8/8/8/8/8/8/R3K3 w - - 99 1", depth);
            assert_eq!(draw.score, 0);
        }
    }

    #[test]
    fn finds_mate_in_two() {
        // Two rooks: 1.Ra7 (or Rb7) and mate next.
        let r = best("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 6);
        assert_eq!(r.score, MATE - 3, "pv {:?}", r.pv.iter().map(|m| m.to_uci()).collect::<Vec<_>>());
    }

    #[test]
    fn wins_hanging_queen() {
        let r = best("rnb1kbnr/pppp1ppp/8/4p1q1/4P3/3P4/PPP2PPP/RNBQKBNR w KQkq - 1 3", 6);
        assert_eq!(r.best.to_uci(), "c1g5");
    }

    #[test]
    fn stalemate_is_a_draw() {
        let r = best("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3);
        assert!(r.best.is_null());
        assert_eq!(r.score, 0);
    }

    /// A position that only returns across a null move is not a repetition:
    /// Ke1-d1 Kh8-g8 Kd1-d2 (null) Kd2-e1 Kg8-h8 rebuilds the start position.
    #[test]
    fn repetition_does_not_reach_past_a_null_move() {
        crate::attacks::init();
        let start = Position::from_fen("7k/8/8/8/8/8/8/4K3 w - - 20 40").unwrap();
        let mut s = Searcher { hashes: vec![0x1234_5678], root_index: 0, ..Searcher::default() }; // a position before the search's root
        let mut p = start.clone();
        for (ply, mv) in ["e1d1", "h8g8", "d1d2", "null", "d2e1", "g8h8"].iter().enumerate() {
            s.hashes.push(p.hash);
            if *mv == "null" {
                p.make_null();
            } else {
                p.make(p.parse_uci_move(mv).unwrap());
            }
            s.plies_from_null[ply + 1] = if *mv == "null" { 0 } else { s.plies_from_null[ply].saturating_add(1) };
        }
        assert_eq!(p.hash, start.hash, "same pieces, same side to move");
        assert_eq!(s.plies_from_null[6], 2);
        assert!(!s.is_repetition(&p, 6));
        // Without the null-move bound the same scan finds it.
        s.plies_from_null[6] = u16::MAX;
        assert!(s.is_repetition(&p, 6));
    }

    /// The only legal move captures into K+B v K: a draw at every depth,
    /// including when quiescence reaches it (it scored +49 cp at depth 1).
    #[test]
    fn capture_into_dead_draw_is_a_draw() {
        for depth in 1..=3 {
            let r = best("8/8/8/8/7B/8/r1k5/K7 w - - 0 1", depth);
            assert_eq!(r.best.to_uci(), "a1a2");
            assert_eq!(r.score, 0, "depth {depth}");
        }
    }

    #[test]
    fn deep_search_is_stable() {
        // Exercises singular extensions, multi-cut and correction history.
        let r = best("r1bq1rk1/pp2b1pp/n1pp1n2/3P1p2/2P1p3/2N1P2N/PP2BPPP/R1BQ1RK1 b - - 2 10", 14);
        assert!(!r.best.is_null());
        assert!(r.score.abs() < 300, "score {}", r.score);
    }

    #[test]
    fn threads_agree_on_a_mate() {
        crate::attacks::init();
        let pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
        let shared = Shared::new(16);
        let mut searchers: Vec<Box<Searcher>> = (0..3).map(|_| Box::new(Searcher::new())).collect();
        for s in searchers.iter_mut() {
            s.print_info = false;
        }
        let r = go_smp(&mut searchers, &pos, &[], &Limits { depth: Some(8), ..Default::default() }, &shared);
        assert_eq!(r.best.to_uci(), "d1d8");
    }

    #[test]
    fn see_values() {
        crate::attacks::init();
        // Pawn takes defended knight: wins at least a knight minus a pawn.
        let pos = Position::from_fen("4k3/8/3p4/4n3/3P4/8/8/4K3 w - - 0 1").unwrap();
        let m = pos.parse_uci_move("d4e5").unwrap();
        assert!(see(&pos, m, 200));
        assert!(!see(&pos, m, 301));
        // Queen steps onto a square a pawn guards: loses the queen for nothing.
        let pos = Position::from_fen("4k3/8/8/3p4/8/8/8/4K2Q w - - 0 1").unwrap();
        let m = pos.parse_uci_move("h1e4").unwrap();
        assert!(!see(&pos, m, 0));
        assert!(!see(&pos, m, -899));
        assert!(see(&pos, m, -900));
        // The same square unguarded is safe.
        let pos = Position::from_fen("4k3/8/8/8/3p4/8/8/4K2Q w - - 0 1").unwrap();
        let m = pos.parse_uci_move("h1e4").unwrap();
        assert!(see(&pos, m, 0));
        // The only recapture is by a pinned knight (Re1 pins Ne7 to Ke8): Bxd5 wins a pawn.
        let pos = Position::from_fen("4k3/4n3/8/3p4/2B5/8/8/4R1K1 w - - 0 1").unwrap();
        let m = pos.parse_uci_move("c4d5").unwrap();
        assert!(see(&pos, m, 0));
        assert!(see(&pos, m, 100));
        // Without the rook the knight is free to recapture: the bishop is lost for a pawn.
        let pos = Position::from_fen("4k3/4n3/8/3p4/2B5/8/8/6K1 w - - 0 1").unwrap();
        let m = pos.parse_uci_move("c4d5").unwrap();
        assert!(!see(&pos, m, 0));
        // A pinned piece may still capture along its pin line: Re1 pins Re6 to
        // Ke8, and Qe4 (between them) is taken: Qe4 Rxe4 Rxe4 loses the queen
        // for a rook. Excluding the pinned rook would call the queen safe.
        let pos = Position::from_fen("4k3/8/4r3/8/7Q/8/8/4R2K w - - 0 1").unwrap();
        let m = pos.parse_uci_move("h4e4").unwrap();
        assert!(!see(&pos, m, 0), "Qe4 Rxe4: the pinned rook captures along its pin line");
        assert!(see(&pos, m, -400));
        // Off the line it cannot: Bxc8 would leave the a8-g2 line, and the king
        // on a8 does not reach c8, so the rook is safe there.
        let pos = Position::from_fen("k7/1b6/8/8/8/8/6Q1/K1R5 w - - 0 1").unwrap();
        let m = pos.parse_uci_move("c1c8").unwrap();
        assert!(see(&pos, m, 0), "Rc8: the pinned bishop cannot take off its pin line");
    }
}
