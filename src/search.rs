//! Alpha-beta search: iterative deepening with aspiration windows, principal
//! variation search, a shared transposition table and quiescence search.
//!
//! Each thread owns a `Searcher`; they share `Shared` (Lazy SMP: helpers
//! search the same root and help through the transposition table). This file
//! holds both and the loop over depths; the rest is in src/search/:
//!
//! - node.rs: one node of the tree, the main search and quiescence
//! - ordering.rs: the order moves are tried in
//! - history.rs: what is learned on the way, and the corrected evaluation
//! - accumulators.rs: what the net needs along the path
//! - repetition.rs: draws
//! - see.rs: static exchange evaluation
//! - score.rs: scores in the hash table, in UCI, as win/draw/loss
//! - time.rs: the clock; threads.rs: several threads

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

mod accumulators;
mod history;
mod node;
mod ordering;
mod repetition;
mod score;
mod see;
mod threads;
mod time;
#[cfg(test)]
mod tests;

use accumulators::*;
use history::*;
use ordering::*;
#[cfg(test)]
use repetition::*;
use score::*;
use see::*;

#[cfg(feature = "evalstats")]
pub use accumulators::print_evalstats;
#[cfg(feature = "verify-acc")]
pub use accumulators::VERIFIED;
pub use score::{format_score, normalized, wdl, wdl_params};
pub use see::see;
pub use threads::go_smp;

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

pub struct Searcher {
    net: Option<Arc<Network>>,
    /// The net reads the fifty-move bucket: its bucket is part of the hash-table key.
    hm_key: bool,
    /// Prefetch a child's hash entry as soon as its move is picked (nets with
    /// combined, lazily updated accumulators: little work then separates the
    /// usual prefetch after `make` from the child's probe; +2-3% nodes/s with
    /// TG1). The eager plain-net update already hides that fetch (-2% there).
    early_tt_prefetch: bool,
    nn: Box<NnueStack>,
    /// Butterfly history [side][from][to].
    /// [side][from attacked][to attacked][from][to] (the attacked indices are
    /// 0 unless `ThreatHistory` is on).
    history: Box<[[[[[i32; 64]; 64]; 2]; 2]; 2]>,
    /// Squares the opponent attacks at each ply's node (for `ThreatHistory`).
    threat_bb: [u64; MAX_PLY + 2],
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
    /// TtTrust: how often hash moves turned out best lately, -HIST_MAX..HIST_MAX.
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
    evals: [i32; MAX_PLY + 2],
    /// The net's raw eval at each ply's node (-INF in check), for `NullEvalReuse`.
    raw_evals: [i32; MAX_PLY + 2],
    /// The late-move reduction the parent applied to the search of this ply's
    /// node (0 if none), read once on entry (hindsight extension/reduction).
    reductions: [i32; MAX_PLY + 2],
    /// Each ply's node is on, or was once on, a principal variation (`TtPvProp`).
    pv_flag: [bool; MAX_PLY + 2],
    /// Quiet history near the root [ply][from * 64 + to].
    low_ply: Box<[[i16; 4096]; LOW_PLY]>,
    /// The history score of the move that led to each ply.
    stat_score: [i32; MAX_PLY + 2],
    /// Each ply's node found a hash entry.
    tt_hit: [bool; MAX_PLY + 2],
    /// The root window's width in this aspiration step.
    root_delta: i32,
    /// TmCarry: the time scale the previous search stopped at, and its score
    /// (i32::MIN: none this game).
    last_scale: f64,
    last_score: i32,
    /// Ln(depth) x ln(moves) x LmrMult, in 1/1024 ply.
    lmr_table: Box<[[i32; 64]; 64]>,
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
    /// The largest clock seen this game (its start), and whether this game is
    /// played with pondering: for `TmPonderPct`.
    clock_start: u64,
    ponder_game: bool,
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

impl Searcher {
    pub fn new() -> Searcher {
        Searcher {
            net: None,
            hm_key: false,
            early_tt_prefetch: false,
            nn: Box::new(NnueStack::new()),
            history: Box::new([[[[[0; 64]; 64]; 2]; 2]; 2]),
            threat_bb: [0; MAX_PLY + 2],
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
            evals: [0; MAX_PLY + 2],
            raw_evals: [0; MAX_PLY + 2],
            reductions: [0; MAX_PLY + 2],
            pv_flag: [false; MAX_PLY + 2],
            low_ply: Box::new([[0; 4096]; LOW_PLY]),
            stat_score: [0; MAX_PLY + 2],
            tt_hit: [false; MAX_PLY + 2],
            root_delta: 1,
            last_scale: 1.0,
            last_score: i32::MIN,
            lmr_table: Box::new([[0; 64]; 64]),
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
            clock_start: 0,
            ponder_game: false,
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
        *self.low_ply = [[0; 4096]; LOW_PLY];
        self.last_scale = 1.0;
        self.last_score = i32::MIN;
        self.clock_start = 0;
        self.ponder_game = false;
    }

    /// Searches `pos`; `game` holds the hashes of the positions played before it.
    pub fn go(&mut self, pos: &Position, game: &[u64], limits: &Limits, shared: &Shared) -> SearchResult {
        self.start = Instant::now();
        for (d, row) in self.lmr_table.iter_mut().enumerate() {
            for (m, r) in row.iter_mut().enumerate() {
                *r = (LN[d.max(1)] * LN[m.max(1)] * get(P::LmrMult) as f64) as i32;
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
        self.excluded = [Move::NULL; MAX_PLY + 2];
        self.cont_key[0] = NO_KEY;
        self.moves[0] = Move::NULL;
        // Per-ply notes a node leaves for its neighbours: none from the last search.
        self.cutoff_cnt = [0; MAX_PLY + 3];
        self.stat_score = [0; MAX_PLY + 2];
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
                break;
            }
            let prev_best = result.best;
            if self.pv_len[0] > 0 {
                result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                result.best = result.pv[0];
            }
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
        let mut delta = get(P::AspDelta);
        let (mut alpha, mut beta) =
            if depth >= 5 { ((prev - delta).max(-INF), (prev + delta).min(INF)) } else { (-INF, INF) };
        let mut d = depth;
        loop {
            self.root_delta = (beta - alpha).max(1);
            let score = self.search(pos, d, 0, alpha, beta, false, shared);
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

    fn update_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][0] = m;
        let child_len = self.pv_len[ply + 1];
        for i in 0..child_len {
            self.pv[ply][i + 1] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = child_len + 1;
    }
}
