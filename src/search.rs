//! Alpha-beta search: iterative deepening with aspiration windows, principal
//! variation search, a shared transposition table, quiescence search, and the
//! usual pruning (reverse futility, null move, late move reductions and
//! pruning, futility, SEE). Each thread owns a `Searcher`; they share `Shared`.

use crate::attacks::*;
use crate::eval::evaluate;
use crate::movegen::*;
use crate::position::Position;
use crate::tt::*;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::LazyLock;
use std::time::Instant;

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32_001;
pub const MATE: i32 = 32_000;
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32;

pub const SEE_VALUE: [i32; 6] = [100, 300, 300, 500, 900, 0];

pub struct Shared {
    pub tt: TT,
    pub stop: AtomicBool,
    pub nodes: AtomicU64,
}

impl Shared {
    pub fn new(hash_mb: usize) -> Shared {
        Shared { tt: TT::new(hash_mb), stop: AtomicBool::new(false), nodes: AtomicU64::new(0) }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    /// Our remaining clock and increment, in ms.
    pub time: Option<u64>,
    pub inc: u64,
    pub movestogo: Option<u64>,
    pub infinite: bool,
    pub move_overhead: u64,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

static LMR: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    let mut t = [[0; 64]; 64];
    for (d, row) in t.iter_mut().enumerate().skip(1) {
        for (m, r) in row.iter_mut().enumerate().skip(1) {
            *r = (0.8 + (d as f64).ln() * (m as f64).ln() / 2.4) as i32;
        }
    }
    t
});

pub struct Searcher {
    history: Box<[[[i32; 64]; 64]; 2]>,
    killers: [[Move; 2]; MAX_PLY + 2],
    evals: [i32; MAX_PLY + 2],
    pv: Box<[[Move; MAX_PLY + 1]; MAX_PLY + 1]>,
    pv_len: [usize; MAX_PLY + 1],
    /// Hashes of the positions before the one being searched (game + path).
    hashes: Vec<u64>,
    pub nodes: u64,
    seldepth: usize,
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    node_limit: u64,
    root_depth: i32,
    stopped: bool,
    /// Print UCI `info` lines (the main thread only).
    pub print_info: bool,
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
    if s >= MATE_BOUND {
        format!("mate {}", (MATE - s + 1) / 2)
    } else if s <= -MATE_BOUND {
        format!("mate {}", -(MATE + s) / 2)
    } else {
        format!("cp {s}")
    }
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
    loop {
        let mine = attackers & pos.colors[color];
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

#[inline(always)]
fn pick(list: &mut MoveList, scores: &mut [i32; MAX_MOVES], i: usize) -> Move {
    let mut best = i;
    for j in i + 1..list.len() {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    list.swap(i, best);
    scores.swap(i, best);
    list.get(i)
}

impl Searcher {
    pub fn new() -> Searcher {
        Searcher {
            history: Box::new([[[0; 64]; 64]; 2]),
            killers: [[Move::NULL; 2]; MAX_PLY + 2],
            evals: [0; MAX_PLY + 2],
            pv: Box::new([[Move::NULL; MAX_PLY + 1]; MAX_PLY + 1]),
            pv_len: [0; MAX_PLY + 1],
            hashes: Vec::with_capacity(1024),
            nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
            node_limit: u64::MAX,
            root_depth: 0,
            stopped: false,
            print_info: true,
        }
    }

    /// Forget everything learned (new game).
    pub fn clear(&mut self) {
        *self.history = [[[0; 64]; 64]; 2];
        self.killers = [[Move::NULL; 2]; MAX_PLY + 2];
    }

    fn set_time(&mut self, limits: &Limits) {
        self.soft_ms = u64::MAX;
        self.hard_ms = u64::MAX;
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        if limits.infinite {
            return;
        }
        let overhead = limits.move_overhead;
        if let Some(mt) = limits.movetime {
            let t = mt.saturating_sub(overhead).max(1);
            self.soft_ms = t;
            self.hard_ms = t;
        } else if let Some(time) = limits.time {
            let avail = time.saturating_sub(overhead).max(1);
            let mtg = limits.movestogo.unwrap_or(20).clamp(1, 40);
            let base = avail / mtg + limits.inc * 3 / 4;
            self.hard_ms = (base * 3).min(avail * 4 / 10).max(1);
            self.soft_ms = base.min(self.hard_ms);
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn check_stop(&mut self, shared: &Shared) {
        if self.root_depth <= 1 {
            return; // always finish depth 1 so there is a move to play
        }
        if shared.stop.load(Relaxed) || self.nodes >= self.node_limit || self.elapsed_ms() >= self.hard_ms {
            self.stopped = true;
        }
    }

    fn is_repetition(&self, pos: &Position) -> bool {
        let n = self.hashes.len();
        let limit = (pos.halfmove as usize).min(n);
        let mut d = 4;
        while d <= limit {
            if self.hashes[n - d] == pos.hash {
                return true;
            }
            d += 2;
        }
        false
    }

    /// Searches `pos`; `game` holds the hashes of the positions played before it.
    pub fn go(&mut self, pos: &Position, game: &[u64], limits: &Limits, shared: &Shared) -> SearchResult {
        self.start = Instant::now();
        self.set_time(limits);
        self.nodes = 0;
        self.stopped = false;
        self.hashes.clear();
        self.hashes.extend_from_slice(game);
        self.killers = [[Move::NULL; 2]; MAX_PLY + 2];

        let mut root_moves = MoveList::new();
        generate_all(pos, &mut root_moves);
        if root_moves.is_empty() {
            let score = if pos.in_check() { -MATE } else { 0 };
            return SearchResult { best: Move::NULL, score, depth: 0, nodes: 0, pv: vec![] };
        }

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        let mut result = SearchResult { best: root_moves.get(0), score: 0, depth: 0, nodes: 0, pv: vec![root_moves.get(0)] };

        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.seldepth = 0;
            let score = self.aspiration(pos, depth, result.score, shared);
            if self.stopped {
                break;
            }
            if self.pv_len[0] > 0 {
                result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                result.best = result.pv[0];
            }
            result.score = score;
            result.depth = depth;
            if self.print_info {
                let ms = self.elapsed_ms();
                let pv: Vec<String> = result.pv.iter().map(|m| m.to_uci()).collect();
                println!(
                    "info depth {depth} seldepth {} score {} nodes {} nps {} hashfull {} time {ms} pv {}",
                    self.seldepth,
                    format_score(score),
                    self.nodes,
                    self.nodes * 1000 / ms.max(1),
                    shared.tt.hashfull(),
                    pv.join(" ")
                );
            }
            if self.elapsed_ms() >= self.soft_ms || self.nodes >= self.node_limit {
                break;
            }
        }
        result.nodes = self.nodes;
        result
    }

    fn aspiration(&mut self, pos: &Position, depth: i32, prev: i32, shared: &Shared) -> i32 {
        let mut delta = 25;
        let (mut alpha, mut beta) =
            if depth >= 5 { ((prev - delta).max(-INF), (prev + delta).min(INF)) } else { (-INF, INF) };
        loop {
            let score = self.negamax(pos, depth, 0, alpha, beta, false, shared);
            if self.stopped {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INF);
            } else if score >= beta {
                beta = (score + delta).min(INF);
            } else {
                return score;
            }
            delta += delta / 2;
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

    fn score_moves(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], tt_move: Move, ply: usize) {
        let us = pos.stm;
        for (i, m) in list.iter().enumerate() {
            scores[i] = if m == tt_move {
                1_000_000_000
            } else if m.is_noisy() {
                if m.is_promo() && m.promo_piece() != QUEEN {
                    -200_000_000
                } else {
                    let victim = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
                    let promo = if m.is_promo() { 800 } else { 0 };
                    let base = if see(pos, m, 0) { 100_000_000 } else { -100_000_000 };
                    base + 16 * (victim + promo) - piece_type(pos.board[m.from()]) as i32
                }
            } else if m == self.killers[ply][0] {
                90_000_000
            } else if m == self.killers[ply][1] {
                89_000_000
            } else {
                self.history[us][m.from()][m.to()]
            };
        }
    }

    fn update_history(&mut self, us: usize, m: Move, bonus: i32) {
        let h = &mut self.history[us][m.from()][m.to()];
        *h += bonus - *h * bonus.abs() / 16_384;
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
        self.seldepth = self.seldepth.max(ply);

        if !root {
            if pos.halfmove >= 100 || pos.insufficient_material() || self.is_repetition(pos) {
                return 0;
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
            if ply >= MAX_PLY - 1 {
                return if in_check { 0 } else { evaluate(pos) };
            }
        }

        let tt = shared.tt.probe(pos.hash);
        let mut tt_move = Move::NULL;
        if let Some(e) = tt {
            tt_move = e.mv;
            let s = score_from_tt(e.score, ply);
            if !pv_node
                && e.depth >= depth
                && (e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && s >= beta)
                    || (e.bound == BOUND_UPPER && s <= alpha))
            {
                return s;
            }
        }

        let static_eval = if in_check {
            -INF
        } else if let Some(e) = tt {
            e.eval
        } else {
            evaluate(pos)
        };
        self.evals[ply] = static_eval;
        let improving = !in_check && ply >= 2 && static_eval > self.evals[ply - 2];

        if !pv_node && !in_check {
            // Reverse futility: far enough above beta that nothing needs searching.
            if depth <= 8
                && static_eval.abs() < MATE_BOUND
                && static_eval - 80 * (depth - improving as i32) >= beta
            {
                return static_eval;
            }
            // Null move: if passing still beats beta, a real move will too.
            if do_null && depth >= 3 && static_eval >= beta && pos.has_non_pawn_material(pos.stm) {
                let r = 3 + depth / 3 + ((static_eval - beta) / 200).min(3);
                let mut child = pos.clone();
                child.make_null();
                self.hashes.push(pos.hash);
                let score = -self.negamax(&child, depth - r, ply + 1, -beta, -beta + 1, false, shared);
                self.hashes.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
        }

        // Internal iterative reduction: no hash move means a less promising node.
        if depth >= 4 && tt_move.is_null() {
            depth -= 1;
        }

        let mut list = MoveList::new();
        generate_all(pos, &mut list);
        if list.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(pos, &list, &mut scores, tt_move, ply);

        let us = pos.stm;
        let old_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut quiets = [Move::NULL; 64];
        let mut n_quiets = 0;
        let mut searched = 0usize;

        for i in 0..list.len() {
            let m = pick(&mut list, &mut scores, i);
            let is_quiet = !m.is_noisy();

            if !root && best_score > -MATE_BOUND {
                if is_quiet {
                    let lmp_limit = (3 + depth * depth) as usize / (2 - improving as usize);
                    if depth <= 8 && searched >= lmp_limit {
                        continue;
                    }
                    if !in_check && depth <= 8 && static_eval + 90 + 90 * depth <= alpha {
                        continue;
                    }
                    if depth <= 8 && !see(pos, m, -60 * depth) {
                        continue;
                    }
                } else if depth <= 6 && !see(pos, m, -100 * depth) {
                    continue;
                }
            }

            let mut child = pos.clone();
            child.make(m);
            shared.tt.prefetch(child.hash);
            self.nodes += 1;
            let gives_check = child.in_check();
            let new_depth = depth - 1 + gives_check as i32;
            self.hashes.push(pos.hash);

            let mut score;
            if searched == 0 {
                score = -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, true, shared);
            } else {
                let mut r = 0;
                if depth >= 3 && searched >= 1 + pv_node as usize && (is_quiet || scores[i] < 0) {
                    r = LMR[depth.min(63) as usize][searched.min(63)];
                    r += !pv_node as i32;
                    r -= improving as i32;
                    r -= gives_check as i32;
                    r -= in_check as i32;
                    if is_quiet {
                        r -= self.history[us][m.from()][m.to()] / 6000;
                    }
                    r = r.clamp(0, (new_depth - 1).max(0));
                }
                score = -self.negamax(&child, new_depth - r, ply + 1, -alpha - 1, -alpha, true, shared);
                if score > alpha && r > 0 {
                    score = -self.negamax(&child, new_depth, ply + 1, -alpha - 1, -alpha, true, shared);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, true, shared);
                }
            }
            self.hashes.pop();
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
                        if is_quiet {
                            if self.killers[ply][0] != m {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = m;
                            }
                            let bonus = (120 * depth - 60).clamp(0, 1500);
                            self.update_history(us, m, bonus);
                            for &q in &quiets[..n_quiets] {
                                self.update_history(us, q, -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if is_quiet && n_quiets < quiets.len() {
                quiets[n_quiets] = m;
                n_quiets += 1;
            }
        }

        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if alpha > old_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let store_move = if best_move.is_null() { tt_move } else { best_move };
        let eval_to_store = if in_check { 0 } else { static_eval };
        shared.tt.store(pos.hash, store_move, score_to_tt(best_score, ply), eval_to_store, depth, bound);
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
        self.seldepth = self.seldepth.max(ply);
        let in_check = pos.in_check();
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { evaluate(pos) };
        }
        let pv_node = beta - alpha > 1;

        let tt = shared.tt.probe(pos.hash);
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

        let static_eval;
        let mut best_score;
        let mut list = MoveList::new();
        if in_check {
            static_eval = -INF;
            best_score = -MATE + ply as i32;
            generate_all(pos, &mut list);
            if list.is_empty() {
                return best_score;
            }
        } else {
            static_eval = if let Some(e) = tt { e.eval } else { evaluate(pos) };
            best_score = static_eval;
            if best_score >= beta {
                return best_score;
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
                16 * victim - piece_type(pos.board[m.from()]) as i32 + if m.is_promo() { 8000 } else { 0 }
            } else {
                -100_000
            };
        }

        let old_alpha = alpha;
        let mut best_move = Move::NULL;
        for i in 0..list.len() {
            let m = pick(&mut list, &mut scores, i);
            if !in_check {
                if m.is_promo() && m.promo_piece() != QUEEN {
                    continue;
                }
                if !see(pos, m, 0) {
                    continue;
                }
            }
            let mut child = pos.clone();
            child.make(m);
            self.nodes += 1;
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

        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if alpha > old_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let eval_to_store = if in_check { 0 } else { static_eval };
        shared.tt.store(pos.hash, best_move, score_to_tt(best_score, ply), eval_to_store, 0, bound);
        best_score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn best(fen: &str, depth: i32) -> SearchResult {
        crate::attacks::init();
        let pos = Position::from_fen(fen).unwrap();
        let shared = Shared::new(16);
        let mut s = Searcher::new();
        s.print_info = false;
        s.go(&pos, &[], &Limits { depth: Some(depth), ..Default::default() }, &shared)
    }

    #[test]
    fn finds_mate_in_one() {
        let r = best("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 4);
        assert_eq!(r.best.to_uci(), "d1d8");
        assert_eq!(r.score, MATE - 1);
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
    }
}
