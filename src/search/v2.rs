//! SearchV2: a second main and quiescence search, written as one design.
//!
//! Where the default search grew piece by piece, here every part of a node
//! is meant to fit the others and to be tuned together:
//!
//! - selection before the moves: razoring, reverse futility up to high depth,
//!   null move at cut nodes only, internal iterative reduction, ProbCut, and a
//!   hash-bound cut at the top of the move loop;
//! - move ordering without killers: captures by capture history and victim,
//!   "good" when SEE clears a bar their history moves; quiets by main, pawn,
//!   low-ply and five continuation histories plus safe-check and threat terms;
//! - per-move pruning on the depth the move would be searched to, moved by the
//!   move's history;
//! - singular extensions of up to three plies and negative extensions, no
//!   check extension;
//! - reductions summed in 1/1024 ply from many signals, applied to every late
//!   move (captures too), allowed to go below zero (a deeper search);
//! - history updates at the end of the node, including after fail lows.
//!
//! Every value is a UCI parameter (`V2...` in src/params.rs).

use super::*;

/// Order bands: hash move, good noisy moves, good quiets, bad noisy moves,
/// bad quiets, under-promotions. Quiets wait as `PENDING` until no good
/// noisy move is left (a cutoff before then never pays for scoring them).
const GOOD_NOISY: i32 = 1_000_000_000;
const PENDING: i32 = 600_000_000;
const BAD_NOISY: i32 = -500_000_000;
const BAD_QUIET: i32 = -1_000_000_000;
const UNDER_PROMO: i32 = -1_500_000_000;

#[inline(always)]
fn key_of(pos: &Position, m: Move) -> usize {
    pos.board[m.from()] as usize * 64 + m.to()
}

#[inline(always)]
fn bonus2(depth: i32) -> i32 {
    (get(P::V2BonusMult) * depth - get(P::V2BonusBase)).clamp(0, get(P::V2BonusMax))
}

#[inline(always)]
fn malus2(depth: i32) -> i32 {
    (get(P::V2MalusMult) * depth - get(P::V2MalusBase)).clamp(0, get(P::V2MalusMax))
}

/// The capture's ordering value: capture history plus a victim weight.
#[inline(always)]
fn victim_value(pos: &Position, m: Move) -> i32 {
    let v = if m.is_capture() { SEE_VALUE[captured_type(pos, m)] } else { 0 };
    v + if m.is_promo() && m.promo_piece() == QUEEN { SEE_VALUE[QUEEN] - SEE_VALUE[PAWN] } else { 0 }
}

impl Searcher {
    /// Continuation history of quiet `key` at the node on `ply`, `dist` moves back.
    #[inline(always)]
    fn cont_at(&self, ply: usize, dist: usize, key: usize) -> i32 {
        if ply + 1 < dist {
            return 0;
        }
        let k = self.cont_key[ply + 1 - dist];
        if k == NO_KEY { 0 } else { self.cont[k * PIECE_SQ + key] as i32 }
    }

    /// (main, pawn, continuation 1 back, continuation 2 back) of a quiet move.
    #[inline(always)]
    fn quiet_parts(&self, pos: &Position, m: Move, ply: usize) -> (i32, i32, i32, i32) {
        debug_assert!(self.threat_ok[ply], "the threat map at ply {ply} is another position's");
        let key = key_of(pos, m);
        let tb = self.threat_bb[ply];
        let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
        let main = self.history[pos.stm][fi][ti][m.from()][m.to()];
        let pawn = self.pawn_hist[(pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ + key] as i32;
        (main, pawn, self.cont_at(ply, 1, key), self.cont_at(ply, 2, key))
    }

    #[inline(always)]
    fn capt_hist(&self, pos: &Position, m: Move) -> i32 {
        if m.is_capture() { self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)] } else { 0 }
    }

    /// Continuation histories of quiet `key` at the node on `ply`, by distance.
    fn update_cont2(&mut self, ply: usize, key: usize, bonus: i32) {
        const W: [(usize, P); 5] = [(1, P::V2ContW1), (2, P::V2ContW2), (3, P::V2ContW3), (4, P::V2ContW4), (6, P::V2ContW6)];
        for (dist, w) in W {
            if ply + 1 >= dist {
                let k = self.cont_key[ply + 1 - dist];
                if k != NO_KEY {
                    gravity16(&mut self.cont[k * PIECE_SQ + key], bonus * get(w) / 1024);
                }
            }
        }
    }

    /// Every history of quiet move `m` at the node on `ply` (its threat map known).
    fn update_quiet2(&mut self, pos: &Position, m: Move, ply: usize, bonus: i32) {
        debug_assert!(self.threat_ok[ply], "the threat map at ply {ply} is another position's");
        let key = key_of(pos, m);
        let tb = self.threat_bb[ply];
        let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
        gravity(&mut self.history[pos.stm][fi][ti][m.from()][m.to()], bonus);
        let pawn_bonus = if bonus > 0 { bonus } else { bonus / 2 };
        gravity16(&mut self.pawn_hist[(pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ + key], pawn_bonus);
        if ply < LOW_PLY {
            gravity16(&mut self.low_ply[ply][m.from() * 64 + m.to()], bonus * get(P::V2LowPlyUpd) / 1024);
        }
        self.update_cont2(ply, key, bonus);
    }

    /// The quiet move that led to `ply`, rewarded at its own node (main
    /// history only when that node's threat map was built).
    fn update_parent_quiet2(&mut self, ply: usize, bonus: i32, parent_stm: usize) {
        let pm = self.moves[ply];
        if self.threat_ok[ply - 1] {
            let tb = self.threat_bb[ply - 1];
            let (fi, ti) = ((tb >> pm.from()) as usize & 1, (tb >> pm.to()) as usize & 1);
            gravity(&mut self.history[parent_stm][fi][ti][pm.from()][pm.to()], bonus);
        }
        self.update_cont2(ply - 1, self.cont_key[ply], bonus);
    }

    /// V2EvalHist: the quiet move that led to `ply` learns from what it did to
    /// the static evaluation, `gain` for its own side.
    fn learn_from_eval(&mut self, pos: &Position, ply: usize, gain: i32) {
        let pm = self.moves[ply];
        if pm.is_null() || pm.is_noisy() || !self.threat_ok[ply - 1] {
            return;
        }
        let max = get(P::V2EvalHistMax);
        let bonus = (gain.clamp(-2000, 2000) * get(P::V2EvalHist) / 8 + get(P::V2EvalHistBase)).clamp(-max, max);
        let tb = self.threat_bb[ply - 1];
        let (fi, ti) = ((tb >> pm.from()) as usize & 1, (tb >> pm.to()) as usize & 1);
        gravity(&mut self.history[pos.stm ^ 1][fi][ti][pm.from()][pm.to()], bonus);
    }

    fn update_capt2(&mut self, pos: &Position, m: Move, bonus: i32) {
        if m.is_capture() {
            gravity(&mut self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)], bonus);
        }
    }

    fn set_threats(&mut self, pos: &Position, ply: usize) {
        self.threat_bb[ply] = if get(P::ThreatHist) != 0 { attacked_by(pos, pos.stm ^ 1) } else { 0 };
        self.threat_ok[ply] = true;
    }

    /// Noisy moves get their band and value; quiets wait as `PENDING`.
    fn score_noisy2(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], start: usize) {
        for (i, m) in list.iter().enumerate().skip(start) {
            scores[i] = if !m.is_noisy() {
                PENDING
            } else if m.is_promo() && m.promo_piece() != QUEEN {
                UNDER_PROMO
            } else {
                let value = self.capt_hist(pos, m) + get(P::V2CapVictim) * victim_value(pos, m) / 8;
                let least = -value / get(P::V2GoodCapDiv);
                let least = if get(P::V2WinCap) > 0 { least.min(get(P::V2WinCap)) } else { least };
                if see(pos, m, least) { GOOD_NOISY + value } else { BAD_NOISY + value }
            };
        }
    }

    /// The real scores of the pending quiets from `start` on.
    fn score_quiets2(&self, pos: &Position, list: &MoveList, scores: &mut [i32; MAX_MOVES], ply: usize, start: usize) {
        let threats = Threats::of(pos);
        let ci = pos.check_info();
        for (i, m) in list.iter().enumerate().skip(start) {
            if scores[i] != PENDING {
                continue;
            }
            let key = key_of(pos, m);
            let (main, pawn, c1, c2) = self.quiet_parts(pos, m, ply);
            let mut s = 2 * main + 2 * pawn + c1 + c2 + self.cont_at(ply, 3, key) + self.cont_at(ply, 4, key) + self.cont_at(ply, 6, key);
            if ply < LOW_PLY {
                s += get(P::V2LowPlyW) * self.low_ply[ply][m.from() * 64 + m.to()] as i32 / (1 + ply as i32);
            }
            s += threats.quiet_bonus(pos, m);
            if pos.gives_check_fast(m, &ci) && see(pos, m, -SEE_VALUE[PAWN]) {
                s += get(P::V2CheckBonus);
            }
            scores[i] = if s > get(P::V2GoodQuiet) { s } else { BAD_QUIET + s };
        }
    }

    /// V2TtVerifyDepth: a deep hash cutoff also needs the hash move's child
    /// entry to agree (no entry there: trusted). Below that depth, or for
    /// mate scores, always true.
    #[allow(clippy::too_many_arguments)]
    fn tt_cut_holds(&self, pos: &Position, depth: i32, tt_move: Move, tt_score: i32, beta: i32, ply: usize, shared: &Shared) -> bool {
        let from = get(P::V2TtVerifyDepth);
        if from == 0 || depth < from || tt_move.is_null() || tt_score.abs() >= MATE_BOUND || !is_legal(pos, tt_move) {
            return true;
        }
        let mut child = pos.clone();
        child.make(tt_move);
        match shared.tt.probe(tt_key(&child, self.hm_key)) {
            Some(e) if e.bound != BOUND_NONE => (tt_score >= beta) == (-score_from_tt(e.score, ply + 1) >= beta),
            _ => true,
        }
    }

    /// A quiet piece going back where it came from, late in a long run of
    /// reversible moves: such lines are not worth extending.
    fn shuffling(&self, pos: &Position, m: Move, ply: usize) -> bool {
        if m.is_noisy() || pos.halfmove < 10 || ply < 20 || self.plies_from_null[ply] < 6 {
            return false;
        }
        let (prev2, prev4) = (self.moves[ply - 1], self.moves[ply - 3]);
        !prev2.is_null() && !prev4.is_null() && m.from() == prev2.to() && prev2.from() == prev4.to()
    }

    /// The planned reduction of the `n`th move (1-based), in 1/1024 ply.
    #[inline(always)]
    fn reduction2(&self, depth: i32, n: usize, improving: bool, delta: i32) -> i32 {
        let base = self.lmr2[depth.clamp(1, 63) as usize][n.clamp(1, 63)];
        base + (!improving) as i32 * base * get(P::V2LmrNotImp) / 1024 - delta * get(P::V2LmrDelta) / self.root_delta.max(1) + get(P::V2LmrBase)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn search2(&mut self, pos: &Position, mut depth: i32, ply: usize, mut alpha: i32, mut beta: i32, cut_node: bool, shared: &Shared) -> i32 {
        self.pv_len[ply] = 0;
        if depth <= 0 {
            return self.qsearch2(pos, ply, alpha, beta, shared);
        }
        if self.nodes & 1023 == 0 {
            self.check_stop(shared);
        }
        if self.stopped {
            return 0;
        }
        let pv_node = beta - alpha > 1;
        let root = ply == 0;
        let all_node = !pv_node && !cut_node;
        let in_check = pos.in_check();
        let excluded = self.excluded[ply];
        self.seldepth = self.seldepth.max(ply);
        self.threat_ok[ply] = false;
        self.cutoff_cnt[ply + 2] = 0;
        self.stat_score[ply + 1] = 0;
        self.null_cuts[ply + 1] = 0;
        self.eval_record[ply] = -INF;

        if !root {
            if pos.halfmove >= 100 {
                return self.fifty_move_score(pos, ply);
            }
            if pos.insufficient_material() || self.is_repetition(pos, ply) {
                return self.draw_score(pos);
            }
            let ds = self.draw_score(pos);
            if alpha < ds && self.upcoming_repetition(pos, ply) {
                alpha = ds;
                if alpha >= beta {
                    return alpha;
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

        // The singular search of this node leaves the table alone.
        let tt = if excluded.is_null() { shared.tt.probe(tt_key(pos, self.hm_key)) } else { None };
        let tt_pv = if excluded.is_null() { pv_node || tt.is_some_and(|e| e.pv) } else { self.pv_flag[ply] };
        self.pv_flag[ply] = tt_pv;
        if excluded.is_null() {
            self.tt_hit[ply] = tt.is_some();
        }
        let tt_valid = tt.is_some_and(|e| e.bound != BOUND_NONE);
        let tt_move = tt.map_or(Move::NULL, |e| e.mv);
        let tt_score = tt.map_or(0, |e| score_from_tt(e.score, ply));
        let tt_depth = if tt_valid { tt.map_or(-1, |e| e.depth) } else { -1 };
        let tt_bound = tt.map_or(BOUND_NONE, |e| e.bound);
        let tt_capture = !tt_move.is_null() && tt_move.is_noisy();

        // Hash cutoff: a fail-high entry needs one ply more than a fail-low
        // one, and at shallow depth its direction must match the node type.
        let will_reduce = get(P::V2IirTt) != 0 && cut_node && !in_check && tt_move.is_null() && depth >= get(P::V2IirDepth);
        if !pv_node
            && excluded.is_null()
            && tt_valid
            && tt_depth > depth - (tt_score <= beta) as i32 - will_reduce as i32
            && (tt_bound & if tt_score >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
            && (cut_node == (tt_score >= beta) || depth > 4)
            && pos.halfmove < 96
            && self.tt_cut_holds(pos, depth, tt_move, tt_score, beta, ply, shared)
        {
            if tt_score >= beta && !tt_move.is_null() && !tt_move.is_noisy() && is_legal(pos, tt_move) {
                self.set_threats(pos, ply);
                self.update_quiet2(pos, tt_move, ply, bonus2(depth) * get(P::V2TtCutBonus) / 1024);
                // The previous move, tried early, was refuted at once.
                let pm = self.moves[ply];
                if ply >= 1 && !pm.is_null() && !pm.is_noisy() && self.move_count[ply - 1] < 4 {
                    self.update_cont2(ply - 1, self.cont_key[ply], -malus2(depth) * get(P::V2EarlyRefuted) / 1024);
                }
            }
            return tt_score;
        }

        // Tablebases, as in the default search.
        let (mut tb_floor, mut tb_ceiling) = (-INF, INF);
        if !root
            && excluded.is_null()
            && pos.halfmove == 0
            && pos.castling == 0
            && pos.occ().count_ones() as usize <= crate::tb::max_pieces()
            && let Some(wdl) = crate::tb::probe_wdl(pos)
        {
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
            (self.raw_evals[ply], self.evals[ply])
        } else {
            let raw = match tt {
                Some(e) => e.eval,
                None => {
                    let r = self.raw_eval(pos, ply);
                    if get(P::EvalOnlyTT) != 0 {
                        shared.tt.store(tt_key(pos, self.hm_key), Move::NULL, 0, r, 0, BOUND_NONE, tt_pv);
                    }
                    r
                }
            };
            (raw, self.corrected(pos, raw, ply))
        };
        self.raw_evals[ply] = raw_eval;
        self.evals[ply] = static_eval;
        let mut eval = static_eval;
        if !in_check
            && tt_valid
            && tt_score.abs() < MATE_BOUND
            && (tt_bound & if tt_score > eval { BOUND_LOWER } else { BOUND_UPPER }) != 0
        {
            eval = tt_score;
        }
        let corr_abs = if in_check { 0 } else { (static_eval - raw_eval).abs() };
        let mut improving = if in_check || ply < 2 {
            false
        } else if self.evals[ply - 2] == -INF {
            ply < 4 || self.evals[ply - 4] == -INF || static_eval > self.evals[ply - 4]
        } else {
            static_eval > self.evals[ply - 2]
        };
        // How much improving counts in reverse futility, in 1/1024 (V2RfpImpSize).
        let improvement = match get(P::V2RfpImpSize) {
            0 => 1024 * improving as i32,
            _ if !improving => 0,
            size => {
                let before = if self.evals[ply - 2] != -INF { self.evals[ply - 2] } else if ply >= 4 { self.evals[ply - 4] } else { -INF };
                if before == -INF { 1024 } else { ((static_eval - before) * 1024 / size).min(2048) }
            }
        };
        let opp_worsening = !in_check && ply >= 1 && self.evals[ply - 1] != -INF && static_eval > -self.evals[ply - 1];

        if get(P::V2EvalHist) != 0 && !in_check && excluded.is_null() && ply >= 1 && self.evals[ply - 1] != -INF {
            self.learn_from_eval(pos, ply, -(static_eval + self.evals[ply - 1]));
        }

        // Hindsight: the parent's reduction of this search was too much if
        // the opponent did not get worse, too little if both sides are content.
        let prior_r = std::mem::replace(&mut self.reductions[ply], 0);
        if !in_check && excluded.is_null() && ply >= 1 && self.evals[ply - 1] != -INF {
            if prior_r >= 3 && !opp_worsening {
                depth += 1;
            }
            if prior_r >= 2 && depth >= 2 && static_eval + self.evals[ply - 1] > get(P::V2HindRed) {
                depth -= 1;
            }
            if get(P::V2EvalRecord) != 0 && prior_r >= 1 && self.excluded[ply - 1].is_null() {
                let gain = -(static_eval + self.evals[ply - 1]);
                let record = self.eval_record[ply - 1];
                if gain > record {
                    self.eval_record[ply - 1] = gain;
                    depth += (record != -INF) as i32;
                }
            }
        }

        // Captures ProbCut saw fall short of beta (V2PcBad).
        let mut refuted = [Move::NULL; 8];
        let mut n_refuted = 0;

        if !in_check && excluded.is_null() {
            // Razoring: hopelessly below alpha: let quiescence decide.
            if !pv_node && (all_node || get(P::V2RazAll) == 0) && eval + get(P::V2RazBase) + get(P::V2RazMult) * depth * depth <= alpha {
                let v = self.qsearch2(pos, ply, alpha, alpha + 1, shared);
                if v <= alpha {
                    return v;
                }
            }
            // Reverse futility, off the principal variation, without a quiet hash move.
            if !tt_pv
                && depth < get(P::V2RfpDepth)
                && eval >= beta
                && (tt_move.is_null() || tt_capture)
                && beta > -MATE_BOUND
                && eval < MATE_BOUND
            {
                let mult = (get(P::V2RfpBase) + get(P::V2RfpSlope) * depth).min(get(P::V2RfpCap)) - get(P::V2RfpNoTt) * tt.is_none() as i32;
                let margin = mult * depth - (get(P::V2RfpImp) * improvement / 1024 + get(P::V2RfpOw) * opp_worsening as i32) * mult / 1024
                    + get(P::V2RfpCorr) * corr_abs / 1024;
                if eval - margin >= beta {
                    let b = get(P::V2RfpBlend);
                    return (b * beta + (1024 - b) * eval) / 1024;
                }
            }
            // Null move at cut nodes, verified when deep.
            if cut_node
                && ply >= self.nmp_min_ply
                && beta > -MATE_BOUND
                && beta >= -1500
                && static_eval + get(P::V2NmpPrior) * self.null_cuts[ply]
                    >= beta - get(P::V2NmpDepthW) * depth - get(P::V2NmpImp) * improving as i32 + get(P::V2NmpBase)
                && pos.has_non_pawn_material(pos.stm)
            {
                let near_hash = get(P::V2NmpTt) != 0 && tt_valid && tt_bound == BOUND_LOWER && tt_score < beta && tt_score.abs() < MATE_BOUND && tt_depth >= depth - 2;
                let goal = if near_hash { tt_score } else { beta };
                let r = get(P::V2NmpR) + depth / get(P::V2NmpRDiv) + ((static_eval - beta) / get(P::V2NmpEvalDiv)).max(0);
                let mut child = pos.clone();
                child.make_null();
                shared.tt.prefetch(tt_key(&child, self.hm_key));
                self.push_move(pos, &child, Move::NULL, ply + 1);
                self.hashes.push(pos.hash);
                self.lateral[ply + 1] = 0;
                let score = -self.search2(&child, depth - r, ply + 1, -goal, -goal + 1, false, shared);
                self.hashes.pop();
                if self.stopped {
                    return 0;
                }
                if score >= goal && score < MATE_BOUND {
                    if self.nmp_min_ply != 0 || depth < get(P::V2NmpVerify) {
                        self.null_cuts[ply] += 1;
                        return score;
                    }
                    self.nmp_min_ply = ply + (3 * (depth - r).max(0) / 4) as usize;
                    let v = self.search2(pos, depth - r, ply, goal - 1, goal, false, shared);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= goal {
                        self.null_cuts[ply] += 1;
                        return score;
                    }
                } else if score < goal && score >= beta - get(P::V2NearNull) && depth > 1 && get(P::V2NearNull) != 0 {
                    depth -= 1;
                }
            }
            improving |= static_eval >= beta;

            // Internal iterative reduction where a cutoff or the pv is expected.
            let iir_prior = get(P::V2IirPrior);
            if !all_node && depth >= get(P::V2IirDepth) && tt_move.is_null() && (iir_prior == 0 || prior_r <= iir_prior) {
                depth -= 1;
            }

            // ProbCut: a capture that clears a raised beta in a shallow search.
            let pc_beta = beta + get(P::V2PcMargin) - get(P::V2PcImp) * improving as i32;
            if !pv_node && depth >= get(P::V2PcDepth) && beta.abs() < MATE_BOUND && !(tt_valid && tt_score < pc_beta) {
                let mut caps = MoveList::new();
                generate_noisy(pos, &mut caps);
                let mut sc = [0i32; MAX_MOVES];
                for (j, m) in caps.iter().enumerate() {
                    sc[j] = self.capt_hist(pos, m) + get(P::V2CapVictim) * victim_value(pos, m) / 8;
                }
                let pc_div = get(P::V2PcEvalDiv);
                let ahead = if pc_div > 0 { ((static_eval - beta) / pc_div).clamp(0, 3) } else { 0 };
                let pc_depth = depth - get(P::V2PcRed) - ahead - get(P::V2PcImpDepth) * improving as i32;
                let least = if get(P::V2PcSeeZero) != 0 { (pc_beta - static_eval).max(0) } else { pc_beta - static_eval };
                for j in 0..caps.len() {
                    let m = pick(&mut caps, &mut sc, j);
                    if (m.is_promo() && m.promo_piece() != QUEEN) || !see(pos, m, least) {
                        continue;
                    }
                    let mut child = pos.clone();
                    child.make(m);
                    shared.tt.prefetch(tt_key(&child, self.hm_key));
                    self.push_move(pos, &child, m, ply + 1);
                    self.prefetch_corr(&child, ply + 1);
                    self.nodes += 1;
                    self.hashes.push(pos.hash);
                    self.lateral[ply + 1] = self.lateral[ply];
                    let mut v = -self.qsearch2(&child, ply + 1, -pc_beta, -pc_beta + 1, shared);
                    if v >= pc_beta && pc_depth > 0 {
                        v = -self.search2(&child, pc_depth, ply + 1, -pc_beta, -pc_beta + 1, !cut_node, shared);
                    }
                    self.hashes.pop();
                    if self.stopped {
                        return 0;
                    }
                    if v >= pc_beta {
                        shared.tt.store(tt_key(pos, self.hm_key), m, score_to_tt(v, ply), raw_eval, pc_depth + 1, BOUND_LOWER, tt_pv);
                        if v.abs() < MATE_BOUND {
                            return v - (pc_beta - beta);
                        }
                    }
                    if v < beta && n_refuted < refuted.len() {
                        refuted[n_refuted] = m;
                        n_refuted += 1;
                    }
                }
            }
        }

        // A deep-enough hash lower bound far above beta settles it.
        let small_pc = beta + get(P::V2SmallPc);
        if !pv_node
            && tt_valid
            && tt_bound & BOUND_LOWER != 0
            && tt_depth >= depth - get(P::V2SmallPcDepth)
            && tt_score >= small_pc
            && beta.abs() < MATE_BOUND
            && tt_score.abs() < MATE_BOUND
        {
            return small_pc;
        }

        // The hash move is searched before the list is built (often it cuts).
        let mut list = MoveList::new();
        let mut lazy = !root && !tt_move.is_null() && is_legal(pos, tt_move);
        let mut first_fixed = lazy;
        if lazy {
            list.push(tt_move);
        } else {
            generate_all(pos, &mut list);
            if list.is_empty() {
                return if in_check { -MATE + ply as i32 } else { self.draw_score(pos) };
            }
            self.set_threats(pos, ply);
            let tt_idx = if tt_move.is_null() { None } else { list.iter().position(|m| m == tt_move) };
            if let Some(j) = tt_idx {
                list.swap(0, j);
                first_fixed = true;
            }
        }
        let mut scores = [0i32; MAX_MOVES];
        let mut noisy_scored = false;

        let old_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut quiets = [Move::NULL; 32];
        let mut n_quiets = 0;
        let mut captures = [Move::NULL; 32];
        let mut n_captures = 0;
        let mut searched = 0usize;
        let mut skip_quiets = false;
        let lmp_limit = ((get(P::V2LmpBase) + depth * depth) / (2 - improving as i32)) as usize;
        let ci = pos.check_info();

        for i in 0..MAX_MOVES {
            if lazy && i == 1 {
                lazy = false;
                list.truncate(0);
                generate_all(pos, &mut list);
                let j = list.iter().position(|m| m == tt_move).expect("a legal hash move is generated");
                list.swap(0, j);
                if !self.threat_ok[ply] {
                    self.set_threats(pos, ply);
                }
            }
            if i >= list.len() {
                break;
            }
            let m = if first_fixed && i == 0 {
                list.get(0)
            } else {
                if !noisy_scored {
                    self.score_noisy2(pos, &list, &mut scores, i);
                    if n_refuted > 0 && get(P::V2PcBad) != 0 {
                        for (j, m) in list.iter().enumerate().skip(i) {
                            if scores[j] > PENDING && refuted[..n_refuted].contains(&m) {
                                scores[j] += BAD_NOISY - GOOD_NOISY;
                            }
                        }
                    }
                    noisy_scored = true;
                }
                let mut m = pick(&mut list, &mut scores, i);
                if scores[i] == PENDING {
                    self.score_quiets2(pos, &list, &mut scores, ply, i);
                    m = pick(&mut list, &mut scores, i);
                }
                m
            };
            if self.early_tt_prefetch {
                shared.tt.prefetch(tt_key_after(pos, m, self.hm_key));
            }
            if m == excluded || (root && self.root_excluded.contains(&m)) {
                continue;
            }
            let is_quiet = !m.is_noisy();
            let gives_check = pos.gives_check_fast(m, &ci);
            let mut r = self.reduction2(depth, searched + 1, improving, beta - alpha);
            let (mut main, mut pawn, mut c1, mut c2) = (0, 0, 0, 0);
            if is_quiet {
                // The hash move is tried before the list: its histories need this node's threat map too.
                if !self.threat_ok[ply] {
                    self.set_threats(pos, ply);
                }
                (main, pawn, c1, c2) = self.quiet_parts(pos, m, ply);
            }
            let capt = self.capt_hist(pos, m);

            if !root && pos.has_non_pawn_material(pos.stm) && best_score > -MATE_BOUND {
                if !skip_quiets && searched >= lmp_limit {
                    skip_quiets = true;
                    drop_quiets(pos, &mut list, &mut scores, i + 1);
                }
                if skip_quiets && is_quiet && !gives_check {
                    continue;
                }
                let mut lmr_depth = depth - 1 - r / 1024;
                if !is_quiet || gives_check {
                    if !gives_check && !in_check && lmr_depth < 8 && !m.is_promo() {
                        let fut = static_eval + get(P::V2CapFutBase) + get(P::V2CapFutMult) * lmr_depth + victim_value(pos, m) + capt * get(P::V2CapFutHist) / 1024;
                        if fut <= alpha {
                            continue;
                        }
                    }
                    // Never asks a capture to win material, however bad its history.
                    if !see(pos, m, -(get(P::V2SeeCap) * depth + capt * get(P::V2SeeCapHist) / 1024).max(0)) {
                        continue;
                    }
                } else {
                    let mut h = c1 + c2 + pawn;
                    if h < -get(P::V2ContPrune) * depth {
                        continue;
                    }
                    h += 2 * main;
                    lmr_depth += h / get(P::V2HistDiv);
                    let fut = static_eval + get(P::V2FutBase) + get(P::V2FutMult) * lmr_depth + get(P::V2FutAlpha) * (static_eval > alpha) as i32;
                    if !in_check && lmr_depth < get(P::V2FutDepth) && fut <= alpha {
                        if best_score <= fut && fut.abs() < MATE_BOUND {
                            best_score = fut;
                        }
                        continue;
                    }
                    let ld = lmr_depth.max(0);
                    if !(in_check && get(P::V2CheckSee) != 0) && !see(pos, m, -get(P::V2SeeQuiet) * ld * ld) {
                        continue;
                    }
                }
            }

            // Singular extension: every other move falls short of the hash
            // score by a margin: this one is pushed deeper (up to three plies).
            let mut ext = 0;
            if !root
                && m == tt_move
                && excluded.is_null()
                && !(get(P::V2NoShuffle) != 0 && self.shuffling(pos, m, ply))
                && depth >= get(P::V2SeDepth) + tt_pv as i32
                && ply < 2 * self.root_depth as usize
                && tt_valid
                && tt_bound & BOUND_LOWER != 0
                && tt_depth >= depth - 3
                && tt_score.abs() < MATE_BOUND
            {
                let s_beta = tt_score - (get(P::V2SeMargin) + get(P::V2SeTtPv) * (tt_pv && !pv_node) as i32) * depth / 64;
                self.excluded[ply] = m;
                let v = self.search2(pos, (depth - 1) / 2, ply, s_beta - 1, s_beta, cut_node, shared);
                self.excluded[ply] = Move::NULL;
                if self.stopped {
                    return 0;
                }
                if v < s_beta {
                    let noisy = tt_capture as i32 * get(P::V2SeNoisy) - self.tt_trust * get(P::V2TtTrust) / HIST_MAX
                        + get(P::V2SeFresh) * (pv_node && tt.is_some_and(|e| !e.pv)) as i32;
                    let dbl = get(P::V2SeDouble) + get(P::V2SeDoublePv) * pv_node as i32 + noisy;
                    let tpl = get(P::V2SeTriple) + get(P::V2SeTriplePv) * pv_node as i32 + noisy;
                    ext = 1 + (v < s_beta - dbl) as i32 + (v < s_beta - tpl) as i32;
                    // Past the root's depth in plies, one ply at most: chains
                    // of multi-ply extensions must not run to the ply limit.
                    if ply as i32 >= self.root_depth {
                        ext = 1;
                    }
                    if get(P::V2SeNodeExt) != 0 {
                        depth += 1;
                    }
                } else if v >= beta && v.abs() < MATE_BOUND {
                    if get(P::V2MultiCorr) != 0 && !in_check && v > static_eval {
                        self.update_corr(pos, v - static_eval, (depth - 1) / 2, ply);
                    }
                    return v; // multi-cut: another move beats beta too
                } else if tt_score >= beta || cut_node {
                    ext = -get(P::V2NegExt);
                }
            }

            let mut child = pos.clone();
            child.make(m);
            shared.tt.prefetch(tt_key(&child, self.hm_key));
            self.push_move(pos, &child, m, ply + 1);
            self.prefetch_corr(&child, ply + 1);
            self.nodes += 1;
            self.move_count[ply] = searched;
            self.lateral[ply + 1] = (self.lateral[ply] + (searched + 1).ilog2() as i32).min(12);
            let mut new_depth = depth - 1 + ext;
            self.hashes.push(pos.hash);
            let nodes_before = self.nodes;

            // The reduction, summed in 1/1024 ply.
            if tt_pv {
                r -= get(P::V2LmrTtPv)
                    + get(P::V2LmrTtPvPv) * pv_node as i32
                    + get(P::V2LmrTtPvGood) * (tt_valid && tt_score > alpha) as i32
                    + get(P::V2LmrTtPvDeep) * (tt_depth >= depth) as i32;
            }
            r -= searched as i32 * get(P::V2LmrMoveCount);
            r -= corr_abs * get(P::V2LmrCorr);
            if cut_node {
                r += get(P::V2LmrCut) + get(P::V2LmrCutNoTt) * tt_move.is_null() as i32;
            }
            if tt_capture {
                r += get(P::V2LmrTtCap);
            }
            if self.cutoff_cnt[ply + 1] > 1 {
                r += get(P::V2LmrCutoff) + get(P::V2LmrCutoff2) * (self.cutoff_cnt[ply + 1] > 2) as i32 + get(P::V2LmrCutoffAll) * all_node as i32;
            } else if m == tt_move {
                r -= get(P::V2LmrTtMove);
            }
            let stat = if is_quiet { 2 * main + c1 + c2 } else { victim_value(pos, m) * get(P::V2StatVictim) / 128 + capt };
            self.stat_score[ply + 1] = stat;
            r -= stat * get(P::V2LmrStat) / 4096;
            if is_quiet && gives_check {
                r -= get(P::V2LmrCheck);
            }
            if !pv_node {
                r += get(P::V2Lateral) * (self.lateral[ply + 1] - 3);
            }
            if is_quiet && !in_check && alpha.abs() < MATE_BOUND {
                r += get(P::V2LmrAlphaEval) * (alpha - eval).clamp(-48, 72);
            }
            if all_node {
                r += r * get(P::V2LmrAll) / (256 * depth + 256);
            }

            let mut score = -INF;
            if depth >= 2 && searched >= 1 {
                // Reduced (or, with a negative reduction, deeper) zero-window search.
                // A negative reduction searches deeper, near the root only.
                let cap = if (ply as i32) < self.root_depth { new_depth + 2 } else { new_depth };
                let d = (new_depth - r / 1024).min(cap).max(1) + pv_node as i32;
                self.reductions[ply + 1] = new_depth - d;
                score = -self.search2(&child, d, ply + 1, -alpha - 1, -alpha, true, shared);
                self.reductions[ply + 1] = 0;
                if score > alpha && !self.stopped {
                    new_depth += (d < new_depth && score > best_score + get(P::V2Deeper)) as i32 - (score < best_score + get(P::V2Shallower)) as i32;
                    if new_depth > d {
                        score = -self.search2(&child, new_depth, ply + 1, -alpha - 1, -alpha, !cut_node, shared);
                    }
                    self.update_cont2(ply, key_of(pos, m), get(P::V2PostLmr));
                }
            } else if !pv_node || searched >= 1 {
                if tt_move.is_null() {
                    r += get(P::V2LmrNoTt);
                }
                let nd = new_depth - (r > get(P::V2LmrFull1)) as i32 - (r > get(P::V2LmrFull2) && new_depth > 2) as i32;
                score = -self.search2(&child, nd, ply + 1, -alpha - 1, -alpha, !cut_node, shared);
            }
            if pv_node && (searched == 0 || score > alpha) && !self.stopped {
                if m == tt_move && tt_depth > 1 {
                    new_depth = new_depth.max(1);
                }
                score = -self.search2(&child, new_depth, ply + 1, -beta, -alpha, false, shared);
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
                    best_move = m;
                    if pv_node {
                        self.update_pv(ply, m);
                    }
                    if score >= beta {
                        self.cutoff_cnt[ply] += (ext < 2 || pv_node) as u32;
                        break;
                    }
                    // A move raised alpha: the rest only need to beat it, with less depth.
                    if depth > 3 && depth < 12 && score.abs() < MATE_BOUND {
                        depth = (depth - get(P::V2AlphaRed)).max(1);
                    }
                    alpha = score;
                }
            }
            if m != best_move {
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
        }

        if searched == 0 && !excluded.is_null() {
            return alpha; // the excluded move was the only one
        }
        if !root && best_score >= beta && best_score.abs() < MATE_BOUND && alpha.abs() < MATE_BOUND {
            best_score = (best_score * depth + beta) / (depth + 1);
        }

        if get(P::V2TtTrust) != 0 && !pv_node && excluded.is_null() && !tt_move.is_null() && !best_move.is_null() {
            gravity(&mut self.tt_trust, if best_move == tt_move { 900 } else { -900 });
        }
        if !best_move.is_null() {
            if !self.threat_ok[ply] {
                self.set_threats(pos, ply);
            }
            let surprise = if !in_check && static_eval <= best_score { get(P::V2HistSurprise) } else { 0 };
            let mut bonus = bonus2(depth + surprise) + get(P::V2BonusTt) * (best_move == tt_move) as i32;
            if ply >= 1 {
                bonus += self.stat_score[ply] / get(P::V2BonusStat);
            }
            let malus = malus2(depth + surprise);
            if !pv_node {
                bonus += bonus * (n_quiets + n_captures) as i32 / get(P::V2BonusMoves);
            }
            if best_move.is_noisy() {
                self.update_capt2(pos, best_move, bonus);
            } else {
                self.update_quiet2(pos, best_move, ply, bonus);
                let mut mal = malus;
                for &q in &quiets[..n_quiets] {
                    mal = mal * get(P::V2MalusDecay) / 1024;
                    self.update_quiet2(pos, q, ply, -mal);
                }
            }
            for &c in &captures[..n_captures] {
                self.update_capt2(pos, c, -malus);
            }
            // The previous quiet move, the first non-hash move tried there, was refuted.
            let pm = self.moves[ply];
            if ply >= 1 && !pm.is_null() && !pm.is_noisy() && self.move_count[ply - 1] == self.tt_hit[ply - 1] as usize {
                self.update_cont2(ply - 1, self.cont_key[ply], -malus * get(P::V2EarlyRefuted) / 1024);
            }
        } else if ply >= 1 && excluded.is_null() && searched > 0 {
            // Fail low: the quiet move that led here refuted the opponent.
            let pm = self.moves[ply];
            if !pm.is_null() && !pm.is_noisy() {
                let mut scale = get(P::V2FlBase)
                    + (get(P::V2FlDepth) * depth).min(get(P::V2FlCap))
                    + get(P::V2FlLate) * (self.move_count[ply - 1] > 8) as i32
                    + get(P::V2FlEval) * (!in_check && best_score <= static_eval - 75) as i32
                    + get(P::V2FlEval2) * (self.evals[ply - 1] != -INF && best_score <= -self.evals[ply - 1] - 50) as i32
                    - self.stat_score[ply] / 128;
                scale = scale.max(0);
                self.update_parent_quiet2(ply, bonus2(depth) * scale / 256, pos.stm ^ 1);
            }
        }

        best_score = best_score.max(tb_floor).min(tb_ceiling);
        if excluded.is_null() {
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else if pv_node && !best_move.is_null() {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            if get(P::CorrSf) != 0 {
                let has_best = !best_move.is_null();
                if !in_check && !(has_best && best_move.is_capture()) && best_score.abs() < MATE_BOUND && (best_score > static_eval) == has_best {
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
            // A fail low under a (former) pv node keeps the pv flag.
            let store_pv = tt_pv || (best_score <= old_alpha && ply >= 1 && self.pv_flag[ply - 1]);
            let store_move = if best_move.is_null() { tt_move } else { best_move };
            let raw_to_store = if in_check { 0 } else { raw_eval };
            shared.tt.store(tt_key(pos, self.hm_key), store_move, score_to_tt(best_score, ply), raw_to_store, depth, bound, store_pv);
        }
        best_score
    }

    fn qsearch2(&mut self, pos: &Position, ply: usize, mut alpha: i32, beta: i32, shared: &Shared) -> i32 {
        // (No repetition look-ahead here: quiescence does not record its path in `hashes`.)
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
        let tt_move = tt.map_or(Move::NULL, |e| e.mv);
        let tt_score = tt.map_or(0, |e| score_from_tt(e.score, ply));
        let tt_bound = tt.map_or(BOUND_NONE, |e| e.bound);
        if !pv_node && tt_bound != BOUND_NONE && (tt_bound & if tt_score >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0 {
            return tt_score;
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
            if tt_bound != BOUND_NONE
                && tt_score.abs() < MATE_BOUND
                && (tt_bound & if tt_score > best_score { BOUND_LOWER } else { BOUND_UPPER }) != 0
            {
                best_score = tt_score;
            }
            if best_score >= beta {
                if best_score.abs() < MATE_BOUND {
                    let b = get(P::V2QsBlend);
                    best_score = (best_score * (1024 - b) + beta * b) / 1024;
                }
                return best_score;
            }
            alpha = alpha.max(best_score);
            generate_noisy(pos, &mut list);
        }

        let mut scores = [0i32; MAX_MOVES];
        for (i, m) in list.iter().enumerate() {
            scores[i] = if m == tt_move {
                i32::MAX
            } else if m.is_noisy() {
                GOOD_NOISY + self.capt_hist(pos, m) + get(P::V2CapVictim) * victim_value(pos, m) / 8
            } else {
                let key = key_of(pos, m);
                self.history[pos.stm][0][0][m.from()][m.to()] + self.cont_at(ply, 1, key)
            };
        }

        let fut_base = static_eval + get(P::V2QsFut);
        let prev_to = if self.moves[ply].is_null() { 64 } else { self.moves[ply].to() };
        let ci = pos.check_info();
        let old_alpha = alpha;
        let mut best_move = Move::NULL;
        let mut seen = 0;
        for i in 0..list.len() {
            let m = pick(&mut list, &mut scores, i);
            if self.early_tt_prefetch {
                shared.tt.prefetch(tt_key_after(pos, m, self.hm_key));
            }
            if !in_check && m.is_promo() && m.promo_piece() != QUEEN {
                continue;
            }
            seen += 1;
            if best_score > -MATE_BOUND {
                let gives_check = pos.gives_check_fast(m, &ci);
                if !in_check && !gives_check && m.to() != prev_to && !m.is_promo() {
                    // After the best few, only recaptures, checks and promotions.
                    if seen > get(P::V2QsMcp) {
                        continue;
                    }
                    let fut = fut_base + victim_value(pos, m);
                    if fut <= alpha {
                        best_score = best_score.max(fut);
                        continue;
                    }
                    if !see(pos, m, alpha - fut_base) {
                        best_score = best_score.max(alpha.min(fut_base));
                        continue;
                    }
                }
                if !m.is_noisy() {
                    continue; // a quiet evasion, once one move has saved the king
                }
                let lean = if get(P::V2QsHist) != 0 { self.capt_hist(pos, m) * get(P::V2QsHist) / HIST_MAX } else { 0 };
                if !see(pos, m, -get(P::V2QsSee) - lean) {
                    continue;
                }
            }
            let mut child = pos.clone();
            child.make(m);
            shared.tt.prefetch(tt_key(&child, self.hm_key));
            self.push_move(pos, &child, m, ply + 1);
            self.prefetch_corr(&child, ply + 1);
            self.nodes += 1;
            let score = -self.qsearch2(&child, ply + 1, -beta, -alpha, shared);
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

        if best_score >= beta && best_score.abs() < MATE_BOUND && !in_check {
            let b = get(P::V2QsBlend);
            best_score = (best_score * (1024 - b) + beta * b) / 1024;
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
