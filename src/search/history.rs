//! What the search learns as it goes: histories of quiet moves and captures,
//! and the corrections of the static evaluation.

use super::*;

pub(super) const HIST_MAX: i32 = 16_384;
pub(super) const PIECE_SQ: usize = 12 * 64;
pub(super) const NO_KEY: usize = usize::MAX;
pub(super) const PAWN_HIST: usize = 512;

/// Plies near the root with their own quiet history .
pub(super) const LOW_PLY: usize = 4;
pub(super) const CORR_SIZE: usize = 16_384;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 96;

#[inline(always)]
pub(super) fn gravity(v: &mut i32, bonus: i32) {
    *v += bonus - *v * bonus.abs() / HIST_MAX;
}

#[inline(always)]
fn gravity16(v: &mut i16, bonus: i32) {
    let mut x = *v as i32;
    gravity(&mut x, bonus);
    *v = x as i16;
}

#[inline(always)]
pub(super) fn key_of(pos: &Position, m: Move) -> usize {
    pos.board[m.from()] as usize * 64 + m.to()
}

#[inline(always)]
pub(super) fn bonus_of(depth: i32) -> i32 {
    (get(P::BonusMult) * depth - get(P::BonusBase)).clamp(0, get(P::BonusMax))
}

#[inline(always)]
pub(super) fn malus_of(depth: i32) -> i32 {
    (get(P::MalusMult) * depth - get(P::MalusBase)).clamp(0, get(P::MalusMax))
}

impl Searcher {
    #[inline]
    fn corr_index(pos: &Position) -> usize {
        pos.stm * CORR_SIZE + (pos.pawn_hash as usize & (CORR_SIZE - 1))
    }

    #[inline]
    fn np_index(pos: &Position, color: usize) -> usize {
        (pos.stm * 2 + color) * CORR_SIZE + (pos.np_hash[color] as usize & (CORR_SIZE - 1))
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

    /// Requests the correction-history entries `corrected` will read at the
    /// child on `ply` (its move already recorded by `push_move`), so they
    /// load while the child's hash entry does. No effect on results.
    #[inline(always)]
    pub(super) fn prefetch_corr(&self, child: &Position, ply: usize) {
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
        if get(P::CorrNonPawn) != 0 {
            let np = (self.corr_np[Self::np_index(pos, WHITE)] as i32 + self.corr_np[Self::np_index(pos, BLACK)] as i32) / 2;
            // The last-two-moves table counts half as much as the others.
            let cont = self.cont_corr_index(ply).map_or(0, |i| self.corr_cont[i] as i32);
            (get(P::CorrPawnW) * pawn + get(P::CorrNpW) * np + get(P::CorrContW) * cont) / (256 * CORR_GRAIN)
        } else {
            pawn / CORR_GRAIN
        }
    }

    #[inline]
    pub(super) fn corrected(&self, pos: &Position, raw: i32, ply: usize) -> i32 {
        let v = raw + self.correction(pos, ply);
        // Fade toward a draw as the fifty-move counter climbs.
        let v = if get(P::FiftyFade) != 0 { v * (200 - pos.halfmove.min(100) as i32) / 200 } else { v };
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    pub(super) fn update_corr(&mut self, pos: &Position, diff: i32, depth: i32, ply: usize) {
        let w = (depth + 1).min(get(P::CorrWMax));
        let blend = |c: &mut i16| *c = ((*c as i32 * (256 - w) + diff * CORR_GRAIN * w) / 256).clamp(-CORR_MAX, CORR_MAX) as i16;
        blend(&mut self.corr[Self::corr_index(pos)]);
        blend(&mut self.corr_np[Self::np_index(pos, WHITE)]);
        blend(&mut self.corr_np[Self::np_index(pos, BLACK)]);
        if let Some(i) = self.cont_corr_index(ply) {
            blend(&mut self.corr_cont[i]);
        }
    }

    /// Continuation history of quiet `key` at the node on `ply`, `dist` moves back.
    #[inline(always)]
    pub(super) fn cont_at(&self, ply: usize, dist: usize, key: usize) -> i32 {
        if ply + 1 < dist {
            return 0;
        }
        let k = self.cont_key[ply + 1 - dist];
        if k == NO_KEY { 0 } else { self.cont[k * PIECE_SQ + key] as i32 }
    }

    /// (main, pawn, continuation 1 back, continuation 2 back) of a quiet move.
    #[inline(always)]
    pub(super) fn quiet_parts(&self, pos: &Position, m: Move, ply: usize) -> (i32, i32, i32, i32) {
        debug_assert!(self.threat_ok[ply], "the threat map at ply {ply} is another position's");
        let key = key_of(pos, m);
        let tb = self.threat_bb[ply];
        let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
        let main = self.history[pos.stm][fi][ti][m.from()][m.to()];
        let pawn = self.pawn_hist[(pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ + key] as i32;
        (main, pawn, self.cont_at(ply, 1, key), self.cont_at(ply, 2, key))
    }

    #[inline(always)]
    pub(super) fn capt_hist(&self, pos: &Position, m: Move) -> i32 {
        if m.is_capture() { self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)] } else { 0 }
    }

    /// Continuation histories of quiet `key` at the node on `ply`, by distance.
    pub(super) fn update_cont(&mut self, ply: usize, key: usize, bonus: i32) {
        const W: [(usize, P); 5] = [(1, P::ContW1), (2, P::ContW2), (3, P::ContW3), (4, P::ContW4), (6, P::ContW6)];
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
    pub(super) fn update_quiet(&mut self, pos: &Position, m: Move, ply: usize, bonus: i32) {
        debug_assert!(self.threat_ok[ply], "the threat map at ply {ply} is another position's");
        let key = key_of(pos, m);
        let tb = self.threat_bb[ply];
        let (fi, ti) = ((tb >> m.from()) as usize & 1, (tb >> m.to()) as usize & 1);
        gravity(&mut self.history[pos.stm][fi][ti][m.from()][m.to()], bonus);
        let pawn_bonus = if bonus > 0 { bonus } else { bonus / 2 };
        gravity16(&mut self.pawn_hist[(pos.pawn_hash as usize % PAWN_HIST) * PIECE_SQ + key], pawn_bonus);
        if ply < LOW_PLY {
            gravity16(&mut self.low_ply[ply][m.from() * 64 + m.to()], bonus * get(P::LowPlyUpd) / 1024);
        }
        self.update_cont(ply, key, bonus);
    }

    /// The quiet move that led to `ply`, rewarded at its own node (main
    /// history only when that node's threat map was built).
    pub(super) fn update_parent_quiet(&mut self, ply: usize, bonus: i32, parent_stm: usize) {
        let pm = self.moves[ply];
        if self.threat_ok[ply - 1] {
            let tb = self.threat_bb[ply - 1];
            let (fi, ti) = ((tb >> pm.from()) as usize & 1, (tb >> pm.to()) as usize & 1);
            gravity(&mut self.history[parent_stm][fi][ti][pm.from()][pm.to()], bonus);
        }
        self.update_cont(ply - 1, self.cont_key[ply], bonus);
    }

    pub(super) fn update_capture(&mut self, pos: &Position, m: Move, bonus: i32) {
        if m.is_capture() {
            gravity(&mut self.capt[pos.board[m.from()] as usize][m.to()][captured_type(pos, m)], bonus);
        }
    }
}
