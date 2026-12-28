//! The clock: how long a move may take, and when to stop.

use super::*;

/// Percent to add to the planned time in a game with pondering and an
/// increment: `pct` with `full` % of the starting clock left or more, nothing
/// from `keep` % down.
pub(super) fn ponder_extra((pct, full, keep): (u64, u64, u64), ponder_game: bool, limits: &Limits, time: u64, start: u64) -> u64 {
    if !ponder_game || limits.inc == 0 || limits.movestogo.is_some() {
        return 0;
    }
    let (full, keep) = (10 * full.max(keep + 1), 10 * keep);
    let left = (1000 * time / start.max(1)).clamp(keep, full);
    pct * (left - keep) / (full - keep)
}

impl Searcher {
    pub(super) fn set_time(&mut self, limits: &Limits, fullmove: u32, stm: usize) {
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
            let sudden = limits.inc == 0 && limits.movestogo.is_none();
            let mtg = limits
                .movestogo
                .unwrap_or(if limits.inc == 0 {
                    get(P::TmMtgNoInc) as u64 + u64::from(fullmove.saturating_sub(1)) * get(P::TmSdGrow) as u64 / 100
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
                avail / mtg + limits.inc * get(P::TmIncPct) as u64 / 100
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
            self.hard_ms = if get(P::TmHardClock) != 0 {
                avail * get(P::TmHardClockPct) as u64 / 100
            } else {
                (base * get(P::TmHardMult) as u64 / 100).min(avail * get(P::TmHardMaxPct) as u64 / 100)
            }
            .max(1);
            if sudden && get(P::TmSdHardPct) != 0 {
                self.hard_ms = self.hard_ms.min(base * get(P::TmSdHardPct) as u64 / 100).max(1);
            }
            self.clock_start = self.clock_start.max(time);
            self.ponder_game |= limits.ponder;
            let plan = (get(P::TmPonderPct) as u64 - 100, get(P::TmPonderFull) as u64, get(P::TmPonderKeep) as u64);
            let extra = ponder_extra(plan, self.ponder_game, limits, time, self.clock_start);
            self.soft_ms = (base * get(P::TmSoftPct) as u64 / 100 * (100 + extra) / 100).min(self.hard_ms);
        }
    }

    #[inline]
    pub(super) fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    pub(super) fn check_stop(&mut self, shared: &Shared) {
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
    pub(super) fn spent(&self, shared: &Shared) -> u64 {
        if self.has_helpers { shared.nodes.load(Relaxed) + self.nodes - self.synced_nodes } else { self.nodes }
    }

    /// UCI: no bestmove during `go infinite` before `stop`, nor while
    /// pondering, even with nothing left to search.
    pub(super) fn wait_for_stop(&self, infinite: bool, shared: &Shared) {
        while self.is_main && !shared.stop.load(Relaxed) && (infinite || (self.pondering && !shared.ponderhit.load(Relaxed))) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The predicted move was played: the clock starts now (with
    /// `PonderKeep`, the pondering so far counts towards this move's time).
    pub(super) fn check_ponderhit(&mut self, shared: &Shared) {
        if self.pondering && shared.ponderhit.load(Relaxed) {
            self.pondering = false;
            if get(P::PonderKeep) == 0 {
                self.start = Instant::now();
            }
        }
    }
}
