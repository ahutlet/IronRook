//! What the net needs along the search path: the accumulators of each ply,
//! brought up to date only when a position there is evaluated, and what a move
//! leaves behind for that.

use super::*;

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

/// Accumulators along the current search path, updated lazily: a ply's is
/// only computed (from its parent's) when something there needs an eval.
/// The network's accumulators along the current line, one per ply, and what is
/// needed to bring each forward from its parent.
pub(super) struct NnueStack {
    pub(super) acc: Vec<Accumulator>,
    pub(super) ok: [bool; MAX_PLY + 2],
    dirty: [Dirty; MAX_PLY + 2],
    /// Refreshes after king moves that change bucket or mirror half.
    cache: crate::nnue::RefreshCache,
    /// Nets with extra inputs (threats) keep one combined accumulator per ply
    /// (`acc`: piece-square and extra inputs summed), computed lazily per
    /// perspective when a ply evaluates (`xok`), in one pass per ply: the
    /// piece-square rows of `dirty` in the ply's orientation (`ori`, set at
    /// each move) and the extra inputs' rows. A null move's ply shares its
    /// parent's accumulator.
    pub(super) xok: [[bool; 2]; MAX_PLY + 2],
    pub(super) ori: [[Orient; 2]; MAX_PLY + 2],
    pub(super) null: [bool; MAX_PLY + 2],
    /// Each ply's move as raw records.
    xrec: Vec<Records>,
    /// Each ply's move and the board before it; its records are built from
    /// these on first use (`xrec_ok`), as many moves are never evaluated below.
    xbefore: Vec<Before>,
    xrec_ok: [bool; MAX_PLY + 2],
    pub(super) hm: [u8; MAX_PLY + 2],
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
    pub(super) fn new() -> NnueStack {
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
    pub(super) fn ensure_c(&mut self, net: &Network, ply: usize, pos: &Position) -> usize {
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

    pub(super) fn ensure(&mut self, net: &Network, ply: usize) {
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

impl Searcher {
    /// Uncorrected static evaluation (NNUE when loaded, else hand-written).
    #[inline]
    pub(super) fn raw_eval(&mut self, pos: &Position, ply: usize) -> i32 {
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
                let v = by_material(v * get(P::EvalScale) / 100, get(P::MatScale), pos);
                count_when_won(v, get(P::WonMaterial), pos).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
            }
            None => evaluate(pos),
        }
    }

    /// Records the move leading to `ply` (NNUE delta and continuation key).
    #[inline]
    pub(super) fn push_move(&mut self, pos: &Position, child: &Position, m: Move, ply: usize) {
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
}
