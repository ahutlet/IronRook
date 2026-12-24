//! Search parameters that can be changed at run time through UCI
//! (`setoption name <Name> value <v>`), for testing a heuristic on and off
//! with one binary and, later, for tuning. Reads are relaxed atomic loads.

use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

macro_rules! params {
    ($( $id:ident = $name:literal, $default:expr, $min:expr, $max:expr; )*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub enum P { $( $id, )* }
        pub const ALL: &[(&str, i32, i32, i32)] = &[ $( ($name, $default, $min, $max), )* ];
        static VALUES: [AtomicI32; ALL.len()] = [ $( AtomicI32::new($default), )* ];
    };
}

params! {
    // 2026-12-05 15:30: SPSA round 2 final (iteration 3000): +7.9 [+1.9, +14.0]
    // at 10+0.1 over the iteration-1933 values (net B512LK16).
    // 2026-12-05 02:30: SPSA round 2 at iteration 1933: +11.2 [+3.8, +18.6] at
    // 8+0.08 over the iteration-1235 values (net B512LK16).
    // 2026-12-04 18:30: SPSA round 2 at iteration 1235: +11.8 [+4.1, +19.6] at
    // 8+0.08 over the iteration-807 values (net B512LK16).
    // 2026-12-04: 42 values from SPSA round 2 at iteration 807 of 3000 (from
    // round 1, G0-512L, 5+0.05): +58.1 [+38.2, +78.4] at 8+0.08 and +57.2
    // [+38.5, +76.3] at 20+0.2 against round 1. Biggest moves: RfpDepth 4 -> 1,
    // QsFutility 161 -> 88, QsDelta 210 -> 324, NmpMinDepth 2 -> 1.
    // 2026-12-03: 35 search values set from SPSA (2064 iterations x 60 games
    // at 5+0.05 on a 64-thread test machine; the time-management values are tested apart):
    // +167 [+134, +203] at 8+0.08 and +154 [+119, +192] at 20+0.2 against the
    // previous hand-set values (net G0-512). Mostly pruning: RfpDepth 8 -> 4,
    // null move, futility and SEE margins (bisection: each part gains).
    RazorBase = "RazorBase", 400, 0, 100_000;
    RazorMult = "RazorMult", 300, 0, 10_000;
    ProbCut = "ProbCutMargin", 200, 0, 100_000;
    LmrCut = "LmrCutNode", 1, 0, 3;
    LmrTtCapture = "LmrTtCapture", 1, 0, 3;
    IirCut = "IirCutNode", 1, 0, 1;
    AspFailHigh = "AspFailHighReduce", 1, 0, 1;
    CorrNonPawn = "CorrNonPawn", 1, 0, 1;
    FiftyFade = "FiftyFade", 1, 0, 1;
    Threats = "ThreatOrdering", 1, 0, 1;
    // Staged move ordering (2026-12-06 profile): score the plain quiet moves only
    // when the picker reaches them (+2% nodes/s; quiets then see fresher history):
    // +11.3 [+3.9, +18.7] at 8+0.08 after 1666 games (H1), on.
    StagedQuiets = "StagedQuiets", 1, 0, 1;
    // The hash move is checked for legality on its own and searched before
    // the move list and the opponent's attack map are built (same tree).
    HashFirst = "HashFirst", 1, 0, 1;
    // Experimental shallow pruning shape, switched on together or apart for a
    // factorial test (2026-12-07: our null moves did reverse futility's job at
    // shallow depth, costing evaluations; RFP stopped at depth 2 with 118 cp a
    // ply). Starting values in another engine's units, scaled to our
    // centipawns by SfScale/1024 (our BG1-1024s eval measured at 0.70 of
    // those units on 400 G1 validation positions). SPSA retunes them.
    // RfpSf: depth < RfpSfDepth, not a PV-table node, no quiet hash move;
    // margin min(base + slope d, cap) d, less without a table hit, less when
    // improving or the opponent worsened, more with a large correction;
    // returns a blend of beta and eval.
    RfpSf = "RfpSf", 0, 0, 1;
    // NmpSf: cut nodes only, static eval at least beta + base - w d - imp
    // (no minimum depth), R = NmpSfR + d / NmpSfRDepthDiv + (se - beta) /
    // NmpSfEvalDiv uncapped, verification search from NmpSfVerifyDepth with
    // null moves off for the next 3/4 of its depth.
    NmpSf = "NmpSf", 0, 0, 1;
    SfScale = "SfScale", 713, 300, 1200;
    RfpSfDepth = "RfpSfDepth", 19, 3, 30;
    RfpSfBase = "RfpSfBase", 45, 10, 120;
    RfpSfSlope = "RfpSfSlope", 4, 0, 12;
    RfpSfCap = "RfpSfCap", 85, 30, 200;
    RfpSfNoTt = "RfpSfNoTt", 20, 0, 60;
    RfpSfImp = "RfpSfImproving", 2789, 0, 5000;
    RfpSfOw = "RfpSfOppWorse", 335, 0, 2000;
    RfpSfCorr = "RfpSfCorr", 676, 0, 2000;
    RfpSfBlend = "RfpSfBlend", 661, 0, 1024;
    // Slack gate (0 = off): an RfpSf cut only when the eval clears the
    // margin by at least this much; closer calls go to the old reverse
    // futility and the null move, which check them with a search.
    RfpSfSlack = "RfpSfSlack", 0, 0, 1000;
    // A node that fails low under a parent on (or once on) a principal
    // variation is stored with the PV flag too, so RfpSf (which skips such
    // nodes) stays off around the main line (0 = off).
    TtPvProp = "TtPvProp", 0, 0, 1;
    // RfpSf only where fewer than this many of the mover's pieces stand
    // attacked by a cheaper piece (knight or bishop by a pawn, rook by a minor,
    // queen by a rook); elsewhere the old shallow RFP. 0 = always (2026-12-08:
    // this RFP cuts wrongly for us at depth 4+, where our evaluation
    // misjudges threats).
    RfpSfThreat = "RfpSfThreat", 0, 0, 3;
    NmpSfBase = "NmpSfBase", 365, 0, 1000;
    NmpSfDepthW = "NmpSfDepthW", 13, 0, 40;
    NmpSfImp = "NmpSfImproving", 47, 0, 200;
    NmpSfR = "NmpSfR", 7, 3, 10;
    NmpSfRDiv = "NmpSfRDepthDiv", 3, 2, 6;
    NmpSfEvalDiv = "NmpSfEvalDiv", 256, 100, 800;
    NmpSfVerify = "NmpSfVerifyDepth", 16, 6, 40;
    // Store an eval-only hash entry right after evaluating a node that had none,
    // so nodes that cut off before their own store (stand-pat, RFP, razoring, null
    // move) are not evaluated again on the next visit:
    // evaluations 78.3 -> 58.4 per 100 nodes, +5.7% nodes/s with BG1-1024, the
    // same bench tree (2026-12-06). On.
    EvalOnlyTT = "EvalOnlyTT", 1, 0, 1;
    // After a null move, take the parent's raw eval negated instead of running
    // the net (null children almost never hit the hash table; we make ~6x more
    // null moves than Stockfish). Not stored in the table. Under test.
    NullEvalReuse = "NullEvalReuse", 0, 0, 1;
    // Node-effort time scaling: -6 Elo [-22, +9] after 630 games at 8+0.08
    // (2026-12-01); retested 2026-12-03 at 12+0.1 with lag, games played out:
    // +9.4 [+0.5, +18.2] after 2038 games (non-regression passed), on.
    NodeTm = "NodeTimeManagement", 1, 0, 1;
    TmLag = "TimeLagPerMove", 0, 0, 1;
    // On `ponderhit`, count the time already spent pondering towards this
    // move instead of starting its clock afresh (as Stockfish does). Fresh,
    // a long ponder left a deep iteration that ran on to the hard limit:
    // on the bot (Mac, 10 threads) a hit after 1 s of pondering answered in
    // 289 ms where a new search took 33 ms; with it, ~5 ms. 2026-12-13:
    // +7.5 [+1.8, +13.2] after 2406 games at 1+0, both sides pondering (lag
    // 100, bot TM options; 0 time losses against 41 without), and -1.1
    // [-7.4, +5.3] after 984 games at 1+1: on.
    PonderKeep = "PonderKeepTime", 1, 0, 1;
    // Tcheran 11.0: the hard limit is a share of the whole clock
    // (TmHardClockPct, 50%) instead of a multiple of the planned time
    // (+22 STC / +12 LTC there). Ours: +10.8 [+3.6, +18.1] after 2054 games
    // at 12+0.2 with 25 ms lag, games played out (2026-12-04): on.
    TmHardClock = "TmHardClock", 1, 0, 1;
    TtPv = "TtPvReduction", 0, 0, 3;
    // Deeper/shallower re-search: +25.9 [+9.5, +42.5] after 644 games at 8+0.08, on.
    LmrDeeper = "LmrDeeperShallower", 1, 0, 1;
    // Batch 4: last-two-moves correction history, the improving flag looking
    // past a ply in check, fail-high blending. Together +43.2 [+21.1, +65.6]
    // after 356 games at 8+0.08 (dev17): on.
    CorrCont = "CorrCont", 1, 0, 1;
    ImprovingFallback = "ImprovingFallback", 1, 0, 1;
    FhBlend = "FailHighBlend", 1, 0, 1;
    // Repeats of positions from before the search count only as threefold.
    // A rules fix after a game where the engine took a
    // single repeat of a game position for a draw: -1.6 [-10.7, +7.4] after
    // 1700 games at 8+0.08 in self-play, where such positions are rare. On.
    RepThreefold = "RepThreefold", 1, 0, 1;
    // Bullet with increment: plan over 30 moves, count half the increment (testing).
    TmReserve = "TmReserve", 0, 0, 1;
    // Batch 5: features with measured gains in other engines. Quiescence
    // futility (200), move-count pruning (3) and fail-high averaging:
    // +54.8 [+36.2, +73.7] after 486 games at 8+0.08, on. Hindsight extension,
    // 4-ply continuation history and margins from the reduced depth:
    // +25.6 [+12.9, +38.4] after 1114 games, on.
    NmpCutOnly = "NmpCutOnly", 0, 0, 1;
    QsFhAvg = "QsFailHighAvg", 1, 0, 1;
    QsFut = "QsFutility", 52, 0, 1000;
    QsMcp = "QsMoveCount", 3, 0, 10;
    HindExt = "HindsightExt", 1, 0, 1;
    HindRed = "HindsightRed", 0, 0, 1;
    HindRedMargin = "HindsightRedMargin", 200, -200, 600;
    Cont4 = "ContHist4", 1, 0, 1;
    LmrDepthPrune = "LmrDepthPrune", 1, 0, 1;
    // Batch 6 (testing): extend every check by a ply (on, as before); capture
    // futility in the main search (margin, 0 = off).
    CheckExt = "CheckExtension", 1, 0, 1;
    CapFut = "CaptureFutility", 0, 0, 1000;
    // Batch 7: main history split by whether the move's from and to squares
    // are attacked by the opponent: +4.7 [+0.8, +8.6] after 11706 games, on.
    // Pawn-structure history: −1.8 after 2943 games, off.
    ThreatHist = "ThreatHistory", 1, 0, 1;
    PawnHist = "PawnHistory", 0, 0, 1;
    // Continuation histories saturate against their sum, not each its own
    // value: +14.6 [+5.9, +23.3] after 2452 games at 8+0.08, on.
    ContSum = "ContHistSum", 1, 0, 1;
    // Batch 8 (testing, off): upcoming-repetition detection with cuckoo tables
    // (a reversible move back to a position in the search: alpha >= draw);
    // continuation correction from the move 4 plies back as well.
    Cuckoo = "Cuckoo", 0, 0, 1;
    CorrCont4 = "CorrCont4", 0, 0, 1;
    // Batch 9 (testing, off): capture history in quiescence move ordering
    // (instead of least valuable attacker); time scaled by how steady the
    // score has been over the last iterations.
    QsCaptHist = "QsCaptureHistory", 0, 0, 1;
    // Score stability: +9.6 [+3.0, +16.2] after 3844 games at 8+0.08, on.
    TmScoreStab = "TmScoreStability", 1, 0, 1;
    // Cap on the combined time scale (per mille; at 10000 it hardly ever acts). With
    // stability, score drop and score stability stacked, one move could
    // take ~3.7x the plan (15 s at 2+1 on Lichess).
    TmScaleMax = "TmScaleMax", 10000, 1000, 30000;
    // Margins and constants (defaults = the hand-picked values), for tuning.
    RfpMargin = "RfpMargin", 118, 20, 200;
    NmpBase = "NmpBase", 4, 1, 6;
    NmpDepthDiv = "NmpDepthDiv", 269, 150, 600;
    NmpEvalDiv = "NmpEvalDiv", 223, 80, 500;
    LmpBase = "LmpBase", 4, 0, 10;
    FutBase = "FutBase", 65, 0, 300;
    FutMult = "FutMult", 64, 30, 250;
    HistPrune = "HistPrune", 2202, 500, 8000;
    SeeQuiet = "SeeQuiet", 44, 10, 200;
    SeeNoisy = "SeeNoisy", 80, 20, 300;
    SeMargin = "SeMargin", 23, 5, 60;
    SeDouble = "SeDouble", 19, 0, 100;
    LmrBase = "LmrBase", 103, 0, 200;
    LmrDiv = "LmrDiv", 243, 150, 400;
    LmrHistDiv = "LmrHistDiv", 5628, 2000, 30000;
    AspDelta = "AspDelta", 16, 5, 80;
    BonusMult = "BonusMult", 179, 50, 400;
    BonusBase = "BonusBase", 119, 0, 400;
    BonusMax = "BonusMax", 1533, 500, 4000;
    QsDelta = "QsDelta", 498, 50, 1000;
    // LMR adjustments in 1/1024 ply (1024 = the old one-ply steps), for tuning.
    LmrNonPvW = "LmrNonPvW", 1215, 0, 3072;
    LmrImprovingW = "LmrImprovingW", 1165, 0, 3072;
    LmrGivesCheckW = "LmrGivesCheckW", 949, 0, 3072;
    LmrInCheckW = "LmrInCheckW", 1070, 0, 3072;
    LmrKillerW = "LmrKillerW", 1126, 0, 3072;
    // Hard-coded constants exposed for SPSA (defaults = the old values, so
    // behaviour is unchanged: the bench stays the same).
    // Time management: time per move scales with how many iterations in a
    // row kept the same best move (0, 1, 2, 3, 4+), per mille.
    TmStab0 = "TmStab0", 2200, 1000, 4000;
    TmStab1 = "TmStab1", 1500, 700, 3000;
    TmStab2 = "TmStab2", 1150, 500, 2500;
    TmStab3 = "TmStab3", 950, 400, 2000;
    TmStab4 = "TmStab4", 800, 300, 1600;
    TmDrop = "TmScoreDrop", 1350, 1000, 2500;
    TmDropMargin = "TmScoreDropMargin", 25, 5, 100;
    TmSoftPct = "TmSoftPct", 60, 30, 120;
    // TmOppClock: the planned time follows the two clocks: this many per cent
    // more or less for every (own - opponent's) / (own + opponent's).
    TmOppClock = "TmOppClock", 0, 0, 200;
    TmHardMult = "TmHardPct", 300, 150, 600;
    TmHardMaxPct = "TmHardMaxPct", 40, 20, 70;
    TmHardClockPct = "TmHardClockPct", 50, 20, 80;
    TmMtgInc = "TmMovesToGoInc", 20, 10, 50;
    // Without increment, plan over 30 moves to go (was 40): +13.2 [+4.9, +21.6]
    // at 30+0 (a scaled 5+0, the Dec 10 match), 1706 games; 50 lost 15.3.
    TmMtgNoInc = "TmMovesToGo", 30, 20, 60;
    // Without an increment (2026-12-08: 15 of 83 such games on Lichess lost on
    // time, all but one after move 55): cap a move's hard limit at this % of
    // its planned time (0 = off: half the clock, TmHardClock), and let the
    // horizon grow with the game, TmMovesToGo + this % of the moves played
    // (0 = off), so long games stop draining the clock. 400 / 50: +49.5
    // [+31.9, +67.4] at 60+0 (old settings lost 87 of 438 games on time, these 0).
    TmSdHardPct = "TmSdHardPct", 400, 0, 2000;
    TmSdGrow = "TmSdGrow", 50, 0, 200;
    TmIncPct = "TmIncPct", 75, 40, 100;
    // Pruning and extension depths.
    RfpDepth = "RfpDepth", 2, 1, 14;
    RazorDepth = "RazorDepth", 4, 1, 6;
    NmpDepth = "NmpMinDepth", 2, 1, 6;
    ProbCutDepth = "ProbCutDepth", 5, 3, 10;
    ProbCutRed = "ProbCutReduction", 4, 2, 6;
    IirDepth = "IirDepth", 6, 2, 8;
    IirCutDepth = "IirCutDepth", 7, 3, 12;
    FutDepth = "FutDepth", 8, 4, 14;
    HistPruneDepth = "HistPruneDepth", 5, 1, 8;
    SeeQuietDepth = "SeeQuietDepth", 8, 4, 14;
    SeeNoisyDepth = "SeeNoisyDepth", 5, 3, 12;
    SeDepth = "SeDepth", 6, 4, 12;
    SeTtMargin = "SeTtDepthMargin", 3, 1, 6;
    AspGrowth = "AspGrowthPct", 58, 20, 150;
    LmrDeeperBase = "LmrDeeperBase", 55, 10, 120;
    LmrDeeperMult = "LmrDeeperMult", 12, 0, 30;
    // Correction history: update weight cap, and how the pawn, non-pawn and
    // continuation corrections are mixed (out of 256).
    CorrWMax = "CorrWeightMax", 14, 4, 64;
    CorrPawnW = "CorrPawnWeight", 124, 32, 256;
    CorrNpW = "CorrNonPawnWeight", 154, 32, 256;
    CorrContW = "CorrContWeight", 63, 0, 192;
    // History malus (for the moves that failed to cut), separate from the bonus.
    MalusMult = "MalusMult", 170, 50, 400;
    MalusBase = "MalusBase", 73, 0, 400;
    MalusMax = "MalusMax", 1957, 500, 4000;
    // CorrSf: an experimental correction history instead of ours (2026-12-07:
    // switching it off triples the experimental RFP's wrong cuts; ours barely
    // matters). Entries +-1024 with a gravity update; the bonus grows with
    // depth: (best - static eval) * depth * CorrSfBonus / 128 (CorrSfBonusLow
    // when no move raised alpha), clamped +-256, times CorrSfScale / 1024.
    // Tables: pawn, minor pieces (knights + bishops), each side's non-pawn
    // pieces, and the last move paired with the move before it and with the
    // move 4 plies back; each updated with its CorrSfUp* / 128 share of the
    // bonus. Correction = sum of weight * entry / 131072.
    CorrSf = "CorrSf", 0, 0, 1;
    CorrSfPawn = "CorrSfPawn", 15341, 0, 40000;
    CorrSfMinor = "CorrSfMinor", 10569, 0, 40000;
    CorrSfNp = "CorrSfNonPawn", 12906, 0, 40000;
    CorrSfCont = "CorrSfCont", 8761, 0, 40000;
    CorrSfBonus = "CorrSfBonus", 12, 2, 40;
    CorrSfBonusLow = "CorrSfBonusLow", 18, 2, 40;
    CorrSfScale = "CorrSfScale", 1061, 256, 4096;
    CorrSfUpMinor = "CorrSfUpMinor", 150, 0, 400;
    CorrSfUpNp = "CorrSfUpNonPawn", 186, 0, 400;
    CorrSfUpCont = "CorrSfUpCont", 130, 0, 400;
    CorrSfUpCont4 = "CorrSfUpCont4", 70, 0, 400;
    // Batch 10 (2026-12-09): from a feature-by-feature comparison with the
    // searches of stronger engines; each off until an SPRT passes.
    // NoisyLmr: late good captures are reduced too, NoisyLmrBase/1024 ply less
    // than a quiet, less again with capture history (history / NoisyLmrHistDiv).
    NoisyLmr = "NoisyLmr", 0, 0, 1;
    NoisyLmrBase = "NoisyLmrBase", 1024, 0, 3072;
    NoisyLmrHistDiv = "NoisyLmrHistDiv", 8192, 1024, 32768;
    // FailLowBonus: a node where every move failed low rewards the quiet move
    // that led to it (main and continuation history of the side that played
    // it): stat_bonus(depth) * (FlBonus, + FlLate when it was a late move,
    // + FlEval when the node ended 100 cp below its static eval) / 128.
    FailLowBonus = "FailLowBonus", 0, 0, 1;
    FlBonus = "FlBonus", 128, 0, 512;
    FlLate = "FlLate", 96, 0, 512;
    FlEval = "FlEval", 96, 0, 512;
    // EvalSwing: the static-eval change across a quiet move scores it in the
    // mover's main history: EvalSwingMult / 8 * clamp(-(eval + parent eval)
    // + EvalSwingOff, +-EvalSwingMax).
    EvalSwing = "EvalSwing", 0, 0, 1;
    EvalSwingMult = "EvalSwingMult", 64, 0, 256;
    EvalSwingOff = "EvalSwingOff", 40, -100, 200;
    EvalSwingMax = "EvalSwingMax", 200, 20, 600;
    // CutoffCnt: reduce late moves CutoffCntW/1024 ply more once more than
    // CutoffCntMin moves at the next ply (since the grandparent was entered)
    // cut off: an all-node sign.
    CutoffCnt = "CutoffCnt", 0, 0, 1;
    CutoffCntW = "CutoffCntW", 1024, 0, 3072;
    CutoffCntMin = "CutoffCntMin", 2, 0, 6;
    // HistFut: quiet futility uses the LMR depth plus history / HistFutDiv
    // (a move with good history is kept longer, a bad one dropped sooner).
    HistFut = "HistFut", 0, 0, 1;
    HistFutDiv = "HistFutDiv", 4096, 1024, 32768;
    // CorrLmr: reduce CorrLmrW/1024 ply less per cp of correction-history
    // correction: the static eval is less trustworthy there.
    CorrLmr = "CorrLmr", 0, 0, 1;
    CorrLmrW = "CorrLmrW", 6, 0, 40;
    // TtCutHist: a hash-table cutoff by a quiet hash move rewards it in the
    // histories (stat_bonus(depth) * TtCutHistW / 128).
    TtCutHist = "TtCutHist", 0, 0, 1;
    TtCutHistW = "TtCutHistW", 96, 0, 512;
    // AlphaRaise: after a move raises alpha without a cutoff, search the rest
    // AlphaRaiseRed ply shallower (depth strictly between Min and Max).
    AlphaRaise = "AlphaRaise", 0, 0, 1;
    AlphaRaiseRed = "AlphaRaiseRed", 1, 1, 3;
    AlphaRaiseMin = "AlphaRaiseMin", 2, 1, 8;
    AlphaRaiseMax = "AlphaRaiseMax", 12, 4, 30;
    // QsTtStandPat: quiescence stands pat on the table's score instead of the
    // static eval when its bound says it is the better estimate.
    QsTtStandPat = "QsTtStandPat", 0, 0, 1;
    // NegExt: a hash move that is not singular is searched NegExtTt ply
    // shallower when its table score beats beta, NegExtCut at cut nodes
    // (0 = the old rule: one ply, only when it beats beta).
    NegExt = "NegExt", 0, 0, 1;
    NegExtTt = "NegExtTt", 2, 1, 3;
    NegExtCut = "NegExtCut", 2, 0, 3;

    // SearchV2 (src/search/v2.rs): a second main and quiescence search written
    // as one design: selection, move ordering, reductions, extensions and
    // history updates meant to be tuned together. Off by default; the values
    // below come from that joint tune (2026-12-10, 1,800 SPSA iterations on
    // TF14) and a second one of the 30 that matter most (2026-12-23, 18,000
    // games on TR2, +9.4 [+2.8, +16.0] at 10+0.1). Margins in centipawns,
    // reductions in 1/1024 ply, history weights in 1/1024 unless noted.
    // TmPlyShare: without moves-to-go, each move gets a share of the clock
    // (after the per-move overhead, as TmLag) that grows with the game's ply:
    // (TmShareBase + TmShareSlope x sqrt(ply + 4)) / 1000, so the opening is
    // played fast and the time goes to the middlegame. Off: the share falls
    // as the game goes on (a growing moves-to-go horizon). 2026-12-10: +16.1
    // [+6.7, +25.5] at 1+0 after 626 games (H1), on.
    TmPlyShare = "TmPlyShare", 1, 0, 1;
    // TtRules: a principal-variation entry counts two plies deeper when
    // deciding whether it may replace a deeper one; and a deep, inexact entry
    // with a mate score loses a ply each time a write to it is refused, so
    // stale mate bounds give way.
    TtRules = "TtRules", 0, 0, 1;
    // TmCarry: part of the time a stable previous move left unused goes to
    // this move (TmCarryW % of the saving, at most +40%), and a score below
    // where the previous move's search ended takes longer (TmPrevW per
    // 10000 per centipawn of the drop; x0.85 to x1.5).
    TmCarry = "TmCarry", 0, 0, 1;
    TmCarryW = "TmCarryW", 50, 0, 100;
    TmPrevW = "TmPrevW", 30, 0, 100;
    TmShareBase = "TmShareBase", 10, 0, 60;
    TmShareSlope = "TmShareSlope", 25, 0, 100;
    TmShareMax = "TmShareMax", 60, 10, 200;

    SearchV2 = "SearchV2", 1, 0, 1;
    V2RazBase = "V2RazorBase", 375, 0, 2000;
    V2RazMult = "V2RazorMult", 339, 0, 1000;
    V2RfpDepth = "V2RfpDepth", 18, 3, 30;
    V2RfpBase = "V2RfpBase", 34, 10, 100;
    V2RfpSlope = "V2RfpSlope", 6, 0, 10;
    V2RfpCap = "V2RfpCap", 82, 20, 150;
    V2RfpNoTt = "V2RfpNoTt", 13, 0, 50;
    V2RfpImp = "V2RfpImproving", 2120, 0, 5000;
    V2RfpOw = "V2RfpOppWorse", 399, 0, 2000;
    V2RfpCorr = "V2RfpCorr", 725, 0, 2000;
    V2RfpBlend = "V2RfpBlend", 626, 0, 1024;
    V2NmpBase = "V2NmpBase", 61, 0, 800;
    V2NmpDepthW = "V2NmpDepthW", 9, 0, 30;
    V2NmpImp = "V2NmpImproving", 37, 0, 150;
    V2NmpR = "V2NmpR", 8, 3, 10;
    V2NmpRDiv = "V2NmpRDepthDiv", 4, 2, 6;
    V2NmpEvalDiv = "V2NmpEvalDiv", 186, 60, 600;
    V2NmpVerify = "V2NmpVerifyDepth", 16, 6, 40;
    V2HindRed = "V2HindsightRedMargin", 24, -200, 600;
    V2IirDepth = "V2IirDepth", 5, 2, 10;
    V2PcMargin = "V2ProbCutMargin", 159, 50, 400;
    V2PcImp = "V2ProbCutImproving", 46, 0, 150;
    V2PcDepth = "V2ProbCutDepth", 3, 2, 8;
    V2PcRed = "V2ProbCutReduction", 4, 2, 6;
    V2SmallPc = "V2SmallProbCut", 308, 100, 1000;
    V2SmallPcDepth = "V2SmallProbCutDepth", 4, 1, 8;
    // Move ordering (history units; a single table saturates at 16384).
    V2CapVictim = "V2CaptureVictim", 66, 0, 256;
    V2GoodCapDiv = "V2GoodCaptureDiv", 17, 4, 64;
    V2CheckBonus = "V2CheckBonus", 11974, 0, 40000;
    V2GoodQuiet = "V2GoodQuiet", -11823, -60000, 20000;
    V2LowPlyW = "V2LowPlyWeight", 4, 0, 16;
    // Per-move pruning.
    V2LmpBase = "V2LmpBase", 2, 0, 10;
    V2CapFutBase = "V2CapFutBase", 155, 0, 500;
    V2CapFutMult = "V2CapFutMult", 172, 50, 400;
    V2CapFutHist = "V2CapFutHist", 71, 0, 512;
    V2SeeCap = "V2SeeCapture", 107, 40, 300;
    V2SeeCapHist = "V2SeeCaptureHist", 22, 0, 128;
    V2ContPrune = "V2ContPrune", 3129, 500, 8000;
    V2HistDiv = "V2HistDiv", 4392, 1000, 12000;
    V2FutBase = "V2FutBase", 39, 0, 400;
    V2FutMult = "V2FutMult", 86, 30, 250;
    V2FutAlpha = "V2FutAlpha", 56, 0, 200;
    V2FutDepth = "V2FutDepth", 12, 4, 20;
    V2SeeQuiet = "V2SeeQuiet", 16, 4, 60;
    // Extensions (singular margins in centipawns; the base per depth in 1/64 cp).
    V2SeDepth = "V2SeDepth", 6, 4, 10;
    V2SeMargin = "V2SeMargin", 122, 32, 400;
    V2SeTtPv = "V2SeTtPv", 67, 0, 256;
    V2SeDouble = "V2SeDouble", 1, -50, 300;
    V2SeDoublePv = "V2SeDoublePv", 195, 0, 500;
    V2SeTriple = "V2SeTriple", 448, 0, 1000;
    V2SeTriplePv = "V2SeTriplePv", 251, 0, 600;
    V2SeNoisy = "V2SeNoisy", 102, 0, 300;
    V2SeNodeExt = "V2SeNodeExt", 0, 0, 1;
    V2NegExt = "V2NegExt", 2, 0, 3;
    // Reductions, in 1/1024 ply.
    V2LmrBase = "V2LmrBase", 992, 0, 3000;
    V2LmrMult = "V2LmrMult", 412, 200, 800;
    V2LmrNotImp = "V2LmrNotImproving", 337, 0, 1024;
    V2LmrDelta = "V2LmrDelta", 738, 0, 2000;
    V2LmrMoveCount = "V2LmrMoveCount", 83, 0, 200;
    V2LmrCorr = "V2LmrCorr", 4, 0, 16;
    V2LmrTtPv = "V2LmrTtPv", 445, 0, 4096;
    V2LmrTtPvPv = "V2LmrTtPvPv", 279, 0, 3000;
    V2LmrTtPvGood = "V2LmrTtPvGood", 361, 0, 3000;
    V2LmrTtPvDeep = "V2LmrTtPvDeep", 265, 0, 3000;
    V2LmrCut = "V2LmrCut", 2059, 0, 6000;
    V2LmrCutNoTt = "V2LmrCutNoTt", 927, 0, 3000;
    V2LmrTtCap = "V2LmrTtCapture", 1058, 0, 3000;
    V2LmrCutoff = "V2LmrCutoff", 45, 0, 2000;
    V2LmrCutoff2 = "V2LmrCutoff2", 996, 0, 3000;
    V2LmrCutoffAll = "V2LmrCutoffAll", 1167, 0, 3000;
    V2LmrTtMove = "V2LmrTtMove", 2113, 0, 4096;
    V2LmrStat = "V2LmrStat", 242, 0, 1024;
    V2StatVictim = "V2StatVictim", 1444, 0, 4096;
    V2LmrAlphaEval = "V2LmrAlphaEval", 4, 0, 16;
    V2LmrAll = "V2LmrAllNode", 234, 0, 1024;
    V2LmrNoTt = "V2LmrNoTt", 1097, 0, 3000;
    V2LmrFull1 = "V2LmrFull1", 5229, 2000, 10000;
    V2LmrFull2 = "V2LmrFull2", 5329, 2000, 12000;
    V2Deeper = "V2Deeper", 45, 10, 120;
    V2Shallower = "V2Shallower", 6, 0, 30;
    V2PostLmr = "V2PostLmr", 813, 0, 3000;
    V2AlphaRed = "V2AlphaRaiseRed", 2, 0, 4;
    // History updates (bonus and malus in history units; the rest in 1/1024).
    V2BonusMult = "V2BonusMult", 125, 50, 400;
    V2BonusBase = "V2BonusBase", 147, 0, 400;
    V2BonusMax = "V2BonusMax", 1823, 500, 4000;
    V2BonusTt = "V2BonusTt", 219, 0, 1000;
    V2BonusStat = "V2BonusStatDiv", 34, 8, 128;
    V2BonusMoves = "V2BonusMoves", 320, 64, 2048;
    V2MalusMult = "V2MalusMult", 248, 50, 400;
    V2MalusBase = "V2MalusBase", 48, 0, 400;
    V2MalusMax = "V2MalusMax", 1667, 500, 4000;
    V2MalusDecay = "V2MalusDecay", 926, 700, 1024;
    V2ContW1 = "V2ContW1", 1114, 0, 1536;
    V2ContW2 = "V2ContW2", 615, 0, 1536;
    V2ContW3 = "V2ContW3", 462, 0, 1536;
    V2ContW4 = "V2ContW4", 464, 0, 1536;
    V2ContW6 = "V2ContW6", 302, 0, 1536;
    V2LowPlyUpd = "V2LowPlyUpdate", 872, 0, 1024;
    V2TtCutBonus = "V2TtCutBonus", 1124, 0, 2048;
    V2EarlyRefuted = "V2EarlyRefuted", 817, 0, 1500;
    V2FlBase = "V2FailLowBase", 66, 0, 512;
    V2FlDepth = "V2FailLowDepth", 33, 0, 128;
    V2FlCap = "V2FailLowCap", 266, 0, 1024;
    V2FlLate = "V2FailLowLate", 106, 0, 512;
    V2FlEval = "V2FailLowEval", 94, 0, 512;
    V2FlEval2 = "V2FailLowEval2", 98, 0, 512;
    // Quiescence.
    V2QsFut = "V2QsFutility", 152, 50, 500;
    V2QsMcp = "V2QsMoveCount", 3, 0, 6;
    V2QsSee = "V2QsSee", 51, 0, 200;
    V2QsBlend = "V2QsBlend", 502, 0, 1024;
    // Off by default (added after the 2026-12-10 tune started): a hash cutoff
    // from this depth up is trusted only if the hash move's child entry agrees
    // (0: never checked); no singular extension for a quiet piece moving
    // back and forth late in a fifty-move sequence.
    V2TtVerifyDepth = "V2TtVerifyDepth", 0, 0, 20;
    V2NoShuffle = "V2NoShuffle", 0, 0, 1;
    // V2EvalHist: a quiet move after which the static evaluation is better (or
    // worse) for its side than before gets a history bonus (or malus) of that
    // many times the change / 8, plus V2EvalHistBase, at most V2EvalHistMax.
    V2EvalHist = "V2EvalHist", 0, 0, 256;
    V2EvalHistBase = "V2EvalHistBase", 200, 0, 1000;
    V2EvalHistMax = "V2EvalHistMax", 1000, 0, 4000;
    // V2TtTrust: how often the hash move turned out best lately (kept per
    // search thread) lowers the double and triple extension margins by up to
    // this much, or raises them when hash moves have been failing.
    // +12.1 [+5.7, +18.5] at 10+0.1 (2026-12-23).
    V2TtTrust = "V2TtTrust", 100, 0, 1000;
    // V2PcEvalDiv: ProbCut searches a ply less for every this much the static
    // evaluation is above beta (at most three; 0: the same depth always).
    V2PcEvalDiv = "V2ProbCutEvalDiv", 0, 0, 1000;
    // V2IirPrior: no internal reduction when the parent already reduced this
    // search by more than this many plies (0: always reduce).
    V2IirPrior = "V2IirPrior", 0, 0, 8;
    // V2IirTt: where a missing hash move will cost this search a ply (internal
    // reduction), a hash entry of that lower depth is deep enough for a cutoff.
    V2IirTt = "V2IirTt", 0, 0, 1;
    // V2LmrCheck: quiet moves that give check are reduced by this much less
    // (1/1024 ply).
    V2LmrCheck = "V2LmrCheck", 0, 0, 3000;
    // Ideas of 2026-12-23, each off until it wins a match (V2HistSurprise did).
    // V2NearNull: a null move that falls short of beta by less than this says a
    // real move will probably hold it: the rest of the node is a ply shallower.
    V2NearNull = "V2NearNull", 0, 0, 300;
    // V2NmpPrior: each null-move cutoff among the parent's earlier moves makes
    // the next one easier to try, by this much of the static evaluation.
    V2NmpPrior = "V2NmpPrior", 0, 0, 300;
    // V2NmpTt: the null move only has to reach a hash lower bound just below
    // beta (from an entry at most two plies shallower).
    V2NmpTt = "V2NmpTtBound", 0, 0, 1;
    // V2RazAll: razoring only where every move is expected to fail low.
    V2RazAll = "V2RazorAllNodes", 0, 0, 1;
    // V2HistSurprise: histories learn as from a search this much deeper when
    // the static evaluation did not see the best score coming.
    // +4.1 [+1.3, +6.8] at 10+0.1 (2026-12-24).
    V2HistSurprise = "V2HistSurprise", 1, 0, 3;
    // V2CorrQueens: the pawn correction history tells positions with queens
    // from those without.
    V2CorrQueens = "V2CorrQueens", 0, 0, 1;
    // V2MultiCorr: a multi-cut teaches the correction histories too.
    V2MultiCorr = "V2MultiCutCorr", 0, 0, 1;
    // V2EvalRecord: a reduced move whose gain in static evaluation beats that
    // of every reduced move before it gets a ply back.
    V2EvalRecord = "V2EvalRecord", 0, 0, 1;
    // V2Lateral: off the principal variation, reductions grow by this much
    // (1/1024 ply) with every doubling of the move numbers on the path here
    // (three doublings are neutral, at most twelve count).
    V2Lateral = "V2LmrLateral", 0, 0, 256;
    // V2AspStable: the first window at the root is up to this much narrower
    // while best move and score stay the same from depth to depth.
    V2AspStable = "V2AspStable", 0, 0, 12;
    // V2PcImpDepth: ProbCut searches this many plies less when improving.
    V2PcImpDepth = "V2ProbCutImpDepth", 0, 0, 2;
    // V2PcSeeZero: ProbCut never tries a capture that loses material.
    V2PcSeeZero = "V2ProbCutSeeZero", 0, 0, 1;
    // V2PcBad: captures that ProbCut saw fall short of beta are tried late.
    V2PcBad = "V2ProbCutBad", 0, 0, 1;
    // V2QsHist: a move's history shifts the exchange it may lose in quiescence
    // by up to this much.
    V2QsHist = "V2QsHistory", 0, 0, 512;
    // Ideas of 2026-12-24, off as well.
    // V2SeFresh: double and triple extensions need this much more where the
    // line has only just become the principal variation.
    V2SeFresh = "V2SeFreshPv", 0, 0, 300;
    // V2WinCap: a capture that wins at least this much is a good one, however
    // bad its history (0: the history decides alone).
    V2WinCap = "V2WinningCapture", 0, 0, 500;
    // V2CheckSee: in check, quiet moves are not pruned for losing material.
    V2CheckSee = "V2CheckSee", 0, 0, 1;
    // V2RfpImpSize: reverse futility's bonus for improving grows with the
    // improvement: as now at this many centipawns, twice that at most
    // (0: the same however small the improvement).
    V2RfpImpSize = "V2RfpImpSize", 0, 0, 200;
    // Off until tested (2026-12-21). UseUnfinished: when the time runs out
    // in the middle of a depth, play the best move that depth has proven so
    // far instead of the last finished depth's. SmpVote: with several threads,
    // they vote on the move (by depth and score) instead of the main thread's
    // always being played.
    UseUnfinished = "UseUnfinished", 0, 0, 1;
    SmpVote = "SmpVote", 0, 0, 1;
}

#[inline(always)]
pub fn get(p: P) -> i32 {
    VALUES[p as usize].load(Relaxed)
}

/// Sets a parameter by its UCI name (case-insensitive); false if unknown.
pub fn set(name: &str, value: i32) -> bool {
    match ALL.iter().position(|(n, ..)| n.eq_ignore_ascii_case(name)) {
        Some(i) => {
            let (_, _, lo, hi) = ALL[i];
            VALUES[i].store(value.clamp(lo, hi), Relaxed);
            true
        }
        None => false,
    }
}

/// Parameters announced in the UCI handshake: the ones a user of the engine
/// may want (time management for online play). The others are internal
/// tuning values: not listed, so a GUI shows a short option list, but still
/// set by `setoption` (tests, SPSA, datagen). `IRONROOK_ALL_OPTIONS=1` lists
/// them all (the book's option reference).
const ANNOUNCED: [&str; 3] = ["TimeLagPerMove", "TmHardClock", "TmMovesToGo"];

/// `option name ...` lines for the UCI handshake.
pub fn uci_options() -> Vec<String> {
    let all = std::env::var("IRONROOK_ALL_OPTIONS").is_ok_and(|v| v == "1");
    ALL.iter()
        .filter(|(n, ..)| all || ANNOUNCED.iter().any(|a| a.eq_ignore_ascii_case(n)))
        .map(|(n, d, lo, hi)| format!("option name {n} type spin default {d} min {lo} max {hi}"))
        .collect()
}
