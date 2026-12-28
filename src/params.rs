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
    AspFailHigh = "AspFailHighReduce", 1, 0, 1;
    CorrNonPawn = "CorrNonPawn", 1, 0, 1;
    FiftyFade = "FiftyFade", 1, 0, 1;
    // Store an eval-only hash entry right after evaluating a node that had none,
    // so nodes that cut off before their own store (stand-pat, RFP, razoring, null
    // move) are not evaluated again on the next visit:
    // evaluations 78.3 -> 58.4 per 100 nodes, +5.7% nodes/s with BG1-1024, the
    // same bench tree (2026-12-06). On.
    EvalOnlyTT = "EvalOnlyTT", 1, 0, 1;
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
    // With PonderKeep most moves after a ponder hit come almost at once, and
    // the clock they save was never planned for: on Lichess (533 games, 2026-12)
    // 84% of it was left after 40 moves at 3+2, against the opponents' 33%.
    // In a game with pondering and an increment, plan this % of the usual time
    // (100 = off) while at least TmPonderFull % of the starting clock is left,
    // less and less below that, and nothing extra from TmPonderKeep % down:
    // that much is kept for the endgame. 200 with 50 / 25: +10.9 [+4.4, +17.3]
    // after 864 games at 15+0.25 and no loss on time, but the clock fell under
    // 10% in 9% of the games at 1+1 (5% without it).
    TmPonderPct = "TmPonderPct", 100, 100, 400;
    TmPonderFull = "TmPonderFull", 50, 10, 100;
    TmPonderKeep = "TmPonderKeep", 25, 0, 90;
    // Tcheran 11.0: the hard limit is a share of the whole clock
    // (TmHardClockPct, 50%) instead of a multiple of the planned time
    // (+22 STC / +12 LTC there). Ours: +10.8 [+3.6, +18.1] after 2054 games
    // at 12+0.2 with 25 ms lag, games played out (2026-12-04): on.
    TmHardClock = "TmHardClock", 1, 0, 1;
    // Correction history by the last two moves (tested together with two other
    // changes: +43.2 [+21.1, +65.6] after 356 games at 8+0.08): on.
    CorrCont = "CorrCont", 1, 0, 1;
    // Repeats of positions from before the search count only as threefold.
    // A rules fix after a game where the engine took a
    // single repeat of a game position for a draw: -1.6 [-10.7, +7.4] after
    // 1700 games at 8+0.08 in self-play, where such positions are rare. On.
    RepThreefold = "RepThreefold", 1, 0, 1;
    // Main history split by whether the move's from and to squares
    // are attacked by the opponent: +4.7 [+0.8, +8.6] after 11706 games, on.
    ThreatHist = "ThreatHistory", 1, 0, 1;
    // Score stability: +9.6 [+3.0, +16.2] after 3844 games at 8+0.08, on.
    TmScoreStab = "TmScoreStability", 1, 0, 1;
    // Cap on the combined time scale (per mille; at 10000 it hardly ever acts). With
    // stability, score drop and score stability stacked, one move could
    // take ~3.7x the plan (15 s at 2+1 on Lichess).
    TmScaleMax = "TmScaleMax", 10000, 1000, 30000;
    AspDelta = "AspDelta", 16, 5, 80;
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
    AspGrowth = "AspGrowthPct", 58, 20, 150;
    // Correction history: update weight cap, and how the pawn, non-pawn and
    // continuation corrections are mixed (out of 256).
    CorrWMax = "CorrWeightMax", 14, 4, 64;
    CorrPawnW = "CorrPawnWeight", 124, 32, 256;
    CorrNpW = "CorrNonPawnWeight", 154, 32, 256;
    CorrContW = "CorrContWeight", 63, 0, 192;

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

    // The search itself (src/search/node.rs): pruning before the moves, move
    // ordering, per-move pruning, extensions, reductions and history updates,
    // meant to be tuned together. First by 1,800 SPSA iterations (2026-12-10,
    // TF14), then all but a few again on TR2 (2026-12-23, three tunes: +9.4
    // [+2.8, +16.0], +4.3 [+1.2, +7.3], and with NearNull +6.1 [+2.1, +10.1] at
    // 10+0.1). Margins in centipawns, reductions in 1/1024 ply, history weights
    // in 1/1024 unless noted.
    RazBase = "RazorBase", 521, 0, 2000;
    RazMult = "RazorMult", 339, 0, 1000;
    RfpDepth = "RfpDepth", 18, 3, 30;
    RfpBase = "RfpBase", 34, 10, 100;
    RfpSlope = "RfpSlope", 6, 0, 10;
    RfpCap = "RfpCap", 82, 20, 150;
    RfpNoTt = "RfpNoTt", 16, 0, 50;
    RfpImp = "RfpImproving", 2120, 0, 5000;
    RfpOw = "RfpOppWorse", 620, 0, 2000;
    RfpCorr = "RfpCorr", 682, 0, 2000;
    RfpBlend = "RfpBlend", 522, 0, 1024;
    NmpBase = "NmpBase", 61, 0, 800;
    NmpDepthW = "NmpDepthW", 5, 0, 30;
    NmpImp = "NmpImproving", 34, 0, 150;
    NmpR = "NmpR", 8, 3, 10;
    NmpRDiv = "NmpRDepthDiv", 4, 2, 6;
    NmpEvalDiv = "NmpEvalDiv", 208, 60, 600;
    NmpVerify = "NmpVerifyDepth", 16, 6, 40;
    HindRed = "HindsightRedMargin", 24, -200, 600;
    IirDepth = "IirDepth", 5, 2, 10;
    PcMargin = "ProbCutMargin", 159, 50, 400;
    PcImp = "ProbCutImproving", 55, 0, 150;
    PcDepth = "ProbCutDepth", 3, 2, 8;
    PcRed = "ProbCutReduction", 4, 2, 6;
    SmallPc = "SmallProbCut", 272, 100, 1000;
    SmallPcDepth = "SmallProbCutDepth", 4, 1, 8;
    // Move ordering (history units; a single table saturates at 16384).
    CapVictim = "CaptureVictim", 92, 0, 256;
    GoodCapDiv = "GoodCaptureDiv", 16, 4, 64;
    CheckBonus = "CheckBonus", 8201, 0, 40000;
    GoodQuiet = "GoodQuiet", -12875, -60000, 20000;
    LowPlyW = "LowPlyWeight", 4, 0, 16;
    // Per-move pruning.
    LmpBase = "LmpBase", 2, 0, 10;
    CapFutBase = "CapFutBase", 104, 0, 500;
    CapFutMult = "CapFutMult", 189, 50, 400;
    CapFutHist = "CapFutHist", 10, 0, 512;
    SeeCap = "SeeCapture", 107, 40, 300;
    SeeCapHist = "SeeCaptureHist", 30, 0, 128;
    ContPrune = "ContPrune", 3129, 500, 8000;
    HistDiv = "HistDiv", 4392, 1000, 12000;
    FutBase = "FutBase", 39, 0, 400;
    FutMult = "FutMult", 86, 30, 250;
    FutAlpha = "FutAlpha", 57, 0, 200;
    FutDepth = "FutDepth", 12, 4, 20;
    SeeQuiet = "SeeQuiet", 16, 4, 60;
    // Extensions (singular margins in centipawns; the base per depth in 1/64 cp).
    SeDepth = "SeDepth", 6, 4, 10;
    SeMargin = "SeMargin", 122, 32, 400;
    SeTtPv = "SeTtPv", 51, 0, 256;
    SeDouble = "SeDouble", 1, -50, 300;
    SeDoublePv = "SeDoublePv", 195, 0, 500;
    SeTriple = "SeTriple", 448, 0, 1000;
    SeTriplePv = "SeTriplePv", 263, 0, 600;
    SeNoisy = "SeNoisy", 86, 0, 300;
    SeNodeExt = "SeNodeExt", 0, 0, 1;
    NegExt = "NegExt", 2, 0, 3;
    // Reductions, in 1/1024 ply.
    LmrBase = "LmrBase", 992, 0, 3000;
    LmrMult = "LmrMult", 412, 200, 800;
    LmrNotImp = "LmrNotImproving", 337, 0, 1024;
    LmrDelta = "LmrDelta", 738, 0, 2000;
    LmrMoveCount = "LmrMoveCount", 83, 0, 200;
    LmrCorr = "LmrCorr", 4, 0, 16;
    LmrTtPv = "LmrTtPv", 445, 0, 4096;
    LmrTtPvPv = "LmrTtPvPv", 279, 0, 3000;
    LmrTtPvGood = "LmrTtPvGood", 361, 0, 3000;
    LmrTtPvDeep = "LmrTtPvDeep", 265, 0, 3000;
    LmrCut = "LmrCut", 2059, 0, 6000;
    LmrCutNoTt = "LmrCutNoTt", 927, 0, 3000;
    LmrTtCap = "LmrTtCapture", 1058, 0, 3000;
    LmrCutoff = "LmrCutoff", 45, 0, 2000;
    LmrCutoff2 = "LmrCutoff2", 996, 0, 3000;
    LmrCutoffAll = "LmrCutoffAll", 1167, 0, 3000;
    LmrTtMove = "LmrTtMove", 2113, 0, 4096;
    LmrStat = "LmrStat", 242, 0, 1024;
    StatVictim = "StatVictim", 1444, 0, 4096;
    LmrAlphaEval = "LmrAlphaEval", 4, 0, 16;
    LmrAll = "LmrAllNode", 234, 0, 1024;
    LmrNoTt = "LmrNoTt", 1097, 0, 3000;
    LmrFull1 = "LmrFull1", 5229, 2000, 10000;
    LmrFull2 = "LmrFull2", 5329, 2000, 12000;
    Deeper = "Deeper", 55, 10, 120;
    Shallower = "Shallower", 6, 0, 30;
    PostLmr = "PostLmr", 813, 0, 3000;
    AlphaRed = "AlphaRaiseRed", 2, 0, 4;
    // History updates (bonus and malus in history units; the rest in 1/1024).
    BonusMult = "BonusMult", 125, 50, 400;
    BonusBase = "BonusBase", 147, 0, 400;
    BonusMax = "BonusMax", 1823, 500, 4000;
    BonusTt = "BonusTt", 219, 0, 1000;
    BonusStat = "BonusStatDiv", 48, 8, 128;
    BonusMoves = "BonusMoves", 320, 64, 2048;
    MalusMult = "MalusMult", 248, 50, 400;
    MalusBase = "MalusBase", 48, 0, 400;
    MalusMax = "MalusMax", 1667, 500, 4000;
    MalusDecay = "MalusDecay", 951, 700, 1024;
    ContW1 = "ContW1", 1114, 0, 1536;
    ContW2 = "ContW2", 615, 0, 1536;
    ContW3 = "ContW3", 462, 0, 1536;
    ContW4 = "ContW4", 464, 0, 1536;
    ContW6 = "ContW6", 302, 0, 1536;
    LowPlyUpd = "LowPlyUpdate", 872, 0, 1024;
    TtCutBonus = "TtCutBonus", 1124, 0, 2048;
    EarlyRefuted = "EarlyRefuted", 817, 0, 1500;
    FlBase = "FailLowBase", 3, 0, 512;
    FlDepth = "FailLowDepth", 30, 0, 128;
    FlCap = "FailLowCap", 132, 0, 1024;
    FlLate = "FailLowLate", 130, 0, 512;
    FlEval = "FailLowEval", 112, 0, 512;
    FlEval2 = "FailLowEval2", 161, 0, 512;
    // Quiescence.
    QsFut = "QsFutility", 152, 50, 500;
    QsMcp = "QsMoveCount", 3, 0, 6;
    QsSee = "QsSee", 47, 0, 200;
    QsBlend = "QsBlend", 519, 0, 1024;
    // Off, not tested alone: a hash cutoff
    // from this depth up is trusted only if the hash move's child entry agrees
    // (0: never checked); no singular extension for a quiet piece moving
    // back and forth late in a fifty-move sequence.
    TtVerifyDepth = "TtVerifyDepth", 0, 0, 20;
    NoShuffle = "NoShuffle", 0, 0, 1;
    // TtTrust: how often the hash move turned out best lately (kept per
    // search thread) lowers the double and triple extension margins by up to
    // this much, or raises them when hash moves have been failing.
    // +12.1 [+5.7, +18.5] at 10+0.1 (2026-12-23).
    TtTrust = "TtTrust", 100, 0, 1000;
    // NearNull: a null move that falls short of beta by less than this says a
    // real move will probably hold it: the rest of the node is a ply shallower.
    NearNull = "NearNull", 40, 0, 300;
    // HistSurprise: histories learn as from a search this much deeper when
    // the static evaluation did not see the best score coming.
    // +4.1 [+1.3, +6.8] at 10+0.1 (2026-12-24).
    HistSurprise = "HistSurprise", 1, 0, 3;
    // EvalScale: the net's score times this percent before the search uses it.
    // The margins belong to the size of the scores they were tuned on; a net
    // whose scores are larger or smaller is brought to it here.
    EvalScale = "EvalScale", 100, 25, 400;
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
