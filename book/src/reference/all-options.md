# All UCI options

IronRook has 336 options. The 16 that players use are explained in [Options](../using/options.md). The rest are the search's own values, kept settable so that changes can be tested and tuned with one binary. The engine doesn't list them in its UCI handshake (a GUI shows only the main options and three time-management ones), but `setoption` sets them; `IRONROOK_ALL_OPTIONS=1` lists them all. Their defaults are the tested ones: change them only to experiment. A "switch" is 0 or 1.

This page is generated from the engine (`tools/book_options.py`), so it always matches the build it was made from.

## Main options

| Option | Default | Range |
|---|---|---|
| [Hash](../using/options.md) | 64 | 1 to 65536 |
| [Threads](../using/options.md) | 1 | 1 to 256 |
| [Move Overhead](../using/options.md) | 30 | 0 to 5000 |
| [Ponder](../using/options.md) | off | on/off |
| [MultiPV](../using/options.md) | 1 | 1 to 256 |
| [UCI_ShowWDL](../using/options.md) | off | on/off |
| [NormalizeScore](../using/options.md) | on | on/off |
| [Contempt](../using/options.md) | 0 | -100 to 100 |
| [UCI_Opponent](../using/options.md) | empty | text |
| [UCI_RatingAdv](../using/options.md) | 0 | -10000 to 10000 |
| [OwnRating](../using/options.md) | 0 | 0 to 4000 |
| [ContemptScale](../using/options.md) | 10 | 0 to 100 |
| [ContemptMax](../using/options.md) | 30 | 0 to 100 |
| [EvalFile](../using/options.md) | `none` | text |
| [BookFile](../using/options.md) | empty | text |
| [SyzygyPath](../using/options.md) | empty | text |

## Search V2

The values of the second search, `SearchV2` (off by default). They mirror the groups below: pruning (`V2Rfp…`, `V2Nmp…`, `V2Razor…`, `V2ProbCut…`, `V2Fut…`, `V2See…`), reductions (`V2Lmr…`), extensions (`V2Se…`), history updates (`V2Bonus…`, `V2Malus…`, `V2Cont…`) and quiescence (`V2Qs…`). They do nothing while `SearchV2` is 0.

| Option | Default | Range |
|---|---|---|
| `SearchV2` | off | switch |
| `V2RazorBase` | 375 | 0 to 2000 |
| `V2RazorMult` | 339 | 0 to 1000 |
| `V2RfpDepth` | 18 | 3 to 30 |
| `V2RfpBase` | 34 | 10 to 100 |
| `V2RfpSlope` | 6 | 0 to 10 |
| `V2RfpCap` | 82 | 20 to 150 |
| `V2RfpNoTt` | 13 | 0 to 50 |
| `V2RfpImproving` | 2120 | 0 to 5000 |
| `V2RfpOppWorse` | 399 | 0 to 2000 |
| `V2RfpCorr` | 725 | 0 to 2000 |
| `V2RfpBlend` | 626 | 0 to 1024 |
| `V2NmpBase` | 61 | 0 to 800 |
| `V2NmpDepthW` | 9 | 0 to 30 |
| `V2NmpImproving` | 37 | 0 to 150 |
| `V2NmpR` | 8 | 3 to 10 |
| `V2NmpRDepthDiv` | 4 | 2 to 6 |
| `V2NmpEvalDiv` | 186 | 60 to 600 |
| `V2NmpVerifyDepth` | 16 | 6 to 40 |
| `V2HindsightRedMargin` | 24 | -200 to 600 |
| `V2IirDepth` | 5 | 2 to 10 |
| `V2ProbCutMargin` | 159 | 50 to 400 |
| `V2ProbCutImproving` | 46 | 0 to 150 |
| `V2ProbCutDepth` | 3 | 2 to 8 |
| `V2ProbCutReduction` | 4 | 2 to 6 |
| `V2SmallProbCut` | 308 | 100 to 1000 |
| `V2SmallProbCutDepth` | 4 | 1 to 8 |
| `V2CaptureVictim` | 66 | 0 to 256 |
| `V2GoodCaptureDiv` | 17 | 4 to 64 |
| `V2CheckBonus` | 11974 | 0 to 40000 |
| `V2GoodQuiet` | -11823 | -60000 to 20000 |
| `V2LowPlyWeight` | 4 | 0 to 16 |
| `V2LmpBase` | 2 | 0 to 10 |
| `V2CapFutBase` | 155 | 0 to 500 |
| `V2CapFutMult` | 172 | 50 to 400 |
| `V2CapFutHist` | 71 | 0 to 512 |
| `V2SeeCapture` | 107 | 40 to 300 |
| `V2SeeCaptureHist` | 22 | 0 to 128 |
| `V2ContPrune` | 3129 | 500 to 8000 |
| `V2HistDiv` | 4392 | 1000 to 12000 |
| `V2FutBase` | 39 | 0 to 400 |
| `V2FutMult` | 86 | 30 to 250 |
| `V2FutAlpha` | 56 | 0 to 200 |
| `V2FutDepth` | 12 | 4 to 20 |
| `V2SeeQuiet` | 16 | 4 to 60 |
| `V2SeDepth` | 6 | 4 to 10 |
| `V2SeMargin` | 122 | 32 to 400 |
| `V2SeTtPv` | 67 | 0 to 256 |
| `V2SeDouble` | 1 | -50 to 300 |
| `V2SeDoublePv` | 195 | 0 to 500 |
| `V2SeTriple` | 448 | 0 to 1000 |
| `V2SeTriplePv` | 251 | 0 to 600 |
| `V2SeNoisy` | 102 | 0 to 300 |
| `V2SeNodeExt` | off | switch |
| `V2NegExt` | 2 | 0 to 3 |
| `V2LmrBase` | 992 | 0 to 3000 |
| `V2LmrMult` | 412 | 200 to 800 |
| `V2LmrNotImproving` | 337 | 0 to 1024 |
| `V2LmrDelta` | 738 | 0 to 2000 |
| `V2LmrMoveCount` | 83 | 0 to 200 |
| `V2LmrCorr` | 4 | 0 to 16 |
| `V2LmrTtPv` | 445 | 0 to 4096 |
| `V2LmrTtPvPv` | 279 | 0 to 3000 |
| `V2LmrTtPvGood` | 361 | 0 to 3000 |
| `V2LmrTtPvDeep` | 265 | 0 to 3000 |
| `V2LmrCut` | 2059 | 0 to 6000 |
| `V2LmrCutNoTt` | 927 | 0 to 3000 |
| `V2LmrTtCapture` | 1058 | 0 to 3000 |
| `V2LmrCutoff` | 45 | 0 to 2000 |
| `V2LmrCutoff2` | 996 | 0 to 3000 |
| `V2LmrCutoffAll` | 1167 | 0 to 3000 |
| `V2LmrTtMove` | 2113 | 0 to 4096 |
| `V2LmrStat` | 242 | 0 to 1024 |
| `V2StatVictim` | 1444 | 0 to 4096 |
| `V2LmrAlphaEval` | 4 | 0 to 16 |
| `V2LmrAllNode` | 234 | 0 to 1024 |
| `V2LmrNoTt` | 1097 | 0 to 3000 |
| `V2LmrFull1` | 5229 | 2000 to 10000 |
| `V2LmrFull2` | 5329 | 2000 to 12000 |
| `V2Deeper` | 45 | 10 to 120 |
| `V2Shallower` | 6 | 0 to 30 |
| `V2PostLmr` | 813 | 0 to 3000 |
| `V2AlphaRaiseRed` | 2 | 0 to 4 |
| `V2BonusMult` | 125 | 50 to 400 |
| `V2BonusBase` | 147 | 0 to 400 |
| `V2BonusMax` | 1823 | 500 to 4000 |
| `V2BonusTt` | 219 | 0 to 1000 |
| `V2BonusStatDiv` | 34 | 8 to 128 |
| `V2BonusMoves` | 320 | 64 to 2048 |
| `V2MalusMult` | 248 | 50 to 400 |
| `V2MalusBase` | 48 | 0 to 400 |
| `V2MalusMax` | 1667 | 500 to 4000 |
| `V2MalusDecay` | 926 | 700 to 1024 |
| `V2ContW1` | 1114 | 0 to 1536 |
| `V2ContW2` | 615 | 0 to 1536 |
| `V2ContW3` | 462 | 0 to 1536 |
| `V2ContW4` | 464 | 0 to 1536 |
| `V2ContW6` | 302 | 0 to 1536 |
| `V2LowPlyUpdate` | 872 | 0 to 1024 |
| `V2TtCutBonus` | 1124 | 0 to 2048 |
| `V2EarlyRefuted` | 817 | 0 to 1500 |
| `V2FailLowBase` | 66 | 0 to 512 |
| `V2FailLowDepth` | 33 | 0 to 128 |
| `V2FailLowCap` | 266 | 0 to 1024 |
| `V2FailLowLate` | 106 | 0 to 512 |
| `V2FailLowEval` | 94 | 0 to 512 |
| `V2FailLowEval2` | 98 | 0 to 512 |
| `V2QsFutility` | 152 | 50 to 500 |
| `V2QsMoveCount` | 3 | 0 to 6 |
| `V2QsSee` | 51 | 0 to 200 |
| `V2QsBlend` | 502 | 0 to 1024 |
| `V2TtVerifyDepth` | 0 | 0 to 20 |
| `V2NoShuffle` | off | switch |
| `V2EvalHist` | 0 | 0 to 256 |
| `V2EvalHistBase` | 200 | 0 to 1000 |
| `V2EvalHistMax` | 1000 | 0 to 4000 |
| `V2TtTrust` | 100 | 0 to 1000 |
| `V2ProbCutEvalDiv` | 0 | 0 to 1000 |
| `V2IirPrior` | 0 | 0 to 8 |
| `V2IirTt` | off | switch |
| `V2LmrCheck` | 0 | 0 to 3000 |
| `V2NearNull` | 0 | 0 to 300 |
| `V2NmpPrior` | 0 | 0 to 300 |
| `V2NmpTtBound` | off | switch |
| `V2RazorAllNodes` | off | switch |
| `V2HistSurprise` | 1 | 0 to 3 |
| `V2CorrQueens` | off | switch |
| `V2MultiCutCorr` | off | switch |
| `V2EvalRecord` | off | switch |
| `V2LmrLateral` | 0 | 0 to 256 |
| `V2AspStable` | 0 | 0 to 12 |
| `V2ProbCutImpDepth` | 0 | 0 to 2 |
| `V2ProbCutSeeZero` | off | switch |
| `V2ProbCutBad` | off | switch |
| `V2QsHistory` | 0 | 0 to 512 |
| `V2SeFreshPv` | 0 | 0 to 300 |
| `V2WinningCapture` | 0 | 0 to 500 |
| `V2CheckSee` | off | switch |
| `V2RfpImpSize` | 0 | 0 to 200 |

## Stockfish comparison switches

Switches that reproduce Stockfish's published formulas, with its constants, for reverse futility pruning, null move and correction history, so the two can be compared inside one search. All off; they were experiments, and IronRook's own versions are stronger here.

| Option | Default | Range |
|---|---|---|
| `RfpSf` | off | switch |
| `NmpSf` | off | switch |
| `SfScale` | 713 | 300 to 1200 |
| `RfpSfDepth` | 19 | 3 to 30 |
| `RfpSfBase` | 45 | 10 to 120 |
| `RfpSfSlope` | 4 | 0 to 12 |
| `RfpSfCap` | 85 | 30 to 200 |
| `RfpSfNoTt` | 20 | 0 to 60 |
| `RfpSfImproving` | 2789 | 0 to 5000 |
| `RfpSfOppWorse` | 335 | 0 to 2000 |
| `RfpSfCorr` | 676 | 0 to 2000 |
| `RfpSfBlend` | 661 | 0 to 1024 |
| `RfpSfSlack` | 0 | 0 to 1000 |
| `RfpSfThreat` | 0 | 0 to 3 |
| `NmpSfBase` | 365 | 0 to 1000 |
| `NmpSfDepthW` | 13 | 0 to 40 |
| `NmpSfImproving` | 47 | 0 to 200 |
| `NmpSfR` | 7 | 3 to 10 |
| `NmpSfRDepthDiv` | 3 | 2 to 6 |
| `NmpSfEvalDiv` | 256 | 100 to 800 |
| `NmpSfVerifyDepth` | 16 | 6 to 40 |
| `CorrSf` | off | switch |
| `CorrSfPawn` | 15341 | 0 to 40000 |
| `CorrSfMinor` | 10569 | 0 to 40000 |
| `CorrSfNonPawn` | 12906 | 0 to 40000 |
| `CorrSfCont` | 8761 | 0 to 40000 |
| `CorrSfBonus` | 12 | 2 to 40 |
| `CorrSfBonusLow` | 18 | 2 to 40 |
| `CorrSfScale` | 1061 | 256 to 4096 |
| `CorrSfUpMinor` | 150 | 0 to 400 |
| `CorrSfUpNonPawn` | 186 | 0 to 400 |
| `CorrSfUpCont` | 130 | 0 to 400 |
| `CorrSfUpCont4` | 70 | 0 to 400 |

## Time management

How the clock is spent: see [Time management](../inside/time.md). `TmShare…` set the share of the clock per move, `TmStab0`–`TmStab4` how much best-move stability shortens the search, `TmHard…` and `TmSd…` the hard limits.

| Option | Default | Range |
|---|---|---|
| `NodeTimeManagement` | on | switch |
| `TimeLagPerMove` | off | switch |
| `PonderKeepTime` | on | switch |
| `TmHardClock` | on | switch |
| `TmReserve` | off | switch |
| `TmScoreStability` | on | switch |
| `TmScaleMax` | 10000 | 1000 to 30000 |
| `TmStab0` | 2200 | 1000 to 4000 |
| `TmStab1` | 1500 | 700 to 3000 |
| `TmStab2` | 1150 | 500 to 2500 |
| `TmStab3` | 950 | 400 to 2000 |
| `TmStab4` | 800 | 300 to 1600 |
| `TmScoreDrop` | 1350 | 1000 to 2500 |
| `TmScoreDropMargin` | 25 | 5 to 100 |
| `TmSoftPct` | 60 | 30 to 120 |
| `TmOppClock` | 0 | 0 to 200 |
| `TmHardPct` | 300 | 150 to 600 |
| `TmHardMaxPct` | 40 | 20 to 70 |
| `TmHardClockPct` | 50 | 20 to 80 |
| `TmMovesToGoInc` | 20 | 10 to 50 |
| `TmMovesToGo` | 30 | 20 to 60 |
| `TmSdHardPct` | 400 | 0 to 2000 |
| `TmSdGrow` | 50 | 0 to 200 |
| `TmIncPct` | 75 | 40 to 100 |
| `TmPlyShare` | on | switch |
| `TmCarry` | off | switch |
| `TmCarryW` | 50 | 0 to 100 |
| `TmPrevW` | 30 | 0 to 100 |
| `TmShareBase` | 10 | 0 to 60 |
| `TmShareSlope` | 25 | 0 to 100 |
| `TmShareMax` | 60 | 10 to 200 |

## Pruning before the moves

Reverse futility pruning (`Rfp…`), razoring (`Razor…`), null move (`Nmp…`, `NullEvalReuse`), ProbCut and internal iterative reductions (`Iir…`).

| Option | Default | Range |
|---|---|---|
| `RazorBase` | 400 | 0 to 100000 |
| `RazorMult` | 300 | 0 to 10000 |
| `ProbCutMargin` | 200 | 0 to 100000 |
| `IirCutNode` | on | switch |
| `NullEvalReuse` | off | switch |
| `NmpCutOnly` | off | switch |
| `RfpMargin` | 118 | 20 to 200 |
| `NmpBase` | 4 | 1 to 6 |
| `NmpDepthDiv` | 269 | 150 to 600 |
| `NmpEvalDiv` | 223 | 80 to 500 |
| `RfpDepth` | 2 | 1 to 14 |
| `RazorDepth` | 4 | 1 to 6 |
| `NmpMinDepth` | 2 | 1 to 6 |
| `ProbCutDepth` | 5 | 3 to 10 |
| `ProbCutReduction` | 4 | 2 to 6 |
| `IirDepth` | 6 | 2 to 8 |
| `IirCutDepth` | 7 | 3 to 12 |

## Pruning the moves

Late move pruning (`Lmp…`), futility pruning (`Fut…`, `CaptureFutility`, `HistFut…`), history pruning (`HistPrune…`) and SEE pruning (`See…`).

| Option | Default | Range |
|---|---|---|
| `CaptureFutility` | 0 | 0 to 1000 |
| `LmpBase` | 4 | 0 to 10 |
| `FutBase` | 65 | 0 to 300 |
| `FutMult` | 64 | 30 to 250 |
| `HistPrune` | 2202 | 500 to 8000 |
| `SeeQuiet` | 44 | 10 to 200 |
| `SeeNoisy` | 80 | 20 to 300 |
| `FutDepth` | 8 | 4 to 14 |
| `HistPruneDepth` | 5 | 1 to 8 |
| `SeeQuietDepth` | 8 | 4 to 14 |
| `SeeNoisyDepth` | 5 | 3 to 12 |
| `HistFut` | off | switch |
| `HistFutDiv` | 4096 | 1024 to 32768 |

## Reductions

Late move reductions: the base and divisor of the reduction formula (`LmrBase`, `LmrDiv`), how history changes it (`LmrHistDiv`), the adjustments for non-PV nodes, improving positions, checks and killers (`Lmr…W`), re-searching deeper or shallower (`LmrDeeper…`), and switches for reducing captures (`NoisyLmr…`) and other variations under test.

| Option | Default | Range |
|---|---|---|
| `LmrCutNode` | 1 | 0 to 3 |
| `LmrTtCapture` | 1 | 0 to 3 |
| `TtPvReduction` | 0 | 0 to 3 |
| `LmrDeeperShallower` | on | switch |
| `HindsightExt` | on | switch |
| `HindsightRed` | off | switch |
| `HindsightRedMargin` | 200 | -200 to 600 |
| `LmrDepthPrune` | on | switch |
| `LmrBase` | 103 | 0 to 200 |
| `LmrDiv` | 243 | 150 to 400 |
| `LmrHistDiv` | 5628 | 2000 to 30000 |
| `LmrNonPvW` | 1215 | 0 to 3072 |
| `LmrImprovingW` | 1165 | 0 to 3072 |
| `LmrGivesCheckW` | 949 | 0 to 3072 |
| `LmrInCheckW` | 1070 | 0 to 3072 |
| `LmrKillerW` | 1126 | 0 to 3072 |
| `LmrDeeperBase` | 55 | 10 to 120 |
| `LmrDeeperMult` | 12 | 0 to 30 |
| `NoisyLmr` | off | switch |
| `NoisyLmrBase` | 1024 | 0 to 3072 |
| `NoisyLmrHistDiv` | 8192 | 1024 to 32768 |
| `CutoffCnt` | off | switch |
| `CutoffCntW` | 1024 | 0 to 3072 |
| `CutoffCntMin` | 2 | 0 to 6 |
| `CorrLmr` | off | switch |
| `CorrLmrW` | 6 | 0 to 40 |
| `AlphaRaise` | off | switch |
| `AlphaRaiseRed` | 1 | 1 to 3 |
| `AlphaRaiseMin` | 2 | 1 to 8 |
| `AlphaRaiseMax` | 12 | 4 to 30 |

## Extensions

Singular extensions (`Se…`: the margin, the depth from which they're tried, the double extension), negative extensions (`NegExt…`) and the check extension.

| Option | Default | Range |
|---|---|---|
| `CheckExtension` | on | switch |
| `SeMargin` | 23 | 5 to 60 |
| `SeDouble` | 19 | 0 to 100 |
| `SeDepth` | 6 | 4 to 12 |
| `SeTtDepthMargin` | 3 | 1 to 6 |
| `NegExt` | off | switch |
| `NegExtTt` | 2 | 1 to 3 |
| `NegExtCut` | 2 | 0 to 3 |

## History and move ordering

The bonuses and penalties that train the move-ordering tables (`Bonus…`, `Malus…`), which tables exist (`ContHist4`, `PawnHistory`, `ThreatHistory`, `QsCaptureHistory`) and how moves are staged (`StagedQuiets`, `ThreatOrdering`, `HashFirst`).

| Option | Default | Range |
|---|---|---|
| `ThreatOrdering` | on | switch |
| `StagedQuiets` | on | switch |
| `HashFirst` | on | switch |
| `ContHist4` | on | switch |
| `ThreatHistory` | on | switch |
| `PawnHistory` | off | switch |
| `ContHistSum` | on | switch |
| `QsCaptureHistory` | off | switch |
| `BonusMult` | 179 | 50 to 400 |
| `BonusBase` | 119 | 0 to 400 |
| `BonusMax` | 1533 | 500 to 4000 |
| `MalusMult` | 170 | 50 to 400 |
| `MalusBase` | 73 | 0 to 400 |
| `MalusMax` | 1957 | 500 to 4000 |
| `FailLowBonus` | off | switch |
| `FlBonus` | 128 | 0 to 512 |
| `FlLate` | 96 | 0 to 512 |
| `FlEval` | 96 | 0 to 512 |
| `EvalSwing` | off | switch |
| `EvalSwingMult` | 64 | 0 to 256 |
| `EvalSwingOff` | 40 | -100 to 200 |
| `EvalSwingMax` | 200 | 20 to 600 |
| `TtCutHist` | off | switch |
| `TtCutHistW` | 96 | 0 to 512 |

## Correction history

How much the learned corrections to the static evaluation weigh (`Corr…Weight`, `CorrWeightMax`) and which tables are used (`CorrCont`, `CorrNonPawn`, `CorrCont4`).

| Option | Default | Range |
|---|---|---|
| `CorrNonPawn` | on | switch |
| `CorrCont` | on | switch |
| `CorrCont4` | off | switch |
| `CorrWeightMax` | 14 | 4 to 64 |
| `CorrPawnWeight` | 124 | 32 to 256 |
| `CorrNonPawnWeight` | 154 | 32 to 256 |
| `CorrContWeight` | 63 | 0 to 192 |

## Quiescence search

Futility margin, move count and stand-pat rules of the capture search.

| Option | Default | Range |
|---|---|---|
| `QsFailHighAvg` | on | switch |
| `QsFutility` | 52 | 0 to 1000 |
| `QsMoveCount` | 3 | 0 to 10 |
| `QsDelta` | 498 | 50 to 1000 |
| `QsTtStandPat` | off | switch |

## Choosing the move

Playing the best move of a depth that was cut short by the clock (`UseUnfinished`), and letting the threads vote on the move (`SmpVote`). Both are off until tested.

| Option | Default | Range |
|---|---|---|
| `UseUnfinished` | off | switch |
| `SmpVote` | off | switch |

## Everything else

Aspiration windows (`Asp…`), transposition-table rules (`Tt…`, `EvalOnlyTT`), repetitions (`RepThreefold`, `Cuckoo`), the fifty-move fade, and small rules of the search.

| Option | Default | Range |
|---|---|---|
| `AspFailHighReduce` | on | switch |
| `FiftyFade` | on | switch |
| `TtPvProp` | off | switch |
| `EvalOnlyTT` | on | switch |
| `ImprovingFallback` | on | switch |
| `FailHighBlend` | on | switch |
| `RepThreefold` | on | switch |
| `Cuckoo` | off | switch |
| `AspDelta` | 16 | 5 to 80 |
| `AspGrowthPct` | 58 | 20 to 150 |
| `TtRules` | off | switch |
