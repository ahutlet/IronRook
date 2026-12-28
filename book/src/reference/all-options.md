# All UCI options

IronRook has 177 options. The 16 that players use are explained in [Options](../using/options.md). The rest are the search's own values, kept settable so that changes can be tested and tuned with one binary. The engine doesn't list them in its UCI handshake (a GUI shows only the main options and three time-management ones), but `setoption` sets them; `IRONROOK_ALL_OPTIONS=1` lists them all. Their defaults are the tested ones: change them only to experiment. A "switch" is 0 or 1.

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

## Time management

How the clock is spent: see [Time management](../inside/time.md). `TmShare…` set the share of the clock per move, `TmStab0`–`TmStab4` how much best-move stability shortens the search, `TmHard…` and `TmSd…` the hard limits.

| Option | Default | Range |
|---|---|---|
| `NodeTimeManagement` | on | switch |
| `TimeLagPerMove` | off | switch |
| `PonderKeepTime` | on | switch |
| `TmHardClock` | on | switch |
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

Razoring (`Razor…`), reverse futility pruning (`Rfp…`), null move (`Nmp…`, `NearNull`), internal iterative reductions, ProbCut (`ProbCut…`) and the cut by a deep hash bound (`SmallProbCut…`).

| Option | Default | Range |
|---|---|---|
| `RazorBase` | 521 | 0 to 2000 |
| `RazorMult` | 339 | 0 to 1000 |
| `RfpDepth` | 18 | 3 to 30 |
| `RfpBase` | 34 | 10 to 100 |
| `RfpSlope` | 6 | 0 to 10 |
| `RfpCap` | 82 | 20 to 150 |
| `RfpNoTt` | 16 | 0 to 50 |
| `RfpImproving` | 2120 | 0 to 5000 |
| `RfpOppWorse` | 620 | 0 to 2000 |
| `RfpCorr` | 682 | 0 to 2000 |
| `RfpBlend` | 522 | 0 to 1024 |
| `NmpBase` | 61 | 0 to 800 |
| `NmpDepthW` | 5 | 0 to 30 |
| `NmpImproving` | 34 | 0 to 150 |
| `NmpR` | 8 | 3 to 10 |
| `NmpRDepthDiv` | 4 | 2 to 6 |
| `NmpEvalDiv` | 208 | 60 to 600 |
| `NmpVerifyDepth` | 16 | 6 to 40 |
| `IirDepth` | 5 | 2 to 10 |
| `ProbCutMargin` | 159 | 50 to 400 |
| `ProbCutImproving` | 55 | 0 to 150 |
| `ProbCutDepth` | 3 | 2 to 8 |
| `ProbCutReduction` | 4 | 2 to 6 |
| `SmallProbCut` | 272 | 100 to 1000 |
| `SmallProbCutDepth` | 4 | 1 to 8 |
| `NearNull` | 40 | 0 to 300 |

## Pruning the moves

Late move pruning (`LmpBase`), futility pruning of quiet moves (`Fut…`) and captures (`CapFut…`), history pruning (`ContPrune`, `HistDiv`) and SEE pruning (`See…`).

| Option | Default | Range |
|---|---|---|
| `LmpBase` | 2 | 0 to 10 |
| `CapFutBase` | 104 | 0 to 500 |
| `CapFutMult` | 189 | 50 to 400 |
| `CapFutHist` | 10 | 0 to 512 |
| `SeeCapture` | 107 | 40 to 300 |
| `SeeCaptureHist` | 30 | 0 to 128 |
| `ContPrune` | 3129 | 500 to 8000 |
| `HistDiv` | 4392 | 1000 to 12000 |
| `FutBase` | 39 | 0 to 400 |
| `FutMult` | 86 | 30 to 250 |
| `FutAlpha` | 57 | 0 to 200 |
| `FutDepth` | 12 | 4 to 20 |
| `SeeQuiet` | 16 | 4 to 60 |

## Extensions

Singular extensions (`Se…`): the margin per depth, the extra needed for a double or triple extension, how much a reliable hash move lowers that (`TtTrust`), and negative extensions.

| Option | Default | Range |
|---|---|---|
| `SeDepth` | 6 | 4 to 10 |
| `SeMargin` | 122 | 32 to 400 |
| `SeTtPv` | 51 | 0 to 256 |
| `SeDouble` | 1 | -50 to 300 |
| `SeDoublePv` | 195 | 0 to 500 |
| `SeTriple` | 448 | 0 to 1000 |
| `SeTriplePv` | 263 | 0 to 600 |
| `SeNoisy` | 86 | 0 to 300 |
| `SeNodeExt` | off | switch |
| `NegExt` | 2 | 0 to 3 |
| `NoShuffle` | off | switch |
| `TtTrust` | 100 | 0 to 1000 |

## Reductions

Late move reductions, in 1/1024 ply: the base, the multiplier and one weight for each sign that a move deserves more or less (`Lmr…`), the hindsight correction, and searching deeper or shallower after a reduced search did well (`Deeper`, `Shallower`).

| Option | Default | Range |
|---|---|---|
| `HindsightRedMargin` | 24 | -200 to 600 |
| `LmrBase` | 992 | 0 to 3000 |
| `LmrMult` | 412 | 200 to 800 |
| `LmrNotImproving` | 337 | 0 to 1024 |
| `LmrDelta` | 738 | 0 to 2000 |
| `LmrMoveCount` | 83 | 0 to 200 |
| `LmrCorr` | 4 | 0 to 16 |
| `LmrTtPv` | 445 | 0 to 4096 |
| `LmrTtPvPv` | 279 | 0 to 3000 |
| `LmrTtPvGood` | 361 | 0 to 3000 |
| `LmrTtPvDeep` | 265 | 0 to 3000 |
| `LmrCut` | 2059 | 0 to 6000 |
| `LmrCutNoTt` | 927 | 0 to 3000 |
| `LmrTtCapture` | 1058 | 0 to 3000 |
| `LmrCutoff` | 45 | 0 to 2000 |
| `LmrCutoff2` | 996 | 0 to 3000 |
| `LmrCutoffAll` | 1167 | 0 to 3000 |
| `LmrTtMove` | 2113 | 0 to 4096 |
| `LmrStat` | 242 | 0 to 1024 |
| `StatVictim` | 1444 | 0 to 4096 |
| `LmrAlphaEval` | 4 | 0 to 16 |
| `LmrAllNode` | 234 | 0 to 1024 |
| `LmrNoTt` | 1097 | 0 to 3000 |
| `LmrFull1` | 5229 | 2000 to 10000 |
| `LmrFull2` | 5329 | 2000 to 12000 |
| `Deeper` | 55 | 10 to 120 |
| `Shallower` | 6 | 0 to 30 |
| `PostLmr` | 813 | 0 to 3000 |
| `AlphaRaiseRed` | 2 | 0 to 4 |

## Move ordering

What counts as a good capture (`GoodCaptureDiv`, `CaptureVictim`) or a good quiet move (`GoodQuiet`), and the bonuses for checks and near the root.

| Option | Default | Range |
|---|---|---|
| `CaptureVictim` | 92 | 0 to 256 |
| `GoodCaptureDiv` | 16 | 4 to 64 |
| `CheckBonus` | 8201 | 0 to 40000 |
| `GoodQuiet` | -12875 | -60000 to 20000 |
| `LowPlyWeight` | 4 | 0 to 16 |

## Histories

The bonuses and penalties that train the move-ordering tables (`Bonus…`, `Malus…`), the weight of each continuation history (`Cont…`), and what is learned after fail lows (`FailLow…`), hash cutoffs and surprises.

| Option | Default | Range |
|---|---|---|
| `ThreatHistory` | on | switch |
| `BonusMult` | 125 | 50 to 400 |
| `BonusBase` | 147 | 0 to 400 |
| `BonusMax` | 1823 | 500 to 4000 |
| `BonusTt` | 219 | 0 to 1000 |
| `BonusStatDiv` | 48 | 8 to 128 |
| `BonusMoves` | 320 | 64 to 2048 |
| `MalusMult` | 248 | 50 to 400 |
| `MalusBase` | 48 | 0 to 400 |
| `MalusMax` | 1667 | 500 to 4000 |
| `MalusDecay` | 951 | 700 to 1024 |
| `ContW1` | 1114 | 0 to 1536 |
| `ContW2` | 615 | 0 to 1536 |
| `ContW3` | 462 | 0 to 1536 |
| `ContW4` | 464 | 0 to 1536 |
| `ContW6` | 302 | 0 to 1536 |
| `LowPlyUpdate` | 872 | 0 to 1024 |
| `TtCutBonus` | 1124 | 0 to 2048 |
| `EarlyRefuted` | 817 | 0 to 1500 |
| `FailLowBase` | 3 | 0 to 512 |
| `FailLowDepth` | 30 | 0 to 128 |
| `FailLowCap` | 132 | 0 to 1024 |
| `FailLowLate` | 130 | 0 to 512 |
| `FailLowEval` | 112 | 0 to 512 |
| `FailLowEval2` | 161 | 0 to 512 |
| `HistSurprise` | 1 | 0 to 3 |

## Correction history

How much the learned corrections to the static evaluation weigh (`Corr…Weight`, `CorrWeightMax`) and which tables are used (`CorrCont`, `CorrNonPawn`).

| Option | Default | Range |
|---|---|---|
| `CorrNonPawn` | on | switch |
| `CorrCont` | on | switch |
| `CorrWeightMax` | 14 | 4 to 64 |
| `CorrPawnWeight` | 124 | 32 to 256 |
| `CorrNonPawnWeight` | 154 | 32 to 256 |
| `CorrContWeight` | 63 | 0 to 192 |

## Quiescence search

Futility margin, move count, SEE limit and how far a fail high is drawn towards beta.

| Option | Default | Range |
|---|---|---|
| `QsFutility` | 152 | 50 to 500 |
| `QsMoveCount` | 3 | 0 to 6 |
| `QsSee` | 47 | 0 to 200 |
| `QsBlend` | 519 | 0 to 1024 |

## Everything else

Aspiration windows (`Asp…`), hash-table rules (`Tt…`, `EvalOnlyTT`), repetitions (`RepThreefold`), the fifty-move fade, the size of the net's scores (`EvalScale`, `MatScale`), and counting pieces once the net's score is near its limit (`WonMaterial`).

| Option | Default | Range |
|---|---|---|
| `AspFailHighReduce` | on | switch |
| `FiftyFade` | on | switch |
| `EvalOnlyTT` | on | switch |
| `RepThreefold` | on | switch |
| `AspDelta` | 16 | 5 to 80 |
| `AspGrowthPct` | 58 | 20 to 150 |
| `TtRules` | off | switch |
| `TtVerifyDepth` | 0 | 0 to 20 |
| `EvalScale` | 100 | 25 to 400 |
| `MatScale` | 0 | 0 to 100 |
| `WonMaterial` | 0 | 0 to 400 |
