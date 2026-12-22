#!/usr/bin/env python3
"""Writes book/src/reference/all-options.md from the engine's own option list.

    python3 tools/book_options.py ./target/release/ironrook

Every option the engine declares appears, with its default and range, in the
group its name belongs to; the text of each group is written here by hand.
Run it again whenever options are added or changed.
"""
import re
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "book" / "src" / "reference" / "all-options.md"

MAIN = ["Hash", "Threads", "Move Overhead", "Ponder", "MultiPV", "UCI_ShowWDL", "NormalizeScore",
        "Contempt", "UCI_Opponent", "UCI_RatingAdv", "OwnRating", "ContemptScale", "ContemptMax",
        "EvalFile", "BookFile", "SyzygyPath"]

# (title, explanation, pattern on the option name); the first group that matches takes the option.
GROUPS = [
    ("Search V2", "The values of the second search, `SearchV2` (off by default). They mirror the groups "
     "below: pruning (`V2Rfp…`, `V2Nmp…`, `V2Razor…`, `V2ProbCut…`, `V2Fut…`, `V2See…`), reductions "
     "(`V2Lmr…`), extensions (`V2Se…`), history updates (`V2Bonus…`, `V2Malus…`, `V2Cont…`) and quiescence "
     "(`V2Qs…`). They do nothing while `SearchV2` is 0.", r"^(SearchV2|V2)"),
    ("Stockfish comparison switches", "Switches that reproduce Stockfish's published formulas, with its "
     "constants, for reverse futility pruning, null move and correction history, so the two can be compared "
     "inside one search. All off; they were experiments, and IronRook's own versions are stronger here.",
     r"Sf"),
    ("Time management", "How the clock is spent: see [Time management](../inside/time.md). `TmShare…` set "
     "the share of the clock per move, `TmStab0`–`TmStab4` how much best-move stability shortens the "
     "search, `TmHard…` and `TmSd…` the hard limits.", r"^(Tm|TimeLag|PonderKeep|NodeTime)"),
    ("Pruning before the moves", "Reverse futility pruning (`Rfp…`), razoring (`Razor…`), null move "
     "(`Nmp…`, `NullEvalReuse`), ProbCut and internal iterative reductions (`Iir…`).",
     r"^(Rfp|Razor|Nmp|NullEval|ProbCut|Iir)"),
    ("Pruning the moves", "Late move pruning (`Lmp…`), futility pruning (`Fut…`, `CaptureFutility`, "
     "`HistFut…`), history pruning (`HistPrune…`) and SEE pruning (`See…`).",
     r"^(Lmp|Fut|CaptureFut|HistFut|HistPrune|See)"),
    ("Reductions", "Late move reductions: the base and divisor of the reduction formula (`LmrBase`, "
     "`LmrDiv`), how history changes it (`LmrHistDiv`), the adjustments for non-PV nodes, improving "
     "positions, checks and killers (`Lmr…W`), re-searching deeper or shallower (`LmrDeeper…`), and "
     "switches for reducing captures (`NoisyLmr…`) and other variations under test.",
     r"^(Lmr|NoisyLmr|AlphaRaise|Hindsight|TtPvRed|CutoffCnt|CorrLmr)"),
    ("Extensions", "Singular extensions (`Se…`: the margin, the depth from which they're tried, the "
     "double extension), negative extensions (`NegExt…`) and the check extension.",
     r"^(Se[A-Z]|SeMargin|SeDouble|SeDepth|NegExt|CheckExt)"),
    ("History and move ordering", "The bonuses and penalties that train the move-ordering tables "
     "(`Bonus…`, `Malus…`), which tables exist (`ContHist4`, `PawnHistory`, `ThreatHistory`, "
     "`QsCaptureHistory`) and how moves are staged (`StagedQuiets`, `ThreatOrdering`, `HashFirst`).",
     r"^(Bonus|Malus|ContHist|PawnHist|ThreatHist|ThreatOrd|QsCaptureHist|StagedQuiets|HashFirst|FailLowBonus|Fl[A-Z]|EvalSwing|TtCutHist)"),
    ("Correction history", "How much the learned corrections to the static evaluation weigh "
     "(`Corr…Weight`, `CorrWeightMax`) and which tables are used (`CorrCont`, `CorrNonPawn`, `CorrCont4`).",
     r"^Corr"),
    ("Quiescence search", "Futility margin, move count and stand-pat rules of the capture search.",
     r"^Qs"),
    ("Choosing the move", "Playing the best move of a depth that was cut short by the clock "
     "(`UseUnfinished`), and letting the threads vote on the move (`SmpVote`). Both are off until tested.",
     r"^(UseUnfinished|SmpVote)"),
    ("Everything else", "Aspiration windows (`Asp…`), transposition-table rules (`Tt…`, `EvalOnlyTT`), "
     "repetitions (`RepThreefold`, `Cuckoo`), the fifty-move fade, and small rules of the search.",
     r"."),
]


def options(engine):
    out = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True, timeout=30,
                         env={**os.environ, "IRONROOK_ALL_OPTIONS": "1"}).stdout  # internal ones too
    opts = []
    for line in out.splitlines():
        m = re.match(r"option name (.+?) type (\w+)(?: default (\S*))?(?: min (-?\d+) max (-?\d+))?", line)
        if m:
            opts.append(m.groups())
    return opts


def value(kind, default, lo, hi):
    if kind == "check":
        return ("on" if default == "true" else "off"), "on/off"
    if kind == "string":
        return (f"`{default}`" if default and default != "<empty>" else "empty"), "text"
    if lo == "0" and hi == "1":
        return ("on" if default == "1" else "off"), "switch"
    return default, f"{lo} to {hi}"


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "target" / "release" / "ironrook")
    opts = options(engine)
    lines = ["# All UCI options", "",
             f"IronRook has {len(opts)} options. The {len(MAIN)} that players use are explained in "
             "[Options](../using/options.md). The rest are the search's own values, kept settable so that "
             "changes can be tested and tuned with one binary. The engine doesn't list them in its UCI "
             "handshake (a GUI shows only the main options and three time-management ones), but "
             "`setoption` sets them; `IRONROOK_ALL_OPTIONS=1` lists them all. Their defaults are the tested "
             "ones: change them only to experiment. A \"switch\" is 0 or 1.", "",
             "This page is generated from the engine (`tools/book_options.py`), so it always matches the "
             "build it was made from.", "",
             "## Main options", "", "| Option | Default | Range |", "|---|---|---|"]
    by_name = {o[0]: o for o in opts}
    for name in MAIN:
        if name in by_name:
            _, kind, default, lo, hi = by_name[name]
            d, r = value(kind, default, lo, hi)
            lines.append(f"| [{name}](../using/options.md) | {d} | {r} |")
    rest = [o for o in opts if o[0] not in MAIN]
    for title, text, pattern in GROUPS:
        group = [o for o in rest if re.search(pattern, o[0])]
        rest = [o for o in rest if o not in group]
        if not group:
            continue
        lines += ["", f"## {title}", "", text, "", "| Option | Default | Range |", "|---|---|---|"]
        for name, kind, default, lo, hi in group:
            d, r = value(kind, default, lo, hi)
            lines.append(f"| `{name}` | {d} | {r} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(opts)} options")


if __name__ == "__main__":
    main()
