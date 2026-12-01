"""SPSA tuning of IronRook's search parameters (src/params.rs), using ironrook-match.

    python3 tools/spsa.py <engine> <net> [iterations] [games per iteration] [concurrency]
    python3 tools/spsa.py ./bin/ironrook-dev8 nets/netC-256.nnue 2000 16 8

Every iteration perturbs all parameters at once by +-c_k (each with a random
sign), plays `games` games (paired openings) between the plus and minus
versions at 5+0.05, and moves each parameter along its sign by
r_k * c_k * (wins - losses). Step sizes follow the usual schedules
(a_k ~ 1/(A+k)^0.602, c_k ~ 1/k^0.101), as on Fishtest.

State is saved to logs/spsa-state.json after every iteration (resume by
running the same command); touch logs/spsa.stop to stop after the current
iteration. Tuned values only count after an SPRT against the defaults.
Expect thousands of iterations (hours of CPU) for a real result.
"""

import json
import os
import random
import re
import subprocess
import sys

ENGINE, NET = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
GAMES = int(sys.argv[4]) if len(sys.argv) > 4 else 16
CONC = int(sys.argv[5]) if len(sys.argv) > 5 else 8
STATE = "logs/spsa-state.json"
STOP = "logs/spsa.stop"

# name: (start, min, max, c_end = perturbation at the end, r_end = learning rate at the end)
PARAMS = {
    "RfpMargin": (80, 20, 200, 8, 0.002),
    "NmpBase": (3, 1, 6, 0.5, 0.002),
    "NmpDepthDiv": (300, 150, 600, 25, 0.002),
    "NmpEvalDiv": (200, 80, 500, 20, 0.002),
    "LmpBase": (3, 0, 10, 1, 0.002),
    "FutBase": (90, 0, 300, 10, 0.002),
    "FutMult": (90, 30, 250, 10, 0.002),
    "HistPrune": (2000, 500, 8000, 200, 0.002),
    "SeeQuiet": (60, 10, 200, 8, 0.002),
    "SeeNoisy": (100, 20, 300, 10, 0.002),
    "SeMargin": (20, 5, 60, 3, 0.002),
    "SeDouble": (24, 0, 100, 4, 0.002),
    "LmrBase": (80, 0, 200, 8, 0.002),
    "LmrDiv": (240, 150, 400, 12, 0.002),
    "LmrHistDiv": (8192, 2000, 30000, 600, 0.002),
    "AspDelta": (25, 5, 80, 3, 0.002),
    "BonusMult": (150, 50, 400, 12, 0.002),
    "BonusBase": (100, 0, 400, 15, 0.002),
    "BonusMax": (1600, 500, 4000, 120, 0.002),
    "QsDelta": (150, 50, 500, 15, 0.002),
}
A_FRAC, ALPHA, GAMMA = 0.1, 0.602, 0.101

state = {"k": 0, "theta": {n: float(p[0]) for n, p in PARAMS.items()}}
if os.path.exists(STATE):
    state = json.load(open(STATE))
A = A_FRAC * ITERS
rng = random.Random(state["k"] * 7919 + 1)

while state["k"] < ITERS and not os.path.exists(STOP):
    k = state["k"]
    plus, minus, signs = {}, {}, {}
    for name, (start, lo, hi, c_end, r_end) in PARAMS.items():
        c_k = c_end * (ITERS ** GAMMA) / ((k + 1) ** GAMMA)
        signs[name] = rng.choice((-1, 1))
        t = state["theta"][name]
        plus[name] = int(round(min(hi, max(lo, t + c_k * signs[name]))))
        minus[name] = int(round(min(hi, max(lo, t - c_k * signs[name]))))
    args = ["./bin/ironrook-match", f"a={ENGINE}", f"b={ENGINE}", f"a.EvalFile={NET}", f"b.EvalFile={NET}",
            "name_a=plus", "name_b=minus", "book=books/natural8.epd", "tc=5+0.05",
            f"games={GAMES}", f"concurrency={CONC}", f"seed={k + 1}"]
    args += [f"a.{n}={v}" for n, v in plus.items()] + [f"b.{n}={v}" for n, v in minus.items()]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    m = re.search(r"final: games \d+\s+W (\d+) D (\d+) L (\d+)", out)
    if not m:
        print("match failed:", out[-500:], flush=True)
        break
    w, d, l = map(int, m.groups())
    result = w - l
    for name, (start, lo, hi, c_end, r_end) in PARAMS.items():
        c_k = c_end * (ITERS ** GAMMA) / ((k + 1) ** GAMMA)
        a_end = r_end * c_end ** 2
        a_k = a_end * (A + ITERS) ** ALPHA / (A + k + 1) ** ALPHA
        r_k = a_k / c_k ** 2
        state["theta"][name] = min(hi, max(lo, state["theta"][name] + r_k * c_k * result * signs[name]))
    state["k"] = k + 1
    json.dump(state, open(STATE + ".tmp", "w"), indent=1)
    os.replace(STATE + ".tmp", STATE)
    if state["k"] % 10 == 0 or state["k"] == 1:
        shown = ", ".join(f"{n} {v:.1f}" for n, v in state["theta"].items())
        print(f"iter {state['k']}: +{w} ={d} -{l} | {shown}", flush=True)
print("stopped at iteration", state["k"])
