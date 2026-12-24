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
Round 2 (2026-12-03): started from round 1's values; time-management values
left out (self-play cannot judge them). Round 3 (2026-12-06, net BG1-1024):
starts from the current defaults in src/params.rs (round 2's final values).
Expect thousands of iterations (hours of CPU) for a real result.

A short tune needs few values and big steps: a value's largest possible move is
about iterations x r_end x games won minus lost per iteration, in units of its
perturbation. A tune of all the search values (2026-12-10: 110 values, 28,800 games,
r_end 0.002) left nearly every value where it started. SPSA_ONLY="Name,..."
tunes only these, SPSA_FIX="Name=v,..." holds values at v on both sides, SPSA_R sets r_end (0.002), SPSA_LIMIT the time control or
nodes (tc=5+0.05), SPSA_MATCH the match runner (./bin/ironrook-match).

Several machines on one tune (.github/workflows/spsa.yml), in rounds: each
starts from the same state with SPSA_SHARD=i/n and does its own SPSA_STEPS of
the iterations; then
    python3 tools/spsa.py merge <new state> <each machine's state>...
applies all their steps to the values they started from.
"""

import json
import math
import os
import random
import re
import subprocess
import sys

if sys.argv[1] == "merge":
    parts = [json.load(open(f)) for f in sys.argv[3:]]
    start = parts[0]["start"]
    assert all(p["start"] == start and p["k"] == parts[0]["k"] for p in parts), "these did not start from the same state"
    assert any(p["done"] for p in parts), "no machine finished an iteration"
    theta = {n: min(hi, max(lo, start[n] + sum(p["theta"][n] - start[n] for p in parts))) for n, (lo, hi) in parts[0]["range"].items()}
    k = parts[0]["k"] + sum(p["done"] for p in parts)
    json.dump({"k": k, "theta": theta}, open(sys.argv[2], "w"), indent=1)
    print(f"iteration {k}, {len(parts)} machines: " + ", ".join(f"{n} {v:.1f}" for n, v in theta.items()))
    sys.exit()

ENGINE, NET = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
GAMES = int(sys.argv[4]) if len(sys.argv) > 4 else 16
CONC = int(sys.argv[5]) if len(sys.argv) > 5 else 8
STATE = os.environ.get("SPSA_STATE", "logs/spsa-state.json")
STOP = "logs/spsa.stop"

# Every search value in src/params.rs (`Name = "UciName", default, min, max;`) but
# the switches and the clock's (self-play cannot judge those), each from its
# default, with a perturbation of 1/25 of its range at the end.
rs_path = os.environ.get("SPSA_PARAMS_RS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "params.rs")
rs = open(rs_path).read()
spec = {m[0]: tuple(int(x.replace("_", "")) for x in m[1:])
        for m in re.findall(r'= "(\w+)", (-?[\d_]+), (-?[\d_]+), (-?[\d_]+);', rs)}
fix = dict(kv.split("=") for kv in os.environ.get("SPSA_FIX", "").split(",") if kv)
FIXED = [f"{n}={v}" for n, v in fix.items()]
PARAMS = {n: (d, lo, hi, max(0.75, (hi - lo) / 25), 0.002) for n, (d, lo, hi) in spec.items()
          if (lo, hi) != (0, 1) and not n.startswith("Tm") and n not in fix}
only = [n for n in os.environ.get("SPSA_ONLY", "").split(",") if n]
if only:
    unknown = [n for n in only if n not in PARAMS]
    assert not unknown, f"SPSA_ONLY: no such search value: {unknown}"
    PARAMS = {n: PARAMS[n] for n in only}
if os.environ.get("SPSA_R"):
    PARAMS = {n: (*p[:4], float(os.environ["SPSA_R"])) for n, p in PARAMS.items()}
LIMIT = os.environ.get("SPSA_LIMIT", "tc=5+0.05")
MATCH = os.environ.get("SPSA_MATCH", "./bin/ironrook-match")
print(f"{len(PARAMS)} values, {ITERS} iterations of {GAMES} games at {LIMIT}, r_end {next(iter(PARAMS.values()))[4]}", flush=True)
A_FRAC, ALPHA, GAMMA = 0.1, 0.602, 0.101

state = {"k": 0, "theta": {n: float(p[0]) for n, p in PARAMS.items()}}
if os.path.exists(STATE):
    state = json.load(open(STATE))
    for n, p in PARAMS.items():  # parameters added since the state was saved
        state["theta"].setdefault(n, float(p[0]))
A = A_FRAC * ITERS
# One of several machines: iterations k0 + shard, k0 + shard + shards, ...
shard, shards = map(int, os.environ.get("SPSA_SHARD", "0/1").split("/"))
split = shards > 1 or "SPSA_STEPS" in os.environ
k0, todo = state["k"], int(os.environ.get("SPSA_STEPS", ITERS))
if split:
    state |= {"start": dict(state["theta"]), "range": {n: p[1:3] for n, p in PARAMS.items()}, "done": 0}
rng = random.Random((k0 + shard) * 7919 + 1)

for k in range(k0 + shard, min(ITERS, k0 + shards * todo), shards):
    if os.path.exists(STOP):
        break
    plus, minus, signs = {}, {}, {}
    for name, (start, lo, hi, c_end, r_end) in PARAMS.items():
        c_k = c_end * (ITERS ** GAMMA) / ((k + 1) ** GAMMA)
        signs[name] = rng.choice((-1, 1))
        t = state["theta"][name]
        # Random rounding: plain round() sends .5 to the even neighbour, so
        # with small integer parameters (depths) plus and minus could be equal.
        u = rng.random()
        plus[name] = int(math.floor(min(hi, max(lo, t + c_k * signs[name])) + u))
        minus[name] = int(math.floor(min(hi, max(lo, t - c_k * signs[name])) + u))
    args = [MATCH, f"a={ENGINE}", f"b={ENGINE}", f"a.EvalFile={NET}", f"b.EvalFile={NET}",
            "name_a=plus", "name_b=minus", "book=books/natural8.epd", LIMIT,
            f"games={GAMES}", f"concurrency={CONC}", f"seed={k + 1}"]
    args += [f"a.{n}={v}" for n, v in plus.items()] + [f"b.{n}={v}" for n, v in minus.items()]
    args += [f"{side}.{o}" for o in FIXED for side in "ab"]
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
    if split:
        state["done"] += 1
    else:
        state["k"] = k + 1
    json.dump(state, open(STATE + ".tmp", "w"), indent=1)
    os.replace(STATE + ".tmp", STATE)
    if split or state["k"] % 10 == 0 or state["k"] == 1:
        shown = ", ".join(f"{n} {v:.1f}" for n, v in state["theta"].items())
        print(f"iter {k + 1}: +{w} ={d} -{l} | {shown}", flush=True)
print(f"did {state['done']} iterations" if split else f"stopped at iteration {state['k']}")
