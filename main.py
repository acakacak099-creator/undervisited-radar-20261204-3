"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot from /input/<id>.in (or argv[1]) and writes a ranked
answer {"ranked": [...]} to /output/<id>.out (or argv[2]).

Method: a 23-feature logistic ranker fitted on the 12 public practice
snapshots (L2 lam=0.3, positive-class weight 5.0), a week gate that outputs
an empty list on no-breakout weeks, and a greedy expected-score pick count
driven by the inferred week kind. Python 3.13 stdlib only, deterministic.
"""
import json
import math
import os
import sys

# Fitted on the 12 practice snapshots (2,325 eligible games, 68 breakouts).
WEIGHTS = [0.760266, 0.179132, -0.129642, -0.194598, 0.404963, 0.279858, -1.276595, -0.846014, -0.565461, 0.228680, -0.588343, -0.563293, 0.133912, 0.416132, 0.416228, 0.563086, 0.562896, -0.471469, 0.179132, -0.330986, 0.454945, 0.828679, 1.490397]
BIAS = -3.801186
MEAN = [5.790997, 0.099709, 0.631027, 1.403486, 0.052467, 13.898710, 1.815189, 0.740038, 0.099921, 11.446993, 0.283874, 3.651685, 8.060291, 0.634120, 6.543975, 9.234249, -2.278953, 1.722783, 2.991281, 2.466810, 0.285726, 0.081997, 0.142685]
STD = [1.573843, 0.605591, 1.463022, 2.598044, 0.029847, 7.748136, 2.297211, 0.791649, 0.167301, 0.071476, 1.101042, 1.480906, 1.314990, 0.215341, 1.539383, 1.483019, 1.483393, 2.847830, 18.167719, 0.510765, 1.117228, 0.135576, 0.178759]

# Week-gate thresholds (load-bearing: do not retune without LOSO evidence).
GATE_DRIFT = 0.07
GATE_FRAC = 0.52
GATE_MEDIAN = 0.01
# Expected breakout counts by inferred week kind, and the shrink applied
# when choosing how many games to pick.
EXP_BREAKOUTS = (2, 6, 16)  # quiet, normal, viral
SHRINK = 1.5


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def features(g):
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    fav = float(g["favorites"])
    session = float(g["avg_session_min"])
    released = float(g["days_since_release"])
    nz = [i for i, x in enumerate(d) if x > 0]
    first_nz = nz[0] if nz else n
    active = n - first_nz
    total = sum(d)
    mean_all = total / n if n else 0.0
    last3 = d[-3:]
    last7 = d[-7:]
    first7 = d[:7]
    first3 = d[:3]
    prev3 = d[-6:-3] if n >= 6 else d[:max(0, n - 3)]
    m3 = sum(last3) / len(last3) if last3 else 0.0
    m7 = sum(last7) / len(last7) if last7 else 0.0
    f7 = sum(first7) / len(first7) if first7 else 0.0
    p3 = sum(prev3) / len(prev3) if prev3 else 0.0
    act = d[first_nz:] if active > 0 else []
    mact = sum(act) / len(act) if act else 0.0
    g_active = (m3 / mact - 1.0) if mact > 0 else 0.0
    g_7 = (m7 / f7 - 1.0) if f7 > 0 else 0.0
    log_l7_f7 = math.log((sum(last7) + 1.0) / (sum(first7) + 1.0))
    fav_share = fav / visits if visits > 0 else 0.0
    spike = (max(d) / mean_all - 1.0) if mean_all > 0 else 0.0
    var = sum((x - mean_all) ** 2 for x in d) / n if n else 0.0
    cv = math.sqrt(var) / mean_all if mean_all > 0 else 0.0
    need = 100000.0 - visits
    need_daily = need / 30.0
    flat_ratio = m3 / need_daily if need_daily > 0 else 10.0
    accel = (m3 / p3 - 1.0) if p3 > 0 else 0.0
    recent_share = sum(last7) / total if total > 0 else 0.0
    proj = visits + 30.0 * m3 * (1.0 + g_7)
    log_l3_f3 = math.log((sum(last3) + 1.0) / (sum(first3) + 1.0))
    momentum = (d[-1] / p3 - 1.0) if p3 > 0 and n else 0.0
    xm = (n - 1) / 2.0
    num = sum((i - xm) * (x - mean_all) for i, x in enumerate(d))
    den = sum((i - xm) ** 2 for i in range(n))
    slope = (num / den / mean_all) if den > 0 and mean_all > 0 else 0.0
    last_share = d[-1] / total if total > 0 else 0.0
    return [
        math.log1p(sum(last3)),
        clamp(g_active, -1.0, 5.0),
        clamp(g_7, -1.0, 5.0),
        log_l7_f7,
        fav_share,
        session,
        clamp(spike, 0.0, 10.0),
        clamp(cv, 0.0, 5.0),
        clamp(flat_ratio, 0.0, 10.0),
        math.log1p(max(need, 0.0)),
        clamp(accel, -1.0, 5.0),
        math.log1p(released),
        math.log1p(visits),
        recent_share,
        math.log1p(sum(last7)),
        math.log1p(max(proj, 0.0)),
        math.log(max(proj, 1.0) / 100000.0),
        log_l3_f3,
        clamp(g_active * 30.0, -30.0, 150.0),
        math.log1p(float(active)),
        clamp(momentum, -1.0, 5.0),
        clamp(slope, -1.0, 1.0),
        last_share,
    ]


def score_game(g):
    f = features(g)
    z = BIAS
    for w, m, s, x in zip(WEIGHTS, MEAN, STD, f):
        z += w * (x - m) / s
    if z >= 30.0:
        return 1.0
    if z <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def halves(d):
    """First/second half of the daily window. For the 14-day snapshots this
    is first-7 vs last-7; for the shorter 7-day example it is first-3 vs
    last-3, so growth is still measurable instead of comparing a window
    against itself (which yields zero drift and trips the week gate)."""
    n = len(d)
    h = n // 2
    return d[:h], d[n - h:]


def growth_7(g):
    d = [float(x) for x in g["daily_visits"]]
    first, second = halves(d)
    m2 = sum(second) / len(second) if second else 0.0
    f1 = sum(first) / len(first) if first else 0.0
    return (m2 / f1 - 1.0) if f1 > 0 else 0.0


def week_stats(games, eligible):
    # Platform drift: total second-half vs first-half visits over all games.
    l7 = 0.0
    f7 = 0.0
    for g in games:
        d = [float(x) for x in g["daily_visits"]]
        first, second = halves(d)
        l7 += sum(second)
        f7 += sum(first)
    drift = (l7 / f7 - 1.0) if f7 > 0 else 0.0
    grows = [growth_7(g) for g in eligible]
    if grows:
        frac = sum(1 for x in grows if x > 0) / len(grows)
        s = sorted(grows)
        mid = len(s) // 2
        median = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0
    else:
        frac = 0.0
        median = 0.0
    return drift, frac, median


def pick_count(ranked_probs, frac):
    """Greedy expected-score pick count. ranked_probs: probs sorted desc."""
    if frac > 0.80:
        expected = EXP_BREAKOUTS[2]
    elif frac > 0.60:
        expected = EXP_BREAKOUTS[1]
    else:
        expected = EXP_BREAKOUTS[0]
    target = max(1, int(round(expected * SHRINK)))
    best_k = 0
    best_score = 0.0
    n = len(ranked_probs)
    for k in range(0, min(10, n) + 1):
        denom = sum(1.0 / math.log2(i + 2) for i in range(max(k, target)))
        if denom <= 0:
            continue
        numer = sum(p / math.log2(i + 2) for i, p in enumerate(ranked_probs[:k]))
        s = numer / denom
        if s > best_score:
            best_score = s
            best_k = k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    drift, frac, median = week_stats(games, eligible)
    if drift < GATE_DRIFT and frac < GATE_FRAC and median < GATE_MEDIAN:
        return []
    scored = sorted(((score_game(g), g["id"]) for g in eligible),
                    key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = pick_count(probs, frac)
    return [gid for _, gid in scored[:k]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for base in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input"):
        if base and os.path.isdir(base):
            names = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if names:
                return os.path.join(base, names[0])
    data = sys.stdin.read()
    if data.strip():
        with open("/tmp/_snapshot.in", "w") as fh:
            fh.write(data)
        return "/tmp/_snapshot.in"
    raise SystemExit("no input snapshot found")


def find_output(in_path):
    if len(sys.argv) > 2:
        return sys.argv[2]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(in_path)
    if name.endswith(".in"):
        name = name[:-3] + ".out"
    return os.path.join(out_dir, name)


def main():
    in_path = find_input()
    with open(in_path) as fh:
        snapshot = json.load(fh)
    out = {"ranked": rank(snapshot)}
    out_path = find_output(in_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
