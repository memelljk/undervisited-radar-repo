#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids (visits < 25,000) most likely to reach 100,000 visits within the
30 days after the snapshot.

Method (fitted on the 12 public practice snapshots, outcomes known):
  * Platform drift (median last-7 / first-7 daily-visits ratio over all
    games) identifies the week kind: <0.92 no-breakout week -> empty list,
    <1.00 quiet, <1.12 normal, else viral. The list length is chosen to
    maximise the expected score under the official scoring rule.
  * Per game, daily counts are winsorised (cap 2.5x the median of nonzero
    days) so a one-day spike cannot inflate the level, and a robust slope
    (median of the second half of nonzero days vs the first half) measures
    sustained growth. The 30-day total is forecast in log space by a small
    linear model with a projected level (level grown 10 days at the robust
    slope), favorites share, session length, age, active days, week drift
    and a spike ratio. Young games (<=5 active days) get their own model:
    launches are judged mostly on level plus staying power, since a 3-day
    slope is noise; but a young level already above ~1500/day is a
    launch-day spike that fades, so the trusted level is capped there.
    For established games the projected slope is also capped by the
    recent 7-day trajectory plus a small margin, so a spike that is
    already fading cannot keep its high 14-day slope.
  * P(breakout) comes from a normal tail on the forecast residual; picks
    are ordered by decreasing P.

Pure stdlib, deterministic: no randomness, no clock, no network.
Usage: python3 main.py [input_path] [output_path]
Without arguments it reads /input/<id>.in (the single *.in file there)
and writes /output/<id>.out.
"""

import json
import math
import os
import sys

# Fitted on the 12 public practice snapshots (log10 of 30-day visits):
#   pred = B0 + B1*projH + B2*fav + B3*sess + B4*lage + B5*nz + B6*drift + B7*spike
# projH = log10(level+1) + 10*slope/ln(10);  fav = favorites/visits;
# sess = avg_session_min;  lage = log10(days_since_release);
# nz = active (nonzero) days;  spike = log10(max daily / median nonzero daily).
YOUNG_BETA = [1.286696, 0.664509, 2.165928, 0.013201,
              -0.632173, 0.035732, 0.821473, 0.467092]
YOUNG_SD = 0.387359
OLD_BETA = [1.335030, 0.916597, 0.857538, 0.002320,
            -0.143536, 0.027877, 0.149047, -0.374027]
OLD_SD = 0.283293

W = [1.0 / math.log2(i + 1) for i in range(1, 11)]  # rank weights, ranks 1..10
LN10 = math.log(10.0)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def winsor(d):
    nz = [v for v in d if v > 0]
    if not nz:
        return [0] * len(d)
    cap = max(1.0, 2.5 * median(nz))
    return [v if v <= cap else cap for v in d]


def robust_slope(d):
    """Log growth per day from medians of the two halves of nonzero days."""
    pts = [(i, v) for i, v in enumerate(d) if v > 0]
    if len(pts) < 4:
        return 0.0
    half = len(pts) // 2
    first = [v for _, v in pts[:half]]
    last = [v for _, v in pts[half:]]
    t1 = sum(i for i, _ in pts[:half]) / half
    t2 = sum(i for i, _ in pts[half:]) / (len(pts) - half)
    if t2 <= t1:
        return 0.0
    return (math.log(median(last) + 1.0) - math.log(median(first) + 1.0)) / (t2 - t1)


def recent_slope(w):
    """Log-linear slope over the last 7 nonzero days of the winsorised series:
    the game's *current* trajectory. A one-day spike that fades leaves the
    14-day half-median slope high while this is ~0 or negative."""
    pts = [(i, v) for i, v in enumerate(w) if v > 0][-7:]
    if len(pts) < 4:
        return None
    n = len(pts)
    mx = sum(i for i, _ in pts) / n
    my = sum(math.log(v + 1.0) for _, v in pts) / n
    var = sum((i - mx) ** 2 for i, _ in pts)
    if var <= 0:
        return None
    cov = sum((i - mx) * (math.log(v + 1.0) - my) for i, v in pts)
    return cov / var


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def platform_drift(games):
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 2:
            continue
        first = sum(d[:7])
        last = sum(d[-7:])
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    return median(ratios)


def breakout_prob(g, drift):
    d = g.get("daily_visits") or []
    visits = g.get("visits", 0)
    if visits >= 25000:
        return 0.0
    nz = sum(1 for v in d if v > 0)
    w = winsor(d)
    recent = [v for v in w[-3:] if v > 0]
    level = sum(recent) / len(recent) if recent else 0.0
    # Young-launch level cap: a game only a few days old whose level is
    # already ~1500+/day is a launch-day spike that fades, not a launch
    # (0/27 such games broke out in the practice set, vs ~15% at level
    # 500-1500); cap the level the forecast trusts for young games.
    if nz <= 5:
        level = min(level, 1500.0)
    if level <= 0.0:
        return 0.0
    slope = robust_slope(w)
    if nz <= 3:
        slope = 0.0
    # A 4-5 day slope is launch noise, not a trend: outside a viral week
    # (drift below the viral cutoff 1.12) a young game's steep slope fades
    # within days, so cap it at 0.24 log/day; in a viral week the rising
    # tide sustains young growth and the slope is trusted as-is.
    if nz <= 5 and drift < 1.12:
        slope = max(-0.2, min(0.24, slope))
    else:
        # Same fade rule for established games: outside a viral week a
        # slope above 0.25 earns no extra credit (0/3 such games broke out
        # in quiet/normal weeks, while 0.20-0.25 is the predictive sweet
        # spot at 15/36); in a viral week the slope is trusted as-is.
        slope = max(-0.2, min(0.25 if drift < 1.12 else 0.4, slope))
    # Recent-trajectory cap (established games only): the 14-day
    # half-median slope stays high for a one-day spike that is already
    # fading (p07: the top-3 false picks all had a 0.25-0.35 gap to
    # their last-7-day slope, while no picked breakout exceeded 0.12),
    # so the forecast may not project growth faster than the recent
    # trajectory plus a small noise margin.
    if nz > 5:
        rs = recent_slope(w)
        if rs is not None:
            slope = min(slope, rs + 0.10)
    proj_h = math.log10(level + 1.0) + 10.0 * slope / LN10
    fav = g.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = float(g.get("avg_session_min", 0.0))
    lage = math.log10(max(1, g.get("days_since_release", 1)))
    base_med = median([v for v in d if v > 0])
    spike = math.log10(max(d) / base_med) if d and base_med > 0 else 0.0
    if nz <= 5:
        beta, sd = YOUNG_BETA, YOUNG_SD
    else:
        beta, sd = OLD_BETA, OLD_SD
    xs = [1.0, proj_h, fav, sess, lage, float(nz), drift, spike]
    pred = sum(b * x for b, x in zip(beta, xs))
    need = 100000 - visits
    z = (math.log10(need) - pred) / sd
    return 1.0 - norm_cdf(z)


def expected_breakouts(drift):
    if drift < 0.92:
        return 0
    if drift < 1.0:
        return 3
    if drift < 1.12:
        return 6
    return 13


def rank_games(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        p = breakout_prob(g, drift)
        scored.append((p, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    enb = expected_breakouts(drift)
    if enb == 0 or not scored:
        return []
    best_n = 0
    best_ev = 0.0
    for n in range(1, min(10, len(scored)) + 1):
        den = sum(W[:max(n, min(enb, 10))])
        ev = sum(scored[i][0] * W[i] for i in range(n)) / den
        if ev > best_ev:
            best_ev = ev
            best_n = n
    return [gid for _, gid in scored[:best_n]]


def find_input():
    if len(sys.argv) >= 2:
        return sys.argv[1], (sys.argv[2] if len(sys.argv) >= 3 else None)
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file under /input")
    stem = names[0][:-3]
    return "/input/" + names[0], "/output/" + stem + ".out"


def main():
    in_path, out_path = find_input()
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    if out_path is None:
        out_path = "/output/" + os.path.basename(in_path)[:-3] + ".out"
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
