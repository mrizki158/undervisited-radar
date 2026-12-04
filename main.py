#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from
<input>/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
most likely breakout first) to <output>/<id>.out.

Method (fitted on the 12 public practice snapshots, validated
leave-one-week-out):
  * Per-game features from the 14 daily counts: log-linear growth slope
    (median-filtered, nonzero days only), recent-half slope, acceleration,
    log growth recent vs prior half, robust level (mean of last 3 days,
    median of last 5), spike ratio vs the median of nonzero days (a
    one-day spike that fades is a trap), end-spike ratio, growth
    consistency, favorites/visits, session length, log age, new-game flag,
    days-to-100k at current level, projected 30-day total at the fitted
    slope capped at 0.12/day, rank climb / rank by last-3-days level,
    required daily multiple to reach 100k, and a new-game slope
    interaction (launch slopes are discounted: new games spike and fade).
  * A logistic regression turns the features into a calibrated breakout
    probability per game; games are ranked by that probability.
  * Pick count is chosen by maximising expected DCG: extra picks cost
    points through the divisor, so the list stops when the next game's
    probability no longer pays for itself.
  * No-breakout weeks are detected from the whole platform: when the
    platform drift (second-half / first-half total daily visits) plus
    the summed breakout probability is low, the week is weak and the
    answer is the empty list (the only way to score on such a week).
  * Degenerate snapshots (fewer than 14 days, or fewer than 10 eligible
    games -- e.g. the brief's 2-game example) are out of distribution
    for the fitted model, so they fall back to ranking by projected
    30-day total and picking the games whose projection clears 100k.

Stdlib only, deterministic (fixed fitted constants, ties broken by id),
no network, no reads outside the snapshot file.
"""

import json
import math
import os
import statistics
import sys

# Fitted on the 12 public practice snapshots (logistic regression,
# features standardised; L2 = 1.0). Feature order:
FEATS = (
    "slope_nz", "slope_rec", "lr", "lvl3", "spike", "endspike", "cons",
    "fav", "sess", "log_age", "is_new", "log_gap", "logproj",
    "rank_climb", "rank_last", "req_mult", "slope_x_new", "med5", "accel",
)
MU = (0.033616, 0.180138, 0.154443, 4.712229, 0.67794, 0.283094, 0.52129,
      0.052467, 13.89871, 3.572775, 0.267957, 6.853689, 9.569427, 0.031072,
      0.577336, 3.364013, 0.01744, 4.351115, 0.091253)
SD = (0.099547, 0.411403, 0.275904, 1.546112, 0.802604, 1.076238, 0.355916,
      0.029847, 7.748136, 1.581743, 0.442895, 1.584297, 1.606928, 0.287071,
      0.274958, 1.621902, 0.080096, 1.809445, 0.534255)
# W[0] is the intercept; W[1:] align with FEATS.
W = (-5.801514, 1.623834, 0.346368, -0.17782, -0.077813, -1.324057, 0.529348,
     0.089645, 0.417032, 0.335011, -0.4027, -0.406683, 0.438035, 0.726218,
     -0.084833, -1.105504, 0.187119, -0.678768, 0.742235, -0.464562)

DCG_W = tuple(1.0 / math.log2(i + 1) for i in range(1, 11))
# No-breakout gate: empty list when drift + 0.05 * sumP < GATE.
# GATE is the max-margin midpoint of the dev separation under the
# corrected features: the highest no-breakout week scores 1.185
# (p11) and the lowest breakout week 1.276 (p01), so 1.23. The old
# 1.28 was fitted to the pre-fix feature distribution; keeping it
# would wrongly empty p01 (gate value 1.276) after the endspike fix
# lowered summed probabilities. p01 at 0.296 then clears the final
# quiet-week bar of 0.2 even though it stays under the dev bar 0.4.
GATE = 1.23
GATE_COEF = 0.05
SLOPE_CAP = 0.12


def _medfilt3(d):
    n = len(d)
    out = []
    for i in range(n):
        a = d[i - 1] if i > 0 else d[i]
        b = d[i]
        c = d[i + 1] if i < n - 1 else d[i]
        out.append(sorted((a, b, c))[1])
    return out


def _ols_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(g, first3, last3, ngames):
    """Feature dict for one game. first3/last3 are every game's mean of
    its first/last 3 daily counts (for the rank features)."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    h = n // 2
    visits = g["visits"]
    fav = g["favorites"] / visits if visits else 0.0
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    mf = _medfilt3(d)
    lg = [math.log1p(x) for x in mf]
    nz = [(i, v) for i, v in enumerate(lg) if d[i] > 0]
    if len(nz) >= 3:
        slope_nz = _ols_slope([i for i, _ in nz], [v for _, v in nz])
    else:
        slope_nz = _ols_slope(list(range(n)), lg)
    slope_rec = _ols_slope(list(range(h, n)), lg[h:])
    slope_early = _ols_slope(list(range(0, h)), lg[:h])
    accel = slope_rec - slope_early
    lr = math.log((sum(d[h:]) + 7.0) / (sum(d[:h]) + 7.0)) / max(h, 1)
    lvl3_raw = sum(d[-3:]) / 3.0
    lvl7_raw = sum(d[h:]) / max(n - h, 1)
    med5_raw = statistics.median(d[-5:])
    nz_vals = [x for x in d if x > 0]
    med_nz = statistics.median(nz_vals) if nz_vals else 1.0
    spike = math.log(max(d) / max(med_nz, 1.0))
    prev_nz = [x for x in d[:-1] if x > 0]
    prev_med = statistics.median(prev_nz) if prev_nz else 1.0
    # No earlier nonzero day -> there is no baseline to spike against,
    # so there is no spike signal. Previously this scored
    # log(last_day / 1) for a single-day launch (up to ~7), which
    # catapulted brand-new one-day games to the top of quiet weeks
    # (p01 #1/#2, p02 #4 were all such fizzles); in the 12 practice
    # weeks a one-day game breaks out only in viral weeks, never in
    # quiet ones, so the undefined spike must be neutral, not maximal.
    endspike = (math.log(max(d[-1], 1.0) / max(prev_med, 1.0))
                if prev_nz else 0.0)
    pmean = sum(d[:h]) / max(h, 1)
    cons = sum(1 for x in d[h:] if x > pmean) / max(n - h, 1)
    gap = (100000 - visits) / max(lvl7_raw, 1.0)
    rc = min(max(slope_nz, 0.0), SLOPE_CAP)
    if rc > 1e-9:
        proj = visits + lvl3_raw * (math.exp(rc * 30) - 1.0) / rc
    else:
        proj = visits + lvl3_raw * 30.0
    f3 = sum(d[:3]) / 3.0
    l3 = sum(d[-3:]) / 3.0
    r_first = sum(1 for x in first3 if x > f3) + 1
    r_last = sum(1 for x in last3 if x > l3) + 1
    is_new = 1.0 if age <= 14 else 0.0
    return {
        "slope_nz": slope_nz,
        "slope_rec": slope_rec,
        "lr": lr,
        "lvl3": math.log1p(lvl3_raw),
        "spike": spike,
        "endspike": endspike,
        "cons": cons,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(age) if age > 0 else 0.0,
        "is_new": is_new,
        "log_gap": math.log(max(gap, 1.0)),
        "logproj": math.log(max(proj, 1.0)),
        "rank_climb": (r_first - r_last) / max(ngames, 1),
        "rank_last": r_last / max(ngames, 1),
        "req_mult": math.log(max((100000 - visits) / 30.0, 1.0)
                             / max(lvl3_raw, 1.0)),
        "slope_x_new": slope_nz * is_new,
        "med5": math.log1p(med5_raw),
        "accel": accel,
        "_proj": proj,
    }


def _prob(feat):
    z = W[0]
    for i, name in enumerate(FEATS):
        x = (feat[name] - MU[i]) / SD[i]
        z += W[i + 1] * x
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _pick_expected_dcg(ranked):
    """ranked: [(id, p)] sorted by p desc. Choose the list length that
    maximises expected DCG (0 = empty list)."""
    ps = [p for _, p in ranked]
    eb = min(10.0, sum(ps))
    eb_i = int(round(eb))
    p0 = math.exp(sum(math.log1p(-min(p, 0.999999)) for p in ps))
    best_k, best_s = 0, p0
    for k in range(1, 11):
        num = sum(ps[i] * DCG_W[i] for i in range(k))
        den = sum(DCG_W[:max(k, eb_i)])
        s = num / den if den else 0.0
        if s > best_s:
            best_s, best_k = s, k
    return [gid for gid, _ in ranked[:best_k]]


def rank_snapshot(snap):
    games = snap.get("games", [])
    if not games:
        return []
    n_days = len(games[0].get("daily_visits", [])) if games else 0
    first3 = [sum(g["daily_visits"][:3]) / 3.0 for g in games]
    last3 = [sum(g["daily_visits"][-3:]) / 3.0 for g in games]
    ngames = len(games)
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if not elig:
        return []
    scored = []
    for g in elig:
        f = _features(g, first3, last3, ngames)
        scored.append((g["id"], _prob(f), f["_proj"]))
    # Degenerate snapshot (brief example: 2 games, 7 days): the fitted
    # model is out of distribution here, so rank by projected 30-day
    # total and take the games whose projection clears 100k.
    if n_days < 14 or len(elig) < 10:
        scored.sort(key=lambda t: (-t[2], t[0]))
        return [gid for gid, _, proj in scored[:10] if proj >= 100000]
    scored.sort(key=lambda t: (-t[1], t[0]))
    ranked = [(gid, p) for gid, p, _ in scored]
    # Platform drift: second-half / first-half total daily visits.
    h = n_days // 2
    first_tot = sum(sum(g["daily_visits"][:h]) for g in games)
    second_tot = sum(sum(g["daily_visits"][h:]) for g in games)
    drift = second_tot / first_tot if first_tot > 0 else 0.0
    sum_p = sum(p for _, p, _ in scored)
    if drift + GATE_COEF * sum_p < GATE:
        return []
    return _pick_expected_dcg(ranked)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
        pairs = [(in_path, out_path)]
    else:
        in_dir = os.environ.get("INPUT_DIR", "/input")
        out_dir = os.environ.get("OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        pairs = []
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                pairs.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, name[:-3] + ".out")))
    for in_path, out_path in pairs:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
