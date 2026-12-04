# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within the next 30 days, from a single snapshot JSON.

## Run

```sh
python3 main.py            # reads $INPUT_DIR/*.in (default /input),
                           # writes $OUTPUT_DIR/*.out (default /output)
python3 main.py in.json out.json   # single file, for local testing
```

Output is `{"ranked": [...]}` — at most 10 eligible game ids, most likely
breakout first, or `[]` when the week looks like a no-breakout week.

## How it ranks

A logistic regression (fitted on the 12 public practice snapshots,
constants baked into `main.py`) turns per-game features into a calibrated
breakout probability:

- **Growth**: log-linear slope of daily visits (median-filtered, nonzero
  days only), recent-half slope, acceleration, log growth recent vs prior
  half, growth consistency.
- **Level**: mean of last 3 days, median of last 5 days, projected 30-day
  total at the fitted slope capped at 0.12/day, days-to-100k at current
  level, required daily multiple to reach 100k.
- **Traps**: spike ratio vs the median of nonzero days and end-spike
  ratio — a one-day spike that fades scores down, not up. A game with
  no earlier nonzero day has no baseline to spike against, so its
  end-spike is 0 (neutral), not log(last day / 1): the old value (up
  to ~7) catapulted single-day launches to the top of quiet weeks,
  where such games never break out in the practice set. The
  no-breakout gate threshold was re-derived after that fix as the
  max-margin midpoint of the dev separation (1.23; no-breakout weeks
  max 1.185, breakout weeks min 1.276).
- **Staying power**: favorites/visits, session length, log age.
- **Entrant tails**: new games (≤14 days) get their own flag and a
  slope interaction — launch slopes are discounted, because new games
  spike and fade.
- **Rank velocity**: rank climb and rank by last-3-days level across the
  whole snapshot.

Games are ranked by calibrated probability, **not** raw score. The list
length is chosen by maximising expected DCG — extra picks cost points
through the divisor, so the list stops when the next game's probability
no longer pays for itself. When the whole platform is weak (low drift
in total daily visits plus low summed breakout probability) the answer
is the empty list: the only way to score on a week where nothing breaks
out. Degenerate snapshots (under 14 days, or under 10 eligible games,
e.g. the brief's 2-game example) fall back to ranking by projected
30-day total.

Every feature term was kept only if it improved the score in at least
two different leave-one-week-out folds on the practice set.

## Validation (kit checker, all 13 public examples)

| case | score | bar | result |
|------|------:|----:|--------|
| ex1  | 1.000 | 1.0 | pass |
| p01  | 0.296 | 0.4 | fail (was 0.168; above the final quiet-week bar 0.2) |
| p02  | 0.469 | 0.4 | pass (was 0.390 fail) |
| p03  | 0.637 | 0.4 | pass |
| p04  | 0.699 | 0.4 | pass (was 0.624) |
| p05  | 0.553 | 0.4 | pass (was 0.494) |
| p06  | 0.617 | 0.4 | pass |
| p07  | 0.487 | 0.4 | pass |
| p08  | 0.936 | 0.4 | pass |
| p09  | 0.678 | 0.4 | pass (was 0.772 — one genuine one-day viral launch now scores lower; the trade is worth it: quiet weeks gain more than viral weeks lose) |
| p10  | 1.000 | 0.4 | pass (empty list) |
| p11  | 1.000 | 0.4 | pass (empty list) |
| p12  | 1.000 | 0.4 | pass (empty list) |

Dev total: **92/100 points** (was 84/100 before the end-spike fix).
Leave-one-week-out mean DCG with the no-breakout gate: 0.663 (vs
0.413 without it — the gate is worth three full points on its own).
Two runs are byte-identical; each case runs in ~0.06 s, far under
the 2 s cap.

Stdlib only, deterministic, no network, no reads outside the snapshot.
