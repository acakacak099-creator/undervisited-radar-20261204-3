# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204-3/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204-3/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
rank the undervisited Roblox games (under 25,000 visits) most likely to pass
100,000 visits within 30 days of the snapshot.

## Method

`main.py` (Python 3.13, stdlib only) scores every eligible game with a
23-feature logistic ranker fitted on the 12 public practice snapshots:
recent level, growth over the active window and the last 7 days, favorites
share, session length, one-day-spike and variance penalties, flat ratio
against the daily rate still needed to reach 100k, acceleration, days since
release, a 30-day projection at the recent growth rate, last-day momentum,
and the full-window growth slope. Momentum is the strongest positive signal;
spike and variance are the strongest penalties.

A week gate outputs an empty list when the week looks like a no-breakout
week (platform drift < 0.07, fewer than 52% of eligible games growing,
median eligible growth < 0.01). The pick count follows a greedy
expected-score rule against the breakout count expected for the inferred
week kind (quiet ~2, normal ~6, viral ~16), shrunk ×1.5.

Deterministic: two runs on the same snapshot write byte-identical output.
Runtime is well under the 2 s per-test cap.
