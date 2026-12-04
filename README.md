# Undervisited Radar

Rank the Roblox games under 25,000 visits most likely to pass 100,000 visits
within the 30 days after a snapshot. Entry for the make.fun competition
"Undervisited Radar: Rank the Next Roblox Breakout"
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`, $500 escrowed).

## How it works

1. **Week kind from platform drift.** The median ratio of last-7-days to
   first-7-days daily visits over all games separates the week kinds cleanly
   in the practice data (no-breakout ≈0.87, quiet ≈0.96, normal ≈1.04,
   viral ≈1.25). A no-breakout week gets an empty list; the other kinds set
   the expected breakout count (3 / 6 / 13) used when choosing the list length.
2. **Robust per-game forecast.** Daily counts are winsorised (cap 2.5× the
   median nonzero day) so a one-day spike cannot inflate the level, and a
   robust slope (medians of the two halves of nonzero days) measures
   sustained growth. The 30-day total is forecast in log space by a small
   linear model: projected level (level grown 10 days at the robust slope),
   favorites share, session length, age, active days, week drift and a spike
   ratio. Games with ≤5 active days (fresh launches) get their own fitted
   model, since a 3-day slope is noise and launches live on level plus
   staying power.
3. **Ranking by breakout probability.** `P = 1 - Φ((log10(need) - pred)/sd)`
   with the fitted residual sd; the list length (0–10) maximises the expected
   score under the official `1/log2(rank+1)` rule.

Coefficients were fitted on the 12 public practice snapshots (outcomes
known). Leave-one-case-out validation: 11 of 12 practice cases pass at the
0.4 bar (88/96 dev points), mean score 0.69; the one miss is a quiet week
whose second breakout is a 3-day launch that is a near-lottery from the
snapshot alone.

## Run

```sh
python3 main.py [input_path] [output_path]
```

With no arguments it reads the single `*.in` file under `/input` and writes
`/output/<id>.out` as `{"ranked": ["g...", ...]}`. Python 3.13, stdlib only,
no network, deterministic (same input → byte-identical output), well under
the 2-second cap (~340 games).
