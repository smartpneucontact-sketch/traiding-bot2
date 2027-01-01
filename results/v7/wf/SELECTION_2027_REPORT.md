# Process slot — selection for 2027 (cutoff 2026-12-31)

Made once, on 2027-01-01, under `process_spec_v2.json` (sha `162bdb25…`).
Sealed in `selections/selection_2027.json` (seal `e64ca686…e774`, file
sha256 `3cef1be7…fabb`). `wf_select.py` refuses a second run.

## Result

The three picks are the same as for 2026, in the same order:

| rank | name | Sharpe at 2026-12-31 | a year earlier |
|---|---|---|---|
| 1 | `dual_momentum_vol` | 1.0546 | 1.1266 |
| 2 | `xs_momentum_top30` | 0.9713 | 1.0871 |
| 3 | `xs_momentum_12_1` | 0.9209 | 1.0239 |
| 4 | `xs_momentum_multi` | 0.8980 | 0.8910 (was 6th) |
| 5 | `adaptive_voltarget_momentum` | 0.8830 | 0.9995 (was 4th) |

The third pick leads the fourth by 0.023. The full ranking of the 21
names is in the selection file. These are the picks of the 2024, 2025
and 2026 legs as well — the same three names for the fourth year
running; `dual_momentum_vol` has been picked in every leg since 2019.

What the extra nine months did to the scores: every pick lost 0.07–0.12
of full-history Sharpe in one year, and `xs_momentum_top30`'s worst
drawdown on the whole history deepened from −42.6% to −49.2% — 2026
holds its deepest drawdown since 2016. The ranking moved underneath the
picks (`adaptive_voltarget_momentum` 4th → 5th, `calendar_tom` 14th →
19th) but not among them.

## Consequence for the live slot

None for trading: the blend the process slot holds is already this
blend, so no rebalance is due at the year boundary. The bot gets a
bundle versioned for 2027 that names this selection
(`scripts/build_variant.py --variant process`, bot repo), which is what
`protocol_process.json` (P_SWAP) asks for, inside its ten-trading-day
window.

## Data the selection ran on

The frozen panel ends 2026-03-27, so the selection ran on an append-only
extension of it to 2026-12-31. The rule was committed before any bar was
fetched, and amended twice — each time before any score existed, each
time committed and pushed on its own:
`PANEL_EXTENSION_2026-12-31_PREREG.md`.

| | |
|---|---|
| Frozen panel | `data_cache.pkl`, sha256 `53d148f1…e5c0`, every cell unchanged |
| Extended panel | `data_cache_2026-12-31.pkl`, sha256 `13bd66e3…a952` (local, not committed) |
| Manifest | `panel_extension_2026-12-31.manifest.json` (per-ticker record) |
| Source | Yahoo via yfinance 1.3.0, `auto_adjust=True`, one fetch on 2027-01-01 |
| Sessions appended | 192 (2026-03-30 to 2026-12-31) |
| Tickers extended to the last session | 1,011 of 1,040 |
| Ending with the frozen panel | 28 (left the market or changed symbol; Yahoo no longer serves them) |
| Cut by the 80% rule | 1 (MRNA, a real +177% day on 2026-08-19) |
| Macro series | 22 of 22 extended |
| Strategy code | unchanged, hash `d96673b28e` |
| Scores | 21 runs, ledger family `wf_score_v2`, `scores_v2.csv` |

Checks that ran before scoring: history identical cell by cell; quoted
SPY / QQQ / IWM closes of 2026-12-30 recovered from the extended panel
equal the live bot's logged closes to the cent; the weight frames of 20
of the 21 names equal the frozen-panel frames exactly up to 2026-03-27
(the 21st, `calendar_tom`, differs on two days for a reason that lies in
the frozen panel's last date — addendum 2).

## Limits to keep in mind when reading the scores

- The universe is still the survivors-only snapshot of March 2026; the
  standing caveat of `REPORT.md` applies unchanged.
- The 28 names that left between April and December end in March in
  this panel instead of on their real last day. Several were taken over
  at a premium (EA, KVUE, HOLX, EXAS, TECH), so the appended months
  slightly understate what a book holding them earned. MRNA is absent
  after 2026-08-18 for the same kind of reason.
- One fetch, one source. Yahoo revises history; the raw fetch is kept
  locally with its sha256 in the manifest.
- The three picks are separated from the fourth by 0.023 of Sharpe. A
  different data vendor could plausibly swap the third and fourth name.
  The rule does not ask for a margin, and none was applied.

---

## Added after the selection: what the process did in 2026

Two single runs on the extended panel, made after the selection was
sealed and with no bearing on it. Both are ledgered in
`results/v7/trials/wf_process_ext.csv`. Engine settings as for the
published process curve (next open, 5 bp, margin 600 bp, 2.0x).

**1. The published process curve, continued to 2026-12-31** (the
walk-forward picks of each leg, full 1,040-name universe):

| | frozen panel (to 2026-03-27) | extended (to 2026-12-31) |
|---|---|---|
| geometric per month, 2019 on | 3.40% | 2.80% |
| Sharpe, 2019 on | 1.03 | 0.86 |
| max drawdown, 2019 on | −57.7% | −71.0% (trough November 2026) |

2026 by month: +30.1, +25.5, −21.5, +52.9, +21.3, +1.1, **−42.0**, +5.7,
+16.4, **−25.2**, **−27.5**, +3.6 — a year of −3.8%, made of +23.7% to
2026-03-27 and −22.2% after. The book was concentrated in
semiconductor and AI-hardware names into July (MKSI, LRCX, MU, STX, WDC,
AMD, GLW and the 3x ETF SOXL) and in refiners and tankers into
November. All three picked sleeves show the same months; it is not one
sleeve and not one name.

**2. The same three picks built on S&P 500 names only** (496 of the
panel's tickers, the index list of the July 2026 scrape) — a diagnostic,
because that is the universe the live bot actually receives (see below):
2026 by month +17.1, +12.7, −12.4, +47.3, +14.3, +14.6, −28.5, +7.7,
+9.9, −17.1, −18.9, +1.7; max drawdown within 2026 −52.9%.

**Over the live process slot's own window** (close of 2026-07-24 to
close of 2026-12-31):

| | return |
|---|---|
| process curve, full research universe, 2x | −37.6% |
| the three picks on S&P 500 names only, 2x | −22.7% |
| live process account (corrected series) | −7.0% |

Reading, with its limits:
- The live account did not lose more than its strategy; the strategy
  itself lost far more over these months. Month by month the account
  followed run 2 closely through October (August +6.6% against +7.7%,
  September +11.8% against +9.9%, October −22.1% against −17.1%) and
  then parted from it in the account's favour: November +0.2% against
  −18.9%, December +10.3% against +1.7% (to the 12-29 close).
- Why they parted is NOT established here. Candidates: the stop of
  2026-10-30, which sold 76% of the book where 40% was intended (fixed
  2026-12-30); rebalance dates (the live slot rebalanced on 10-28 and
  11-27, the sleeves on their own 21-day grids); and TECH, the largest
  weight of the live book in November and frozen from 2026-12-02. The
  account's daily moves in November were about as large as in
  September, so it was not simply sitting in cash. Two months of
  difference in one account are not evidence of skill in the live layer.
- The research universe and the traded universe are different things.
  Between 36% and 53% of the backtested book's weight is in S&P 500
  names; the rest is mid and small caps and leveraged ETFs. The live
  bot's universe file has held 497–499 names every day since its record
  began on 2026-08-31: its Nasdaq-100 and Russell-1000 lists come back
  empty, so it trades the S&P 500 alone. The references on the
  scoreboards (3.40%/mo process, 3.68%/mo primary) were measured on the
  1,040-name universe.
- Limits: one Yahoo fetch; 28 names end in March (TECH among them, so
  no backtest here holds it in November); the S&P list is today's
  members applied to five months; the picks in run 2 are fixed rather
  than walked forward. Good to a few points, not to a decimal.
- A 2x process with a −71% drawdown on its own history sits far beyond
  the −45% kill bar of `protocol_process.json`; the −57.7% disclosed
  there as accepted risk is no longer the worst on record.
