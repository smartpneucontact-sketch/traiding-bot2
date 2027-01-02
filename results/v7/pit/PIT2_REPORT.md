# PIT2 — what the three live constructions earn on the stocks the bot trades

Measured 2027-01-01 under `PIT2_PREREG.md` (rule and one addendum, both
committed before any run). 20 runs, ledger family `pit2`. Numbers:
`pit2_results.csv`; checks and diagnostics: `pit2_info.json`.

## Answer

On point-in-time S&P 500 membership — the universe the live bot
receives — the three live constructions compound at about **0.9% to
1.05% a month at the live 2x leverage**, with Sharpe ratios near 0.5 and
drawdowns of 48% to 63%. At 1x they make 0.8% to 1.0% a month.

A plain S&P 500 index position over the same 10¾ years made **1.11% a
month at 1x** (Sharpe 0.83, drawdown 34%) and 1.45% at 2x. On this
universe, at equal leverage, none of the three constructions beats
holding the index over the whole period, since 2019 or since 2023. The
one near-exception: since 2024 the process blend is level with the
index at 1x (1.30% against 1.27%) and behind it at 2x. The
constructions' figures are upper bounds (see limits); the index's is
not.

The returns on the scoreboards (3.3% to 3.7% a month) exist only on the
1,040-name research universe. Between 77% and 79% of those books' weight
sits on names that were not index members on the decision date.

## Results — full period, 2016-04-01 to 2026-12-31

Geometric return per month / Sharpe / maximum drawdown. "As live" means
with the overlays the bundle carries (book gate; for X also the freeze).

| 2x leverage | research universe | S&P 500, point in time |
|---|---|---|
| Primary, as live | 2.69% / 0.89 / −63.8% | **0.90% / 0.48 / −51.3%** |
| Candidate X, as live | 2.79% / 0.94 / −60.8% | **0.92% / 0.49 / −47.8%** |
| Process (2026/27 picks) | 3.24% / 0.92 / −71.0% | **1.05% / 0.51 / −63.3%** |
| Primary, no overlay | 3.20% / 0.94 / −68.4% | 0.96% / 0.49 / −56.5% |
| Candidate X, no overlay | 3.48% / 1.01 / −65.8% | 1.10% / 0.53 / −57.3% |

| 1x leverage | research universe | S&P 500, point in time |
|---|---|---|
| Primary, as live | 1.85% / 0.97 / −38.6% | 0.78% / 0.57 / −29.8% |
| Candidate X, as live | 1.87% / 1.03 / −36.3% | 0.77% / 0.60 / −27.4% |
| Process (2026/27 picks) | 2.29% / 1.01 / −41.9% | 0.97% / 0.62 / −36.9% |

| S&P 500 index (SPY, dividends reinvested) | |
|---|---|
| 1x | 1.11% / 0.83 / −33.7% |
| 2x, rebalanced daily, 6% a year on the borrowed half | 1.45% / 0.67 / −59.0% |

Leverage: on point-in-time membership, going from 1x to 2x adds 0.08 to
0.15 points of monthly return and takes the drawdown from 27–37% to
48–63%.

The books are not fully invested: at the 2x setting they hold 1.65x to
1.83x gross on average, at 1x 0.88x to 0.91x. Against the index held at
each book's own average exposure (same financing rate), full period:

| point in time, as live | construction | index at the same exposure |
|---|---|---|
| Primary, 2x setting (1.68x) | 0.90% / −51.3% | 1.37% / −51.9% |
| Candidate X, 2x setting (1.65x) | 0.92% / −47.8% | 1.36% / −51.0% |
| Process, 2x setting (1.83x) | 1.05% / −63.3% | 1.41% / −55.3% |
| Primary, 1x setting (0.90x) | 0.78% / −29.8% | 1.00% / −30.6% |
| Candidate X, 1x setting (0.88x) | 0.77% / −27.4% | 0.99% / −30.1% |
| Process, 1x setting (0.91x) | 0.97% / −36.9% | 1.02% / −31.2% |

The index is ahead in every row, with a similar drawdown. Since 2023
the gap is wider (for example 0.84% against 1.98% for the primary at
the 2x setting) and the index's drawdown is about half.

## By period — S&P 500 point in time, as live, 2x (index alongside)

| geometric per month | Primary | Candidate X | Process | index 1x | index 2x |
|---|---|---|---|---|---|
| 2019 on | 1.02% | 1.09% | 1.20% | 1.24% | 1.66% |
| 2023 on | 0.84% | 0.81% | 1.37% | 1.44% | 2.19% |
| 2024 on | 0.81% | 0.59% | 1.45% | 1.27% | 1.83% |
| year 2026 (total) | −4.5% | −1.8% | +11.1% | +7.3% | +5.7% |

The same at 1x: 2019 on 0.86% / 0.88% / 1.12%; 2023 on 0.82% / 0.80% /
1.20%; 2024 on 0.82% / 0.69% / 1.30%.

Calendar years, total return at 2x:

| | Primary PIT | X PIT | Process PIT | index 1x |
|---|---|---|---|---|
| 2017 | +32.4% | +33.9% | +34.0% | +21.7% |
| 2018 | −14.1% | −18.8% | −14.5% | −4.6% |
| 2019 | +38.8% | +30.8% | +41.2% | +31.2% |
| 2020 | +15.7% | +38.5% | +5.5% | +18.3% |
| 2021 | +31.4% | +44.5% | +31.1% | +28.7% |
| 2022 | −16.0% | −26.4% | −16.3% | −18.2% |
| 2023 | +11.6% | +19.0% | +14.3% | +26.2% |
| 2024 | +25.2% | +31.1% | +34.5% | +24.9% |
| 2025 | +11.9% | −3.8% | +12.7% | +17.7% |
| 2026 | −4.5% | −1.8% | +11.1% | +7.3% |

## Over each slot's live window, to 2026-12-31

| | Primary (from 07-17) | Candidate X (from 07-20) | Process (from 07-24) |
|---|---|---|---|
| construction on the research universe, as live, 2x | −39.8% | −36.1% | −37.6% |
| construction on S&P 500 point in time, as live, 2x | −29.7% | −28.4% | −25.2% |
| live account (corrected series) | −13.9% | −17.5% | −7.0% |
| index 1x | −2.1% | −2.0% | −1.5% |
| index 2x | −8.2% | −7.9% | −7.0% |

Each account lost less than its own construction did in the backtest
over these months, by 11 to 18 points. `SELECTION_2027_REPORT.md` shows
for the process slot that account and backtest moved together through
October and parted in November and December; the cause is not
established. It should not be read as an edge of the live layer.

## Checks that passed

- **Fidelity.** Sliced at 2026-03-27, the primary on the research
  universe at 2x reproduces the published row (3.68% / 1.06 / −60.3%),
  and on point-in-time membership it reproduces `PIT_REPORT.md`
  (1.08% / 0.53 / −56.5%).
- **Membership.** The frozen reconstruction is unchanged on every date
  it covers and equals the frame `PIT_REPORT.md` used. 24 events after
  2026-07-14 were applied from the moved change log, none refused; two
  symbol changes were resolved by CIK (EQR → VMRK, PSKY → SKYD; the
  panel's symbols kept); the member set on 2026-12-31 equals the fresh
  constituents table; the daily count stayed at 503–504.
- **Residual sleeve.** The eligibility twin returns exactly what
  `strategies_v2.residual_momentum` returns when nothing is restricted.
- Strategy code untouched (hash `d96673b28e`); frozen scrape not
  overwritten.

Not applied, as the rule says: the moved log differs from the frozen
log on a few dates before the frozen scrape — ten rows it has that the
frozen log lacks and eight the other way (edited symbols and dates,
e.g. the 2019 Fox rows one day later). They are listed in
`pit2_info.json`; the frozen log stays in force.

## Diagnostics

- Weight of the research-universe book on names that were not index
  members at the decision date: 77% (primary), 79% (X), 77% (process) on
  average, up to 94%; 58–60% on names that were never members.
- Book gate engaged 72 days a year on the research universe and 28 on
  point-in-time membership (primary); the freeze 8 days a year.
- Share of the true index with no bars in the panel: 23% in 2016, 16%
  in 2019, 7.5% in 2023, 3.4% in 2025, 2.6% in 2026.

## Limits

- **Upper bound for the constructions.** Members that left the market
  have no bars, so the point-in-time arm never holds a name on its way
  to zero or out. The index figure has no such gap. The bias is largest
  early; even so the constructions trail the index from 2023 on, where
  92–97% of the index is visible.
- **The index figure is a price calculation, not an engine run**, and it
  was added after the 20 runs: it is not in `PIT2_PREREG.md`. It has no
  trading cost (an index fund's is a few basis points a year); the 2x
  line assumes daily rebalancing and 6% a year on the borrowed half,
  the strategy runs' own margin rate.
- **Tier stops are not modelled** in any arm. They are part of the live
  accounts; their measured effect on the research universe was a
  smaller drawdown at a similar return.
- **The process row uses today's picks over the whole history**; they
  were the walk-forward picks from 2024 on only.
- April–December 2026 rests on one Yahoo fetch, with 28 names ending in
  March. Selection is restricted at the change log's granularity.
- One period, one market. Ten years that contain one long bull market
  are not proof that momentum on large caps has no edge; they are the
  evidence available here, and it does not show one.

## What this measurement does not decide

Whether the return on the wider universe is real. It is where all of
the backtested excess sits, it is the part free data cannot check for
survivorship, and it came with drawdowns of 61% to 71% at 2x. That
needs point-in-time data for the wider universe (the pending Norgate
run), not another pass over this panel.
