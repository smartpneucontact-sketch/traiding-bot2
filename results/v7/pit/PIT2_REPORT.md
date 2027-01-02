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

## Added 2027-01-02: what to expect per month (reporting arithmetic, not pre-registered)

On 2027-01-02 the owner declined the Norgate run and asked what the
accounts can be expected to make per month and whether a strategic
change exists. `report_expect.py` re-reads the curves of this
measurement — no strategy run, no ledger row — and writes
`expect_2027-01-02.json`. Nothing in this section was pre-registered.

**A month on point-in-time membership, as live at 2x (129 months).**

| | primary | X | process | index 1x |
|---|---|---|---|---|
| geometric per month | 0.90% | 0.92% | 1.05% | 1.11% |
| standard deviation of a month | 10.2% | 9.8% | 11.0% | 4.3% |
| months above zero | 55% | 57% | 56% | 69% |
| 10th / 90th percentile month | −11.7 / +13.1% | −11.9 / +12.6% | −12.1 / +13.9% | −4.7 / +6.0% |
| worst / best month | −27.7 / +37.6% | −25.0 / +34.1% | −32.1 / +42.2% | −12.5 / +12.7% |
| months at −10% or worse | 13% | 12% | 14% | 1% |
| 12-month windows below zero | 29% | 35% | 30% | 12% |
| below the peak at 2026-12-31 | −47% | −44% | −44% | −7% |

All three point-in-time curves peak on 2026-06-22. At 1x the standard
deviation of a month is 5.1–5.4%, the 10th / 90th percentiles about
−5.6 / +7.0%, and 3% of months are at −10% or worse.

**Market exposure (monthly regression on the index, full period).**

| curves (primary / X / process) | beta | intercept per month | t |
|---|---|---|---|
| index members, 2x | 1.84 / 1.72 / 2.08 | −0.80 / −0.67 / −0.85% | −1.4 / −1.2 / −1.4 |
| index members, 1x | 0.94 / 0.89 / 1.02 | −0.22 / −0.17 / −0.11% | −0.7 / −0.5 / −0.4 |
| research universe, 2x | 2.38 / 2.14 / 2.96 | +0.89 / +1.16 / +1.12% | +0.9 / +1.2 / +1.1 |
| research universe, 1x | 1.21 / 1.09 / 1.43 | +0.69 / +0.82 / +0.91% | +1.3 / +1.6 / +1.8 |
| index at 2x (6% financing) | 2.03 | −0.60% | — |

- No intercept is distinguishable from zero. On index members the
  constructions are market exposure with a negative remainder. On the
  research universe the remainder is positive but inside the noise even
  before that universe's hindsight: at the measured size and residual
  volatility, 13 to 49 years of months would be needed for t = 2.
- From 2023 on (48 months, wide error) the research-universe books at
  2x carry beta 3.5 (primary) and 4.1 (process) with an intercept of
  about −0.9%/mo; the index-member books 2.7 and 2.9 with −2.4 and
  −2.2%/mo.
- Rough compounding if the market's arithmetic mean were 0.9%/mo (about
  10% a year) and not the 1.2% measured here: 0.35–0.42%/mo at 2x and
  0.49–0.66% at 1x on index members; about 0.8% and 0.7% if the
  remainder beyond financing is taken as zero. In an average market the
  constructions are not expected to compound faster at 2x than at 1x.

**The index over a long history** (SPY with dividends reinvested,
1994–2026, one Yahoo fetch frozen under `data_ext/expect_2027-01-02/`;
5 bp a side, 6% a year on the borrowed part, idle cash earns nothing).
The trend rule is Faber's: invested for the next month when the
month-end close is above the average of the last 10 month-end closes,
decided at that close and traded at the next session's close; 8 and 12
months are a sensitivity check, all three reported.

| | per month | max drawdown | worst year |
|---|---|---|---|
| held, 1x | 0.84% | −55% | −37% |
| held, 1.5x | 0.90% | −76% | −54% |
| held, 2x | 0.89% | −90% | −68% |
| trend rule, 1x (10 / 8 / 12 months) | 0.71 / 0.76 / 0.78% | −28 / −28 / −21% | −22 / −22 / −13% |
| trend rule, 1.5x | 0.82 / 0.90 / 0.92% | −40 / −40 / −31% | −32 / −32 / −19% |
| trend rule, 2x | 0.90 / 1.01 / 1.03% | −50 / −50 / −41% | −41 / −41 / −26% |

Over 2016-04..2026-12 the rule at 1x made 0.66 / 0.82 / 0.86%/mo
against 1.11% held, and the 10-month rule lost 22% in 2022; over
2000–2012 it made 0.45%/mo against 0.13% held. It cuts the long bear
markets and costs in sideways ones; it does not raise the return.

**The protocols' pass marks from the 2026-12-31 close.** Primary
(1.8%/mo over 12 months): +44.1% needed by 2027-07-20; process
(1.65%/mo): +31.1% by 2027-07-27. Share of all windows of that length
in the point-in-time 2x curves that reach the mark without touching the
kill level: 6.2% and 21.6%. Share that touch the kill level (a further
fall of 22.9% / 14.7% / 28.5% for primary / X / process): 22%, 36%,
18%. Candidate X's absolute backstop (−35%) is 7.6% below today's value
and is passed in 57% of windows. These are unconditional frequencies
from overlapping windows in a decade that was strong for the index.

**Limits.** The intercepts and the compounding estimates are rough: 129
months, one market, a benchmark of one index. The point-in-time curves
remain upper bounds. The index section is a calculation on one ETF, not
an engine run. None of this was pre-registered.

**Status of the wider-universe question.** The Norgate run named above
will not happen (owner's decision, 2027-01-02). The free route written
up on 2026-09-29 (SEC filings of the iShares Russell funds for
membership, Tiingo's free tier for delisted prices) is not built and
needs a Tiingo key that has not been set. Either could show that the
wider-universe figures are false; the table above says neither could
show them to be reliable.
