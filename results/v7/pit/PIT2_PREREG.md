# PIT2 — the three live constructions on point-in-time S&P 500 membership, to 2026-12-31

Written 2027-01-01, before any run of this measurement. Owner's question:
what can the three live accounts realistically earn on the stocks the
bot actually trades? The bot receives the S&P 500 list and nothing else
(`SELECTION_2027_REPORT.md`, last section); every reference on its
scoreboards was measured on the 1,040-name research universe.

This is a measurement under fixed settings, not a search. Nothing is
chosen among the arms; every run is ledgered (family `pit2`) and every
number is reported.

## What already exists

`PIT_REPORT.md` (WS1c, 2026-07-16) measured the primary's un-gated blend
to 2026-03-27: 3.68%/mo on the research universe, 1.08%/mo with
selection restricted to point-in-time S&P 500 members (2x). PIT2 keeps
that method and adds the other two live constructions, the overlays the
bundles carry, and the nine months to 2026-12-31.

## Constructions (sleeves and parameters as the live bundles carry them)

| | blend (equal thirds) | overlays in the bundle |
|---|---|---|
| P — primary `combo_v2.3_nofreeze` | `xs_momentum` n30 + `dual_momentum_voltarget` n30 + `adaptive_voltarget_momentum` n30 | book-drawdown gate, 60 d, ramp 12% → 30% |
| X — Candidate X `ASM_Bst_BTF1` | `residual_momentum` (market+sector betas, raw, n30) + dual n30 + adaptive n30 | the same book gate; SPY-drawdown freeze (21 d peak, 12%, 8%, 14 d) |
| R — process, 2026/2027 picks | dual n30 + `xs_momentum` n30 + `xs_momentum` n50 | none |

R uses the slot's current picks over the whole history. They are the
walk-forward picks of the 2024, 2025 and 2026 legs, so from 2024-01-01
R is the process as it would have run; before that the picks are
hindsight and R is not the walk-forward process.

## Arms

- Universe: research (no restriction) and PIT (at each decision date a
  sleeve may pick only names that were index members on that date;
  signals on full price history, engine prices unmasked — the WS1c
  method, `strategies._restrict_to_eligible`).
- Overlays: none, and as in the bundle (P, X). The gate and the freeze
  are daily multipliers on the pre-leverage book, applied to the
  decision-side daily frame as in `validation/book_gate.py`
  (`book_drawdown_series`, `linear_ramp_gate`) and
  `assemble_candidates.py` (`freeze_signal_spy_drawdown`); the gate is
  computed from the arm's own un-gated book.
- Leverage 1.0 and 2.0 (live is 2.0).
- 20 runs in all.

NOT modelled in any arm: the portfolio tier stops (the live stop layer).

## Engine and data

`exp_lib.run_trial`, `engine_v2`, next open, 5 bp per side, margin
600 bp a year on gross above 1.0x, leverage cap 2.0 — the settings of
`PIT_REPORT.md` and of the process reference. Panel: the append-only
extension `data_cache_2026-12-31.pkl` (sha256 `13bd66e3…a952`); up to
2026-03-27 it is the frozen panel cell for cell. Strategy code is not
edited (hash `d96673b28e`).

`strategies_v2.residual_momentum` has no eligibility parameter. The PIT
arm uses a twin in the experiment script that repeats its loop and
applies `strategies._restrict_to_eligible` to the scores before the
top-30 cut — the same helper at the same place as in the other sleeves.
Checked before use: without a restriction the twin returns exactly the
frame `residual_momentum` returns.

## Membership to 2026-12-31 — append only

The frozen reconstruction (Wikipedia scrape of 2026-07-14, events to
2026-06-22) is used unchanged for every date it covers. It is extended
to 2026-12-31 by applying, forward in time, the change-log events dated
after 2026-07-14 from ONE fresh fetch of the same page. The frozen
parquets are not overwritten.

- A symbol that changed since July is resolved by matching the CIK
  between the frozen and the fresh constituents tables; the panel's
  (older) symbol is kept.
- Checks, each of which stops the run: a new removal must name a
  then-member; a new addition must name a non-member; the member set on
  2026-12-31 must equal the fresh constituents table after the symbol
  map; the daily count must stay in [495, 510].
- Events the fresh log dates on or before 2026-07-14 that the frozen log
  lacks are counted and reported, not applied.

## Fidelity gates (stop if missed)

Sliced at 2026-03-27 from the runs on the extended panel:
1. P, research universe, no overlay, 2x: geometric 3.68%/mo ± 0.2 pp,
   Sharpe 1.06 ± 0.03, max drawdown −60.3% ± 1 pp (the published row;
   tolerances of `exp_pit_survivorship.py`).
2. P, PIT, no overlay, 2x: geometric 1.08%/mo ± 0.05 pp, max drawdown
   −56.5% ± 0.5 pp (the `PIT_REPORT.md` row).

## What will be reported

From each run's equity: the window to 2026-03-27, the window to
2026-12-31, 2019 on, 2023 on, every calendar year, and each slot's live
window (P from the 2026-07-17 close, X from 2026-07-20, R from
2026-07-24, to 2026-12-31) next to the live account's corrected return.
Also the share of each research-universe book that sits outside the
index, and the gate and freeze engagement.

## Limits, known before running

- Still an upper bound. Members that left the market have no bars in
  the panel: 24.8% of the index in 2016, 17% in 2019, 8.5% in 2023,
  4.4% in 2025, 1.6% in 2026. The PIT arm cannot hold what it cannot
  see, so early years flatter it most; 2023 on is the cleanest read.
- April–December 2026 rests on one Yahoo fetch; 28 names end in March.
- The live bot trades Wikipedia's list of the day; this reproduces it at
  the change log's granularity.
- Tier stops are not modelled, so drawdowns here are those of the
  strategy with its own gates, not of the account with its stop layer.
- R before 2024 uses picks chosen with hindsight.

---

## Addendum 1 — 2027-01-01, before any run

The first start of `exp_pit_live.py` stopped at the membership step,
before any sleeve was built and before any run: the constituents page no
longer carries a change log. Its history shows why. On 2026-08-11
(revision 1368903137, edit summary "move to Historical components of the
S&P 500, format") the "Selected changes" table was moved to the article
*Historical components of the S&P 500*. The constituents page keeps only
the current table.

What changes in the rule above, and nothing else:

- The change-log events after 2026-07-14 are taken from ONE fetch of
  that article (`data_pit/raw/sp500_changes_page_20270101.html`, 418 rows,
  latest event 2026-12-21). The table has gained a seventh column
  (`Refs`); it is identified by its header (effective date, added,
  removed), not by its position or width.
- The current constituents table — for the CIK symbol map and for the
  end-of-2026 check — comes from the fetch of the original page already
  made (`data_pit/raw/sp500_page_20270101.html`, 503 rows).
- All checks stand as written, including the comparison of the moved
  log's rows dated on or before 2026-07-14 with the frozen log (counted
  and reported, not applied).

The frozen reconstruction is still used unchanged for every date it
covers, and the frozen parquets are still not overwritten.
