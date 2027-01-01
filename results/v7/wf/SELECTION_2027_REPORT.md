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
